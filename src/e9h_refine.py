r"""E9h：多模型平均 + 方案附近再精修 —— 补 E9g"最终规划"的两块短板（R = 72 还多用一架的 4 个场景；海拔差长尾）。
新文件。读的东西同 E9g，只往 results\28_e9h_refine\ 里写。依赖 e9g_final_eval.py 等。

两个修法（都不用重训）：
  多模型平均（ens）：几个不同随机种子训出的轨迹感知网络，输出取平均再排候选。
  精修（ref）：方案排出来以后，把每一步每架无人机周围的点阵邻点（前后左右各 --ref-r 格以内）并进候选（再并上前后各 1 步），
              用同一个动态规划再解一遍：先试少一架，再试同样架数飞得更低；重复，直到不再变好或到 --ref-iter 轮。
              候选只增不减（原方案一定还在里面），所以每一轮只会更好、不会更差。
对比（--variants）：
  final            E9g 最终规划（单个模型）
  final_ref        最终规划 + 精修
  final_ens        最终规划，网络换成多模型平均
  final_ens_ref    多模型平均 + 精修
  random_esc       随机 + 先加候选
  random_ref       随机 + 先加候选 + 精修（看精修本身能补多少，网络的贡献要扣掉这一块）
  joint            轨迹感知标签（上限）

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e9h_refine.py --device cuda
默认原测试集、64 m、R = 72 和 144，约 10 分钟。多模型平均默认用 joint_v2.pt、joint_v2_s1.pt、joint_v2_s2.pt，
种子模型还没训完时自动跳过 ens 两档，先出精修的结果；训完再跑一遍同样的命令即可。
其他：--ensemble "data\models\joint_v2.pt,data\models\joint_v2_s1.pt"；--ref-r 2；--ref-iter 3；--groups / --lattices 同 E9g
输出 results\28_e9h_refine\：summary.txt（发回这个）、per_scene.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9c_joint_oracle as C9
import e9d_eval_jnet as D9
import e9g_final_eval as G9
import joint_common as JC
import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "28_e9h_refine"
TC = RA.CFG["relay_train"]
NAME = {"final": "最终规划", "final_ref": "最终规划+精修", "final_ens": "多模型平均", "final_ens_ref": "多模型平均+精修",
        "random_esc": "随机+先加候选", "random_ref": "随机+先加候选+精修", "joint": "轨迹感知标签（上限）"}
pc = time.perf_counter


def grid_of(ctx, lat):
    nd = ctx.nodes[lat]
    Gn = int(np.floor((SG.HALF_CORE - E3.X0 - 1e-6) / lat)) + 1
    gi = np.round((nd[:, 0] - E3.X0) / lat).astype(int)
    gj = np.round((nd[:, 1] - E3.X0) / lat).astype(int)
    grid = np.full((Gn, Gn), -1)
    grid[gi, gj] = np.arange(len(nd))
    return gi, gj, grid


def neigh(nodes_list, gi, gj, grid, r):
    out = []
    for u in nodes_list:
        i, j = gi[u], gj[u]
        sl = grid[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
        out.append(sl[sl >= 0])
    return np.unique(np.concatenate(out)) if out else np.array([], int)


def run_ref(ctx, lat, R, ladder, P, w, refine, r_cells, iters):
    """同 E9g.run，但保留轨迹，并可在方案附近精修。"""
    plan = B9.Plan(ctx, lat)
    t_dp, got, Cs_ok = 0.0, None, None
    for nf, B, fn, reg in ladder:
        Cs = G9.cand_sets(ctx, plan, fn, B, P if nf < 3 else P // 2, w, reg)
        t0 = pc()
        val, path = B9.dp_fleet(plan, Cs, R, nf)
        t_dp += pc() - t0
        if np.isfinite(val):
            got, Cs_ok = (nf, val, path), Cs
            break
    n_ref, nf0, val0 = 0, (got[0] if got else 4), (got[1] if got else np.nan)
    if got and refine:
        gi, gj, grid = grid_of(ctx, lat)
        T = len(ctx.W)
        for it in range(iters):
            nf, val, path = got
            add = [neigh(q, gi, gj, grid, r_cells) for q in path]
            Cs_new = [np.unique(np.concatenate([Cs_ok[k]] + add[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]
            better = None
            for nf2 in range(1, nf + 1):
                if nf2 == 3 and max(len(c) for c in Cs_new) > 160:
                    continue
                t0 = pc()
                v2, p2 = B9.dp_fleet(plan, Cs_new, R, nf2)
                t_dp += pc() - t0
                if np.isfinite(v2) and (nf2 < nf or v2 < val - 1e-6):
                    better = (nf2, v2, p2)
                    break
                if np.isfinite(v2) and nf2 == nf:
                    break
            if better is None:
                break
            got, Cs_ok, n_ref = better, Cs_new, n_ref + 1
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays,
             n_cand=float(np.mean([len(c) for c in Cs_ok])) if Cs_ok else np.nan, n_ref=n_ref, nf0=nf0, joint0=val0)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--groups", default="test")
    ap.add_argument("--variants", default="final,final_ref,final_ens,final_ens_ref,random_esc,random_ref,joint")
    ap.add_argument("--lattices", default="64")
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--ref-r", type=int, default=2, help="精修时并入方案周围几格以内的点阵邻点")
    ap.add_argument("--ref-iter", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jnet", default=str(Path("data") / "models" / "joint_v2.pt"))
    ap.add_argument("--ensemble", default=",".join(str(Path("data") / "models" / f) for f in
                                                   ("joint_v2.pt", "joint_v2_s1.pt", "joint_v2_s2.pt")))
    ap.add_argument("--region-src", default="net")
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    vars_ = [v.strip() for v in args.variants.split(",") if v.strip()]
    lats = [int(x) for x in args.lattices.split(",") if x.strip()]
    lat_R = [(64, 72.0), (64, 144.0)] * (64 in lats) + [(32, 72.0)] * (32 in lats)
    B = args.base_b
    jp = D9.make_jnet(args.jnet, args.device)
    if jp is None:
        print(f"没有找到 {args.jnet}"); raise SystemExit(1)
    ens = None
    if any("ens" in v for v in vars_):
        ps = [p.strip() for p in args.ensemble.split(",") if p.strip()]
        ms = [D9.make_jnet(p, args.device) for p in ps]
        if len(ps) < 2 or any(m is None for m in ms):
            print(f"多模型平均要的模型不全（{ps}），先跳过 ens 两档"); vars_ = [v for v in vars_ if "ens" not in v]
        else:
            def ens_predict(x, ms=ms):
                outs = [m["predict"](x) for m in ms]
                return np.mean([o[0] for o in outs], axis=0), sum(o[1] for o in outs)
            ens = dict(predict=ens_predict, reach=ms[0]["reach"], ctx=ms[0]["ctx"], n=len(ms))
    pred = None
    if args.region_src == "net":
        import eval_relay_v3 as EV
        pred = EV.make_predictor("vis", args.device)
        if pred is None:
            print("没有旧的每步网络 relay_alt_vis.pt"); raise SystemExit(1)
    ref32 = B9.read_exact()
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    test = [i for i in range(TC["test"][0], TC["test"][1] + 1) if has(i)]
    pool = [i for i in range(300, 500) if has(i)]
    hard = [i for i in test + pool if any(v["nf"] >= 3 for v in D9.ref_e12(i).values())]
    todo = []
    for g in groups:
        ids = {"test": test, "pool": pool, "hard": hard}[g]
        if args.quick:
            ids = ids[:2] if g != "hard" else ids[:1]
        todo += [(g, i) for i in ids]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"组 {groups}；规划 {vars_}；B = {B}；精修 {args.ref_r} 格、最多 {args.ref_iter} 轮；点阵与 R {lat_R}；"
          f"单模型 {jp['path']}；多模型平均 {ens['n'] if ens else 0} 个", flush=True)
    rows = []
    t_all = pc()
    for j, (g, idx) in enumerate(todo):
        ctx = B9.Ctx(idx)
        ref64 = D9.ref_e12(idx)
        rng = np.random.default_rng([idx, 9])
        my = [(l, R) for l, R in lat_R if not (g in ("pool", "hard") and l == 32)]
        if g == "hard":
            my = [(l, R) for l, R in my if ref64.get(int(R), {}).get("nf", 0) >= 3]
        else:
            my = [(l, R) for l, R in my if (l == 64 and ref64.get(int(R), {}).get("nf", 9) <= 2) or (l == 32 and (idx, 32, int(R)) in ref32)]
        if not my:
            continue
        used = sorted({l for l, _ in my})
        maps, tf = {}, {}
        for key, model in (("single", jp), ("ens", ens)):
            if model is None or not any((("ens" in v) == (key == "ens")) and v.startswith("final") for v in vars_):
                continue
            maps[key], tf[key] = [], 0.0
            for k in range(len(ctx.W)):
                lo, t = model["predict"](JC.joint_input(ctx.sc, k, model["ctx"]))
                maps[key].append(lo)
                tf[key] += t
        if args.region_src == "net":
            sco, t_fwd_r = ctx.scores("net", pred, rng, used)
        else:
            sco, t_fwd_r = ctx.scores("oracle", None, rng, used)
        regs = {}
        for l in used:
            z = ctx.nodes[l][:, 2]
            near = B9.Plan(ctx, l).near
            r1, r2 = [], []
            for k, (cs, rs, prob) in enumerate(sco[l]):
                ci = np.nonzero(near[k])[0]
                order = ci[np.lexsort((z[ci], -cs[ci]))]
                n = int(np.clip((prob[ci] >= args.theta).sum(), B, 4 * B))
                r1.append(order[:n])
                r2.append(np.union1d(order[:n], np.lexsort((z, -rs))[:B]))
            regs[l] = (r1, r2, near)
        rnd = ctx.scores("random", None, rng, used)[0]
        dj = JC.load_labels(idx, len(ctx.W), len(ctx.nodes[64]))
        for lat, R in my:
            nd = ctx.nodes[lat]
            z = nd[:, 2]
            if g == "hard":
                e = None
            elif lat == 64:
                e = dict(nf=ref64[int(R)]["nf"], opt=ref64[int(R)]["opt"])
            else:
                v = ref32[(idx, 32, int(R))]
                e = dict(nf=v["nf"], opt=v["joint1"] if v["nf"] == 1 else v["joint2"])
            r1, r2, near = regs[lat]
            for var in vars_:
                refine = var.endswith("_ref")
                if var.startswith("final"):
                    key = "ens" if "ens" in var else "single"
                    model = ens if key == "ens" else jp
                    c = model["reach"].index(int(R))
                    js = [B9.block_scores([m[c]], nd, float(lat))[0] for m in maps[key]]

                    def plain(k, b, js_=js):
                        return np.lexsort((z, -js_[k]))[:b]

                    def strat(k, b, js_=js, near_=near):
                        ci = np.nonzero(near_[k])[0]
                        co = np.nonzero(~near_[k])[0]
                        return np.union1d(ci[np.lexsort((z[ci], -js_[k][ci]))[:b - b // 2]],
                                          co[np.lexsort((z[co], -js_[k][co]))[:b // 2]])
                    lad = [(1, m * B, plain, r1) for m in (1, 2, 4, 8)] + [(2, m * B, strat, r2) for m in (1, 2, 4, 8)] + \
                          [(3, m * B, strat, None) for m in (1, 2)]
                    t_fwd = tf[key] + t_fwd_r
                elif var == "joint":
                    if dj is None or int(R) not in JC.REACH or not dj[1][JC.REACH.index(int(R))]:
                        continue
                    de = dj[2][JC.REACH.index(int(R))]
                    js = [np.where(np.isfinite(d), -d, -1e9) for d in de] if lat == 64 else D9.joint_scores_32(ctx, de)
                    fn = (lambda js_: lambda k, b: np.lexsort((z, -js_[k]))[:b])(js)
                    lad = [(1, B, fn, None), (2, B, fn, None), (3, max(2, B // 2), fn, None)]
                    t_fwd = 0.0
                else:
                    def rfn(k, b, sc_=rnd[lat], near_=near):
                        cs, rs, _ = sc_[k]
                        ci = np.nonzero(near_[k])[0]
                        return np.union1d(ci[np.lexsort((z[ci], -cs[ci]))[:b // 2]], np.lexsort((z, -rs))[:b - b // 2])
                    lad = [(1, m * B, rfn, None) for m in (1, 2, 4, 8)] + [(2, m * B, rfn, None) for m in (1, 2, 4)] + \
                          [(3, max(2, B // 2), rfn, None)]
                    t_fwd = 0.0
                r = dict(group=g, scene=idx, var=var, lat=lat, R=R, steps=len(ctx.W), exact_nf=e["nf"] if e else np.nan,
                         t_vis=ctx.t_vis, t_fwd=t_fwd)
                r.update(run_ref(ctx, lat, R, lad, args.park, args.w, refine, args.ref_r, args.ref_iter))
                r["t_total"] = ctx.t_vis + t_fwd + r["t_los"] + r["t_cov"] + r["t_dp"]
                if e:
                    r["gap_same"] = (r["joint"] - e["opt"]) if r["nf"] == e["nf"] else np.nan
                rows.append(r)
        if (j + 1) % 5 == 0 or j + 1 == len(todo):
            print(f"  {j + 1}/{len(todo)}（{g} terrain_{idx:04d}），已用 {(pc() - t_all) / 60:.1f} 分钟", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    L = [f"E9h 多模型平均与精修  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""),
         f"CPU {E3.cpu_name()}；单模型 {jp['path']}（第 {jp['epoch']} 轮，{jp['dev']}）；多模型平均 {ens['n'] if ens else 0} 个；"
         f"B = {B}，停靠 {args.park} 个，并上前后各 {args.w} 步；精修：方案周围 {args.ref_r} 格以内、最多 {args.ref_iter} 轮"]
    for g in groups:
        L.append("")
        L.append(f"【{G9.GROUP[g]}】")
        for lat, R in lat_R:
            X0 = [r for r in rows if r["group"] == g and r["lat"] == lat and r["R"] == R]
            if not X0:
                continue
            L.append(f"   {lat} m 点阵，R = {R:g} m（{len({r['scene'] for r in X0})} 个场景）")
            if g == "hard":
                L.append(f"   {'规划':18s}{'排出 3 架可行方案':>14s}{'排出时平均海拔(中位)':>18s}{'视距条数':>9s}{'耗时(中位)':>10s}{'复核':>6s}")
            else:
                L.append(f"   {'规划':18s}{'架数同精确':>9s}{'多用':>5s}   同架数时海拔差(中位/90分位/最大)  <=3m 比例  精修省下的架数/平均降低"
                         f"{'视距条数':>9s}{'耗时(中位)':>10s}{'复核':>6s}")
            for v in vars_:
                X = [r for r in X0 if r["var"] == v]
                if not X:
                    continue
                tl = (f"{B9.pct([r['n_pairs'] + r['n_rays'] for r in X], 50) / 1e4:>7.2f} 万{B9.pct([r['t_total'] for r in X], 50):>9.1f} s"
                      f"{sum(r['ok'] for r in X):>4d}/{len(X)}")
                if g == "hard":
                    got = [r for r in X if r["nf"] == 3]
                    L.append(f"   {NAME[v]:18s}{len(got):>9d}/{len(X):<4d}{B9.pct([r['joint'] for r in got], 50):>16.1f} m{tl}")
                    continue
                same = sum(1 for r in X if r["nf"] == r["exact_nf"])
                more = sum(1 for r in X if r["nf"] > r["exact_nf"])
                gg = [r["gap_same"] for r in X]
                fin = [x for x in gg if np.isfinite(x)]
                ok3 = np.mean([x <= 3 for x in fin]) * 100 if fin else float("nan")
                saved = sum(1 for r in X if r["nf"] < r["nf0"])
                drop = [r["joint0"] - r["joint"] for r in X if r["nf"] == r["nf0"] and np.isfinite(r["joint0"])]
                L.append(f"   {NAME[v]:18s}{same:>6d}/{len(X):<3d}{more:>5d}   {B9.pct(gg, 50):7.1f} /{B9.pct(gg, 90):6.1f} /{B9.pct(gg, 100):6.1f} m"
                         f"{ok3:>8.0f}%   {saved:>6d} / {np.mean(drop) if drop else 0:4.1f} m     {tl}")
            L.append("")
    L.append("说明：同 E9g；'精修省下的架数' = 精修后比精修前少用一架的场景数，'平均降低' = 架数没变的场景里精修让平均海拔降了多少。")
    L.append(f"总用时 {(pc() - t_all) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
