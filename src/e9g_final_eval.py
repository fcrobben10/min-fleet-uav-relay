r"""E9g：最终规划 + 全面评估（论文主表）。
新文件。读 data\scenes、data\relay_ds_v2、data\joint_ds、data\models\joint_v2.pt（--jnet）、data\models\relay_alt_vis.pt、
E8b 的 per_scene.csv（32 m 参照），只往 results\27_e9g_final\ 里写。

最终规划（在 E9f 最好一档上再改三处）：
  1. 单机阶段不分区（按网络分数取前 B 个）——单机只要窗口附近的位置，E9f 分区后在 291、296 上多派了一架；
     两架、三架阶段才分区（一半窗口 300 m 内、一半其余地方），中继 / 搭档位置不会被挤掉。
  2. 保底网：单机阶段用旧每步网络的覆盖区域；两架、三架阶段用覆盖区域 ∪ 中继图前 B 个。
  3. 候选先加再加架数：单机 B→8B，两架 B→8B，三架 B→2B（E9f 三架只给 B/2，274、287、297 连 3 架都没排出）。
  可选：测试时 8 向平均（输入旋转、翻转成 8 份，各推理一次再转回来取平均），不用重训。
对比（--variants）：
  final       最终规划
  final_tta   最终规划 + 测试时 8 向平均
  e9f         E9f 最好的一档（网络+分区+保底含中继+先加候选），作参照
  random_esc  随机 + 先加候选（单机 B→8B，两架 B→4B）
  joint       轨迹感知标签前 B 个（上限；难题组没有标签）
场景组（--groups）：test（270~299）、pool（300~499，训练没见过）、hard（精确解至少要 3 架）；
点阵（--lattices）：64（R = 72、144）和 32（R = 72，只 test 组有参照）。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e9g_final_eval.py --groups test --lattices 64 --device cuda
先只跑原测试集 64 m（约 5 分钟），选定 final 还是 final_tta；然后全部：
    cd D:\papermeeting2; python src\e9g_final_eval.py --variants "最终选定的那个,random_esc,joint" --device cuda
全部约 1 小时。
输出 results\27_e9g_final\：summary.txt（发回这个）、per_scene.csv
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
import joint_common as JC
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "27_e9g_final"
TC = RA.CFG["relay_train"]
NAME = {"final": "最终规划", "final_tta": "最终规划+8向平均", "e9f": "E9f 最好一档", "random_esc": "随机+先加候选",
        "joint": "轨迹感知标签（上限）"}
GROUP = {"test": "原测试集 270~299", "pool": "新场景池 300~499（训练没见过）", "hard": "E10：精确解至少要 3 架"}
pc = time.perf_counter


def tta(predict):
    """测试时 8 向平均：x[6,H,W] 旋转 / 翻转成 8 份，各推理一次，输出转回来取平均。"""
    def f(x):
        acc, tt = None, 0.0
        for k in range(8):
            r = k % 4
            xk = np.flip(x, axis=2) if k >= 4 else x
            xk = np.ascontiguousarray(np.rot90(xk, r, axes=(1, 2)))
            yk, t = predict(xk)
            yk = np.rot90(yk, -r, axes=(1, 2))
            if k >= 4:
                yk = np.flip(yk, axis=2)
            acc = yk.astype(np.float64) if acc is None else acc + yk
            tt += t
        return (acc / 8).astype(np.float32), tt
    return f


def cand_sets(ctx, plan, top_fn, B, P, w, region):
    park = C9.park_set(ctx, plan, P)
    base = []
    for k in range(len(ctx.W)):
        s = np.union1d(top_fn(k, B), park)
        if region is not None:
            s = np.union1d(s, region[k])
        base.append(s)
    T = len(base)
    return [np.unique(np.concatenate(base[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]


def run(ctx, lat, R, ladder, P, w):
    """ladder：[(架数, B, top_fn, region)]，依次试，排出就停。"""
    plan = B9.Plan(ctx, lat)
    t_dp, got, used = 0.0, None, None
    for nf, B, fn, reg in ladder:
        Cs = cand_sets(ctx, plan, fn, B, P if nf < 3 else P // 2, w, reg)
        t0 = pc()
        val, path = B9.dp_fleet(plan, Cs, R, nf)
        t_dp += pc() - t0
        if np.isfinite(val):
            got, used = (nf, val, path), float(np.mean([len(c) for c in Cs]))
            break
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, n_cand=used or np.nan)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--groups", default="test,pool,hard")
    ap.add_argument("--variants", default="final,final_tta,e9f,random_esc,joint")
    ap.add_argument("--lattices", default="64,32")
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jnet", default=str(Path("data") / "models" / "joint_v2.pt"))
    ap.add_argument("--region-src", default="net", help="保底网来源：net（正式）或 oracle（只用于测试）")
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    vars_ = [v.strip() for v in args.variants.split(",") if v.strip()]
    lats = [int(x) for x in args.lattices.split(",") if x.strip()]
    lat_R = [(64, 72.0), (64, 144.0)] * (64 in lats) + [(32, 72.0)] * (32 in lats)
    B = args.base_b
    need_j = any(v in ("final", "final_tta", "e9f") for v in vars_)
    jp = D9.make_jnet(args.jnet, args.device) if need_j else None
    if need_j and jp is None:
        print(f"没有找到 {args.jnet}"); raise SystemExit(1)
    pred = None
    if need_j and args.region_src == "net":
        import eval_relay_v3 as EV
        pred = EV.make_predictor("vis", args.device)
        if pred is None:
            print("没有旧的每步网络 relay_alt_vis.pt（保底网要用）"); raise SystemExit(1)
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
    print(f"组 {groups}（test {len(test)}、pool {len(pool)}、hard {len(hard)} 个场景）；规划 {vars_}；B = {B}；点阵与 R {lat_R}；"
          f"jnet {jp['path'] + '（第 ' + str(jp['epoch']) + ' 轮，' + jp['dev'] + '）' if jp else '无'}", flush=True)
    rows = []
    t_all = pc()
    for j, (g, idx) in enumerate(todo):
        ctx = B9.Ctx(idx)
        ref64 = D9.ref_e12(idx)
        rng = np.random.default_rng([idx, 9])
        my_lat = [(l, R) for l, R in lat_R if not (g in ("pool", "hard") and l == 32)]
        if g == "hard":
            my_lat = [(l, R) for l, R in my_lat if ref64.get(int(R), {}).get("nf", 0) >= 3]
        else:
            my_lat = [(l, R) for l, R in my_lat if
                      (l == 64 and ref64.get(int(R), {}).get("nf", 9) <= 2) or (l == 32 and (idx, 32, int(R)) in ref32)]
        if not my_lat:
            continue
        used_lats = sorted({l for l, _ in my_lat})
        jm, jm_t, t_fwd, t_fwd_t = {}, {}, 0.0, 0.0
        if jp:
            pf = jp["predict"]
            pt = tta(pf)
            for k in range(len(ctx.W)):
                x = JC.joint_input(ctx.sc, k, jp["ctx"])
                if any(v in ("final", "e9f") for v in vars_):
                    lo, t = pf(x); jm[k] = lo; t_fwd += t
                if "final_tta" in vars_:
                    lo, t = pt(x); jm_t[k] = lo; t_fwd_t += t
        regs, t_fwd_r = {}, 0.0
        if jp:
            if args.region_src == "net":
                sco, t_fwd_r = ctx.scores("net", pred, rng, used_lats)
            else:
                sco, _ = ctx.scores("oracle", None, rng, used_lats)
            for l in used_lats:
                nd = ctx.nodes[l]
                z = nd[:, 2]
                near = B9.Plan(ctx, l).near
                r1, r2 = [], []
                for k, (cs, rs, prob) in enumerate(sco[l]):
                    ci = np.nonzero(near[k])[0]
                    order = ci[np.lexsort((z[ci], -cs[ci]))]
                    n = int(np.clip((prob[ci] >= args.theta).sum(), B, 4 * B))
                    r1.append(order[:n])
                    r2.append(np.union1d(order[:n], np.lexsort((z, -rs))[:B]))
                regs[l] = (r1, r2, near)
        rnd = ctx.scores("random", None, rng, used_lats)[0]
        dj = JC.load_labels(idx, len(ctx.W), len(ctx.nodes[64]))
        for lat, R in my_lat:
            nd = ctx.nodes[lat]
            z = nd[:, 2]
            if g == "hard":
                e = None
            elif lat == 64:
                v = ref64[int(R)]
                e = dict(nf=v["nf"], opt=v["opt"])
            else:
                v = ref32[(idx, 32, int(R))]
                e = dict(nf=v["nf"], opt=v["joint1"] if v["nf"] == 1 else v["joint2"])
            for var in vars_:
                if var in ("final", "final_tta", "e9f"):
                    c = jp["reach"].index(int(R))
                    maps = jm_t if var == "final_tta" else jm
                    js = [B9.block_scores([maps[k][c]], nd, float(lat))[0] for k in range(len(ctx.W))]
                    r1, r2, near = regs[lat]

                    def plain(k, b, js_=js):
                        return np.lexsort((z, -js_[k]))[:b]

                    def strat(k, b, js_=js, near_=near):
                        ci = np.nonzero(near_[k])[0]
                        co = np.nonzero(~near_[k])[0]
                        return np.union1d(ci[np.lexsort((z[ci], -js_[k][ci]))[:b - b // 2]],
                                          co[np.lexsort((z[co], -js_[k][co]))[:b // 2]])
                    if var == "e9f":
                        lad = [(1, m * B, strat, r2) for m in (1, 2, 4, 8)] + [(2, m * B, strat, r2) for m in (1, 2, 4, 8)] + \
                              [(3, max(2, B // 2), strat, None)]
                    else:
                        lad = [(1, m * B, plain, r1) for m in (1, 2, 4, 8)] + [(2, m * B, strat, r2) for m in (1, 2, 4, 8)] + \
                              [(3, m * B, strat, None) for m in (1, 2)]
                    t_fwd_v = (t_fwd_t if var == "final_tta" else t_fwd) + t_fwd_r
                elif var == "joint":
                    if dj is None or int(R) not in JC.REACH or not dj[1][JC.REACH.index(int(R))]:
                        continue
                    de = dj[2][JC.REACH.index(int(R))]
                    js = ([np.where(np.isfinite(d), -d, -1e9) for d in de] if lat == 64 else D9.joint_scores_32(ctx, de))
                    lad = [(1, B, (lambda js_: lambda k, b: np.lexsort((z, -js_[k]))[:b])(js), None),
                           (2, B, (lambda js_: lambda k, b: np.lexsort((z, -js_[k]))[:b])(js), None),
                           (3, max(2, B // 2), (lambda js_: lambda k, b: np.lexsort((z, -js_[k]))[:b])(js), None)]
                    t_fwd_v = 0.0
                else:
                    near_r = B9.Plan(ctx, lat).near

                    def rfn(k, b, sc_=rnd[lat], near_=near_r):
                        cs, rs, _ = sc_[k]
                        ci = np.nonzero(near_[k])[0]
                        return np.union1d(ci[np.lexsort((z[ci], -cs[ci]))[:b // 2]], np.lexsort((z, -rs))[:b - b // 2])
                    lad = [(1, m * B, rfn, None) for m in (1, 2, 4, 8)] + [(2, m * B, rfn, None) for m in (1, 2, 4)] + \
                          [(3, max(2, B // 2), rfn, None)]
                    t_fwd_v = 0.0
                r = dict(group=g, scene=idx, var=var, lat=lat, R=R, steps=len(ctx.W), exact_nf=e["nf"] if e else np.nan,
                         t_vis=ctx.t_vis, t_fwd=t_fwd_v)
                r.update(run(ctx, lat, R, lad, args.park, args.w))
                r["t_total"] = ctx.t_vis + t_fwd_v + r["t_los"] + r["t_cov"] + r["t_dp"]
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
    L = [f"E9g 最终规划评估  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""),
         f"CPU {E3.cpu_name()}；jnet {jp['path'] + '（第 ' + str(jp['epoch']) + ' 轮，' + jp['dev'] + '）' if jp else '无'}；"
         f"基础候选数 B = {B}，停靠 {args.park} 个，并上前后各 {args.w} 步；保底网来源 {args.region_src}"]
    for g in groups:
        L.append("")
        L.append(f"【{GROUP[g]}】" + ("  64 m 参照来自 E12、32 m 参照来自 E8b" if g == "test" else ("  参照来自 E12" if g == "pool" else "  没有精确参照")))
        for lat, R in lat_R:
            X0 = [r for r in rows if r["group"] == g and r["lat"] == lat and r["R"] == R]
            if not X0:
                continue
            L.append(f"   {lat} m 点阵，R = {R:g} m（{len({r['scene'] for r in X0})} 个场景）")
            if g == "hard":
                L.append(f"   {'规划':20s}{'排出 3 架可行方案':>14s}{'排出时平均海拔(中位)':>18s}{'视距条数':>9s}{'耗时(中位)':>10s}{'复核':>6s}")
            else:
                L.append(f"   {'规划':20s}{'架数同精确':>9s}{'多用':>5s}   同架数时海拔差(中位/90分位/最大)   <=3 m 的比例"
                         f"{'最终每步候选':>12s}{'视距条数':>9s}{'耗时(中位)':>10s}{'复核':>6s}")
            for v in vars_:
                X = [r for r in X0 if r["var"] == v]
                if not X:
                    continue
                tl = f"{B9.pct([r['n_pairs'] + r['n_rays'] for r in X], 50) / 1e4:>7.2f} 万{B9.pct([r['t_total'] for r in X], 50):>9.1f} s{sum(r['ok'] for r in X):>4d}/{len(X)}"
                if g == "hard":
                    got = [r for r in X if r["nf"] == 3]
                    L.append(f"   {NAME[v]:20s}{len(got):>9d}/{len(X):<4d}{B9.pct([r['joint'] for r in got], 50):>16.1f} m{tl}")
                else:
                    same = sum(1 for r in X if r["nf"] == r["exact_nf"])
                    more = sum(1 for r in X if r["nf"] > r["exact_nf"])
                    gg = [r["gap_same"] for r in X]
                    ok3 = np.mean([x <= 3 for x in gg if np.isfinite(x)]) * 100 if np.isfinite(gg).any() else float("nan")
                    L.append(f"   {NAME[v]:20s}{same:>6d}/{len(X):<3d}{more:>5d}   {B9.pct(gg, 50):7.1f} /{B9.pct(gg, 90):6.1f} /{B9.pct(gg, 100):6.1f} m"
                             f"{ok3:>10.0f}%{B9.pct([r['n_cand'] for r in X], 50):>12.0f}{tl}")
            L.append("")
    L.append("说明：多用 = 比精确解多用的架数；同架数时海拔差 = 架数与精确相同的场景里平均海拔之差，<=3 m 的比例按这些场景算；"
             "最终每步候选 = 排出方案那一级的每步候选数（中位）；视距条数含基站视线；耗时含基站视域、网络前向、视距、覆盖、规划。")
    L.append(f"总用时 {(pc() - t_all) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
