r"""E14：规划侧"断链修补" —— 修 R = 72 时排不出方案（274、287、297）和多派一架（296）的场景。只在开发集（270~299）上调。
新文件。读的东西同 E9h（data\scenes、relay_ds_v2、joint_ds、joint_v2.pt、relay_alt_vis.pt、E8/E8b 的 per_scene.csv），
只往 results\30_e14_repair\ 里写。依赖 e9b、e9c、e9d、e9g 等。

诊断（E9h 逐场景数据 + 沙盒里 274 的精确解）：
  R = 72 时没达最优的 4 个场景里，274、287、297 不是"多一架"，而是候选里连 3 架的方案都排不出；296 是 1 架的场景用了 2 架。
  274 的精确最优轨迹：一架从第 11 步起连续 18 步以最大速度跟着车队飞（64 m 点阵上 R = 72 一步只能挪到上下左右的邻点，
  每一步的位置都被上一步卡死）；另一架停在一个看不到基站的低处、经前一架连回基站，到第 29 步再前出接替中继。
  这种一路被卡死的链，只要有一步的位置不在候选里就断了；精修只在已有方案附近找，救不回来。
修法（不重训）："断链修补"。候选上的动态规划往前推，推到某一步所有状态都不可行时，把上一步还活着的位置的"一步可达邻点"
  临时并进这一步的候选，接着往前推；还不行就往回退一步、在前一步也这样扩，最多退 --back 步。
  只在每个架数的最后一档（候选最多的那档）排不出时才启用，所以本来就排得出的场景方案完全不变；
  耗时会多一点：比如两架的场景，单机那一级排不出后也会先试一次单机修补（单机很便宜），表里的耗时照实算进去。
对比（--variants）：
  final_ref        E9h 的"最终规划 + 精修"（基线，复现）
  final_rep_ref    最终规划 + 断链修补 + 精修（新）
  random_rep_ref   随机 + 先加候选 + 断链修补 + 精修（看修补本身能补多少；网络的贡献要和它比）

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e14_repair.py --quick --device cuda
    cd D:\papermeeting2; python src\e14_repair.py --device cuda
第一条 2 个场景，约 1~2 分钟；第二条开发集 30 个场景、64 m（R = 72、144）+ 32 m（R = 72），约 15~25 分钟。
其他：--lattices "64"（只跑 64 m）；--back 3；--cap2 1200；--cap3 200；--scenes "274,287,296,297"（只跑指定场景）
输出 results\30_e14_repair\：summary.txt（发回这个）、per_scene.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e9g_final_eval as G9
import e9h_refine as H9
import joint_common as JC
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "30_e14_repair"
TC = RA.CFG["relay_train"]
NAME = {"final_ref": "最终规划+精修", "final_rep_ref": "最终规划+修补+精修", "random_rep_ref": "随机+修补+精修"}
pc = time.perf_counter


# ------------------------------------------------------------------ 断链修补
def nbr_lists(plan, R):
    """每个点阵节点的"一步可达邻点"（三维距离 <= R，含自己），按 R 缓存在 plan 上。"""
    if not hasattr(plan, "_nb"):
        plan._nb = {}
    key = round(float(R), 3)
    if key not in plan._nb:
        tree = cKDTree(plan.P)
        plan._nb[key] = [np.asarray(v, int) for v in tree.query_ball_point(plan.P, float(R) + 1e-6)]
    return plan._nb[key]


def advance(plan, Vp, Cp, Cc, k, R, nf):
    """同 B9.dp_fleet 的一步：从上一步的值 Vp（候选 Cp）转移到这一步的候选 Cc，再乘上这一步的可行性。"""
    D = np.linalg.norm(plan.P[Cp][:, None, :] - plan.P[Cc][None, :, :], axis=2) <= R + 1e-6
    preds = [np.nonzero(D[:, j])[0] for j in range(len(Cc))]
    V, bk = Vp, []
    for ax in range(nf):
        Vm = np.moveaxis(V, ax, 0)
        Wm = np.full((len(Cc),) + Vm.shape[1:], np.inf)
        Bm = np.zeros((len(Cc),) + Vm.shape[1:], np.int32)
        for j, pr in enumerate(preds):
            if len(pr):
                sub = Vm[pr]
                a = sub.argmin(axis=0)
                Wm[j] = np.take_along_axis(sub, a[None], 0)[0]
                Bm[j] = pr[a]
        V = np.moveaxis(Wm, 0, ax)
        bk.append(np.moveaxis(Bm, 0, ax))
    F, cost = B9.feas_cost(plan, Cc, k, nf)
    return np.where(F, cost + V, np.inf), bk


def alive_nodes(V, C, limit=None):
    """还活着（值有限）的状态里出现过的位置；limit 不为空时按状态好坏排序、取前 limit 个位置。"""
    fin = np.isfinite(V)
    if not fin.any():
        return np.array([], int)
    if limit is None:
        out = [C[np.nonzero(fin.any(axis=tuple(a for a in range(V.ndim) if a != ax)))[0]] for ax in range(V.ndim)]
        return np.unique(np.concatenate(out))
    flat = np.flatnonzero(fin)
    order = flat[np.argsort(V.ravel()[flat], kind="stable")]
    nodes, seen = [], set()
    for s in order:
        for i in np.unravel_index(int(s), V.shape):
            u = int(C[i])
            if u not in seen:
                seen.add(u)
                nodes.append(u)
        if len(nodes) >= limit:
            break
    return np.array(nodes, int)


def widen(Cs, k, Vprev, Cprev, nb, cap):
    """把上一步活着的位置的一步可达邻点并进第 k 步的候选；cap 限制这一步候选的总数（好状态的邻点优先）。"""
    alive = alive_nodes(Vprev, Cprev, None if cap is None else max(8, cap // 6))
    if not len(alive):
        return 0
    have = set(Cs[k].tolist())
    add = []
    for u in alive:
        for v in nb[u]:
            v = int(v)
            if v not in have:
                have.add(v)
                add.append(v)
    if cap is not None:
        add = add[:max(0, cap - len(Cs[k]))]
    if not add:
        return 0
    Cs[k] = np.union1d(Cs[k], np.array(add, int))
    return len(add)


def dp_fleet_rep(plan, Cs, R, nf, back=3, cap=None):
    """带断链修补的固定编队动态规划。返回 (全程平均海拔或 nan, 轨迹或 None, 修补后的候选, 信息)。"""
    T = len(Cs)
    Cs = [np.asarray(c, int).copy() for c in Cs]
    nb = nbr_lists(plan, R)
    info = dict(kf=-1, n_wid=0, n_back=0, steps=set())
    F, cost = B9.feas_cost(plan, Cs[0], 0, nf)
    Vs, Bk = [None] * T, [None] * T
    Vs[0] = np.where(F, cost, np.inf)
    if not np.isfinite(Vs[0]).any():
        info["kf"] = 0
        return np.nan, None, Cs, info
    k = 1
    while k < T:
        V, bk = advance(plan, Vs[k - 1], Cs[k - 1], Cs[k], k, R, nf)
        if not np.isfinite(V).any():
            if info["kf"] < 0:
                info["kf"] = k
            ok = False
            for d in range(back + 1):
                j0 = k - d
                if j0 < 1:
                    break
                for j in range(j0, k + 1):
                    if widen(Cs, j, Vs[j - 1], Cs[j - 1], nb, cap):
                        info["n_wid"] += 1
                        info["steps"].add(j)
                    if j < k:
                        Vs[j], Bk[j] = advance(plan, Vs[j - 1], Cs[j - 1], Cs[j], j, R, nf)
                V, bk = advance(plan, Vs[k - 1], Cs[k - 1], Cs[k], k, R, nf)
                info["n_back"] = max(info["n_back"], d)
                if np.isfinite(V).any():
                    ok = True
                    break
            if not ok:
                return np.nan, None, Cs, info
        Vs[k], Bk[k] = V, bk
        k += 1
    VT = Vs[T - 1]
    best = float(VT.min())
    st = list(np.unravel_index(int(np.argmin(VT)), VT.shape))
    path = [[int(Cs[T - 1][s]) for s in st]]
    for k in range(T - 1, 0, -1):
        for ax in range(nf - 1, -1, -1):
            st[ax] = int(Bk[k][ax][tuple(st)])
        path.append([int(Cs[k - 1][s]) for s in st])
    return best / (nf * T), path[::-1], Cs, info


def miss_steps(Cs, de, nf):
    """诊断用（64 m，有 E12 标签时）：逐步看候选里最好的位置离"整条任务最优"差多少（E12 的 delta）。
    返回如 "无可用 13-15；最好也差>2m 16-20；最差一步差 7.4 m"：无可用 = 候选里能用在某条可行 nf 架轨迹上的位置少于 nf 个。"""
    if de is None:
        return ""
    none_, far = [], []
    worst = 0.0
    for k, c in enumerate(Cs):
        d = np.sort(de[k][c].astype(np.float64))
        if len(d) < nf or not np.isfinite(d[nf - 1]):
            none_.append(k)
            continue
        if d[0] > 2.0:
            far.append(k)
        worst = max(worst, float(d[0]))
    out = []
    if none_:
        out.append(f"无可用 {compact(none_)}")
    if far:
        out.append(f"最好也差>2m {compact(far)}")
    out.append(f"最好位置最差的一步差 {worst:.1f} m")
    return "；".join(out)


def compact(ks):
    if not ks:
        return ""
    out, a, b = [], ks[0], ks[0]
    for x in ks[1:]:
        if x == b + 1:
            b = x
        else:
            out.append(f"{a}" if a == b else f"{a}-{b}")
            a = b = x
    out.append(f"{a}" if a == b else f"{a}-{b}")
    return " ".join(out)


# ------------------------------------------------------------------ 规划（E9h.run_ref + 修补）
def run_rep(ctx, lat, R, ladder, P, w, refine, r_cells, iters, repair, back, cap2, cap3, de=None, exact_nf=None):
    plan = B9.Plan(ctx, lat)
    t_dp, t_rep, got, Cs_ok = 0.0, 0.0, None, None
    info = dict(rep_nf=0, kf=-1, n_wid=0, n_back=0, n_wsteps=0, max_c=0, miss="")
    for nf in sorted({l[0] for l in ladder}):
        last = None
        for nf_, B, fn, reg in [l for l in ladder if l[0] == nf]:
            Cs = G9.cand_sets(ctx, plan, fn, B, P if nf < 3 else P // 2, w, reg)
            t0 = pc()
            val, path = B9.dp_fleet(plan, Cs, R, nf)
            t_dp += pc() - t0
            last = Cs
            if np.isfinite(val):
                got, Cs_ok = (nf, val, path), Cs
                break
        if got:
            break
        if last is not None and exact_nf is not None and nf == exact_nf and lat == 64:
            info["miss"] = miss_steps(last, de, nf)
        if repair and last is not None:
            t0 = pc()
            val, path, Cs2, inf = dp_fleet_rep(plan, last, R, nf, back, cap3 if nf >= 3 else cap2)
            dt = pc() - t0
            t_dp += dt
            t_rep += dt
            if nf == exact_nf or info["kf"] < 0:
                info.update(kf=inf["kf"], n_wid=inf["n_wid"], n_back=inf["n_back"], n_wsteps=len(inf["steps"]),
                            max_c=int(max(len(c) for c in Cs2)))
            if np.isfinite(val):
                got, Cs_ok = (nf, val, path), Cs2
                info["rep_nf"] = nf
                break
    n_ref, nf0, val0 = 0, (got[0] if got else 4), (got[1] if got else np.nan)
    if got and refine:
        gi, gj, grid = H9.grid_of(ctx, lat)
        T = len(ctx.W)
        for it in range(iters):
            nf, val, path = got
            add = [H9.neigh(q, gi, gj, grid, r_cells) for q in path]
            Cs_new = [np.unique(np.concatenate([Cs_ok[k]] + add[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]
            better = None
            for nf2 in range(1, nf + 1):
                if nf2 == 3 and max(len(c) for c in Cs_new) > 160:
                    continue
                if nf2 == 2 and max(len(c) for c in Cs_new) > cap2:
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
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, t_rep=t_rep, n_pairs=plan.n_pairs, n_rays=plan.n_rays,
             n_cand=float(np.mean([len(c) for c in Cs_ok])) if Cs_ok else np.nan, n_ref=n_ref, nf0=nf0, joint0=val0, **info)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenes", default="", help="只跑指定场景，如 \"274,287,296,297\"（要加引号）")
    ap.add_argument("--variants", default="final_ref,final_rep_ref,random_rep_ref")
    ap.add_argument("--lattices", default="64,32")
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--ref-r", type=int, default=2)
    ap.add_argument("--ref-iter", type=int, default=3)
    ap.add_argument("--back", type=int, default=3, help="断链修补最多往回退几步")
    ap.add_argument("--cap2", type=int, default=1200, help="两架时修补后每步候选上限")
    ap.add_argument("--cap3", type=int, default=200, help="三架时修补后每步候选上限")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jnet", default=str(Path("data") / "models" / "joint_v2.pt"))
    args = ap.parse_args()
    vars_ = [v.strip() for v in args.variants.split(",") if v.strip()]
    lats = [int(x) for x in args.lattices.split(",") if x.strip()]
    lat_R = [(64, 72.0), (64, 144.0)] * (64 in lats) + [(32, 72.0)] * (32 in lats)
    B = args.base_b
    jp = D9.make_jnet(args.jnet, args.device)
    if jp is None:
        print(f"没有找到 {args.jnet}"); raise SystemExit(1)
    import eval_relay_v3 as EV
    pred = EV.make_predictor("vis", args.device)
    if pred is None:
        print("没有旧的每步网络 relay_alt_vis.pt"); raise SystemExit(1)
    ref32 = B9.read_exact()
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    ids = [i for i in range(TC["test"][0], TC["test"][1] + 1) if has(i)]
    if args.scenes:
        want = {int(s) for s in args.scenes.split(",") if s.strip()}
        ids = [i for i in ids if i in want]
    if args.quick:
        ids = ids[:2]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"开发集 {len(ids)} 个场景；规划 {vars_}；点阵与 R {lat_R}；B = {B}；修补最多退 {args.back} 步、候选上限 {args.cap2}/{args.cap3}；"
          f"jnet {jp['path']}（第 {jp['epoch']} 轮，{jp['dev']}）", flush=True)
    rows = []
    t_all = pc()
    for j, idx in enumerate(ids):
        ctx = B9.Ctx(idx)
        ref64 = D9.ref_e12(idx)
        rng = np.random.default_rng([idx, 9])
        my = [(l, R) for l, R in lat_R if (l == 64 and ref64.get(int(R), {}).get("nf", 9) <= 2) or (l == 32 and (idx, 32, int(R)) in ref32)]
        if not my:
            continue
        used = sorted({l for l, _ in my})
        maps, tf = [], 0.0
        for k in range(len(ctx.W)):
            lo, t = jp["predict"](JC.joint_input(ctx.sc, k, jp["ctx"]))
            maps.append(lo)
            tf += t
        sco, t_fwd_r = ctx.scores("net", pred, rng, used)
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
            if lat == 64:
                e = dict(nf=ref64[int(R)]["nf"], opt=ref64[int(R)]["opt"])
                de = dj[2][JC.REACH.index(int(R))] if (dj is not None and int(R) in JC.REACH and dj[1][JC.REACH.index(int(R))]) else None
            else:
                v = ref32[(idx, 32, int(R))]
                e = dict(nf=v["nf"], opt=v["joint1"] if v["nf"] == 1 else v["joint2"])
                de = None
            r1, r2, near = regs[lat]
            c = jp["reach"].index(int(R))
            js = [B9.block_scores([m[c]], nd, float(lat))[0] for m in maps]

            def plain(k, b, js_=js):
                return np.lexsort((z, -js_[k]))[:b]

            def strat(k, b, js_=js, near_=near):
                ci = np.nonzero(near_[k])[0]
                co = np.nonzero(~near_[k])[0]
                return np.union1d(ci[np.lexsort((z[ci], -js_[k][ci]))[:b - b // 2]], co[np.lexsort((z[co], -js_[k][co]))[:b // 2]])

            def rfn(k, b, sc_=rnd[lat], near_=near):
                cs, rs, _ = sc_[k]
                ci = np.nonzero(near_[k])[0]
                return np.union1d(ci[np.lexsort((z[ci], -cs[ci]))[:b // 2]], np.lexsort((z, -rs))[:b - b // 2])

            for var in vars_:
                if var.startswith("final"):
                    lad = [(1, m * B, plain, r1) for m in (1, 2, 4, 8)] + [(2, m * B, strat, r2) for m in (1, 2, 4, 8)] + \
                          [(3, m * B, strat, None) for m in (1, 2)]
                    t_fwd = tf + t_fwd_r
                else:
                    lad = [(1, m * B, rfn, None) for m in (1, 2, 4, 8)] + [(2, m * B, rfn, None) for m in (1, 2, 4)] + \
                          [(3, max(2, B // 2), rfn, None)]
                    t_fwd = 0.0
                r = dict(group="dev", scene=idx, var=var, lat=lat, R=R, steps=len(ctx.W), exact_nf=e["nf"], t_vis=ctx.t_vis, t_fwd=t_fwd)
                r.update(run_rep(ctx, lat, R, lad, args.park, args.w, var.endswith("_ref"), args.ref_r, args.ref_iter,
                                 "_rep" in var, args.back, args.cap2, args.cap3, de, e["nf"]))
                r["t_total"] = ctx.t_vis + t_fwd + r["t_los"] + r["t_cov"] + r["t_dp"]
                r["gap_same"] = (r["joint"] - e["opt"]) if r["nf"] == e["nf"] else np.nan
                rows.append(r)
        if (j + 1) % 5 == 0 or j + 1 == len(ids):
            print(f"  {j + 1}/{len(ids)}（terrain_{idx:04d}），已用 {(pc() - t_all) / 60:.1f} 分钟", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    L = [f"E14 断链修补  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""),
         f"CPU {E3.cpu_name()}；jnet {jp['path']}（第 {jp['epoch']} 轮，{jp['dev']}）；开发集 {len(ids)} 个场景；B = {B}，停靠 {args.park} 个，"
         f"并上前后各 {args.w} 步；精修 {args.ref_r} 格、最多 {args.ref_iter} 轮；修补最多退 {args.back} 步、每步候选上限 {args.cap2}（两架）/ {args.cap3}（三架）"]
    for lat, R in lat_R:
        X0 = [r for r in rows if r["lat"] == lat and r["R"] == R]
        if not X0:
            continue
        L += ["", f"   {lat} m 点阵，R = {R:g} m（{len({r['scene'] for r in X0})} 个场景）",
              f"   {'规划':16s}{'架数同精确':>8s}{'多用':>5s}{'排不出':>6s}   同架数海拔差(中位/90分位/最大)  <=3m 比例{'修补触发':>7s}"
              f"{'视距条数':>9s}{'耗时(中位/最长)':>14s}{'复核':>6s}"]
        for v in vars_:
            X = [r for r in X0 if r["var"] == v]
            if not X:
                continue
            same = sum(1 for r in X if r["nf"] == r["exact_nf"])
            more = sum(1 for r in X if r["exact_nf"] < r["nf"] < 4)
            none = sum(1 for r in X if r["nf"] >= 4)
            gg = [r["gap_same"] for r in X]
            fin = [x for x in gg if np.isfinite(x)]
            ok3 = np.mean([x <= 3 for x in fin]) * 100 if fin else float("nan")
            trig = sum(1 for r in X if r.get("rep_nf", 0))
            L.append(f"   {NAME.get(v, v):16s}{same:>5d}/{len(X):<3d}{more:>5d}{none:>6d}   {B9.pct(gg, 50):7.1f} /{B9.pct(gg, 90):6.1f} /{B9.pct(gg, 100):6.1f} m"
                     f"{ok3:>8.0f}%{trig:>7d}{B9.pct([r['n_pairs'] + r['n_rays'] for r in X], 50) / 1e4:>8.2f} 万"
                     f"{B9.pct([r['t_total'] for r in X], 50):>7.1f} /{max(r['t_total'] for r in X):5.1f} s{sum(r['ok'] for r in X):>4d}/{len(X)}")
    L += ["", "逐场景（只列\"最终规划+精修\"没达最优架数的场景；架数 4 表示连 3 架都没排出）"]
    bad = sorted({(r["scene"], r["lat"], r["R"]) for r in rows if r["var"] == "final_ref" and r["nf"] != r["exact_nf"]})
    for s, lat, R in bad:
        L.append(f"   terrain_{s:04d}  {lat} m  R = {R:g}：精确 {next(r['exact_nf'] for r in rows if r['scene'] == s and r['lat'] == lat and r['R'] == R)} 架")
        for v in vars_:
            r = next((r for r in rows if r["scene"] == s and r["lat"] == lat and r["R"] == R and r["var"] == v), None)
            if r is None:
                continue
            extra = ""
            if r.get("miss"):
                extra += f"；候选诊断：{r['miss']}"
            if r.get("kf", -1) >= 0 and "_rep" in v:
                extra += (f"；第 {r['kf']} 步开始断，扩了 {r['n_wsteps']} 步、最多退 {r['n_back']} 步、每步候选最多 {r['max_c']} 个，"
                          f"修补用时 {r['t_rep']:.1f} s")
            gap = f"，同架数海拔差 {r['gap_same']:.1f} m" if np.isfinite(r.get("gap_same", np.nan)) else ""
            L.append(f"      {NAME.get(v, v):16s} {r['nf']} 架{gap}，耗时 {r['t_total']:.1f} s{extra}")
    L += ["", "说明：多用 = 排出了但比精确多用架数；排不出 = 连 3 架都没排出；修补触发 = 普通候选排不出、靠断链修补排出的场景数；",
          "      候选诊断（只在 64 m、有 E12 标签时）：无可用 = 这一步候选里能用在某条可行轨迹上的位置少于所需架数；",
          "      最好也差>2m = 这一步候选里最好的位置也会让整条任务平均海拔至少高 2 m。两样都没有却还是排不出，说明断在链上（位置都在，接不起来）。",
          f"总用时 {(pc() - t_all) / 60:.1f} 分钟"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
