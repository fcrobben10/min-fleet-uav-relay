r"""E13：非学习的联合规划基线 —— 动笔前必须回答审稿人那句"每步往前重规划不就行了？"。纯 CPU，不用网络。
新文件。读 data\scenes、data\relay_ds_v2、data\joint_ds（64 m 精确参照）、E8 / E8b 的 per_scene.csv（64 m 精确耗时、32 m 精确参照），
只往 results\29_e13_rh_baseline\ 里写。只用开发集（原测试集 270~299）。

两类对手。约束、复核与本方法完全相同（每步覆盖 >= 95%、全部连回基站、相邻两步每架三维位移 <= R），视距都按需算、都计入成本：
  一、滚动时域（MPC 思路）rh1 / rh4 / rh8，64 m 点阵，R = 72、144：
      每一步从编队当前位置出发，第 h 步只看每架在 h x R 以内能到的位置，在接下来 H 步上做固定编队的动态规划，只执行第一步，
      下一步再重规划。H = 1 就是贪心逐步重规划。第一步没有"当前位置"，用整片点阵做前 H 步的规划选出起点。
      架数按 1 → 2 → 3 试，能一路飞到终点的最小架数就是它的答案；中途无路可走算这一级失败（标准滚动时域，不回溯）。
      三架时状态是三次方：起点 = 两架整片点阵规划的起点 + 第三架停在基站视域里最低处；之后每架的可达范围截到最近的 49 个点（约 4 格）。
  二、32 m 粗到细精确 c2f，R = 72：
      64 m 上的精确联合最优（用 E12 标签恢复轨迹；耗时取 E8 实测的建图 + 规划），放到 32 m 点阵上（嵌套点阵，64 m 的节点都在 32 m 里），
      再在方案周围 ±2 格（32 m）里精修：先试少一架，再试更低，最多 --c2f-iter 轮。对照 E8b 的 32 m 精确最优。
      64 m 精确都要 3 架以上的场景（如 0283），这条路没有起点，记为排不出。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e13_rh_baseline.py --quick
    cd D:\papermeeting2; python src\e13_rh_baseline.py
第一条 2 个场景，约 2~4 分钟；第二条开发集 30 个场景，4 个进程，约 30~60 分钟（rh8 在 R = 144 时最慢）。
可以和 E14 同时跑（E14 主要用 GPU 和一个 CPU 核）；两边耗时都会偏大，论文耗时最后统一干净重测。
其他：--variants "rh1,rh4,rh8,c2f"；--workers 4；--scenes "274,287"；--c2f-iter 5
输出 results\29_e13_rh_baseline\：summary.txt（发回这个）、per_scene.csv
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e9h_refine as H9
import e14_repair as R14
import joint_common as JC
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "29_e13_rh_baseline"
TC = RA.CFG["relay_train"]
NAME = {"rh1": "贪心逐步重规划 H=1", "rh4": "滚动时域 H=4", "rh8": "滚动时域 H=8", "c2f": "64m精确+32m精修",
        "final_ref": "本方法（E9h）", "final_rep_ref": "本方法+修补（E14）"}
pc = time.perf_counter


# ------------------------------------------------------------------ 滚动时域
def cone(plan, tree, nodes, rad, cap_each=None):
    """每架当前位置 rad 以内的点阵节点的并集；cap_each 不为空时每架只留水平最近的 cap_each 个。"""
    out = []
    for u in nodes:
        v = np.asarray(tree.query_ball_point(plan.P[u], rad + 1e-6), int)
        if cap_each is not None and len(v) > cap_each:
            d = np.linalg.norm(plan.P[v, :2] - plan.P[u, :2], axis=1)
            v = v[np.argsort(d, kind="stable")[:cap_each]]
        out.append(v)
    return np.unique(np.concatenate(out))


def dp_window(plan, C0, V0, Cs, ks, R, nf):
    """从第 ks[0] 步（候选 C0、初值 V0）往后推到 ks[-1]，返回 (最好总代价, 第 ks[0] 步的状态, 第 ks[1] 步的状态)。"""
    V, Cp, backs = V0, C0, []
    for h in range(1, len(ks)):
        V, bk = R14.advance(plan, V, Cp, Cs[h], ks[h], R, nf)
        if not np.isfinite(V).any():
            return np.inf, None, None
        backs.append(bk)
        Cp = Cs[h]
    best = float(V.min())
    st = list(np.unravel_index(int(np.argmin(V)), V.shape))
    at = {len(ks) - 1: list(st)}
    for h in range(len(ks) - 1, 0, -1):
        for ax in range(nf - 1, -1, -1):
            st[ax] = int(backs[h - 1][ax][tuple(st)])
        at[h - 1] = list(st)
    s0 = [int(C0[s]) for s in at[0]]
    s1 = [int(Cs[1][s]) for s in at[1]] if len(ks) > 1 else None
    return best, s0, s1


def free_start(plan, allc, T, H, R, nf):
    """没有上一步时：整片点阵上做前 H 步的固定编队规划，返回第 0 步的位置（每架节点号）。"""
    ks = list(range(0, min(T, H + 1)))
    F, cost = B9.feas_cost(plan, allc, 0, nf)
    V0 = np.where(F, cost, np.inf)
    if not np.isfinite(V0).any():
        return None, 0
    if len(ks) == 1:
        st = np.unravel_index(int(np.argmin(V0)), V0.shape)
        return [int(allc[s]) for s in st], -1
    best, start, _ = dp_window(plan, allc, V0, [allc] * len(ks), ks, R, nf)
    return (start, -1) if start is not None else (None, 1)


def rh_plan(ctx, R, H, nf, lat=64):
    """一个架数下的滚动时域。返回 (平均海拔或 nan, 轨迹或 None, plan, 失败步)。"""
    plan = B9.Plan(ctx, lat)
    tree = cKDTree(plan.P)
    T = len(ctx.W)
    n = len(plan.P)
    allc = np.arange(n)
    cap_each = None
    if nf >= 3:
        cap_each = 49                                         # 约 4 格半径
    # 起点
    if nf <= 2:
        start, kf = free_start(plan, allc, T, H, R, nf)
        if start is None:
            return np.nan, None, plan, kf
    else:
        # 三架：先用两架的整片点阵规划选出两架的起点，第三架停在基站视域里最低的位置；两架都排不出时，退到 60 个候选里逐个比
        two, _ = free_start(plan, allc, T, H, R, 2)
        vis = B9.block_scores([ctx.sc.base_vis], ctx.nodes[lat], lat)[0] >= 0.5
        vi = np.nonzero(vis)[0]
        low = vi[np.argsort(plan.z[vi], kind="stable")]
        start = None
        if two is not None:
            for u in low:
                if int(u) not in two:
                    cand = two + [int(u)]
                    F, _ = B9.feas_cost(plan, np.array(cand, int), 0, 3)
                    if bool(F[0, 1, 2]):
                        start = cand
                        break
        if start is None:
            near0 = np.nonzero(plan.near[0])[0]
            plan.ensure(near0, 0)
            cnt = plan.cov[np.ix_(near0, ctx.W[0])].sum(axis=1)
            C0 = np.union1d(low[:30], near0[np.argsort(-cnt, kind="stable")[:30]])
            F, cost = B9.feas_cost(plan, C0, 0, nf)
            V0 = np.where(F, cost, np.inf)
            if not np.isfinite(V0).any():
                return np.nan, None, plan, 0
            st = np.unravel_index(int(np.argmin(V0)), V0.shape)
            start = [int(C0[s]) for s in st]
    path = [start]
    pos = start
    for k in range(0, T - 1):
        ks = list(range(k, min(T, k + H + 1)))
        Cs = [np.array(pos, int)] + [cone(plan, tree, pos, h * R, cap_each) for h in range(1, len(ks))]
        V0 = np.full((nf,) * nf, np.inf)
        V0[tuple(range(nf))] = 0.0
        best, _, nxt = dp_window(plan, Cs[0], V0, Cs, ks, R, nf)
        if nxt is None:
            return np.nan, None, plan, k + 1
        pos = nxt
        path.append(pos)
    val = float(sum(plan.z[q].sum() for q in path)) / (nf * T)
    return val, path, plan, -1


def run_rh(ctx, R, H):
    t0 = pc()
    tl = dict(t_los=0.0, t_cov=0.0, n_pairs=0, n_rays=0)
    fails = []
    got = None
    for nf in (1, 2, 3):
        val, path, plan, kf = rh_plan(ctx, R, H, nf)
        for key in tl:
            tl[key] += getattr(plan, key)
        if path is not None:
            got = (nf, val, path, plan)
            break
        fails.append(f"{nf}架断在第{kf}步")
    r = dict(t_total=pc() - t0, **tl, fail="；".join(fails))          # 滚动时域不需要基站视域图，不计 t_vis
    if got:
        nf, val, path, plan = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    return r


# ------------------------------------------------------------------ 32 m 粗到细精确
def run_c2f(ctx, R, de64, nf64, t_exact64, iters, r_cells, w):
    r = dict(t_los=0.0, t_cov=0.0, n_pairs=0, n_rays=0, fail="")
    if de64 is None or nf64 is None or nf64 > 2:
        r.update(nf=4, joint=np.nan, ok=1, t_total=np.nan, fail="64 m 精确要 3 架以上，没有起点")
        return r
    plan64 = B9.Plan(ctx, 64)
    Cs64 = [np.nonzero(np.isfinite(d) & (d <= 1e-3))[0] for d in de64]
    v64, p64 = B9.dp_fleet(plan64, Cs64, R, nf64)
    if p64 is None:
        r.update(nf=4, joint=np.nan, ok=1, t_total=np.nan, fail="E12 标签恢复不出 64 m 精确轨迹")
        return r
    n32, n64 = ctx.nodes[32], ctx.nodes[64]
    key = {(int(round(x)), int(round(y))): i for i, (x, y) in enumerate(n32[:, :2])}
    path = [[key[(int(round(n64[u, 0])), int(round(n64[u, 1])))] for u in q] for q in p64]
    plan = B9.Plan(ctx, 32)
    t0 = pc()
    nf = nf64
    ok0 = B9.check_path(plan, path, R, nf)
    val = float(sum(plan.z[q].sum() for q in path)) / (nf * len(path))
    got = (nf, val, path)
    Cs_ok = [np.array(sorted(set(q)), int) for q in path]
    gi, gj, grid = H9.grid_of(ctx, 32)
    T = len(ctx.W)
    n_ref = 0
    for it in range(iters):
        nf, val, path = got
        add = [H9.neigh(q, gi, gj, grid, r_cells) for q in path]
        Cs_new = [np.unique(np.concatenate([Cs_ok[k]] + add[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]
        better = None
        for nf2 in range(1, nf + 1):
            if nf2 == 3 and max(len(c) for c in Cs_new) > 160:
                continue
            v2, p2 = B9.dp_fleet(plan, Cs_new, R, nf2)
            if np.isfinite(v2) and (nf2 < nf or v2 < val - 1e-6):
                better = (nf2, v2, p2)
                break
            if np.isfinite(v2) and nf2 == nf:
                break
        if better is None:
            break
        got, Cs_ok, n_ref = better, Cs_new, n_ref + 1
    t_ref = pc() - t0
    nf, val, path = got
    r.update(t_los=plan.t_los, t_cov=plan.t_cov, n_pairs=plan.n_pairs, n_rays=plan.n_rays, nf=nf, joint=val,
             ok=int(B9.check_path(plan, path, R, nf) and ok0), n_ref=n_ref, t_ref=t_ref, t_exact64=t_exact64,
             t_total=(t_exact64 if np.isfinite(t_exact64) else np.nan) + t_ref, joint64=v64)
    return r


# ------------------------------------------------------------------ 一个场景
def run_scene(task):
    idx, vars_, iters = task
    ctx = B9.Ctx(idx)
    ref64 = D9.ref_e12(idx)
    ref = B9.read_exact()
    dj = JC.load_labels(idx, len(ctx.W), len(ctx.nodes[64]))
    rows = []
    for v in vars_:
        if v.startswith("rh"):
            H = int(v[2:])
            for R in (72.0, 144.0):
                e = ref64.get(int(R))
                if not e or e["nf"] > 2:
                    continue
                r = dict(scene=idx, var=v, lat=64, R=R, steps=len(ctx.W), exact_nf=e["nf"], t_vis=0.0)
                r.update(run_rh(ctx, R, H))
                r["gap_same"] = (r["joint"] - e["opt"]) if r["nf"] == e["nf"] else np.nan
                rows.append(r)
        elif v == "c2f":
            R = 72.0
            e32 = ref.get((idx, 32, 72))
            if not e32:
                continue
            e64 = ref64.get(72, {})
            de = dj[2][JC.REACH.index(72)] if (dj is not None and dj[1][JC.REACH.index(72)]) else None
            t64 = ref.get((idx, 64, 72), {}).get("t", np.nan)
            r = dict(scene=idx, var=v, lat=32, R=R, steps=len(ctx.W), exact_nf=e32["nf"], t_vis=0.0)
            r.update(run_c2f(ctx, R, de, e64.get("nf"), t64, iters, 2, 1))
            opt = e32["joint1"] if e32["nf"] == 1 else e32["joint2"]
            r["gap_same"] = (r["joint"] - opt) if r["nf"] == e32["nf"] else np.nan
            rows.append(r)
    return idx, rows


def ours_rows():
    """如果已经有 E14（或 E9h）的逐场景结果，拿来并排比较。"""
    out = []
    for f, vs in ((ROOT / "results" / "30_e14_repair" / "per_scene.csv", ("final_ref", "final_rep_ref")),
                  (ROOT / "results" / "28_e9h_refine" / "per_scene.csv", ("final_ref",))):
        if f.exists():
            for r in csv.DictReader(open(f, encoding="utf-8-sig")):
                if r.get("var") in vs and r.get("group", "test") in ("test", "dev"):
                    g = lambda k: float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan
                    out.append(dict(scene=int(r["scene"]), var=r["var"], lat=int(float(r["lat"])), R=g("R"), nf=int(g("nf")),
                                    exact_nf=int(g("exact_nf")), gap_same=g("gap_same"), t_total=g("t_total"),
                                    n_pairs=g("n_pairs"), n_rays=g("n_rays"), ok=int(g("ok"))))
            if out:
                return out, f.parent.name
    return [], ""


def line(name, X):
    same = sum(1 for r in X if r["nf"] == r["exact_nf"])
    more = sum(1 for r in X if r["exact_nf"] < r["nf"] < 4)
    none = sum(1 for r in X if r["nf"] >= 4)
    gg = [r["gap_same"] for r in X]
    fin = [x for x in gg if np.isfinite(x)]
    ok3 = np.mean([x <= 3 for x in fin]) * 100 if fin else float("nan")
    tt = [r["t_total"] for r in X if np.isfinite(r["t_total"])]
    return (f"   {name:18s}{same:>5d}/{len(X):<3d}{more:>5d}{none:>6d}   {B9.pct(gg, 50):7.1f} /{B9.pct(gg, 90):6.1f} /{B9.pct(gg, 100):6.1f} m"
            f"{ok3:>8.0f}%{B9.pct([r['n_pairs'] + r['n_rays'] for r in X], 50) / 1e4:>8.2f} 万"
            f"{B9.pct(tt, 50):>7.1f} /{(max(tt) if tt else float('nan')):6.1f} s{sum(r['ok'] for r in X):>4d}/{len(X)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--variants", default="rh1,rh4,rh8,c2f")
    ap.add_argument("--scenes", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--c2f-iter", type=int, default=5)
    args = ap.parse_args()
    vars_ = [v.strip() for v in args.variants.split(",") if v.strip()]
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    ids = [i for i in range(TC["test"][0], TC["test"][1] + 1) if has(i)]
    if args.scenes:
        want = {int(s) for s in args.scenes.split(",") if s.strip()}
        ids = [i for i in ids if i in want]
    if args.quick:
        ids = ids[:2]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"开发集 {len(ids)} 个场景；基线 {vars_}；{args.workers} 个进程", flush=True)
    rows = []
    t_all = pc()
    tasks = [(i, vars_, args.c2f_iter) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, (idx, rr) in enumerate(ex.map(run_scene, tasks)):
            rows += rr
            print(f"  terrain_{idx:04d} 完成；{j + 1}/{len(ids)}，已用 {(pc() - t_all) / 60:.1f} 分钟", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    ours, src = ours_rows()
    ref = B9.read_exact()
    L = [f"E13 非学习联合规划基线  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""),
         f"CPU {E3.cpu_name()}；开发集 {len(ids)} 个场景；{args.workers} 个进程并行（耗时偏大，只看相对大小）；"
         f"本方法一行取自 {src or '（还没有 E14 / E9h 的逐场景结果）'}"]
    for lat, R in ((64, 72.0), (64, 144.0), (32, 72.0)):
        X0 = [r for r in rows if r["lat"] == lat and r["R"] == R]
        if not X0:
            continue
        sc = sorted({r["scene"] for r in X0})
        te = [ref[(s, lat, int(R))]["t"] for s in sc if (s, lat, int(R)) in ref and np.isfinite(ref[(s, lat, int(R))].get("t", np.nan))]
        L += ["", f"   {lat} m 点阵，R = {R:g} m（{len(sc)} 个场景；精确联合规划耗时中位 {B9.pct(te, 50):.1f} s，来自 E8/E8b）",
              f"   {'规划':18s}{'架数同精确':>8s}{'多用':>5s}{'排不出':>6s}   同架数海拔差(中位/90分位/最大)  <=3m 比例"
              f"{'视距条数':>9s}{'耗时(中位/最长)':>15s}{'复核':>6s}"]
        for v in ("final_ref", "final_rep_ref"):
            X = [r for r in ours if r["var"] == v and r["lat"] == lat and r["R"] == R and r["scene"] in sc]
            if X:
                L.append(line(NAME[v], X))
        for v in vars_:
            X = [r for r in X0 if r["var"] == v]
            if X:
                L.append(line(NAME.get(v, v), X))
    fails = [r for r in rows if r["nf"] != r["exact_nf"] and r["var"].startswith("rh")]
    if fails:
        L += ["", "滚动时域没达最优架数的场景（逐个）："]
        for r in sorted(fails, key=lambda r: (r["var"], r["R"], r["scene"])):
            L.append(f"   {NAME[r['var']]:16s} R = {r['R']:g}  terrain_{r['scene']:04d}：精确 {r['exact_nf']} 架，"
                     f"它 {'排不出' if r['nf'] >= 4 else str(r['nf']) + ' 架'}（{r['fail']}）")
    L += ["", "说明：多用 = 排出了但比精确多用架数；排不出 = 连 3 架都没飞到终点；视距条数 = 机间视距 + 基站视线（按需算的）；",
          "      c2f 的耗时 = E8 实测的 64 m 精确（建图 + 规划，用到 64 m 全图视距）+ 32 m 精修，视距条数只计 32 m 精修那部分。",
          f"总用时 {(pc() - t_all) / 60:.1f} 分钟"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
