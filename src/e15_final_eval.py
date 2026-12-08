r"""E15：最终统一评估 —— 论文所有主表从这里出。之后方法再改，就整体重跑这一个脚本。
新文件。读 data\scenes、data\relay_ds_v2、data\joint_ds、data\ood_pools.json、三个种子的 joint_v2*.pt、relay_alt_vis.pt、
E8 / E8b 的 per_scene.csv；只往 results\33_e15_final\ 里写。

两段跑：
  A 段（主进程，用 GPU）：每个场景过一遍网络（3 个种子的轨迹感知网络 + 旧的每步网络），只把"每个候选位置的分数"缓存到
     results\33_e15_final\cache\（每个场景约 1 MB），网络前向耗时一并记下。
  B 段（多进程，纯 CPU）：每个场景一个任务，跑全部规划方法，结果写 rows\terrain_XXXX.json，轨迹写 traj\terrain_XXXX.npz。
  两段都能中断续跑：已经有缓存 / 结果的场景自动跳过（--force 重算）。

场景组（--groups）：
  dev      开发集 270~299（方法是在它上面调的，单独列，不作主结论）
  test     留出测试集 300~499（主表）
  hard     难题组：1000~1999 里精确解至少要 3 架的（场景, R）
  gentle / rugged          换地形统计（data\ood_pools.json）
  real_mid / real_rugged   真实 DEM（同一个清单；没有就自动跳过）
方法（64 m 点阵，R = 72、144）：
  ours_s0 / ours_s1 / ours_s2   本方法：最终规划 + 断链修补 + 精修，三个种子的网络
  random                        随机候选 + 先加候选 + 断链修补 + 精修（去掉学习的对照）
  rh8                           滚动时域 H = 8（MPC 一类，同 E13）
  prfi                          PRFI 改编版（Viet & Romero，概率路线图 + 可行初始化，见 prfi_plan 的说明）
  joint                         轨迹感知标签前 B 个（上限，只在有标签时）
  exact                         精确联合规划（E12；只记录参照和恢复出的轨迹，不计耗时）
32 m 点阵（R = 72，只在开发集，参照来自 E8b）：
  ours_c2f32   本方法 64 m 出方案（种子 0），在 32 m 上局部精修
  c2f32        64 m 精确 + 32 m 局部精修（同 E13）
  ours32       本方法直接在 32 m 上排（候选数按点阵密度放大，B = 48）

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e15_final_eval.py --quick --device cuda
    cd D:\papermeeting2; python src\e15_final_eval.py --device cuda
第一条每组 2 个场景，约 5~10 分钟；第二条全部，A 段约 10 分钟，B 段 6 个进程约 2~4 小时（滚动时域最慢）。
只出汇总（不重算）：python src\e15_final_eval.py --summary-only
其他：--groups "test,hard"；--methods "ours_s0,rh8"；--workers 6；--seeds "0,1,2"；--prfi-c 100
输出 results\33_e15_final\：summary.txt（发回这个）、per_scene.csv、rows\、traj\、cache\
"""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import convoy as CV
import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e9g_final_eval as G9
import e9h_refine as H9
import e13_rh_baseline as R13
import e14_repair as R14
import joint_common as JC
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "33_e15_final"
CACHE, ROWS, TRAJ = OUT / "cache", OUT / "rows", OUT / "traj"
TC = RA.CFG["relay_train"]
REACH = (72.0, 144.0)
WP = 1e6
NAME = {"ours_s0": "本方法（种子0）", "ours_s1": "本方法（种子1）", "ours_s2": "本方法（种子2）", "random": "随机+修补+精修",
        "rh8": "滚动时域 H=8", "prfi": "PRFI 改编", "joint": "轨迹感知标签（上限）", "exact": "精确参照",
        "ours_c2f32": "本方法64m+32m精修", "c2f32": "64m精确+32m精修", "ours32": "本方法直接32m(B=48)"}
GROUP = {"dev": "开发集 270~299（方法在它上面调过，只作参考）", "test": "留出测试集 300~499（主表）",
         "hard": "难题组 1000~1999（精确解至少要 3 架）", "gentle": "更平缓地形 2000~", "rugged": "更崎岖地形 2100~",
         "real_mid": "真实 DEM（起伏同训练）", "real_rugged": "真实 DEM（更崎岖）"}
M64 = ["ours_s0", "ours_s1", "ours_s2", "random", "rh8", "prfi", "joint", "exact"]
M32 = ["ours_c2f32", "c2f32", "ours32"]
pc = time.perf_counter


# ================================================================== 场景清单
def scene_list(groups, quick):
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    man = ROOT / "data" / "ood_pools.json"
    ood = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
    out = []
    for g in groups:
        if g == "dev":
            ids = [i for i in range(TC["test"][0], TC["test"][1] + 1) if has(i)]
        elif g == "test":
            ids = [i for i in range(300, 500) if has(i)]
        elif g == "hard":
            ids = [i for i in range(1000, 2000) if has(i) and any(v["nf"] >= 3 for v in D9.ref_e12(i).values())]
        else:
            ids = [i for i in ood.get(g, {}).get("scenes", []) if has(i)]
        if quick:
            ids = ids[:2]
        for i in ids:
            ref = D9.ref_e12(i)
            Rs = [R for R in REACH if int(R) in ref and (g != "hard" or ref[int(R)]["nf"] >= 3)]
            if Rs:
                out.append((g, i, Rs))
    return out


# ================================================================== A 段：网络分数缓存（GPU）
def phase_a(todo, seeds, device, force):
    need = [(g, i) for g, i, _ in todo if force or not (CACHE / f"terrain_{i:04d}.npz").exists()]
    if not need:
        print("A 段：缓存都在，跳过", flush=True)
        return
    import eval_relay_v3 as EV
    models = {}
    for s in seeds:
        p = Path("data") / "models" / ("joint_v2.pt" if s == 0 else f"joint_v2_s{s}.pt")
        m = D9.make_jnet(str(p), device)
        if m is None:
            raise SystemExit(f"没有找到 {p}")
        models[s] = m
    pred = EV.make_predictor("vis", device)
    if pred is None:
        raise SystemExit("没有旧的每步网络 relay_alt_vis.pt")
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = pc()
    for j, (g, idx) in enumerate(need):
        ctx = B9.Ctx(idx)
        lats = [64, 32] if g == "dev" else [64]
        T = len(ctx.W)
        out = {"t_vis": np.float64(ctx.t_vis)}
        for s, m in models.items():
            maps, tf = [], 0.0
            for k in range(T):
                lo, t = m["predict"](JC.joint_input(ctx.sc, k, m["ctx"]))
                maps.append(lo)
                tf += t
            for lat in lats:
                nd = ctx.nodes[lat]
                arr = np.zeros((len(m["reach"]), T, len(nd)), np.float32)
                for c in range(len(m["reach"])):
                    for k in range(T):
                        arr[c, k] = B9.block_scores([maps[k][c]], nd, float(lat))[0]
                out[f"js{lat}_s{s}"] = arr
            out[f"tf_s{s}"] = np.float64(tf)
            out[f"reach_s{s}"] = np.array(m["reach"])
        sco, tfr = ctx.scores("net", pred, np.random.default_rng([idx, 9]), lats)
        for lat in lats:
            for key, pos in (("cs", 0), ("rs", 1), ("prob", 2)):
                out[f"{key}{lat}"] = np.stack([v[pos] for v in sco[lat]]).astype(np.float32)
        out["tfr"] = np.float64(tfr)
        np.savez_compressed(CACHE / f"terrain_{idx:04d}.npz", **out)
        if (j + 1) % 20 == 0 or j + 1 == len(need):
            print(f"  A 段 {j + 1}/{len(need)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)


# ================================================================== 通用：带轨迹的阶梯规划（同 E14.run_rep，多返回轨迹）
def plan_ladder(ctx, lat, R, ladder, P, w, refine, r_cells, iters, repair, back, cap2, cap3):
    plan = B9.Plan(ctx, lat)
    t_dp, got, Cs_ok, rep_nf = 0.0, None, None, 0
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
        if repair and last is not None:
            t0 = pc()
            val, path, Cs2, _ = R14.dp_fleet_rep(plan, last, R, nf, back, cap3 if nf >= 3 else cap2)
            t_dp += pc() - t0
            if np.isfinite(val):
                got, Cs_ok, rep_nf = (nf, val, path), Cs2, nf
                break
    if got and refine:
        gi, gj, grid = H9.grid_of(ctx, lat)
        T = len(ctx.W)
        for it in range(iters):
            nf, val, path = got
            add = [H9.neigh(q, gi, gj, grid, r_cells) for q in path]
            Cs_new = [np.unique(np.concatenate([Cs_ok[k]] + add[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]
            better = None
            for nf2 in range(1, nf + 1):
                mx = max(len(c) for c in Cs_new)
                if (nf2 == 3 and mx > 160) or (nf2 == 2 and mx > cap2):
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
            got, Cs_ok = better, Cs_new
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, rep_nf=rep_nf)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
        return r, np.array(path, np.int32)
    r.update(nf=4, joint=np.nan, ok=1)
    return r, None


# ================================================================== PRFI 改编版
def feas_configs(plan, k, Q):
    """一批编队位置 Q [C, nf]（节点号）在第 k 步：可行、代价（各架海拔和）、覆盖比例、是否连通。"""
    Q = np.asarray(Q, int)
    C, nf = Q.shape
    allu = np.unique(Q)
    plan.ensure(allu, k)
    cols = plan.ctx.W[k]
    bits_u = np.where(plan.near[k][allu], CV.pack(plan.cov[np.ix_(allu, cols)]), np.uint64(0))
    pos = np.searchsorted(allu, Q)
    bb = CV.pack(plan.ctx.cov_b[cols][None, :])[0]
    need = RA._need(cols)
    orb = np.full(C, bb, np.uint64)
    for d in range(nf):
        orb |= bits_u[pos[:, d]]
    cnt = np.bitwise_count(orb)
    cov = cnt >= need
    dist = np.ones(C, bool)
    for d in range(nf):
        for e in range(d + 1, nf):
            dist &= Q[:, d] != Q[:, e]
    lbq = plan.lb[Q] > 0
    A = {}
    want = cov & dist & ~lbq.all(axis=1)
    for d in range(nf):
        for e in range(d + 1, nf):
            if want.any():
                plan.pairs(Q[want, d], Q[want, e])
            A[(d, e)] = A[(e, d)] = plan.A[Q[:, d], Q[:, e]] > 0
    reach = lbq.copy()
    for _ in range(nf):
        new = reach.copy()
        for d in range(nf):
            for e in range(nf):
                if d != e:
                    new[:, d] |= reach[:, e] & A[(d, e)]
        reach = new
    conn = reach.all(axis=1)
    return cov & dist & conn, plan.z[Q].sum(axis=1), np.minimum(1.0, cnt / max(need, 1)), conn & dist


def prfi_plan(ctx, R, nf, C, rng, lat=64):
    """PRFI（Viet & Romero，概率路线图 + 可行初始化）按本文问题改编：
    1) 初始路径：一架一架地在"时间展开图"上走最短路。先排的那架（负责覆盖）代价 = 海拔 + 罚分 x 没覆盖到的比例；
       最后一架在前面几架都定了的前提下，整个编队不可行就罚分（原文的权重 (16) 同理：不在目标集合里就罚）。
       相邻两步只能挪到一步可达的位置（同本文的 R）。原文的"抬高"在本文没有意义（离地高度固定），不做。
    2) 概率路线图：每一步在初始编队周围抽 C 个编队（每架按到初始位置距离的倒数为概率抽），只留可行的（初始编队总保留），
       在这些编队组成的分层图上做最短路（相邻两步每架位移 <= R），目标同本文（全程海拔和）。
    返回 (平均海拔或 nan, 轨迹 [T, nf] 或 None, plan)。"""
    plan = B9.Plan(ctx, lat)
    T = len(ctx.W)
    n = len(plan.P)
    allc = np.arange(n)
    nb = R14.nbr_lists(plan, R)
    deg = max(len(v) for v in nb)
    NBm = np.full((n, deg), -1, int)
    for u, v in enumerate(nb):
        NBm[u, :len(v)] = v
    paths = []
    for d in range(nf):
        last = d == nf - 1
        cost = np.empty((T, n))
        for k in range(T):
            Q = np.column_stack([np.full(n, p[k]) for p in paths] + [allc])
            ok, c, frac, conn = feas_configs(plan, k, Q)
            pen = np.where(ok, 0.0, WP) if last else WP * (1.0 - frac)
            if not last and paths:
                pen = pen + np.where(conn, 0.0, WP / 10)
            cost[k] = plan.z + pen
        V = cost[0].copy()
        backs = []
        for k in range(1, T):
            Vn = np.where(NBm >= 0, V[np.maximum(NBm, 0)], np.inf)
            a = Vn.argmin(axis=1)
            backs.append(NBm[np.arange(n), a])
            V = Vn[np.arange(n), a] + cost[k]
        u = int(np.argmin(V))
        p = [u]
        for k in range(T - 1, 0, -1):
            u = int(backs[k - 1][u])
            p.append(u)
        paths.append(np.array(p[::-1]))
    Qt = np.column_stack(paths)
    P2 = plan.P[:, :2]
    layers = []
    for k in range(T):
        draws = np.empty((C, nf), int)
        for d in range(nf):
            dd = np.linalg.norm(P2 - P2[Qt[k, d]], axis=1)
            wgt = np.where(dd > 0, 1.0 / np.maximum(dd, 1e-9), 0.0)
            draws[:, d] = rng.choice(n, C, p=wgt / wgt.sum())
        Qk = np.unique(np.vstack([Qt[k][None, :], draws]), axis=0)
        ok, c, _, _ = feas_configs(plan, k, Qk)
        is_t = (Qk == Qt[k][None, :]).all(axis=1)
        keep = ok | is_t
        layers.append((Qk[keep], np.where(ok[keep], c[keep], c[keep] + WP)))
    V = layers[0][1].astype(float)
    backs = []
    for k in range(1, T):
        Qp, _ = layers[k - 1]
        Qc, cc = layers[k]
        Dd = np.ones((len(Qp), len(Qc)), bool)
        for d in range(nf):
            Dd &= np.linalg.norm(plan.P[Qp[:, d]][:, None, :] - plan.P[Qc[:, d]][None, :, :], axis=2) <= R + 1e-6
        Mx = np.where(Dd, V[:, None], np.inf)
        b = Mx.argmin(axis=0)
        V = Mx[b, np.arange(len(Qc))] + cc
        backs.append(b)
    best = float(V.min()) if len(V) else np.inf
    if not np.isfinite(best) or best >= WP:
        return np.nan, None, plan
    s = int(np.argmin(V))
    path = [layers[T - 1][0][s]]
    for k in range(T - 1, 0, -1):
        s = int(backs[k - 1][s])
        path.append(layers[k - 1][0][s])
    path = np.array(path[::-1], np.int32)
    return best / (nf * T), path, plan


def run_prfi(ctx, R, C, seed):
    t0 = pc()
    tl = dict(t_los=0.0, t_cov=0.0, n_pairs=0, n_rays=0)
    rng = np.random.default_rng(seed)
    for nf in (1, 2, 3):
        val, path, plan = prfi_plan(ctx, R, nf, C, rng)
        for key in tl:
            tl[key] += getattr(plan, key)
        if path is not None:
            return dict(t_total=pc() - t0, nf=nf, joint=val, ok=int(B9.check_path(plan, path.tolist(), R, nf)), **tl), path
    return dict(t_total=pc() - t0, nf=4, joint=np.nan, ok=1, **tl), None


# ================================================================== 32 m 局部精修（起点给定）
def refine32(ctx, R, nf, path64, iters, r_cells, w):
    n32, n64 = ctx.nodes[32], ctx.nodes[64]
    key = {(int(round(x)), int(round(y))): i for i, (x, y) in enumerate(n32[:, :2])}
    path = [[key[(int(round(n64[u, 0])), int(round(n64[u, 1])))] for u in q] for q in path64]
    plan = B9.Plan(ctx, 32)
    t0 = pc()
    val = float(sum(plan.z[q].sum() for q in path)) / (nf * len(path))
    got = (nf, val, path)
    Cs_ok = [np.array(sorted(set(q)), int) for q in path]
    gi, gj, grid = H9.grid_of(ctx, 32)
    T = len(ctx.W)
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
        got, Cs_ok = better, Cs_new
    nf, val, path = got
    r = dict(t_ref=pc() - t0, t_los=plan.t_los, t_cov=plan.t_cov, n_pairs=plan.n_pairs, n_rays=plan.n_rays,
             nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    return r, np.array(path, np.int32)


def exact_path(ctx, R, de, nf):
    plan = B9.Plan(ctx, 64)
    Cs = [np.nonzero(np.isfinite(d) & (d <= 1e-3))[0] for d in de]
    val, path = B9.dp_fleet(plan, Cs, R, nf)
    return (np.array(path, np.int32) if path is not None else None), val


# ================================================================== B 段：一个场景
def regions(ctx, lat, cs, rs, prob, B, theta):
    z = ctx.nodes[lat][:, 2]
    near = B9.Plan(ctx, lat).near
    r1, r2 = [], []
    for k in range(len(ctx.W)):
        ci = np.nonzero(near[k])[0]
        order = ci[np.lexsort((z[ci], -cs[k][ci]))]
        n = int(np.clip((prob[k][ci] >= theta).sum(), B, 4 * B))
        r1.append(order[:n])
        r2.append(np.union1d(order[:n], np.lexsort((z, -rs[k]))[:B]))
    return r1, r2, near


def final_ladder(js, z, near, r1, r2, B):
    def plain(k, b):
        return np.lexsort((z, -js[k]))[:b]

    def strat(k, b):
        ci = np.nonzero(near[k])[0]
        co = np.nonzero(~near[k])[0]
        return np.union1d(ci[np.lexsort((z[ci], -js[k][ci]))[:b - b // 2]], co[np.lexsort((z[co], -js[k][co]))[:b // 2]])
    return [(1, m * B, plain, r1) for m in (1, 2, 4, 8)] + [(2, m * B, strat, r2) for m in (1, 2, 4, 8)] + \
           [(3, m * B, strat, None) for m in (1, 2)]


def run_scene(task):
    g, idx, Rs, opt = task
    t_scene = pc()
    ctx = B9.Ctx(idx)
    cache = np.load(CACHE / f"terrain_{idx:04d}.npz")
    ref64 = D9.ref_e12(idx)
    ref = B9.read_exact()
    dj = JC.load_labels(idx, len(ctx.W), len(ctx.nodes[64]))
    rng_r = np.random.default_rng([idx, 9])
    lats = [64, 32] if (g == "dev" and any(m in opt["methods"] for m in M32)) else [64]
    rnd = ctx.scores("random", None, rng_r, lats)[0]
    B, P, w = opt["B"], opt["park"], opt["w"]
    rows, traj = [], {}
    tfr, t_vis = float(cache["tfr"]), float(cache["t_vis"])

    def add(method, lat, R, r, path, exact_nf, opt_val, t_extra=0.0):
        r = dict(r)
        r.update(group=g, scene=idx, method=method, lat=lat, R=R, steps=len(ctx.W), exact_nf=exact_nf)
        if "t_total" not in r:
            r["t_total"] = t_extra + r.get("t_los", 0) + r.get("t_cov", 0) + r.get("t_dp", 0)
        r["gap_same"] = (r["joint"] - opt_val) if (np.isfinite(opt_val) and r["nf"] == exact_nf) else np.nan
        rows.append(r)
        if path is not None:
            traj[f"{method}|{lat}|{int(R)}"] = np.asarray(path, np.int32)

    regs64 = regions(ctx, 64, cache["cs64"], cache["rs64"], cache["prob64"], B, opt["theta"])
    z64 = ctx.nodes[64][:, 2]
    ours64_path = {}
    for R in Rs:
        e = ref64[int(R)]
        enf = min(e["nf"], 3)
        eopt = e["opt"] if e["nf"] <= 2 else np.nan
        ci = JC.REACH.index(int(R))
        de = dj[2][ci] if (dj is not None and dj[1][ci]) else None
        r1, r2, near = regs64
        for s in opt["seeds"]:
            m = f"ours_s{s}"
            if m not in opt["methods"]:
                continue
            c = list(cache[f"reach_s{s}"]).index(int(R))
            js = cache[f"js64_s{s}"][c]
            lad = final_ladder(js, z64, near, r1, r2, B)
            r, path = plan_ladder(ctx, 64, R, lad, P, w, True, opt["ref_r"], opt["ref_iter"], True, opt["back"], opt["cap2"], opt["cap3"])
            r["t_fwd"] = float(cache[f"tf_s{s}"]) + tfr
            r["t_total"] = t_vis + r["t_fwd"] + r["t_los"] + r["t_cov"] + r["t_dp"]
            add(m, 64, R, r, path, enf, eopt)
            if s == opt["seeds"][0]:
                ours64_path[R] = (r, path)
        if "random" in opt["methods"]:
            def rfn(k, b, sc_=rnd[64]):
                cs, rs, _ = sc_[k]
                ci_ = np.nonzero(near[k])[0]
                return np.union1d(ci_[np.lexsort((z64[ci_], -cs[ci_]))[:b // 2]], np.lexsort((z64, -rs))[:b - b // 2])
            lad = [(1, m * B, rfn, None) for m in (1, 2, 4, 8)] + [(2, m * B, rfn, None) for m in (1, 2, 4)] + \
                  [(3, max(2, B // 2), rfn, None)]
            r, path = plan_ladder(ctx, 64, R, lad, P, w, True, opt["ref_r"], opt["ref_iter"], True, opt["back"], opt["cap2"], opt["cap3"])
            add("random", 64, R, r, path, enf, eopt, t_vis)
        if "rh8" in opt["methods"]:
            t0 = pc()
            tl = dict(t_los=0.0, t_cov=0.0, n_pairs=0, n_rays=0)
            got = None
            for nf in (1, 2, 3):
                val, path, plan, kf = R13.rh_plan(ctx, R, opt["rh_h"], nf)
                for key in tl:
                    tl[key] += getattr(plan, key)
                if path is not None:
                    got = (nf, val, path, plan)
                    break
            r = dict(t_total=pc() - t0, **tl)
            if got:
                nf, val, path, plan = got
                r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
            else:
                r.update(nf=4, joint=np.nan, ok=1)
                path = None
            add("rh8", 64, R, r, path, enf, eopt)
        if "prfi" in opt["methods"]:
            r, path = run_prfi(ctx, R, opt["prfi_c"], [idx, int(R), 7])
            add("prfi", 64, R, r, path, enf, eopt)
        if "joint" in opt["methods"] and de is not None:
            js = [np.where(np.isfinite(d), -d, -1e9) for d in de]
            fn = (lambda js_: lambda k, b: np.lexsort((z64, -js_[k]))[:b])(js)
            lad = [(1, B, fn, None), (2, B, fn, None), (3, max(2, B // 2), fn, None)]
            r, path = plan_ladder(ctx, 64, R, lad, P, w, False, 0, 0, False, 0, opt["cap2"], opt["cap3"])
            add("joint", 64, R, r, path, enf, eopt)
        if "exact" in opt["methods"] and de is not None and e["nf"] <= 2:
            path, val = exact_path(ctx, R, de, e["nf"])
            t_ex = ref.get((idx, 64, int(R)), {}).get("t", np.nan)
            add("exact", 64, R, dict(nf=e["nf"], joint=e["opt"], ok=1, t_total=t_ex), path, enf, eopt)
    # ---------------------------------------------------------- 32 m（开发集，R = 72）
    if 32 in lats and 72.0 in Rs and (idx, 32, 72) in ref:
        e32 = ref[(idx, 32, 72)]
        enf = e32["nf"]
        eopt = e32["joint1"] if enf == 1 else e32["joint2"]
        if "ours_c2f32" in opt["methods"] and 72.0 in ours64_path and ours64_path[72.0][1] is not None:
            r0, p0 = ours64_path[72.0]
            r, path = refine32(ctx, 72.0, r0["nf"], p0.tolist(), 5, 2, 1)
            r["t_total"] = r0["t_total"] + r["t_ref"]
            for key in ("t_los", "t_cov", "n_pairs", "n_rays"):
                r[key] += r0[key]
            add("ours_c2f32", 32, 72.0, r, path, enf, eopt)
        if "c2f32" in opt["methods"] and ref64.get(72, {}).get("nf", 9) <= 2 and dj is not None and dj[1][0]:
            p0, _ = exact_path(ctx, 72.0, dj[2][0], ref64[72]["nf"])
            if p0 is not None:
                r, path = refine32(ctx, 72.0, ref64[72]["nf"], p0.tolist(), 5, 2, 1)
                r["t_total"] = ref.get((idx, 64, 72), {}).get("t", np.nan) + r["t_ref"]
                add("c2f32", 32, 72.0, r, path, enf, eopt)
        if "ours32" in opt["methods"]:
            s = opt["seeds"][0]
            c = list(cache[f"reach_s{s}"]).index(72)
            js = cache[f"js32_s{s}"][c]
            B32 = 4 * B
            r1, r2, near = regions(ctx, 32, cache["cs32"], cache["rs32"], cache["prob32"], B32, opt["theta"])
            lad = final_ladder(js, ctx.nodes[32][:, 2], near, r1, r2, B32)
            r, path = plan_ladder(ctx, 32, 72.0, lad, P, w, True, opt["ref_r"], opt["ref_iter"], True, opt["back"], opt["cap2"], opt["cap3"])
            r["t_fwd"] = float(cache[f"tf_s{s}"]) + tfr
            add("ours32", 32, 72.0, r, path, enf, eopt, t_vis + r["t_fwd"])
    TRAJ.mkdir(parents=True, exist_ok=True)
    ROWS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TRAJ / f"terrain_{idx:04d}.npz", nodes64=ctx.nodes[64][:, :3].astype(np.float32),
                        **({"nodes32": ctx.nodes[32][:, :3].astype(np.float32)} if 32 in lats else {}), **traj)
    clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else (v.item() if hasattr(v, "item") else v))
              for k, v in r.items()} for r in rows]
    (ROWS / f"terrain_{idx:04d}.json").write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
    return g, idx, len(rows), pc() - t_scene


# ================================================================== 汇总
def f(x):
    return np.nan if x is None else float(x)


def load_rows():
    rows = []
    for p in sorted(ROWS.glob("terrain_*.json")):
        rows += json.loads(p.read_text(encoding="utf-8"))
    for r in rows:
        for k in ("joint", "gap_same", "t_total", "R"):
            r[k] = f(r.get(k))
    return rows


def stat_line(name, X):
    two = [r for r in X if r["exact_nf"] <= 2]
    hard = [r for r in X if r["exact_nf"] >= 3]
    s = f"   {name:20s}"
    if two:
        same = sum(r["nf"] == r["exact_nf"] for r in two)
        more = sum(r["exact_nf"] < r["nf"] < 4 for r in two)
        none = sum(r["nf"] >= 4 for r in two)
        gg = [r["gap_same"] for r in two]
        fin = [x for x in gg if np.isfinite(x)]
        ok3 = np.mean([x <= 3 for x in fin]) * 100 if fin else float("nan")
        s += (f"{same:>5d}/{len(two):<4d}{more:>4d}{none:>5d}   {B9.pct(gg, 50):6.1f} /{B9.pct(gg, 90):5.1f} /{B9.pct(gg, 100):5.1f} m"
              f"{ok3:>6.0f}%")
    else:
        s += " " * 52
    if hard:
        s += f"   3架 {sum(r['nf'] == 3 for r in hard):>3d}/{len(hard):<3d}"
    else:
        s += " " * 13
    tt = [r["t_total"] for r in X if np.isfinite(r["t_total"])]
    los = [f(r.get("n_pairs", 0)) + f(r.get("n_rays", 0)) for r in X if r.get("n_pairs") is not None]
    s += (f"{B9.pct(los, 50) / 1e4:>7.2f} 万{B9.pct(tt, 50):>7.1f} /{(max(tt) if tt else float('nan')):6.1f} s"
          f"{sum(int(r.get('ok', 1)) for r in X):>5d}/{len(X)}")
    return s


def summarize(seeds, t_all):
    rows = load_rows()
    if not rows:
        print("还没有结果")
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    L = [f"E15 最终统一评估  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；多进程并行，耗时偏大，只看相对大小（论文耗时另做干净计时）",
         "列：架数同精确 / 多用 / 排不出（只算精确 <= 2 架的场景）；同架数海拔差 中位/90分位/最大；<=3 m 比例；"
         "3 架 = 精确至少要 3 架的场景里排出 3 架的个数（2 架已被精确解证明不可行，排出 3 架即架数最优）；视距条数；耗时 中位/最长；复核"]
    for g in GROUP:
        G = [r for r in rows if r["group"] == g]
        if not G:
            continue
        L += ["", f"【{GROUP[g]}】（{len({r['scene'] for r in G})} 个场景）"]
        for lat, R in ((64, 72.0), (64, 144.0), (32, 72.0)):
            X0 = [r for r in G if r["lat"] == lat and r["R"] == R]
            if not X0:
                continue
            L.append(f"  {lat} m 点阵，R = {R:g} m")
            ms = M64 if lat == 64 else M32
            for m in ms:
                X = [r for r in X0 if r["method"] == m]
                if X:
                    L.append(stat_line(NAME[m], X))
            if lat == 64:
                per = []
                for s in seeds:
                    X = [r for r in X0 if r["method"] == f"ours_s{s}" and r["exact_nf"] <= 2]
                    if X:
                        gg = [r["gap_same"] for r in X]
                        per.append((100 * np.mean([r["nf"] == r["exact_nf"] for r in X]), B9.pct(gg, 50), B9.pct(gg, 90)))
                if len(per) > 1:
                    a = np.array(per)
                    L.append(f"   本方法 {len(per)} 个种子：架数同精确 {a[:, 0].mean():.1f} ± {a[:, 0].std(ddof=1):.1f} %，"
                             f"同架数海拔差中位 {a[:, 1].mean():.2f} ± {a[:, 1].std(ddof=1):.2f} m，"
                             f"90 分位 {a[:, 2].mean():.2f} ± {a[:, 2].std(ddof=1):.2f} m")
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）；轨迹在 {TRAJ}"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="缓存和结果都重算")
    ap.add_argument("--groups", default="dev,test,hard,gentle,rugged,real_mid,real_rugged")
    ap.add_argument("--methods", default=",".join(M64 + M32))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--ref-r", type=int, default=2)
    ap.add_argument("--ref-iter", type=int, default=3)
    ap.add_argument("--back", type=int, default=3)
    ap.add_argument("--cap2", type=int, default=1200)
    ap.add_argument("--cap3", type=int, default=200)
    ap.add_argument("--rh-h", type=int, default=8)
    ap.add_argument("--prfi-c", type=int, default=100)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t_all = pc()
    if args.summary_only:
        summarize(seeds, t_all)
        return
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    todo = scene_list(groups, args.quick)
    OUT.mkdir(parents=True, exist_ok=True)
    cnt = {g: sum(1 for x in todo if x[0] == g) for g in groups}
    print(f"场景：{cnt}；方法 {args.methods}；种子 {seeds}；{args.workers} 个进程", flush=True)
    phase_a(todo, seeds, args.device, args.force)
    opt = dict(methods=[m.strip() for m in args.methods.split(",") if m.strip()], seeds=seeds, B=args.base_b, park=args.park,
               w=args.w, theta=args.theta, ref_r=args.ref_r, ref_iter=args.ref_iter, back=args.back, cap2=args.cap2,
               cap3=args.cap3, rh_h=args.rh_h, prfi_c=args.prfi_c)
    tasks = [(g, i, Rs, opt) for g, i, Rs in todo if args.force or not (ROWS / f"terrain_{i:04d}.json").exists()]
    print(f"B 段：{len(tasks)} 个场景要算（其余已有结果）", flush=True)
    t0 = pc()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, (g, idx, nr, dt) in enumerate(ex.map(run_scene, tasks)):
            print(f"  {g} terrain_{idx:04d}：{nr} 条，{dt:.0f} s；{j + 1}/{len(tasks)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
    summarize(seeds, t_all)


if __name__ == "__main__":
    main()
