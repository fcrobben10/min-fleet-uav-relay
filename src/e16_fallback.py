r"""E16：逐架播种兜底 —— 补本方法的两个弱点：① 要 3 架的场景（网络只见过 <= 2 架的标签）；② 少数场景什么都排不出。
新文件。复用 E15 的网络分数缓存（results\33_e15_final\cache，必须先跑过 E15），只往 results\34_e16_fallback\ 里写。

做法：本方法（网络候选 + 先加候选 + 断链修补）整条阶梯都排不出时才启用，所以本来排得出的场景方案和耗时完全不变。
  兜底按架数 1 → 2 → 3 依次试：
  1) 逐架初始轨迹（借 PRFI 的可行初始化）：一架一架地在整片点阵的时间展开图上做单机最短路，
     先排的那架代价 = 海拔 + 罚分 x 没覆盖的比例，最后一架在前面都定了的前提下编队不可行就罚分；
  2) 把初始轨迹每步每架周围 ±r 格（64 m 点阵，默认 2 格）的点、再并上前后各 1 步，作为候选；
     两架以内再并上网络阶梯最后一档的候选；
  3) 交给本方法同一套编队动态规划；排不出再断链修补；排出后同样局部精修。
对比（汇总里并排列出，E15 那几行直接读 E15 的结果，不重算）：
  本方法（E15）、本方法 + 兜底（新）、PRFI 改编（E15）

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e16_fallback.py --quick
    cd D:\papermeeting2; python src\e16_fallback.py
第一条每组 2 个场景，几分钟；第二条默认跑开发集、难题组、留出测试集、更崎岖、两组真实地形，3 个种子，6 个进程，估计 30~60 分钟。
其他：--groups "hard,rugged"；--seeds "0"；--fb-r 2；--workers 6；--summary-only
输出 results\34_e16_fallback\：summary.txt（发回这个）、rows\、traj\
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e9c_joint_oracle as C9
import e9d_eval_jnet as D9
import e9h_refine as H9
import e14_repair as R14
import e15_final_eval as F
import joint_common as JC

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "34_e16_fallback"
ROWS, TRAJ = OUT / "rows", OUT / "traj"
WP = F.WP
pc = time.perf_counter


# ------------------------------------------------------------------ 逐架初始轨迹（同 E15.prfi_plan 的第一步）
def seq_tentative(ctx, plan, R, nf):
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
            ok, c, frac, conn = F.feas_configs(plan, k, Q)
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
    return np.column_stack(paths)


def refine(ctx, plan, lat, R, got, Cs_ok, w, r_cells, iters, cap2):
    gi, gj, grid = H9.grid_of(ctx, lat)
    T = len(ctx.W)
    t_dp = 0.0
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
    return got, t_dp


def fallback(ctx, R, last_cs, opt):
    """整条阶梯都排不出时：逐架播种 + 编队 DP（+ 修补）+ 精修。返回 (结果字典, 轨迹或 None)。"""
    plan = B9.Plan(ctx, 64)
    gi, gj, grid = H9.grid_of(ctx, 64)
    T = len(ctx.W)
    t_dp, got, Cs_ok, how = 0.0, None, None, ""
    for nf in (1, 2, 3):
        Qt = seq_tentative(ctx, plan, R, nf)
        r = opt["fb_r"] if nf < 3 else max(1, opt["fb_r"] - 1)
        seed = [H9.neigh(Qt[k], gi, gj, grid, r) for k in range(T)]
        Cs = []
        for k in range(T):
            c = np.unique(np.concatenate(seed[max(0, k - 1):min(T, k + 2)]))
            if nf <= 2 and last_cs is not None:
                c = np.union1d(c, last_cs[k])
            Cs.append(c)
        t0 = pc()
        val, path = B9.dp_fleet(plan, Cs, R, nf)
        t_dp += pc() - t0
        if np.isfinite(val):
            got, Cs_ok, how = (nf, val, path), Cs, f"播种{nf}架"
            break
        t0 = pc()
        val, path, Cs2, _ = R14.dp_fleet_rep(plan, Cs, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
        t_dp += pc() - t0
        if np.isfinite(val):
            got, Cs_ok, how = (nf, val, path), Cs2, f"播种+修补{nf}架"
            break
    out = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, fb=how or "失败")
    if got is None:
        out.update(nf=4, joint=np.nan, ok=1)
        return out, None
    got, td = refine(ctx, plan, 64, R, got, Cs_ok, 1, opt["ref_r"], opt["ref_iter"], opt["cap2"])
    out["t_dp"] += td
    nf, val, path = got
    out.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    return out, np.array(path, np.int32)


# ------------------------------------------------------------------ 一个场景
def run_scene(task):
    g, idx, Rs, opt = task
    t_scene = pc()
    ctx = B9.Ctx(idx)
    cache = np.load(F.CACHE / f"terrain_{idx:04d}.npz")
    ref64 = D9.ref_e12(idx)
    tfr, t_vis = float(cache["tfr"]), float(cache["t_vis"])
    B, P, w = opt["B"], opt["park"], opt["w"]
    r1, r2, near = F.regions(ctx, 64, cache["cs64"], cache["rs64"], cache["prob64"], B, opt["theta"])
    z64 = ctx.nodes[64][:, 2]
    rows, traj = [], {}
    for R in Rs:
        e = ref64[int(R)]
        enf = min(e["nf"], 3)
        eopt = e["opt"] if e["nf"] <= 2 else np.nan
        for s in opt["seeds"]:
            c = list(cache[f"reach_s{s}"]).index(int(R))
            js = cache[f"js64_s{s}"][c]
            lad = F.final_ladder(js, z64, near, r1, r2, B)
            r, path = F.plan_ladder(ctx, 64, R, lad, P, w, True, opt["ref_r"], opt["ref_iter"], True, opt["back"],
                                    opt["cap2"], opt["cap3"])
            r["t_fwd"] = float(cache[f"tf_s{s}"]) + tfr
            r["fb"] = ""
            if r["nf"] >= 4:
                plan0 = B9.Plan(ctx, 64)
                last2 = C9_last(ctx, plan0, lad, P, w)
                r2_, path = fallback(ctx, R, last2, opt)
                for key in ("t_los", "t_cov", "t_dp", "n_pairs", "n_rays"):
                    r2_[key] = r2_[key] + r[key]
                r2_["t_fwd"], r2_["rep_nf"] = r["t_fwd"], r.get("rep_nf", 0)
                r = r2_
            r["t_total"] = t_vis + r["t_fwd"] + r["t_los"] + r["t_cov"] + r["t_dp"]
            r.update(group=g, scene=idx, method=f"ours_fb_s{s}", lat=64, R=R, steps=len(ctx.W), exact_nf=enf)
            r["gap_same"] = (r["joint"] - eopt) if (np.isfinite(eopt) and r["nf"] == enf) else np.nan
            rows.append(r)
            if path is not None:
                traj[f"ours_fb_s{s}|64|{int(R)}"] = np.asarray(path, np.int32)
    TRAJ.mkdir(parents=True, exist_ok=True)
    ROWS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(TRAJ / f"terrain_{idx:04d}.npz", **traj)
    clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else (v.item() if hasattr(v, "item") else v))
              for k, v in r.items()} for r in rows]
    (ROWS / f"terrain_{idx:04d}.json").write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
    return g, idx, sum(1 for r in rows if r["fb"]), pc() - t_scene


def C9_last(ctx, plan, lad, P, w):
    """网络阶梯两架那一级最后一档的候选（兜底时并进去）。"""
    two = [l for l in lad if l[0] == 2]
    if not two:
        return None
    nf, B, fn, reg = two[-1]
    import e9g_final_eval as G9
    return G9.cand_sets(ctx, plan, fn, B, P, w, reg)


# ------------------------------------------------------------------ 汇总
def summarize(seeds, t_all):
    new = []
    for p in sorted(ROWS.glob("terrain_*.json")):
        new += json.loads(p.read_text(encoding="utf-8"))
    if not new:
        print("还没有结果")
        return
    old = F.load_rows()
    keyset = {(r["group"], r["scene"], float(r["R"])) for r in new}
    for r in new:
        for k in ("joint", "gap_same", "t_total", "R"):
            r[k] = F.f(r.get(k))
    old = [r for r in old if (r["group"], r["scene"], r["R"]) in keyset and r["lat"] == 64]
    L = [f"E16 逐架播种兜底  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         "列同 E15：架数同精确 / 多用 / 排不出（精确 <= 2 架的场景）；同架数海拔差；<=3 m 比例；3 架 = 精确至少 3 架的场景里排出 3 架的个数；视距；耗时；复核",
         "本方法（E15）与 PRFI 两行读 E15 的结果（同一批场景），本方法 + 兜底是这次新算的"]
    for g in F.GROUP:
        G_new = [r for r in new if r["group"] == g]
        if not G_new:
            continue
        L += ["", f"【{F.GROUP[g]}】（{len({r['scene'] for r in G_new})} 个场景）"]
        for R in F.REACH:
            Xn = [r for r in G_new if r["R"] == R]
            if not Xn:
                continue
            L.append(f"  64 m 点阵，R = {R:g} m")
            for s in seeds:
                Xo = [r for r in old if r["group"] == g and r["R"] == R and r["method"] == f"ours_s{s}"]
                Xf = [r for r in Xn if r["method"] == f"ours_fb_s{s}"]
                if Xo:
                    L.append(F.stat_line(f"本方法（种子{s}）", Xo))
                if Xf:
                    L.append(F.stat_line(f"本方法+兜底（种子{s}）", Xf))
                    trig = [r for r in Xf if r.get("fb")]
                    if trig:
                        ok = sum(r["nf"] < 4 for r in trig)
                        L.append(f"      兜底触发 {len(trig)} 次，排出 {ok} 次（"
                                 + "、".join(sorted({r['fb'] for r in trig})) + "）")
            Xp = [r for r in old if r["group"] == g and r["R"] == R and r["method"] == "prfi"]
            if Xp:
                L.append(F.stat_line("PRFI 改编（E15）", Xp))
            per = []
            for s in seeds:
                X = [r for r in Xn if r["method"] == f"ours_fb_s{s}" and r["exact_nf"] <= 2]
                if X:
                    gg = [r["gap_same"] for r in X]
                    per.append((100 * np.mean([r["nf"] == r["exact_nf"] for r in X]), B9.pct(gg, 90)))
            if len(per) > 1:
                a = np.array(per)
                L.append(f"   本方法+兜底 {len(per)} 个种子：架数同精确 {a[:, 0].mean():.1f} ± {a[:, 0].std(ddof=1):.1f} %，"
                         f"海拔差 90 分位 {a[:, 1].mean():.2f} ± {a[:, 1].std(ddof=1):.2f} m")
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--groups", default="dev,hard,test,rugged,real_mid,real_rugged")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fb-r", type=int, default=2)
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--ref-r", type=int, default=2)
    ap.add_argument("--ref-iter", type=int, default=3)
    ap.add_argument("--back", type=int, default=3)
    ap.add_argument("--cap2", type=int, default=1200)
    ap.add_argument("--cap3", type=int, default=200)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    t_all = pc()
    if args.summary_only:
        summarize(seeds, t_all)
        return
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    todo = [x for x in F.scene_list(groups, args.quick) if (F.CACHE / f"terrain_{x[1]:04d}.npz").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    opt = dict(seeds=seeds, B=args.base_b, park=args.park, w=args.w, theta=args.theta, ref_r=args.ref_r,
               ref_iter=args.ref_iter, back=args.back, cap2=args.cap2, cap3=args.cap3, fb_r=args.fb_r)
    tasks = [(g, i, Rs, opt) for g, i, Rs in todo if args.force or not (ROWS / f"terrain_{i:04d}.json").exists()]
    print(f"场景 {len(todo)} 个（要算 {len(tasks)} 个）；种子 {seeds}；{args.workers} 个进程", flush=True)
    t0 = pc()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, (g, idx, ntrig, dt) in enumerate(ex.map(run_scene, tasks)):
            print(f"  {g} terrain_{idx:04d}：兜底触发 {ntrig} 次，{dt:.0f} s；{j + 1}/{len(tasks)}，已用 {(pc() - t0) / 60:.1f} 分钟",
                  flush=True)
    summarize(seeds, t_all)


if __name__ == "__main__":
    main()
