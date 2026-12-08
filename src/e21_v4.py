r"""E21：v4 = v3 网络（不重训）+ 两级候选的编队搜索 + 局部精修。最后一次加东西：v4 兜不住，就回去改网络，不再加任何环节。
新文件。读 data\models\v3*.pt、results\38_e20_v3\cache（E20 的网络分数缓存，共用，验证集场景缺的会补算），
以及 E15 / E16 / E17 / E20 已有的结果（基线不重算）；只往 results\39_e21_v4\ 里写（--quick 时写 39_e21_v4_quick，互不干扰）。

方法只有三块，只有一个网络：
  1. 多头网络（v3，三个种子）：各架数的轨迹价值图、角色图。架数头不进规划（E20 里它过拟合，还造成了 8 次失败）。
  2. 一个编队搜索，候选范围分两级，可行性由它保证：
     网络级：架数 1 → 2 → 3；每档候选 = 该架数价值图前 b 个 ∪ 角色图区域 ∪ 停靠点，b = B、2B、4B、8B（3 架 B、2B），
             最大一档还排不出就在断链的步局部扩（同 E14）。同 v3，只是不用架数头。
     全点阵级（网络级到 3 架都排不出才进）：架数 1 → 2 → 3；在整片点阵的时间展开图上一架一架做最短路（PRFI 的初始化），
             每个点的代价 = 海拔 + 不可行罚分 + λ x (1 - 网络价值)，网络价值取该架数价值图；
             路线左右各 2 格（3 架 1 格）并上前后各 1 步，两架以内再并上网络级 2 架最大一档的候选，做同一个编队 DP，断链再局部扩。
  3. 局部精修（同 E9h）。
  λ = 0 时全点阵级就是 E16 的兜底；不要网络级、λ = 0 就是 E17（只用播种）。

λ 怎么定（不碰测试集）：先在验证集 240~269 和开发集 270~299 上，只跑全点阵级（种子 0 的网络），λ 取 0、10、25、50、100 m，
  按事先定好的规则自动选：架数对的个数最多 → 同架数海拔差均值最小 → λ 小的优先。选定写进 lambda.json，之后正式评估都用它。
  想手动指定：--lam 25；想重选：--retune。

方法（--methods）：ours_v4_s0 / s1 / s2（三个种子），ours_v4_c2f32（开发集，64 m 出方案再到 32 m 精修）；
  消融（种子 0，只在 --abl-groups 默认 test、hard、rugged 上跑）：abl_noguide（λ = 0）、abl_nofull（没有全点阵级，即 v3 去掉架数头）、
  abl_guideonly（没有网络级，只用网络引导的全点阵级）、abl_noref（不精修）。去掉网络 = E17（只用播种），直接读它的结果。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
  冒烟（每组 2 个场景，结果写到 39_e21_v4_quick，几分钟）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e21_v4.py --quick --workers 10
  正式（选 λ + 三个种子全部组 + 消融，约 1 小时）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e21_v4.py --workers 10
  随时 Ctrl+C，再跑同一条命令就接着算（按场景、按方法补算；结果文件先写临时文件再改名）。只出汇总：--summary-only
输出：summary.txt（发回这个）、per_scene.csv、lambda.json、tune\、rows\、traj\
"""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e9g_final_eval as G9
import e9h_refine as H9
import e14_repair as R14
import e15_final_eval as F
import e16_fallback as G16
import e20_eval_v3 as E20
import relay_alt as RA
import joint_common as JC
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CACHE = RES / "38_e20_v3" / "cache"
TAG = "v3"
ROWS_E20 = RES / "38_e20_v3" / "rows"
MULT = E20.MULT
LAMS = (0, 10, 25, 50, 100)
MAIN = ["ours_v4_s0", "ours_v4_s1", "ours_v4_s2", "ours_v4_c2f32"]
ABLS = {"abl_noguide": dict(guide=False), "abl_nofull": dict(full=False), "abl_guideonly": dict(net=False),
        "abl_noref": dict(ref=False)}
NAME = {"ours_v4_s0": "v4（种子0）", "ours_v4_s1": "v4（种子1）", "ours_v4_s2": "v4（种子2）",
        "ours_v4_c2f32": "v4 64m+32m精修", "abl_noguide": "消融：全点阵级不引导", "abl_nofull": "消融：没有全点阵级",
        "abl_guideonly": "消融：没有网络级", "abl_noref": "消融：不精修",
        "ours_v3_s0": "v3（E20，种子0）", "ours_fb_s0": "旧方法+兜底(种子0)", "seed_only": "只用播种(E17)",
        "prfi": "PRFI 改编", "random": "随机+修补+精修(E15)", "rh8": "滚动时域 H=8", "joint": "轨迹感知标签(上限)",
        "exact": "精确参照", "ours_c2f32": "旧方法64m+32m精修", "c2f32": "64m精确+32m精修"}
BASE64 = ["ours_v3_s0", "ours_fb_s0", "seed_only", "prfi", "random", "rh8", "joint", "exact"]
pc = time.perf_counter


def method_seed(m):
    if m.startswith("ours_v4_s"):
        return int(m[len("ours_v4_s"):])
    return 0


# ================================================================== 全点阵级：网络引导的逐架最短路
def seq_guided(ctx, plan, R, nf, guide, lam):
    """同 E16.seq_tentative（PRFI 的可行初始化），点代价多一项 lam x guide[k]（guide 为 None 或 lam = 0 时完全等同 E16）。"""
    T = len(ctx.W)
    n = len(plan.P)
    allc = np.arange(n)
    nb = R14.nbr_lists(plan, R)
    deg = max(len(v) for v in nb)
    NBm = np.full((n, deg), -1, int)
    for u, v in enumerate(nb):
        NBm[u, :len(v)] = v
    use_g = guide is not None and lam > 0
    paths = []
    for d in range(nf):
        last = d == nf - 1
        cost = np.empty((T, n))
        for k in range(T):
            Q = np.column_stack([np.full(n, p[k]) for p in paths] + [allc])
            ok, c, frac, conn = F.feas_configs(plan, k, Q)
            pen = np.where(ok, 0.0, F.WP) if last else F.WP * (1.0 - frac)
            if not last and paths:
                pen = pen + np.where(conn, 0.0, F.WP / 10)
            cost[k] = plan.z + pen + (lam * guide[k] if use_g else 0.0)
        Vc = cost[0].copy()
        backs = []
        for k in range(1, T):
            Vn = np.where(NBm >= 0, Vc[np.maximum(NBm, 0)], np.inf)
            a = Vn.argmin(axis=1)
            backs.append(NBm[np.arange(n), a])
            Vc = Vn[np.arange(n), a] + cost[k]
        u = int(np.argmin(Vc))
        p = [u]
        for k in range(T - 1, 0, -1):
            u = int(backs[k - 1][u])
            p.append(u)
        paths.append(np.array(p[::-1]))
    return np.column_stack(paths)


def guide_of(sc, nf):
    """1 - 网络价值（价值图是 64 m 块内平均的 logit）；在 [0, 1]，越小越受网络青睐。"""
    v = np.clip(sc["V"][nf], -30.0, 30.0)
    return 1.0 - 1.0 / (1.0 + np.exp(-v))


# ================================================================== v4 规划器
def plan_v4(ctx, R, sc, regs, opt, fl, lam):
    """一个 R。fl：net（网络级）、exp（网络级逐档加候选 + 局部扩）、full（全点阵级）、guide（全点阵级用网络引导）、ref（精修）。"""
    plan = B9.Plan(ctx, 64)
    gi, gj, grid = H9.grid_of(ctx, 64)
    T = len(ctx.W)
    B, P, w = opt["B"], opt["park"], opt["w"]
    z = plan.z
    r1, r2, near = regs if regs is not None else (None, None, None)
    t_dp, got, Cs_ok, lvl, rep, last2 = 0.0, None, None, "", 0, None
    if fl["net"]:
        for nf in V.NFS:
            Vn = sc["V"][nf]

            def top(k, b, Vn=Vn, nf=nf):
                if nf == 1:
                    return np.lexsort((z, -Vn[k]))[:b]
                ci = np.nonzero(near[k])[0]
                co = np.nonzero(~near[k])[0]
                return np.union1d(ci[np.lexsort((z[ci], -Vn[k][ci]))[:b - b // 2]],
                                  co[np.lexsort((z[co], -Vn[k][co]))[:b // 2]])

            reg = r1 if nf == 1 else (r2 if nf == 2 else None)
            last = None
            for m in (MULT[nf] if fl["exp"] else (1,)):
                Cs = G9.cand_sets(ctx, plan, top, m * B, P if nf < 3 else P // 2, w, reg)
                t0 = pc()
                val, path = B9.dp_fleet(plan, Cs, R, nf)
                t_dp += pc() - t0
                last = Cs
                if np.isfinite(val):
                    got, Cs_ok, lvl = (nf, val, path), Cs, f"{nf}x{m}"
                    break
            if nf == 2:
                last2 = last
            if got:
                break
            if fl["exp"] and last is not None:
                t0 = pc()
                val, path, Cs2, _ = R14.dp_fleet_rep(plan, last, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
                t_dp += pc() - t0
                if np.isfinite(val):
                    got, Cs_ok, lvl, rep = (nf, val, path), Cs2, f"{nf}rep", 1
                    break
    if got is None and fl["full"]:
        for nf in V.NFS:
            g = guide_of(sc, nf) if fl["guide"] else None
            t0, c0 = pc(), plan.t_los + plan.t_cov
            Qt = seq_guided(ctx, plan, R, nf, g, lam)
            t_dp += (pc() - t0) - (plan.t_los + plan.t_cov - c0)       # 视距、覆盖已各自计时，这里只记其余计算
            r = opt["fb_r"] if nf < 3 else max(1, opt["fb_r"] - 1)
            seed = [H9.neigh(Qt[k], gi, gj, grid, r) for k in range(T)]
            Cs = []
            for k in range(T):
                c = np.unique(np.concatenate(seed[max(0, k - 1):min(T, k + 2)]))
                if nf <= 2 and last2 is not None:
                    c = np.union1d(c, last2[k])
                Cs.append(c)
            t0 = pc()
            val, path = B9.dp_fleet(plan, Cs, R, nf)
            t_dp += pc() - t0
            if np.isfinite(val):
                got, Cs_ok, lvl = (nf, val, path), Cs, f"F{nf}"
                break
            t0 = pc()
            val, path, Cs2, _ = R14.dp_fleet_rep(plan, Cs, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
            t_dp += pc() - t0
            if np.isfinite(val):
                got, Cs_ok, lvl, rep = (nf, val, path), Cs2, f"F{nf}rep", 1
                break
    nf0 = got[0] if got else 4
    if got and fl["ref"]:
        got, td = G16.refine(ctx, plan, 64, R, got, Cs_ok, w, opt["ref_r"], opt["ref_iter"], opt["cap2"])
        t_dp += td
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, nf0=nf0,
             lvl=lvl, rep=rep, full=int(lvl.startswith("F")))
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
        return r, np.array(path, np.int32)
    r.update(nf=4, joint=np.nan, ok=1)
    return r, None


def ref_of(e):
    return min(e["nf"], 3), (e["opt"] if e["nf"] <= 2 else np.nan)


# ================================================================== 选 λ：验证集 + 开发集，只跑全点阵级
def run_tune(task):
    g, idx, Rs, opt = task
    t_scene = pc()
    out = Path(opt["out"])
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(CACHE / f"terrain_{idx:04d}.npz")
    ref64 = D9.ref_e12(idx)
    rows = []
    fl = dict(net=False, exp=True, full=True, guide=True, ref=True)
    for R in Rs:
        sc = E20.scores(cache, 0, R)
        enf, eopt = ref_of(ref64[int(R)])
        for lam in LAMS:
            r, _ = plan_v4(ctx, R, sc, None, opt, fl, lam)
            r.update(group=g, scene=idx, method=f"tune_lam{lam}", lat=64, R=R, exact_nf=enf, lam=lam, mt=opt["mt0"])
            r["gap_same"] = (r["joint"] - eopt) if (np.isfinite(eopt) and r["nf"] == enf) else np.nan
            rows.append(E20.clean(r))
    (out / "tune").mkdir(parents=True, exist_ok=True)
    E20.save_json(out / "tune" / f"terrain_{idx:04d}.json", rows)
    return g, idx, len(Rs) * len(LAMS), pc() - t_scene


def pick_lambda(rows):
    table, best = [], None
    for lam in LAMS:
        X = [r for r in rows if r["method"] == f"tune_lam{lam}"]
        if not X:
            continue
        ok = sum(int(r["nf"]) == int(r["exact_nf"]) for r in X)
        un = sum(int(r["nf"]) >= 4 for r in X)
        gg = [F.f(r.get("gap_same")) for r in X]
        gg = [x for x in gg if np.isfinite(x)]
        gm = float(np.mean(gg)) if gg else np.inf
        table.append((lam, ok, len(X), un, gm, B9.pct(gg, 90)))
        key = (ok, -gm, -lam)
        if best is None or key > best[0]:
            best = (key, lam)
    return (best[1] if best else 0), table


# ================================================================== 正式评估：一个场景
def run_scene(task):
    g, idx, Rs, todo_m, opt = task
    t_scene = pc()
    out = Path(opt["out"])
    rows_f, traj_f = out / "rows" / f"terrain_{idx:04d}.json", out / "traj" / f"terrain_{idx:04d}.npz"
    rows = [r for r in E20.read_json(rows_f) if r["method"] not in todo_m]
    traj = {k: v for k, v in (E20.read_npz(traj_f) or {}).items() if k.split("|")[0] not in todo_m}
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(CACHE / f"terrain_{idx:04d}.npz")
    if cache is None:
        raise RuntimeError(f"terrain_{idx:04d} 没有网络分数缓存（{CACHE}）")
    ref64 = D9.ref_e12(idx)
    T = len(ctx.W)
    t_vis = float(cache["t_vis"])
    lam = opt["lam"]
    regs_s = {}

    def add(method, lat, R, r, path, exact_nf, opt_val, mt):
        r = dict(r)
        r.update(group=g, scene=idx, method=method, lat=lat, R=R, steps=T, exact_nf=exact_nf, mt=mt, lam=lam)
        r["gap_same"] = (r["joint"] - opt_val) if (np.isfinite(opt_val) and r["nf"] == exact_nf) else np.nan
        rows.append(E20.clean(r))
        if path is not None:
            traj[f"{method}|{lat}|{int(R)}"] = np.asarray(path, np.int32)

    for R in Rs:
        enf, eopt = ref_of(ref64[int(R)])
        for m in todo_m:
            if m == "ours_v4_c2f32":
                continue
            fl = dict(net=True, exp=True, full=True, guide=True, ref=True)
            fl.update(ABLS.get(m, {}))
            s = method_seed(m)
            sc = E20.scores(cache, s, R)
            if s not in regs_s:
                regs_s[s] = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], opt["B"], opt["theta"])
            r, path = plan_v4(ctx, R, sc, regs_s[s], opt, fl, lam)
            r.update(t_fwd=float(cache[f"tf_s{s}"]), t_vis=t_vis)
            r["t_total"] = t_vis + r["t_fwd"] + r["t_los"] + r["t_cov"] + r["t_dp"]
            add(m, 64, R, r, path, enf, eopt, opt["mt"].get(m))
    if "ours_v4_c2f32" in todo_m and 72.0 in Rs:
        ref = B9.read_exact()
        r0 = next((r for r in rows if r["method"] == "ours_v4_s0" and int(r["lat"]) == 64 and float(r["R"]) == 72.0), None)
        p0 = traj.get("ours_v4_s0|64|72")
        if (idx, 32, 72) in ref and r0 is not None and p0 is not None and int(r0["nf"]) < 4:
            e32 = ref[(idx, 32, 72)]
            enf = e32["nf"]
            eopt = e32["joint1"] if enf == 1 else e32["joint2"]
            r, path = F.refine32(ctx, 72.0, int(r0["nf"]), np.asarray(p0).tolist(), 5, 2, 1)
            r["t_total"] = F.f(r0.get("t_total")) + r["t_ref"]
            for key in ("t_los", "t_cov", "n_pairs", "n_rays"):
                r[key] += F.f(r0.get(key, 0.0))
            add("ours_v4_c2f32", 32, 72.0, r, path, enf, eopt, opt["mt"].get("ours_v4_c2f32"))
    (out / "rows").mkdir(parents=True, exist_ok=True)
    (out / "traj").mkdir(parents=True, exist_ok=True)
    traj["nodes64"] = ctx.nodes[64][:, :3].astype(np.float32)
    if "ours_v4_c2f32|32|72" in traj:
        traj["nodes32"] = ctx.nodes[32][:, :3].astype(np.float32)
    E20.save_npz(traj_f, traj)
    E20.save_json(rows_f, rows)
    return g, idx, len(todo_m), pc() - t_scene


# ================================================================== 汇总
def summarize(out, lam, table, t_all):
    new = E20.load_dir(out / "rows")
    if not new:
        print("还没有结果")
        return
    keys = []
    for r in new:
        keys += [k for k in r if k not in keys]
    with open(out / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(new)
    keyset = {(r["group"], r["scene"], r["lat"], r["R"]) for r in new}
    base = [r for r in E20.load_dir(E20.E15_ROWS) + E20.load_dir(E20.E16_ROWS) + E20.load_dir(E20.E17_ROWS)
            + E20.load_dir(ROWS_E20) if (r["group"], r["scene"], r["lat"], r["R"]) in keyset]
    seeds = sorted({method_seed(r["method"]) for r in new if r["method"].startswith("ours_v4_s")})
    v4m = [f"ours_v4_s{s}" for s in seeds]
    L = [f"E21 v4（v3 网络 + 两级候选搜索 + 精修）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；多进程并行，耗时偏大，只看相对大小（论文耗时另做干净计时）",
         "列同 E15：架数同精确 / 多用 / 排不出（精确 <= 2 架）；同架数海拔差 中位/90分位/最大；<=3 m 比例；"
         "3 架 = 精确至少 3 架的场景里排出 3 架的个数；视距条数；耗时 中位/最长；复核。基线读 E15 / E16 / E17 / E20，同一批场景",
         "", f"【选 λ】验证集 240~269 + 开发集 270~299，只跑全点阵级（种子 0 的网络）。选用 λ = {lam:g} m"]
    for lam_, ok, n, un, gm, g90 in table:
        L.append(f"   λ = {lam_:>3g} m：架数对 {ok}/{n}，排不出 {un}，同架数海拔差 均值 {gm:.2f} m、90 分位 {g90:.1f} m"
                 + ("   ← 选用" if lam_ == lam else ""))
    for g in F.GROUP:
        G = [r for r in new if r["group"] == g]
        if not G:
            continue
        L += ["", f"【{F.GROUP[g]}】（{len({r['scene'] for r in G})} 个场景）"]
        for lat, R in ((64, 72.0), (64, 144.0), (32, 72.0)):
            X0 = [r for r in G if r["lat"] == lat and r["R"] == R]
            if not X0:
                continue
            Bx = [r for r in base if r["group"] == g and r["lat"] == lat and r["R"] == R]
            L.append(f"  {lat} m 点阵，R = {R:g} m")
            if lat == 32:
                for m, src in (("ours_v4_c2f32", X0), ("ours_c2f32", Bx), ("c2f32", Bx)):
                    X = [r for r in src if r["method"] == m]
                    if X:
                        L.append(F.stat_line(NAME[m], X))
                continue
            for m in v4m + list(ABLS):
                X = [r for r in X0 if r["method"] == m]
                if X:
                    L.append(F.stat_line(NAME[m], X))
            per = [E20.seed_stats([r for r in X0 if r["method"] == m]) for m in v4m if any(r["method"] == m for r in X0)]
            if len(per) > 1:
                a = np.array(per, float)
                L.append(f"   v4 {len(per)} 个种子：架数同精确 {E20.mean_sd(a[:, 0])} %，海拔差中位 {E20.mean_sd(a[:, 1])} m，"
                         f"90 分位 {E20.mean_sd(a[:, 2])} m，排不出 {'/'.join(str(int(x)) for x in a[:, 3])}"
                         + (f"，3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}" if a[0, 5] else ""))
            for m in BASE64:
                X = [r for r in Bx if r["method"] == m]
                if X:
                    L.append(F.stat_line(NAME[m], X))
            fb = [E20.seed_stats([r for r in Bx if r["method"] == f"ours_fb_s{s}"]) for s in (0, 1, 2)
                  if any(r["method"] == f"ours_fb_s{s}" for r in Bx)]
            if len(fb) > 1:
                a = np.array(fb, float)
                L.append(f"   旧方法+兜底 {len(fb)} 个种子：架数同精确 {E20.mean_sd(a[:, 0])} %，90 分位 {E20.mean_sd(a[:, 2])} m")
            Xs = [r for r in X0 if r["method"] in v4m]
            if Xs:
                lv = {}
                for r in Xs:
                    k_ = r.get("lvl") or "无"
                    lv[k_] = lv.get(k_, 0) + 1
                nfull = sum(int(r.get("full", 0)) for r in Xs)
                L.append(f"   v4 诊断（{len(v4m)} 个种子合计 {len(Xs)} 次）：进全点阵级 {nfull} 次；排出的档位 "
                         + "，".join(f"{k} {v}" for k, v in sorted(lv.items())))
                L.append(f"      耗时拆分（中位，秒）：基站视域 {B9.pct([r['t_vis'] for r in Xs], 50):.2f}、网络 {B9.pct([r['t_fwd'] for r in Xs], 50):.2f}、"
                         f"视距 {B9.pct([r['t_los'] for r in Xs], 50):.2f}、覆盖 {B9.pct([r['t_cov'] for r in Xs], 50):.2f}、"
                         f"规划 {B9.pct([r['t_dp'] for r in Xs], 50):.2f}")
    L += accept(new, base, seeds)
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）；轨迹在 {out / 'traj'}"]
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {out}")


def accept(new, base, seeds):
    def sel(rows, g, R, m):
        return [r for r in rows if r["group"] == g and r["lat"] == 64 and r["R"] == R and r["method"] == m]
    ok = lambda c: "达标" if c else "未达标"
    L = ["", "【验收线（交接文档 7.4；耗时只列出不判，视距要明显少于只用播种）】"]
    st = {s: E20.seed_stats(sel(new, "test", 72.0, f"ours_v4_s{s}")) for s in seeds if sel(new, "test", 72.0, f"ours_v4_s{s}")}
    h72 = {s: E20.seed_stats(sel(new, "hard", 72.0, f"ours_v4_s{s}")) for s in seeds if sel(new, "hard", 72.0, f"ours_v4_s{s}")}
    h144 = {s: E20.seed_stats(sel(new, "hard", 144.0, f"ours_v4_s{s}")) for s in seeds if sel(new, "hard", 144.0, f"ours_v4_s{s}")}
    so_t, so_h = E20.seed_stats(sel(base, "test", 72.0, "seed_only")), E20.seed_stats(sel(base, "hard", 72.0, "seed_only"))
    pr_t = E20.seed_stats(sel(base, "test", 72.0, "prfi"))
    fb_t = [E20.seed_stats(sel(base, "test", 72.0, f"ours_fb_s{s}")) for s in (0, 1, 2) if sel(base, "test", 72.0, f"ours_fb_s{s}")]
    if st:
        a = np.array(list(st.values()), float)
        L.append(f"  留出集 R=72 架数同精确 {'/'.join(f'{x:.1f}' for x in a[:, 0])} %（线 99.0）：{ok(a[:, 0].min() >= 99.0)}")
        L.append(f"  留出集 R=72 排不出 {'/'.join(str(int(x)) for x in a[:, 3])}（线 0）：{ok(a[:, 3].max() == 0)}")
        if fb_t:
            f90 = np.nanmean([x[2] for x in fb_t])
            L.append(f"  留出集 R=72 海拔差 90 分位 均值 {np.nanmean(a[:, 2]):.2f} m（旧方法+兜底 {f90:.2f} m）：{ok(np.nanmean(a[:, 2]) <= f90 + 0.3)}")
        if np.isfinite(so_t[0]):
            L.append(f"  对只用播种（留出集 R=72）：架数同精确 {np.mean(a[:, 0]):.1f} vs {so_t[0]:.1f} %：{ok(np.mean(a[:, 0]) > so_t[0])}；"
                     f"视距中位 {np.mean(a[:, 7]) / 1e4:.2f} vs {so_t[7] / 1e4:.2f} 万：{ok(np.mean(a[:, 7]) < 0.75 * so_t[7])}；"
                     f"耗时中位 {np.mean(a[:, 6]):.1f} vs {so_t[6]:.1f} s")
        if np.isfinite(pr_t[0]):
            L.append(f"  对 PRFI（留出集 R=72）：架数同精确 {np.mean(a[:, 0]):.1f} vs {pr_t[0]:.1f} %：{ok(np.mean(a[:, 0]) > pr_t[0])}")
    if h72:
        a = np.array(list(h72.values()), float)
        L.append(f"  难题组 R=72 排出 3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}（线 25）：{ok(a[:, 4].min() >= 25)}")
        if np.isfinite(so_h[6]):
            L.append(f"  难题组 R=72 对只用播种：3 架 {np.mean(a[:, 4]):.1f} vs {so_h[4]}；视距中位 {np.mean(a[:, 7]) / 1e4:.2f} vs {so_h[7] / 1e4:.2f} 万；"
                     f"耗时中位 {np.mean(a[:, 6]):.1f} vs {so_h[6]:.1f} s")
    if h144:
        a = np.array(list(h144.values()), float)
        L.append(f"  难题组 R=144 排出 3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}（线 全部）：{ok(a[:, 4].min() >= a[0, 5])}")
    return L


# ================================================================== 主程序
def val_list(quick):
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    ids = [i for i in range(240, 270) if has(i)]
    ids = ids[:2] if quick else ids
    out = []
    for i in ids:
        ref = D9.ref_e12(i)
        Rs = [R for R in F.REACH if int(R) in ref]
        if Rs:
            out.append(("val", i, Rs))
    return out


def run_pool(fn, tasks, workers, what):
    print(f"{what}：{len(tasks)} 个场景要算", flush=True)
    if not tasks:
        return
    t0 = pc()
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        for j, (g, idx, nm, dt) in enumerate(ex.map(fn, tasks)):
            print(f"  {g} terrain_{idx:04d}：{nm} 项，{dt:.0f} s；{j + 1}/{len(tasks)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
    except KeyboardInterrupt:
        for pr in list((getattr(ex, "_processes", None) or {}).values()):
            try:
                pr.terminate()
            except Exception:
                pass
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="结果全部重算（缓存不动）")
    ap.add_argument("--retune", action="store_true", help="重新选 λ")
    ap.add_argument("--lam", type=float, default=None, help="手动指定 λ（米），不选")
    ap.add_argument("--groups", default="dev,test,hard,gentle,rugged,real_mid,real_rugged")
    ap.add_argument("--abl-groups", default="test,hard,rugged")
    ap.add_argument("--methods", default=",".join(MAIN + list(ABLS)))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--fb-r", type=int, default=2)
    ap.add_argument("--ref-r", type=int, default=2)
    ap.add_argument("--ref-iter", type=int, default=3)
    ap.add_argument("--back", type=int, default=3)
    ap.add_argument("--cap2", type=int, default=1200)
    ap.add_argument("--cap3", type=int, default=200)
    args = ap.parse_args()
    t_all = pc()
    out = RES / ("39_e21_v4_quick" if args.quick else "39_e21_v4")
    out.mkdir(parents=True, exist_ok=True)
    lam_f = out / "lambda.json"
    if args.summary_only:
        d = json.loads(lam_f.read_text(encoding="utf-8")) if lam_f.exists() else {"lam": float("nan"), "table": []}
        summarize(out, d["lam"], d["table"], t_all)
        return
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in MAIN and m not in ABLS]
    if bad:
        raise SystemExit(f"不认识的方法 {bad}")
    for s in sorted({method_seed(m) for m in methods} | {0}):
        if not E20.model_path(TAG, s).exists() or not E20.finished(TAG, s):
            raise SystemExit(f"模型 {E20.model_path(TAG, s).name} 不在或没训完")
    mt = {m: E20.model_mt(TAG, method_seed(m)) for m in methods}
    mt0 = E20.model_mt(TAG, 0)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    abl_groups = {g.strip() for g in args.abl_groups.split(",") if g.strip()}
    opt = dict(out=str(out), mt=mt, mt0=mt0, B=args.base_b, park=args.park, w=args.w, theta=args.theta, fb_r=args.fb_r,
               ref_r=args.ref_r, ref_iter=args.ref_iter, back=args.back, cap2=args.cap2, cap3=args.cap3)

    # ---- 1) 选 λ：验证集 + 开发集，只跑全点阵级（种子 0 的网络）
    tune_sc = val_list(args.quick) + F.scene_list(["dev"], args.quick)
    if args.lam is not None:
        lam, table = float(args.lam), []
        print(f"λ 手动指定为 {lam:g} m", flush=True)
    else:
        tune_todo = []
        if args.retune or not lam_f.exists():
            for g, idx, Rs in tune_sc:
                rr = E20.read_json(out / "tune" / f"terrain_{idx:04d}.json")
                if args.retune or not rr or any(r.get("mt") != mt0 for r in rr):
                    tune_todo.append((g, idx, Rs))
        E20.phase_a([(g, idx, Rs, ["ours_v3_s0"]) for g, idx, Rs in tune_todo], TAG, CACHE, args.device, args.chunk, False)
        run_pool(run_tune, [(g, idx, Rs, opt) for g, idx, Rs in tune_todo], args.workers, "选 λ")
        if tune_todo or not lam_f.exists():
            rows = []
            for g, idx, Rs in tune_sc:
                rows += E20.read_json(out / "tune" / f"terrain_{idx:04d}.json")
            lam, table = pick_lambda(rows)
            E20.save_json(lam_f, {"lam": lam, "table": table, "rule": "架数对最多 → 同架数海拔差均值最小 → λ 小优先"})
        d = json.loads(lam_f.read_text(encoding="utf-8"))
        lam, table = float(d["lam"]), d["table"]
        print(f"选用 λ = {lam:g} m", flush=True)
    opt["lam"] = lam

    # ---- 2) 正式评估要算的（模型或 λ 变了的结果会重算）
    todo = []
    for g, idx, Rs in F.scene_list(groups, args.quick):
        have = set() if args.force else {r["method"] for r in E20.read_json(out / "rows" / f"terrain_{idx:04d}.json")
                                         if r.get("mt") == mt.get(r["method"]) and r.get("lam") == lam}
        ms = [m for m in methods if m not in have and (m != "ours_v4_c2f32" or g == "dev") and (m not in ABLS or g in abl_groups)]
        if ms:
            todo.append((g, idx, Rs, ms))
    print(f"正式评估要算的场景 {len(todo)}；方法 {methods}；{args.workers} 个进程", flush=True)
    E20.phase_a([(g, idx, Rs, sorted({f"ours_v3_s{method_seed(m)}" for m in ms})) for g, idx, Rs, ms in todo],
                TAG, CACHE, args.device, args.chunk, False)

    # ---- B 段
    run_pool(run_scene, [(g, idx, Rs, ms, opt) for g, idx, Rs, ms in todo], args.workers, "正式评估")
    summarize(out, lam, table, t_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
