r"""E39：方案 A —— 把 E38 里的两处 3 架修正并入方法，重跑所有走到过 3 架的规划。
新文件，不改旧文件、不动 E27 的结果；只往 results\57_e39_three_fix\ 写。之后出图出表时再把这里的行合并进去。

两处修正（与 E38 的 role 相同）：
  ① 精修：3 架时某步候选超过 160 个，不再整个跳过，改成只在方案本身周围精修（还大就缩到 1 格）。
  ② 3 架网络级候选：预算加倍（窗口道路内外各 12 起步），停靠 12 个。
两处都只在 3 架时生效：1、2 架就能排出的规划一个字都不变。
重跑范围：所有组（留出集、难题组、两个合成迁移组、两个真实地形组；开发集不报告，不跑）里，
          E27 中本文或任何消融用了 3 架、或者排不出的任务；这些任务上的全部方法都重跑一遍
          （其中原来用 1、2 架排出的，正好拿来自检：应与 E27 逐个相同）。
方法：本文三个种子；消融（种子 0，只在留出集、难题组、更崎岖合成组上，同 E27）：去掉网络级、网络级只用基础预算、
      去掉全点阵级、不精修。PRFI、滚动时域不变，不重跑。
输出：rows\terrain_XXXX.json（与 E27 的行同字段）、traj\terrain_XXXX.npz、runs.csv、summary.txt

运行（PowerShell，整行粘贴；跑的时候别开别的重任务）
  冒烟（约 3 分钟）：cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e39_three_fix_rerun.py --quick --workers 4
  正式：            cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e39_three_fix_rerun.py --workers 6
时间：按 E38 实测（每次规划中位 11~40 s，6 个进程每分钟约 17 次）推算，正式约 600 次规划，30~45 分钟。
可中断续跑；--force 全部重算。回传 results\57_e39_three_fix\summary.txt（冒烟是 57_e39_three_fix_quick）。
"""
import argparse
import csv
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e9g_final_eval as G9
import e9h_refine as H9
import e15_final_eval as F
import e16_fallback as G16
import e20_eval_v3 as E20
import e21_v4 as E21
import e27_final_eval as E27

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
D27 = RES / "45_e27_final"
GROUPS = ("test", "hard", "gentle", "rugged", "real_mid", "real_rugged")
ABL_GROUPS = ("test", "hard", "rugged")
OPT = dict(B=12, park=12, w=1, theta=0.45, fb_r=2, ref_r=2, ref_iter=3, back=3, cap2=1200, cap3=200,
           los="cpu", cache=str(D27 / "cache"), gdir="", out="", mt={}, mt0=0)
CAP3_REF = 160
pc = time.perf_counter
NAN = float("nan")


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else NAN
    except (TypeError, ValueError):
        return NAN


# ================================================================== 两处修正（常开）
def refine_fixed(ctx, plan, lat, R, got, Cs_ok, w, r_cells, iters, cap2):
    gi, gj, grid = H9.grid_of(ctx, lat)
    T = len(ctx.W)
    t_dp = 0.0
    for it in range(iters):
        nf, val, path = got
        add = [H9.neigh(q, gi, gj, grid, r_cells) for q in path]
        Cs_new = [np.unique(np.concatenate([Cs_ok[k]] + add[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]
        better = None
        for nf2 in range(1, nf + 1):
            Cu = Cs_new
            mx = max(len(c) for c in Cu)
            if nf2 == 3 and mx > CAP3_REF:
                Cu = [np.unique(np.concatenate(add[max(0, k - w):min(T, k + w + 1)] + [np.asarray(path[k], int)])) for k in range(T)]
                if max(len(c) for c in Cu) > CAP3_REF:
                    a1 = [H9.neigh(q, gi, gj, grid, 1) for q in path]
                    Cu = [np.unique(np.concatenate(a1[max(0, k - w):min(T, k + w + 1)] + [np.asarray(path[k], int)])) for k in range(T)]
                if max(len(c) for c in Cu) > CAP3_REF:
                    continue
            if nf2 == 2 and mx > cap2:
                continue
            t0 = pc()
            v2, p2 = B9.dp_fleet(plan, Cu, R, nf2)
            t_dp += pc() - t0
            if np.isfinite(v2) and (nf2 < nf or v2 < val - 1e-6):
                better = (nf2, v2, p2, Cu)
                break
            if np.isfinite(v2) and nf2 == nf:
                break
        if better is None:
            break
        got, Cs_ok = better[:3], better[3]
    return got, t_dp


_cand0 = G9.cand_sets


def cand_sets_fixed(ctx, plan, top, B, P, w, reg):
    if P == OPT["park"] // 2:                       # 只有 3 架的调用传 P // 2
        return _cand0(ctx, plan, top, 2 * B, OPT["park"], w, reg)
    return _cand0(ctx, plan, top, B, P, w, reg)


G16.refine = refine_fixed
G9.cand_sets = cand_sets_fixed


# ================================================================== 一次规划
def job(task):
    g, idx, R, m, out = task
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(D27 / "cache" / f"terrain_{idx:04d}.npz")
    s = E27.method_seed(m)
    sc = E27.scores(cache, s, R)
    regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], OPT["B"], OPT["theta"])
    fl = dict(E27.FL0, **E27.ABLS.get(m, {}))
    t0 = pc()
    r, path = E27.plan_final(ctx, R, sc, regs, OPT, fl, lambda c: B9.Plan(c, 64))
    t = pc() - t0
    enf, eopt = E21.ref_of(D9.ref_e12(idx)[int(R)])
    nf = int(r.get("nf", 4))
    j = fnum(r.get("joint"))
    row = dict(group=g, scene=idx, R=R, method=m, nf=nf, exact_nf=int(enf), joint=j,
               gap_same=(j - eopt) if (nf == enf and enf <= 2) else NAN, lvl=r.get("lvl", ""), rep=r.get("rep", 0),
               full=r.get("full", 0), ok=r.get("ok", ""), t_total=t, n_pairs=r.get("n_pairs", 0), n_rays=r.get("n_rays", 0),
               lat=64, mode="cpu_e39", steps=len(ctx.W))
    if path is not None:
        tr = Path(out) / "traj_runs"
        tr.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tr / f"{idx:04d}__{m}__{int(R)}.npz", path=np.asarray(path, np.int32),
                            nodes64=ctx.nodes[64][:, :3].astype(np.float32))
    return row


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = RES / ("57_e39_three_fix_quick" if args.quick else "57_e39_three_fix")
    out.mkdir(parents=True, exist_ok=True)
    L = [f"E39 方案 A：3 架两处修正并入方法后重跑  {time.strftime('%Y-%m-%d %H:%M:%S')}"]

    def log(s):
        print(s, flush=True)
        L.append(s)

    old = {}
    for r in E20.load_dir(D27 / "rows"):
        if int(r.get("lat", 64)) == 64:
            old[(int(r["scene"]), float(r["R"]), r["method"])] = r
    methods = [f"fin_s{s}" for s in (0, 1, 2)]
    tasks_m = []
    for g, idx, Rs in F.scene_list(list(GROUPS), False):
        ms = methods + (list(E27.ABLS) if g in ABL_GROUPS else [])
        for R in Rs:
            R = float(R)
            rows = [old.get((idx, R, m)) for m in ms]
            if any(r is not None and int(r["nf"]) >= 3 for r in rows):
                tasks_m += [(g, idx, R, m) for m in ms if old.get((idx, R, m)) is not None]
    if args.quick:
        keep = []
        for grp, n in (("hard", 2), ("test", 1), ("rugged", 1)):
            ids = sorted({(t[1], t[2]) for t in tasks_m if t[0] == grp})[:n]
            keep += [t for t in tasks_m if (t[1], t[2]) in ids]
        tasks_m = keep
    path = out / "runs.csv"
    fields = ["group", "scene", "R", "method", "nf", "exact_nf", "joint", "gap_same", "lvl", "rep", "full", "ok",
              "t_total", "n_pairs", "n_rays", "lat", "mode", "steps"]
    have = []
    if path.exists() and not args.force:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            have = list(csv.DictReader(fh))
    elif path.exists():
        path.unlink()
    done = {(int(r["scene"]), float(r["R"]), r["method"]) for r in have}
    todo = [(g, idx, R, m, str(out)) for g, idx, R, m in tasks_m if (idx, R, m) not in done]
    nmis = len({(t[1], t[2]) for t in tasks_m})
    log(f"涉及 3 架的任务 {nmis} 个：" + "，".join(f"{g} {len({(t[1], t[2]) for t in tasks_m if t[0] == g})}" for g in GROUPS
                                            if any(t[0] == g for t in tasks_m)) + f"；规划 {len(tasks_m)} 次，要跑 {len(todo)} 次")
    t0 = pc()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(job, t) for t in todo]
        for j, f in enumerate(as_completed(futs)):
            try:
                row = f.result()
                new = not path.exists()
                with open(path, "a", newline="", encoding="utf-8-sig") as fh:
                    wr = csv.DictWriter(fh, fieldnames=fields)
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
                have.append({k: str(row[k]) for k in fields})
            except Exception:
                log(f"  一次规划出错：\n{traceback.format_exc()}")
            if (j + 1) % 20 == 0 or j + 1 == len(todo):
                el = (pc() - t0) / 60
                print(f"  {j + 1}/{len(todo)}，已用 {el:.1f} 分钟，预计还要 {el / (j + 1) * (len(todo) - j - 1):.0f} 分钟", flush=True)

    # ---- 按场景写行和轨迹（与 E27 同格式）
    by = {}
    for r in have:
        by.setdefault(int(r["scene"]), []).append(r)
    (out / "rows").mkdir(exist_ok=True)
    (out / "traj").mkdir(exist_ok=True)
    for idx, rows in by.items():
        clean = []
        for r in rows:
            d = dict(r)
            for k in ("R", "joint", "gap_same", "t_total"):
                d[k] = None if not np.isfinite(fnum(d[k])) else fnum(d[k])
            for k in ("scene", "nf", "exact_nf", "rep", "full", "n_pairs", "n_rays", "lat", "steps"):
                try:
                    d[k] = int(float(d[k]))
                except (TypeError, ValueError):
                    pass
            clean.append(d)
        (out / "rows" / f"terrain_{idx:04d}.json").write_text(json.dumps(clean, ensure_ascii=False), encoding="utf-8")
        tr = {}
        for p in sorted((out / "traj_runs").glob(f"{idx:04d}__*.npz")):
            _, m, R = p.stem.split("__")
            d = np.load(p)
            tr[f"{m}|64|{R}"] = d["path"]
            tr["nodes64"] = d["nodes64"]
        if tr:
            np.savez_compressed(out / "traj" / f"terrain_{idx:04d}.npz", **tr)

    # ---- 汇总
    X = have
    new = {(int(r["scene"]), float(r["R"]), r["method"]): r for r in X}
    log("【自检】E27 里原来用 1、2 架排出的（任务, 方法），新跑应逐个相同")
    same = [k for k, r in new.items() if k in old and int(old[k]["nf"]) <= 2 and int(r["nf"]) == int(old[k]["nf"])
            and abs(fnum(r["joint"]) - fnum(old[k]["joint"])) < 1e-3]
    tot = [k for k in new if k in old and int(old[k]["nf"]) <= 2]
    log(f"  相同 {len(same)}/{len(tot)}（应全部相同）")
    log("【一、精确要 3 架的任务】排出 = 用 3 架排出；海拔变化 = 新减旧（同任务、新旧都用 3 架；负数表示更低）；网络级 = 停在网络级排出")
    allm = methods + list(E27.ABLS)
    for g in GROUPS:
        for R in (72.0, 144.0):
            ks = sorted({(k[0], k[1]) for k, r in new.items() if r["group"] == g and k[1] == R and int(r["exact_nf"]) >= 3})
            if not ks:
                continue
            log(f"  {g} R={R:g}：{len(ks)} 个任务")
            for m in allm:
                S = [(k, new[(k[0], k[1], m)]) for k in ks if (k[0], k[1], m) in new]
                if not S:
                    continue
                o = [old[(k[0], k[1], m)] for k, _ in S]
                sn = sum(int(r["nf"]) == 3 for _, r in S)
                so = sum(int(r["nf"]) == 3 for r in o)
                d = np.array([fnum(r["joint"]) - fnum(old[(k[0], k[1], m)]["joint"]) for k, r in S
                              if int(r["nf"]) == 3 and int(old[(k[0], k[1], m)]["nf"]) == 3])
                nl = sum(int(r["nf"]) == 3 and not str(r["lvl"]).startswith("F") for _, r in S)
                nlo = sum(int(r["nf"]) == 3 and not str(r["lvl"]).startswith("F") for r in o)
                log(f"    {m:10s}：排出 {so} → {sn}；网络级 {nlo} → {nl}"
                    + (f"；海拔变化 均值 {d.mean():+.2f}、中位 {np.median(d):+.2f} m（更低 {(d < -0.01).sum()}，更高 {(d > 0.01).sum()}）" if len(d) else "")
                    + f"；耗时中位 {np.median([fnum(r['t_total']) for _, r in S]):.1f} s")
            ref = {k: new.get((k[0], k[1], "abl_nonet")) for k in ks}
            for m in methods:
                d = np.array([fnum(new[(k[0], k[1], m)]["joint"]) - fnum(ref[k]["joint"]) for k in ks
                              if (k[0], k[1], m) in new and ref.get(k) is not None
                              and int(new[(k[0], k[1], m)]["nf"]) == 3 and int(ref[k]["nf"]) == 3])
                if len(d):
                    log(f"    {m} 比 去掉网络级（都已修正）：均值 {d.mean():+.2f}、中位 {np.median(d):+.2f} m（更低 {(d < -0.01).sum()}，"
                        f"相同 {(abs(d) <= 0.01).sum()}，更高 {(d > 0.01).sum()}）")
    log("【二、精确 2 架以内、但原来多用了架数或排不出的任务】多用 / 排不出：旧 → 新")
    for g in GROUPS:
        for R in (72.0, 144.0):
            for m in allm:
                S = [(k, r) for k, r in new.items() if r["group"] == g and k[1] == R and k[2] == m and int(r["exact_nf"]) <= 2]
                if not S:
                    continue
                ex_o = sum(int(old[k]["exact_nf"]) < int(old[k]["nf"]) < 4 for k, _ in S)
                no_o = sum(int(old[k]["nf"]) >= 4 for k, _ in S)
                ex_n = sum(int(r["exact_nf"]) < int(r["nf"]) < 4 for _, r in S)
                no_n = sum(int(r["nf"]) >= 4 for _, r in S)
                if ex_o or no_o or ex_n or no_n:
                    log(f"  {g} R={R:g} {m}：多用 {ex_o} → {ex_n}，排不出 {no_o} → {no_n}")
    log(f"全部结束，用时 {(pc() - t0) / 60:.1f} 分钟；结果在 {out}")
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
