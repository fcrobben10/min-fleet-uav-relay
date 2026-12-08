r"""E41（B1b）：3 架精确最优，用\"上界 + 两种松弛下界\"剪枝后在显卡上精确递推。新文件，不改旧文件；只往 results\59_b1b_exact3\ 写。
核心算法在 exact3_core.py（与本文件放在同一个 src 目录），本文件只管读数据、自检和汇总。

为什么要 B1b：E40 的\"静态筛位置\"一个都筛不掉（每步 1024 个全留），原因是第三架在大多数步里只是凑数的，
停在任何连得回基站的地方都行。所以必须用\"整条任务代价\"的下界来剪，而不是静态可行性。
做法（详见 exact3_core.py 开头）：
  上界 U：已知方案里，经本模型逐步核实可行的最低总代价（来源 E27 轨迹、E39 轨迹、E40 截断递推的轨迹）。
  下界一 分块松弛：2x2 格并成一块，三架按块走（块三元组 1678 万个，显卡上完整前向 + 后向）。
  下界二 两两松弛：两架按真实位置走，第三架每步自由补位（105 万个状态）。
  每步每格\"经过它的最好整条代价\"的下界 > U 的格子丢掉；在剩下的格子上做 3 架完整递推，递推中再按状态剪。
  每步剩下的格子都 <= smax，结果就是精确最优；否则只留下界最低的 smax 个，结果是\"有界\"：最优被夹在 [下界, 找到的方案] 之间。
  正确性：最优轨迹上的状态永远满足 已走 + 下界 <= 最优 <= U，不会被剪掉。

自检（任何一项不对，后面的数都不能信）：
  ① 2 架：同一套递推代码求 6 个 2 架任务的精确解（不剪、不截断），应与 E12 逐个相同。
  ② 已知方案在本模型下逐步可行、代价与记录相同（核对静态可行性和位移的实现）。
  ③ 下界不越界：每个已核实方案，全局下界、每步每格下界、每步\"已走 + 状态下界\"都不超过它的代价。违反数应为 0。
  ④ 子集对拍（前 --subset-n 个任务）：每步取下界最低的 160 格加已知最好方案的格子，不剪枝递推一次、剪枝递推一次，结果应相同。
  ⑤ 精确结果 <= 每个已核实方案；最优轨迹再用规划器自己的 check_path 独立验一遍。

运行（PowerShell，整行粘贴；主要用显卡，可以和 CPU 上的 E39 重跑同时挂）
  冒烟（2 个 3 架任务 + 2 个 2 架自检 + 子集对拍，粗估 5~15 分钟）：
    cd D:\papermeeting2; python src\e41_b1b_exact3.py --quick
  正式（47 个 3 架任务 + 6 个 2 架自检）：
    cd D:\papermeeting2; python src\e41_b1b_exact3.py
  只重出汇总（例如 E39 重跑完之后）：python src\e41_b1b_exact3.py --summary-only
时间：每步剩多少格子事先不知道，只能粗估每个任务 1~4 分钟、正式 1~3 小时；每个任务结束都打印按实测速度的剩余时间。
内存：--ram-gb（默认 6）以内放内存，超出的中间结果写到 results\59_b1b_exact3\tmp，任务结束即删；显存约 2~3 GB（smax 448）。
其他：--smax 448；--bs 2；--iters 3；--only \"1068:72,1854:144\"；--force；--subset-n 2
回传 results\59_b1b_exact3\summary.txt（冒烟是 59_b1b_exact3_quick）。
"""
import argparse
import csv
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import exact3_core as XC
import relay as RY
import relay_alt as RA
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e12_joint_labels as JL
import e15_final_eval as F
import e20_eval_v3 as E20

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
D27 = RES / "45_e27_final"
D38 = RES / "56_three_uav_fix"
D39 = [RES / "57_e39_three_fix", RES / "57_e39_three_fix_v4"]
D40 = RES / "58_b1_exact3"
INF = float("inf")
pc = time.perf_counter
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def ival(x):
    v = fnum(x)
    return int(v) if np.isfinite(v) else 0


def q(a, p):
    a = [x for x in a if np.isfinite(x)]
    return float(np.percentile(a, p)) if a else float("nan")


# ================================================================== 实例：按格子编号（同 E12）
def build_inst(xp, idx):
    S = RY.build(idx)
    G, LAT, X0 = JL.G, JL.LAT, JL.X0
    nodes, rp = np.asarray(S["nodes"], float), S["rpts"]
    gi = np.round((nodes[:, 0] - X0) / LAT).astype(int)
    gj = np.round((nodes[:, 1] - X0) / LAT).astype(int)
    flat = gi * G + gj
    M = G * G
    xyz = np.full((M, 3), np.nan)
    xyz[flat] = nodes[:, :3]
    ex = np.zeros(M, bool)
    ex[flat] = True
    Lb = np.zeros(M, bool)
    Lb[flat] = np.asarray(S["Lb"], bool)
    A = np.zeros((M, M), bool)
    A[np.ix_(flat, flat)] = np.asarray(S["A"], bool)
    steps = []
    for cols in JL.windows(len(rp)):
        w = rp[cols]
        dmin = np.min(np.hypot(nodes[:, 0:1] - w[None, :, 0], nodes[:, 1:2] - w[None, :, 1]), axis=1)
        Cn = np.asarray(S["cov"][:, cols], bool).copy()
        Cn[dmin > JL.COVER] = False
        b = np.asarray(S["cov_b"][cols], bool)
        need = int(RA._need(cols))
        Nc = np.ones((M, len(cols)), np.float32)
        Nc[flat] = (~Cn).astype(np.float32)
        steps.append(dict(Nc=Nc, m0=(~b).astype(np.float32), lim=float(len(cols) - need)))
    return XC.Inst(xp, G, LAT, xyz, ex, Lb, A, steps)


def cells_of(path_ids, nodes_xy):
    G, LAT, X0 = JL.G, JL.LAT, JL.X0
    P = np.asarray(path_ids, int)
    xy = np.asarray(nodes_xy, float)[P]
    gi = np.round((xy[..., 0] - X0) / LAT).astype(int)
    gj = np.round((xy[..., 1] - X0) / LAT).astype(int)
    return (gi * G + gj).tolist()


# ================================================================== 已知方案
_CACHE = {}


def rows27():
    if "r27" not in _CACHE:
        _CACHE["r27"] = [r for r in E20.load_dir(D27 / "rows") if int(r.get("lat", 64)) == 64]
    return _CACHE["r27"]


def all_known_values(reload=False):
    """{(场景, R): {来源: 3 架平均海拔}}。只用来对照；剪枝用的上界只取经核实的轨迹。"""
    if "kv" in _CACHE and not reload:
        return _CACHE["kv"]
    out = {}

    def put(idx, R, src, v):
        v = fnum(v)
        d = out.setdefault((int(idx), float(R)), {})
        if np.isfinite(v) and (src not in d or v < d[src]):
            d[src] = v

    for r in rows27():
        if int(r["nf"]) == 3:
            put(r["scene"], r["R"], f"E27:{r['method']}", r["joint"])
    for f, tag in [(D38 / "runs.csv", "E38")] + [(d / "runs.csv", "E39" + ("v4" if d.name.endswith("_v4") else "")) for d in D39]:
        if f.exists():
            with open(f, newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    if ival(r.get("nf")) == 3:
                        m = r.get("method") or f"{r.get('var')}_s{r.get('seed')}"
                        put(r["scene"], r["R"], f"{tag}:{m}", r["joint"])
    f = D40 / "missions.csv"
    if f.exists():
        with open(f, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r["kind"] == "exact3" and r.get("check_ok") == "1":
                    put(r["scene"], r["R"], "E40:trunc", r["opt"])
    _CACHE["kv"] = out
    return out


def known_values(idx, R):
    return all_known_values().get((int(idx), float(R)), {})


def known_paths(idx, R, ctx_nodes):
    """(来源, 格子轨迹 [T][3], 记录的平均海拔或 nan)。"""
    out = []
    t = E20.read_npz(D27 / "traj" / f"terrain_{idx:04d}.npz") or {}
    rec = {r["method"]: fnum(r["joint"]) for r in rows27() if int(r["scene"]) == idx and float(r["R"]) == R}
    for k, p in t.items():
        if k.endswith(f"|64|{int(R)}") and np.asarray(p).ndim == 2 and np.asarray(p).shape[1] == 3:
            m = k.split("|")[0]
            out.append((f"E27:{m}", cells_of(p, t["nodes64"][:, :2]), rec.get(m, float("nan"))))
    for d in D39:
        tr = d / "traj_runs"
        if not tr.exists():
            continue
        recs = {}
        if (d / "runs.csv").exists():
            with open(d / "runs.csv", newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    if int(r["scene"]) == idx and float(r["R"]) == R:
                        recs[r["method"]] = fnum(r["joint"])
        tag = "E39" + ("v4" if d.name.endswith("_v4") else "")
        for f in sorted(tr.glob(f"{idx:04d}__*__{int(R)}.npz")):
            z = np.load(f)
            p = np.asarray(z["path"])
            if p.ndim == 2 and p.shape[1] == 3:
                m = f.stem.split("__")[1]
                out.append((f"{tag}:{m}", cells_of(p, z["nodes64"][:, :2]), recs.get(m, float("nan"))))
    f = D40 / "paths" / f"terrain_{idx:04d}_R{int(R)}_n3.npz"
    if f.exists():
        z = np.load(f)
        out.append(("E40:trunc", cells_of(z["path_ctx"], ctx_nodes[:, :2]), float("nan")))
    return out


def planner_check(ctx, R, path_cells, nf):
    G, LAT, X0 = JL.G, JL.LAT, JL.X0
    nd = ctx.nodes[64]
    key = {(int(round((x - X0) / LAT)) * G + int(round((y - X0) / LAT))): i for i, (x, y) in enumerate(nd[:, :2])}
    p = [[key[int(u)] for u in qq] for qq in path_cells]
    plan = B9.Plan(ctx, 64)
    ok = bool(B9.check_path(plan, p, R, nf))
    return ok, float(np.mean([plan.z[qq].mean() for qq in p])), p


# ================================================================== 一条 3 架任务
def run3(xp, g, idx, R, args, out, log):
    t0 = pc()
    I = build_inst(xp, idx)
    t_build = pc() - t0
    T, NFT = I.T, 3 * I.T
    ctx = B9.Ctx(idx)
    fp = XC.fine_preds(I, R)
    # ---- 已知方案核实
    paths = known_paths(idx, R, ctx.nodes[64])
    ver, n_bad, n_mis = [], 0, 0
    for src, p, rec in paths:
        if len(p) != T:
            n_bad += 1
            continue
        bs_, bm_ = XC.path_feasible(I, p, fp)
        c = XC.path_cost(I, p)
        if bs_ or bm_:
            n_bad += 1
            log(f"    注意：{src} 的轨迹在本模型下不可行（静态 {bs_} 步、位移 {bm_} 次）")
            continue
        if np.isfinite(rec) and abs(c / NFT - rec) > 0.01:
            n_mis += 1
        ver.append((src, p, c))
    ver.sort(key=lambda t: t[2])
    U_in = ver[0][2] if ver else INF
    keep = [set() for _ in range(T)]
    for _, p, _ in ver[:8]:
        for k in range(T):
            keep[k] |= set(int(u) for u in p[k])
    # ---- 两种松弛
    tmp = out / "tmp" / f"{idx:04d}_{int(R)}"
    t0 = pc()
    Bd = XC.Bounds(I, R, bs=args.bs, sub=args.sub, ram_bytes=args.ram_gb * 1e9, tmpdir=tmp)
    t_bounds = pc() - t0
    row = dict(kind="exact3", group=g, scene=idx, R=R, T=T, n_known=len(paths), n_known_ok=len(ver), n_known_bad=n_bad,
               n_cost_mismatch=n_mis, U_in=U_in / NFT if np.isfinite(U_in) else float("nan"),
               U_src=ver[0][0] if ver else "", t_build=t_build, t_enum=getattr(Bd, "t_enum", 0.0),
               t_block=getattr(Bd, "t_block", 0.0), t_pair=getattr(Bd, "t_pair", 0.0))
    if not Bd.feasible:
        row.update(mode="infeasible3")
        Bd.close()
        shutil.rmtree(tmp, ignore_errors=True)
        return row, None
    margin = args.margin * NFT
    row.update(lb_static=Bd.lb_static / NFT, lb_block=Bd.lb_block / NFT, lb_pair=Bd.lb_pair / NFT, lb=Bd.lb / NFT)
    viol = sum(Bd.check_path_bounds(p, margin) for _, p, _ in ver)
    row["bound_viol"] = viol
    if np.isfinite(U_in):
        for wh in ("blk", "pair", "both"):
            S = Bd.survivors(U_in + margin, wh)
            sz = [len(s) for s in S]
            row[f"surv_{wh}_med"], row[f"surv_{wh}_max"] = float(np.median(sz)), int(max(sz))
    # ---- 子集对拍
    if args.subset_left[0] > 0 and ver:
        args.subset_left[0] -= 1
        t0 = pc()
        best_cells = [set(int(u) for u in ver[0][1][k]) for k in range(T)]
        sets = []
        for k in range(T):
            e = np.nonzero(I.ex)[0]
            o = e[np.argsort(Bd.LBcell[k, e], kind="stable")][:160]
            sets.append(np.array(sorted(set(o.tolist()) | best_cells[k]), np.int64))
        r0 = XC.fine_dp(I, sets, fp, 3, store=XC.Store(args.ram_gb * 1e9 / 4, tmp / "s0"))
        r1 = XC.fine_dp(I, sets, fp, 3, r0["val"] + margin if r0 else INF, Bd.make_prune(),
                        store=XC.Store(args.ram_gb * 1e9 / 4, tmp / "s1")) if r0 else None
        ok = (r0 is not None and r1 is not None and abs(r0["val"] - r1["val"]) < 1e-2 and r0["val"] <= U_in + 1e-2)
        row.update(subset_ok=int(ok), subset_val=(r0["val"] / NFT if r0 else float("nan")), t_subset=pc() - t0)
        log(f"    子集对拍：不剪枝 {r0['val'] / NFT if r0 else float('nan'):.3f} m，剪枝 {r1['val'] / NFT if r1 else float('nan'):.3f} m，"
            f"{'相同' if ok else '不同！'}（{pc() - t0:.0f} s）")
    # ---- 精确递推
    t0 = pc()
    res = XC.solve3(Bd, U_in, keep, args.smax, margin, iters=args.iters,
                    store_factory=lambda: XC.Store(args.ram_gb * 1e9 / 2, tmp / "st"))
    row["t_dp"] = pc() - t0
    h = res["hist"]
    row.update(mode=res["mode"], iters=len(h), size_med=h[0]["size_med"] if h else float("nan"),
               size_max=max(x["size_max"] for x in h) if h else 0, n_trunc=h[-1]["n_trunc"] if h else 0,
               nnz_max=res.get("nnz_max", 0))
    path = None
    if "val" in res:
        path = res["path"]
        row["opt"] = res["val"] / NFT
        ok, alt, pctx = planner_check(ctx, R, path, 3)
        row.update(check_ok=int(ok), alt_check=alt)
        np.savez_compressed(out / "paths" / f"terrain_{idx:04d}_R{int(R)}_n3.npz", path_cells=np.asarray(path, np.int32),
                            path_ctx=np.asarray(pctx, np.int32), LBcell=np.where(np.isfinite(Bd.LBcell), Bd.LBcell / NFT, np.inf).astype(np.float32),
                            mode=np.array(res["mode"]))
    Bd.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return row, path


def run2(xp, idx, R):
    t0 = pc()
    I = build_inst(xp, idx)
    fp = XC.fine_preds(I, R)
    sets = [np.nonzero(I.ex)[0] for _ in range(I.T)]
    r = XC.fine_dp(I, sets, fp, 2, chunk=64)
    ref = fnum(D9.ref_e12(idx)[int(R)]["opt"])
    row = dict(kind="check2", group="test", scene=idx, R=R, T=I.T, ref=ref, t_dp=pc() - t0)
    if r is None:
        row.update(mode="infeasible2")
        return row
    row.update(mode="exact", opt=r["val"] / (2 * I.T))
    ok, alt, _ = planner_check(B9.Ctx(idx), R, r["path"], 2)
    row.update(check_ok=int(ok), alt_check=alt)
    return row


# ================================================================== 汇总
FIELDS = ["kind", "group", "scene", "R", "T", "mode", "opt", "ref", "U_in", "U_src", "lb", "lb_static", "lb_block", "lb_pair",
          "n_known", "n_known_ok", "n_known_bad", "n_cost_mismatch", "bound_viol", "subset_ok", "subset_val",
          "surv_blk_med", "surv_blk_max", "surv_pair_med", "surv_pair_max", "surv_both_med", "surv_both_max",
          "iters", "size_med", "size_max", "n_trunc", "nnz_max", "check_ok", "alt_check",
          "t_build", "t_enum", "t_block", "t_pair", "t_subset", "t_dp", "t_total"]


def summarize(X, log):
    log("【一、自检】")
    C2 = [r for r in X if r["kind"] == "check2"]
    same = [r for r in C2 if abs(fnum(r.get("opt")) - fnum(r.get("ref"))) < 1e-3]
    log(f"  ① 2 架精确（不剪不截）与 E12 相同 {len(same)}/{len(C2)}；路径校验通过 {sum(r.get('check_ok') == '1' for r in C2)}/{len(C2)}")
    X3 = [r for r in X if r["kind"] == "exact3"]
    if not X3:
        return
    nk = sum(ival(r.get("n_known")) for r in X3)
    nb = sum(ival(r.get("n_known_bad")) for r in X3)
    nm = sum(ival(r.get("n_cost_mismatch")) for r in X3)
    log(f"  ② 已知 3 架轨迹 {nk} 条：本模型下不可行 {nb} 条（应为 0），代价与记录不符 {nm} 条（应为 0）")
    bv = sum(ival(r.get("bound_viol")) for r in X3)
    log(f"  ③ 下界越界次数 {bv}（应为 0）")
    so = [r for r in X3 if r.get("subset_ok") not in ("", None)]
    log(f"  ④ 子集对拍 相同 {sum(r['subset_ok'] == '1' for r in so)}/{len(so)}")
    er = [r for r in X3 if r["mode"] == "error"]
    ex = [r for r in X3 if r["mode"] == "exact"]
    above = [r for r in ex if fnum(r["opt"]) > fnum(r["U_in"]) + 1e-3]
    log(f"  ⑤ 精确结果高于已核实上界的 {len(above)} 个、剪枝后连已知方案都找不到的 {len(er)} 个（都应为 0）；"
        f"最优轨迹经规划器校验通过 {sum(r.get('check_ok') == '1' for r in X3 if r.get('opt') not in ('', None))}/"
        f"{sum(r.get('opt') not in ('', None) for r in X3)}")
    log("【二、能不能精确算】幸存 = 每步下界不超过上界的格子数（共约 1024）")
    for R in (72.0, 144.0):
        S = [r for r in X3 if float(r["R"]) == R]
        if not S:
            continue
        md = {m: sum(r["mode"] == m for r in S) for m in sorted({r["mode"] for r in S})}
        log(f"  R={R:g}：{len(S)} 个任务，" + "，".join(f"{k} {v}" for k, v in md.items()))
        for wh, nm_ in (("blk", "只用分块下界"), ("pair", "只用两两下界"), ("both", "两个都用")):
            a = [fnum(r.get(f"surv_{wh}_med")) for r in S]
            b = [fnum(r.get(f"surv_{wh}_max")) for r in S]
            log(f"    {nm_}：每步幸存 中位数的中位 {q(a, 50):.0f}，最多的中位 {q(b, 50):.0f}、最大 {np.nanmax(b) if any(np.isfinite(b)) else float('nan'):.0f}")
        tt = [fnum(r["t_total"]) for r in S]
        log(f"    用时 中位 {q(tt, 50):.0f} s、最长 {np.nanmax(tt):.0f} s；其中枚举 {q([fnum(r['t_enum']) for r in S], 50):.0f}、"
            f"分块 {q([fnum(r['t_block']) for r in S], 50):.0f}、两两 {q([fnum(r['t_pair']) for r in S], 50):.0f}、"
            f"递推 {q([fnum(r['t_dp']) for r in S], 50):.0f} s（中位）")
    log("【三、下界有多紧】（上界 - 下界），平均海拔口径，m")
    for key, nm_ in (("lb_static", "逐步静态"), ("lb_block", "分块"), ("lb_pair", "两两"), ("lb", "取大")):
        d = [fnum(r["U_in"]) - fnum(r.get(key)) for r in X3]
        log(f"  {nm_}：中位 {q(d, 50):.2f}，90 分位 {q(d, 90):.2f}，最大 {np.nanmax(d) if any(np.isfinite(d)) else float('nan'):.2f}")
    if ex:
        log("【四、3 架精确最优比已知最好低多少】差 = 精确 - 已知最好（含 E27、E38、E39、E40 全部来源，读汇总时的最新文件）")
        d = []
        for r in ex:
            kv = known_values(int(r["scene"]), float(r["R"]))
            b = min(kv.values()) if kv else float("nan")
            d.append(fnum(r["opt"]) - b)
        d = np.array(d)
        log(f"  精确 {len(ex)} 个任务：均值 {np.nanmean(d):+.2f} m，中位 {np.nanmedian(d):+.2f} m，最低 {np.nanmin(d):+.2f} m；"
            f"低 1 m 以上 {(d < -1).sum()} 个，与已知最好相同 {(np.abs(d) < 0.01).sum()} 个；高于已知最好 {(d > 0.01).sum()} 个（应为 0）")
        log("【五、各方法离 3 架精确最优多远】只在精确的任务上；差 = 方法 - 精确，m")
        for src in ("E39:fin_s0", "E39:fin_s1", "E39:fin_s2", "E39:abl_nonet", "E39:abl_noref", "E27:fin_s0", "E40:trunc"):
            dd = []
            for r in ex:
                kv = known_values(int(r["scene"]), float(r["R"]))
                if src in kv:
                    dd.append(kv[src] - fnum(r["opt"]))
            if dd:
                dd = np.array(dd)
                log(f"  {src:14s}：{len(dd)} 个，中位 {np.median(dd):.2f}，90 分位 {np.percentile(dd, 90):.2f}，最大 {dd.max():.2f}，"
                    f"与精确相同 {(dd < 0.01).sum()} 个")
    bd = [r for r in X3 if r["mode"] == "bounded"]
    if bd:
        w = [fnum(r["opt"]) - fnum(r["lb"]) for r in bd]
        log(f"【六、有界的任务】{len(bd)} 个：最优被夹在 [下界, 找到的方案] 里，区间宽 中位 {q(w, 50):.2f} m、最大 {np.nanmax(w):.2f} m")


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--smax", type=int, default=448)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--sub", type=int, default=16)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--margin", type=float, default=0.01, help="剪枝留的余量，m（平均到每架每步）")
    ap.add_argument("--ram-gb", type=float, default=6.0)
    ap.add_argument("--subset-n", type=int, default=2)
    ap.add_argument("--check-n", type=int, default=6)
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out = RES / ("59_b1b_exact3_quick" if args.quick else "59_b1b_exact3")
    (out / "paths").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xp = XC.TorchXP(torch, dev)
    L = [f"E41（B1b）3 架精确最优：上界 + 两种松弛下界剪枝  {time.strftime('%Y-%m-%d %H:%M:%S')}  设备 {dev}"
         + (f"（{torch.cuda.get_device_name(0)}）" if dev.type == "cuda" else "（没有显卡，会很慢）")
         + f"；smax {args.smax}，分块 {args.bs}x{args.bs}"]

    def log(s):
        print(s, flush=True)
        L.append(s)

    path = out / "missions.csv"
    have = []
    if path.exists() and not args.force:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            have = list(csv.DictReader(fh))
    elif path.exists():
        path.unlink()

    if not args.summary_only:
        enf = {(int(r["scene"]), float(r["R"])): int(r.get("exact_nf", 0)) for r in rows27()}
        groups = {i: g for g, i, _ in F.scene_list(["hard", "test"], False)}
        miss3 = sorted({(groups.get(k[0], "?"), k[0], k[1]) for k, v in enf.items() if v >= 3 and k[0] in groups},
                       key=lambda t: (t[0] != "test", t[1], t[2]))
        miss2 = sorted({("test", k[0], k[1]) for k, v in enf.items() if v == 2 and groups.get(k[0]) == "test"})[:args.check_n]
        if args.only:
            want = {(int(a), float(b)) for a, b in (x.split(":") for x in args.only.split(",") if x.strip())}
            miss3 = [m for m in miss3 if (m[1], m[2]) in want]
            miss2 = []
        if args.quick:
            miss3 = [m for m in miss3 if m[0] == "hard"][:2]
            miss2 = miss2[:2]
        done = {(r["kind"], int(r["scene"]), float(r["R"])) for r in have}
        jobs = [("check2", g, i, R) for g, i, R in miss2] + [("exact3", g, i, R) for g, i, R in miss3]
        jobs = [j for j in jobs if (j[0], j[2], j[3]) not in done]
        log(f"要算：2 架自检 {sum(j[0] == 'check2' for j in jobs)} 个，3 架 {sum(j[0] == 'exact3' for j in jobs)} 个")
        args.subset_left = [args.subset_n - sum(r.get("subset_ok") not in ("", None) for r in have)]
        t_all = pc()

        def write(row):
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8-sig") as fh:
                wr = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    wr.writeheader()
                wr.writerow(row)
            have.append({k: ("" if row.get(k) is None else str(row.get(k, ""))) for k in FIELDS})

        for n, (kind, g, idx, R) in enumerate(jobs):
            t0 = pc()
            try:
                if kind == "check2":
                    row = run2(xp, idx, R)
                    row["t_total"] = pc() - t0
                    write(row)
                    log(f"  2 架自检 terrain_{idx:04d} R={R:g}：{fnum(row.get('opt')):.2f} m（E12 {fnum(row['ref']):.2f} m）"
                        f"{'，相同' if abs(fnum(row.get('opt')) - fnum(row['ref'])) < 1e-3 else '，不同！'}；校验 {row.get('check_ok', '-')}；{row['t_total']:.0f} s")
                else:
                    log(f"  3 架 {g} terrain_{idx:04d} R={R:g} 开始")
                    row, _ = run3(xp, g, idx, R, args, out, log)
                    row["t_total"] = pc() - t0
                    write(row)
                    log(f"    {row['mode']}：上界 {fnum(row.get('U_in')):.2f}（{row.get('U_src', '')}），下界 {fnum(row.get('lb')):.2f}"
                        f"（静态 {fnum(row.get('lb_static')):.2f} / 分块 {fnum(row.get('lb_block')):.2f} / 两两 {fnum(row.get('lb_pair')):.2f}）；"
                        f"每步幸存 中位 {fnum(row.get('surv_both_med')):.0f}、最多 {fnum(row.get('surv_both_max')):.0f}；"
                        f"结果 {fnum(row.get('opt')):.2f} m；校验 {row.get('check_ok', '-')}；已知轨迹 {row.get('n_known_ok')}/{row.get('n_known')} 条可行，"
                        f"界违反 {row.get('bound_viol', '-')}；用时 {row['t_total']:.0f} s（建图 {row['t_build']:.0f}，枚举 {fnum(row.get('t_enum')):.0f}，"
                        f"分块 {fnum(row.get('t_block')):.0f}，两两 {fnum(row.get('t_pair')):.0f}，递推 {fnum(row.get('t_dp')):.0f}）")
            except Exception:
                log(f"  {kind} terrain_{idx:04d} R={R:g} 出错：\n{traceback.format_exc()}")
                shutil.rmtree(out / "tmp", ignore_errors=True)
            xp.free()
            el = (pc() - t_all) / 60
            print(f"  进度 {n + 1}/{len(jobs)}，已用 {el:.1f} 分钟，按目前速度还要约 {el / (n + 1) * (len(jobs) - n - 1):.0f} 分钟", flush=True)
        log(f"本次计算用时 {(pc() - t_all) / 60:.1f} 分钟")
    all_known_values(reload=True)
    summarize(have, log)
    log(f"结果在 {out}")
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
