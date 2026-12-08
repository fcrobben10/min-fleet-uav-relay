r"""E48：3 架规划器改进试验（不重训）。新文件，不改旧文件；只往 results\65_e48_planner3\ 写。

背景（7.1 末尾的分析）：新网络 v3rank3t 停在网络级排出的 3 架方案已经接近最优，长尾全部来自退回全点阵级的任务，
而新网络退回得反而更多。推测是网络高分区又宽又平，3 架第一、二档候选挤在同一片低处，缺中继位，拼不成链。
这里只改规划器、不重训，看网络级排出的比例能不能上去、长尾能不能跟着下来。

规划器 = E45 的规划器（v5 次序 + E39 两处 3 架修正），网络 = <tag> 三个种子（读 E45 的网络分数缓存）。
变体（都只在 3 架时生效，1、2 架的规划一个字不变）：
  cur    同 E45。自检：应与 results\61_eval3_<tag>\runs.csv 逐个相同（架数、海拔、档位）。默认只跑种子 0。
  tier   3 架网络级在 1、2 倍之外再加 4 倍、8 倍两档；每步候选超过 --cap 个（默认 200）就按比例缩预算，
         缩到不比上一档大就跳过这一档。不设上限时 8 倍档每步 300 多个，3 架 DP 按候选数三次方变慢，CPU 吃不消。
  role   候选按角色分名额，总数不变：窗口道路内一半（覆盖位，同现在），窗口道路外一半再对半分成
         连得到基站的（基站视域内且在链路距离内）和连不到基站的（中间中继位）；某类不够就由另一类补。
  merge  退回全点阵级时，把网络级第一档的 3 架候选并进初始轨迹的邻域；每步总数不超过 --cap，超出时按网络分数取。
  all    三处合用。
共用的 plan3 也给 E47（诊断）和 E49（补标签）用。

运行（PowerShell，整行粘贴）
  冒烟（3 个任务，种子 0，五种变体，约 3~5 分钟）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e48_planner3.py --quick --workers 4
  正式（47 个任务；cur 种子 0，其余四种三个种子，共 611 次规划）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e48_planner3.py --workers 6
其他：--tag v3rank3t；--vars "cur,tier,role,merge,all"；--seeds "0,1,2"；--cur-seeds "0"；--cap 200；--summary-only；--force
可中断续跑。回传 results\65_e48_planner3\summary.txt（冒烟是 65_e48_planner3_quick）。
"""
import argparse
import csv
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e9h_refine as H9
import e14_repair as R14
import e15_final_eval as F
import e20_eval_v3 as E20
import e21_v4 as E21
import e27_final_eval as E27
import e39_three_fix_rerun as E39          # 导入即打上两处修正；这里显式调用原始候选函数和修好的精修，不靠补丁里的判断
import e45_eval3 as E45
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CAND0 = E39._cand0                         # 原始 G9.cand_sets
REFINE = E39.refine_fixed                  # 修好的精修
MULT = E20.MULT
OPT = dict(E39.OPT)                        # B=12, park=12, w=1, theta=0.45, fb_r=2, ref_r=2, ref_iter=3, back=3, cap2=1200, cap3=200
CAP = 200
VARS = {"cur": dict(mult3=(1, 2), role3=False, cap3=0, merge3=False),
        "tier": dict(mult3=(1, 2, 4, 8), role3=False, cap3=CAP, merge3=False),
        "role": dict(mult3=(1, 2), role3=True, cap3=0, merge3=False),
        "merge": dict(mult3=(1, 2), role3=False, cap3=0, merge3=True),
        "all": dict(mult3=(1, 2, 4, 8), role3=True, cap3=CAP, merge3=True)}
NAME = {"cur": "现规划器(E45)", "tier": "加 4、8 倍档", "role": "按角色分名额", "merge": "退回时并入网络候选", "all": "三处合用"}
pc = time.perf_counter
NAN = float("nan")
fnum = E45.fnum


# ================================================================== 3 架候选
def bs_mask(ctx, plan):
    """连得到基站的位置（规划前不现算视距，用基站视域图代替，同停靠点的取法），且在链路距离内。"""
    vis = B9.block_scores([ctx.sc.base_vis], ctx.nodes[plan.lat], plan.lat)[0] >= 0.5
    return vis & (np.linalg.norm(plan.P - ctx.base[None], axis=1) <= B9.R_LINK)


def make_top(Vn, near, z, role, bsm):
    """role=False 时与 plan_v5 里 2、3 架的 top 逐行相同。"""
    def top(k, b):
        ci = np.nonzero(near[k])[0]
        co = np.nonzero(~near[k])[0]
        a = ci[np.lexsort((z[ci], -Vn[k][ci]))[:b - b // 2]]
        if not role:
            return np.union1d(a, co[np.lexsort((z[co], -Vn[k][co]))[:b // 2]])
        nout = b // 2
        cb, cm = co[bsm[co]], co[~bsm[co]]
        ob = cb[np.lexsort((z[cb], -Vn[k][cb]))]
        om = cm[np.lexsort((z[cm], -Vn[k][cm]))]
        qb = min(len(ob), (nout + 1) // 2)
        qm = min(len(om), nout - qb)
        qb = min(len(ob), nout - qm)
        return np.union1d(a, np.concatenate([ob[:qb], om[:qm]]).astype(int))
    return top


def cand3(ctx, plan, top, b, P, w, cap):
    """返回 (候选, 实际用的预算, 每步最多几个)。cap>0 时每步超过 cap 就把预算按 0.85 缩。"""
    while True:
        Cs = CAND0(ctx, plan, top, b, P, w, None)
        mx = max(len(c) for c in Cs)
        if not cap or mx <= cap or b <= 8:
            return Cs, b, mx
        b = max(8, int(b * 0.85))


# ================================================================== 规划器（plan_v5 + E39 两处修正 + 本试验的 3 架选项）
def plan3(ctx, R, sc, regs, opt, fl, mk, var):
    plan = mk(ctx)
    gi, gj, grid = H9.grid_of(ctx, 64)
    T = len(ctx.W)
    B, P, w = opt["B"], opt["park"], opt["w"]
    z = plan.z
    r1, r2, near = regs
    t_dp, got, Cs_ok, lvl, rep, cert = 0.0, None, None, "", 0, 0
    info = dict(n3max=0, b3=0, nmerge=0)
    first3 = None
    for nf in V.NFS:
        last = None
        # ---- 网络级
        if fl["net"]:
            Vn = sc["V"][nf]
            if nf < 3:
                def top(k, b, Vn=Vn, nf=nf):
                    if nf == 1:
                        return np.lexsort((z, -Vn[k]))[:b]
                    ci = np.nonzero(near[k])[0]
                    co = np.nonzero(~near[k])[0]
                    return np.union1d(ci[np.lexsort((z[ci], -Vn[k][ci]))[:b - b // 2]],
                                      co[np.lexsort((z[co], -Vn[k][co]))[:b // 2]])

                reg = r1 if nf == 1 else r2
                for m in (MULT[nf] if fl["exp"] else (1,)):
                    Cs = CAND0(ctx, plan, top, m * B, P, w, reg)
                    t0 = pc()
                    val, path = B9.dp_fleet(plan, Cs, R, nf)
                    t_dp += pc() - t0
                    last = Cs
                    if np.isfinite(val):
                        got, Cs_ok, lvl = (nf, val, path), Cs, f"{nf}x{m}"
                        break
            else:
                top3 = make_top(Vn, near, z, var["role3"], bs_mask(ctx, plan) if var["role3"] else None)
                prev = 0
                for m in (var["mult3"] if fl["exp"] else (1,)):
                    Cs, b, mx = cand3(ctx, plan, top3, 2 * m * B, P, w, var["cap3"])   # E39：3 架预算加倍、停靠 P 个
                    if b <= prev:
                        continue
                    prev = b
                    if first3 is None:
                        first3 = Cs
                    info["n3max"], info["b3"] = max(info["n3max"], mx), b
                    t0 = pc()
                    val, path = B9.dp_fleet(plan, Cs, R, nf)
                    t_dp += pc() - t0
                    last = Cs
                    if np.isfinite(val):
                        got, Cs_ok, lvl = (nf, val, path), Cs, f"{nf}x{m}"
                        break
            if got is None and fl["exp"] and last is not None:
                t0 = pc()
                val, path, Cs2, _ = R14.dp_fleet_rep(plan, last, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
                t_dp += pc() - t0
                if np.isfinite(val):
                    got, Cs_ok, lvl, rep = (nf, val, path), Cs2, f"{nf}rep", 1
        if got:
            break
        # ---- 全点阵级
        if fl["full"]:
            t0, c0 = pc(), plan.t_los + plan.t_cov
            Qt = E21.seq_guided(ctx, plan, R, nf, None, 0.0)
            skip = False
            if nf == 1 and opt.get("cert", True):
                ok = [bool(F.feas_configs(plan, k, np.asarray(Qt[k], int)[None, :])[0][0]) for k in range(T)]
                skip = not all(ok)
                cert = int(skip)
            t_dp += (pc() - t0) - (plan.t_los + plan.t_cov - c0)
            if skip:
                continue
            r = opt["fb_r"] if nf < 3 else max(1, opt["fb_r"] - 1)
            seed = [H9.neigh(Qt[k], gi, gj, grid, r) for k in range(T)]
            mg = nf == 3 and var["merge3"] and first3 is not None
            V3 = sc["V"][3] if mg else None
            Cs = []
            for k in range(T):
                c = np.unique(np.concatenate(seed[max(0, k - 1):min(T, k + 2)]))
                if nf <= 2 and last is not None:
                    c = np.union1d(c, last[k])
                if mg:
                    add = np.setdiff1d(first3[k], c)
                    room = max(0, CAP_MERGE[0] - len(c))
                    if len(add) > room:
                        add = add[np.lexsort((z[add], -V3[k][add]))][:room]
                    info["nmerge"] += len(add)
                    c = np.union1d(c, add)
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
        got, td = REFINE(ctx, plan, 64, R, got, Cs_ok, w, opt["ref_r"], opt["ref_iter"], opt["cap2"])
        t_dp += td
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, nf0=nf0,
             lvl=lvl, rep=rep, full=int(lvl.startswith("F")), cert1=cert, **info)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
        return r, np.array(path, np.int32)
    r.update(nf=4, joint=np.nan, ok=1)
    return r, None


CAP_MERGE = [CAP]


# ================================================================== 一次规划
def job(task):
    idx, R, s, var, cache_dir, out, cap = task
    VARS["tier"]["cap3"] = VARS["all"]["cap3"] = cap
    CAP_MERGE[0] = cap
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(Path(cache_dir) / f"terrain_{idx:04d}.npz")
    sc = E27.scores(cache, s, R)
    regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], OPT["B"], OPT["theta"])
    t0 = pc()
    r, path = plan3(ctx, R, sc, regs, OPT, dict(E27.FL0), lambda c: B9.Plan(c, 64), VARS[var])
    t = pc() - t0
    if path is not None:
        d = Path(out) / "traj_runs"
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{idx:04d}__{var}_s{s}__{int(R)}.npz", path=np.asarray(path, np.int32))
    return dict(scene=idx, R=R, seed=s, var=var, nf=int(r.get("nf", 4)), joint=fnum(r.get("joint")), lvl=r.get("lvl", ""),
                ok=r.get("ok", ""), t=t, t_dp=r.get("t_dp", NAN), n3max=r.get("n3max", 0), b3=r.get("b3", 0),
                nmerge=r.get("nmerge", 0))


# ================================================================== 汇总
def read_csv(f):
    if not f.exists():
        return []
    with open(f, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def bestof(dd, ref):
    out = {}
    for k in ref:
        v = [d[k] for d in dd if k in d and np.isfinite(d[k])]
        out[k] = min(v) if v else NAN
    return out


def summarize(rows, ref, args, out, log):
    key = lambda r: (int(r["scene"]), float(r["R"]))
    new_v, new_l, new_t, new_n = {}, {}, {}, {}
    for r in rows:
        g = (r["var"], int(r["seed"]))
        new_v.setdefault(g, {})[key(r)] = fnum(r["joint"]) if int(r["nf"]) == 3 else NAN
        new_l.setdefault(g, {})[key(r)] = r["lvl"]
        new_t.setdefault(g, []).append(fnum(r["t"]))
        new_n.setdefault(r["var"], []).append(fnum(r["n3max"]))
    e45 = read_csv(RES / f"61_eval3_{args.tag}" / "runs.csv")
    b_v, b_l, b_t, b_raw = {}, {}, {}, {}
    for r in e45:
        s = int(r["seed"])
        b_v.setdefault(s, {})[key(r)] = fnum(r["joint"]) if int(r["nf"]) == 3 else NAN
        b_l.setdefault(s, {})[key(r)] = r["lvl"]
        b_t.setdefault(s, []).append(fnum(r["t"]))
        b_raw[(key(r), s)] = r
    nn_v, nn_l, nn_t = {}, {}, []
    for r in read_csv(E45.BASE):
        if r["method"] == "abl_nonet" and key(r) in ref:
            nn_v[key(r)] = fnum(r["joint"]) if int(r["nf"]) == 3 else NAN
            nn_l[key(r)] = r["lvl"]
            nn_t.append(fnum(r["t_total"]))
    log("【自检】cur 与 E45 同一种子逐个比（架数、海拔差 < 0.001 m、档位）")
    for s in sorted({int(r["seed"]) for r in rows if r["var"] == "cur"}):
        X = [r for r in rows if r["var"] == "cur" and int(r["seed"]) == s and (key(r), s) in b_raw]
        same = [r for r in X if int(r["nf"]) == int(b_raw[(key(r), s)]["nf"]) and r["lvl"] == b_raw[(key(r), s)]["lvl"]
                and ((not np.isfinite(fnum(r["joint"])) and not np.isfinite(fnum(b_raw[(key(r), s)]["joint"])))
                     or abs(fnum(r["joint"]) - fnum(b_raw[(key(r), s)]["joint"])) < 1e-3)]
        log(f"  种子 {s}：相同 {len(same)}/{len(X)}（应全部相同）" + ("" if len(same) == len(X) else "；不同的："
            + "，".join(f"{key(r)[0]}:{key(r)[1]:g}" for r in X if r not in same)[:300]))
    vars_ = [v for v in VARS if any(g[0] == v for g in new_v)]
    for grp, Rs in (("全部", (72.0, 144.0)), ("R=72", (72.0,)), ("R=144", (144.0,))):
        rr = {k: v for k, v in ref.items() if k[1] in Rs}
        if not rr:
            continue
        log(f"【{grp}，{len(rr)} 个任务】至少差 = 方案 - 参照上；停在网络级 = 3 架方案在网络级排出；耗时为多进程，只看相对")
        for s in sorted(b_v):
            log(E45.fmt(f"E45 现规划器 种子{s}", E45.stats(b_v[s], rr, b_l[s], b_t[s])))
        if len(b_v) > 1:
            log(E45.fmt("E45 三种子最好", E45.stats(bestof(list(b_v.values()), rr), rr)))
        if nn_v:
            log(E45.fmt("去掉网络级(E39)", E45.stats(nn_v, rr, nn_l, nn_t)))
        for v in vars_:
            ss = sorted(g[1] for g in new_v if g[0] == v)
            for s in ss:
                g = (v, s)
                line = E45.fmt(f"{NAME[v]} 种子{s}", E45.stats(new_v[g], rr, new_l[g], new_t[g]))
                if s in b_v:
                    d = np.array([new_v[g][k] - b_v[s][k] for k in rr if k in new_v[g] and k in b_v[s]
                                  and np.isfinite(new_v[g][k]) and np.isfinite(b_v[s][k])])
                    if len(d):
                        line += (f"；对 E45 同种子：更低 {(d < -0.01).sum()}、相同 {(np.abs(d) <= 0.01).sum()}、"
                                 f"更高 {(d > 0.01).sum()}，平均 {d.mean():+.2f} m")
                log(line)
            if len(ss) > 1:
                log(E45.fmt(f"{NAME[v]} 三种子最好", E45.stats(bestof([new_v[(v, s)] for s in ss], rr), rr)))
    log("【3 架网络级候选规模】每次规划里网络级 3 架候选每步最多几个（中位 / 最大）")
    for v in vars_:
        a = [x for x in new_n.get(v, []) if np.isfinite(x) and x > 0]
        if a:
            log(f"  {NAME[v]}：中位 {np.median(a):.0f}，最大 {max(a):.0f}")
    if len(b_v) > 1:
        eb = bestof(list(b_v.values()), ref)
        tail = sorted([k for k in ref if np.isfinite(eb.get(k, NAN)) and eb[k] - ref[k][1] >= 3.0], key=lambda k: -(eb[k] - ref[k][1]))
        if tail:
            log(f"【长尾任务】E45 三种子取最好仍差 3 m 以上的 {len(tail)} 个；各变体三种子取最好的至少差，m")
            for k in tail:
                parts = []
                for v in vars_:
                    ss = [s for (vv, s) in new_v if vv == v]
                    bo = bestof([new_v[(v, s)] for s in ss], {k: ref[k]})[k]
                    parts.append(f"{v} {bo - ref[k][1]:.2f}" if np.isfinite(bo) else f"{v} 排不出")
                log(f"  terrain_{k[0]:04d} R={k[1]:g}：E45 {eb[k] - ref[k][1]:.2f}；" + "，".join(parts))


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3rank3t")
    ap.add_argument("--vars", default="cur,tier,role,merge,all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cur-seeds", default="0")
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out = RES / ("65_e48_planner3_quick" if args.quick else "65_e48_planner3")
    out.mkdir(parents=True, exist_ok=True)
    L = [f"E48 3 架规划器改进试验（不重训，网络 {args.tag}）  {time.strftime('%Y-%m-%d %H:%M:%S')}；每步候选上限 {args.cap}"]

    def log(s):
        print(s, flush=True)
        L.append(s)

    ref = {}
    for r in read_csv(E45.REF):
        ref[(int(r["scene"]), float(r["R"]))] = (fnum(r["lo"]), fnum(r["hi"]), r.get("exact", ""))
    if args.quick:
        ref = dict(list(ref.items())[:3])
    cache_dir = RES / f"61_eval3_{args.tag}" / "cache"
    path = out / "runs.csv"
    fields = ["scene", "R", "seed", "var", "nf", "joint", "lvl", "ok", "t", "t_dp", "n3max", "b3", "nmerge"]
    if args.force and path.exists() and not args.summary_only:
        path.unlink()
    rows = read_csv(path)
    if not args.summary_only:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        cur_seeds = [int(s) for s in args.cur_seeds.split(",") if s.strip()]
        if args.quick:
            seeds = cur_seeds = [0]
        ok_s = []
        for s in sorted(set(seeds) | set(cur_seeds)):
            d = E20.read_npz(cache_dir / f"terrain_{next(iter(ref))[0]:04d}.npz") if ref else None
            if d is not None and f"v64_s{s}" in d:
                ok_s.append(s)
        log(f"任务 {len(ref)} 个；缓存 {cache_dir}；有网络分数的种子 {ok_s}")
        done = {(int(r["scene"]), float(r["R"]), int(r["seed"]), r["var"]) for r in rows}
        todo = []
        for v in [x.strip() for x in args.vars.split(",") if x.strip()]:
            if v not in VARS:
                raise SystemExit(f"不认识的变体 {v}")
            for s in (cur_seeds if v == "cur" else seeds):
                if s not in ok_s:
                    continue
                todo += [(k[0], k[1], s, v, str(cache_dir), str(out), args.cap) for k in ref if (k[0], k[1], s, v) not in done]
        log(f"要跑 {len(todo)} 次规划（{args.workers} 个进程）")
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
                    rows.append({k: str(row[k]) for k in fields})
                except Exception:
                    log(f"  一次规划出错：\n{traceback.format_exc()}")
                if (j + 1) % 10 == 0 or j + 1 == len(todo):
                    el = (pc() - t0) / 60
                    print(f"  {j + 1}/{len(todo)}，已用 {el:.1f} 分钟，按目前速度还要约 {el / (j + 1) * (len(todo) - j - 1):.0f} 分钟", flush=True)
        log(f"规划用时 {(pc() - t0) / 60:.1f} 分钟")
    rows = [r for r in rows if (int(r["scene"]), float(r["R"])) in ref]
    summarize(rows, ref, args, out, log)
    log(f"全部结束；结果在 {out}")
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
