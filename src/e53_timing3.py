r"""E53：3 架规划的干净计时 + 分段 + 显卡 3 架 DP。新文件，不改旧文件；只往 results\70_e53_timing3\ 写。
要和 gpu_fleet.py、e48_planner3.py 放在同一个 src 里。

为什么：E50 的耗时（中位 24~49 s）是 6 进程并行、视距在 CPU 上现算的数，不是论文的口径；而且不知道时间花在哪。
这里按 E30 的口径重新量：单进程、机器上不跑别的、视距和覆盖查 GPU 整表（E27.GPlan，同 E30 的 ours_gpu），
规划器 = E50 的 tm（v5 次序 + E39 两处修正 + 3 架加 4、8 倍档 + 退回时并入，每步上限 200），并且：
  ① 分段计时：建规划对象、先试 1 架、先试 2 架、3 架候选、3 架 DP（网络级各档）、3 架局部扩、3 架全点阵级、精修，
     另记其中查视距与覆盖的时间、每次 DP 调用的规模和耗时。
  ② 3 架 DP 搬到显卡（gpu_fleet.py）：n³ 的可行性和逐轴转移在显卡上算，float64、并列取法同 numpy，结果应与 CPU 逐位相同。
     变体：cpu（原样）、gpu3（3 架 DP 走显卡）、gpu23（2、3 架 DP 都走显卡，可选）。
自检（任何一项不过，显卡变体就不跑，CPU 计时照跑）：
  0. 随机小实例：显卡版 DP / 可行性 / 单步转移与原函数逐个比（numpy 后端和 torch 后端各一遍）。
  1. 真数据对拍：第一个网络的前 --check-n 个任务，每一次 3 架 DP、每一步局部扩转移都两边算、逐次比，规划按 CPU 结果走。
  2. CPU 版与 E50 同一排序、同一种子逐个比（架数、海拔、档位）：验证整表口径和复制的规划器与 E50 相同。
  3. 显卡版与 CPU 版逐个比（架数、海拔、档位、方案）：应全部相同，所以质量不变，只比时间。
网络（--nets，名字:种子）：默认 v3rank3u:0、v3rank2:0；--with-low 再加不用学习的低处优先（慢，约多 1 小时）。
在线合计（估）= 规划 + 角色区域 + （网络 + 基站视域 + GPU 整表）÷ 2。后三项一个场景算一次、两个 R 共用（同 E30），
取 E45 / E27 缓存里的记录值；规划和角色区域是这里现量的。

运行（PowerShell，整行粘贴；独占机器，别同时跑训练、评估）
  冒烟（3 个任务，只跑 v3rank3u，约 5~10 分钟）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e53_timing3.py --quick
  正式（47 个任务，v3rank3u、v3rank2 两个网络 × cpu、gpu3 两个变体，约 1~1.5 小时；加 --with-low 再多约 1 小时）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e53_timing3.py
其他：--with-low；--variants "cpu,gpu3,gpu23"；--nets "v3rank3u:0,v3rank2:0"；--check-n 10；--cap 200；--chunk 16777216（显存紧就减半）；
      --summary-only；--force。按 (任务, 网络, 变体) 续跑。回传 results\70_e53_timing3\summary.txt（冒烟是 70_e53_timing3_quick）。
"""
import argparse
import csv
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e9h_refine as H9
import e14_repair as R14
import e15_final_eval as F
import e20_eval_v3 as E20
import e21_v4 as E21
import e27_final_eval as E27
import e48_planner3 as P48
import gpu_fleet as GF
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
REF = RES / "60_e42_exact3_more" / "ref3.csv"
GDIR = RES / "45_e27_final" / "gpu"
TM = dict(mult3=(1, 2, 4, 8), role3=False, cap3=200, merge3=True)
NETS = {"v3rank3u": (RES / "61_eval3_v3rank3u" / "cache", RES / "67_e50_ctrl_v3rank3u", "new"),
        "v3rank3t": (RES / "61_eval3_v3rank3t" / "cache", RES / "67_e50_ctrl", "new"),
        "v3rank2": (RES / "45_e27_final" / "cache", RES / "67_e50_ctrl", "old"),
        "low": (None, RES / "67_e50_ctrl", "low")}
STAGES = ("mk", "nf1", "nf2", "c3", "d3", "r3", "nf3", "ref", "chk")
SNAME = {"mk": "建规划对象", "nf1": "先试 1 架", "nf2": "先试 2 架", "c3": "3 架候选", "d3": "3 架 DP（网络级各档）",
         "r3": "3 架局部扩", "f3": "3 架全点阵级", "ref": "精修", "chk": "核验", "oth": "其他"}
VNAME = {"cpu": "CPU", "gpu3": "显卡 3 架", "gpu23": "显卡 2、3 架"}
FIELDS = (["scene", "R", "net", "seed", "variant", "nf", "joint", "lvl", "ok", "t", "t_reg", "tf", "t_vis", "t_pre"]
          + [f"st_{s}" for s in STAGES] + ["los", "n3max", "n_dp3", "t_dp3", "n_adv3", "t_adv3", "n_dp2", "t_dp2", "path"])
CFIELDS = ["net", "variant", "scene", "R", "kind", "nf", "nmax", "T", "t"]
pc = time.perf_counter
NAN = float("nan")
fnum = P48.fnum
read_csv = P48.read_csv


# ================================================================== 规划器：P48.plan3（var = tm）逐行复制，只加分段计时
def plan3_timed(ctx, R, sc, regs, opt, fl, mk, var, ST):
    t00 = pc()
    plan = mk(ctx)
    ST["mk"] += pc() - t00
    gi, gj, grid = H9.grid_of(ctx, 64)
    T = len(ctx.W)
    B, P, w = opt["B"], opt["park"], opt["w"]
    z = plan.z
    r1, r2, near = regs
    t_dp, got, Cs_ok, lvl, rep, cert = 0.0, None, None, "", 0, 0
    info = dict(n3max=0, b3=0, nmerge=0)
    first3 = None
    for nf in V.NFS:
        tn0 = pc()
        try:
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
                    for m in (P48.MULT[nf] if fl["exp"] else (1,)):
                        Cs = P48.CAND0(ctx, plan, top, m * B, P, w, reg)
                        t0 = pc()
                        val, path = B9.dp_fleet(plan, Cs, R, nf)
                        t_dp += pc() - t0
                        last = Cs
                        if np.isfinite(val):
                            got, Cs_ok, lvl = (nf, val, path), Cs, f"{nf}x{m}"
                            break
                else:
                    tc = pc()
                    top3 = P48.make_top(Vn, near, z, var["role3"], P48.bs_mask(ctx, plan) if var["role3"] else None)
                    ST["c3"] += pc() - tc
                    prev = 0
                    for m in (var["mult3"] if fl["exp"] else (1,)):
                        tc = pc()
                        Cs, b, mx = P48.cand3(ctx, plan, top3, 2 * m * B, P, w, var["cap3"])
                        ST["c3"] += pc() - tc
                        if b <= prev:
                            continue
                        prev = b
                        if first3 is None:
                            first3 = Cs
                        info["n3max"], info["b3"] = max(info["n3max"], mx), b
                        t0 = pc()
                        val, path = B9.dp_fleet(plan, Cs, R, nf)
                        d = pc() - t0
                        t_dp += d
                        ST["d3"] += d
                        last = Cs
                        if np.isfinite(val):
                            got, Cs_ok, lvl = (nf, val, path), Cs, f"{nf}x{m}"
                            break
                if got is None and fl["exp"] and last is not None:
                    t0 = pc()
                    val, path, Cs2, _ = R14.dp_fleet_rep(plan, last, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
                    d = pc() - t0
                    t_dp += d
                    if nf == 3:
                        ST["r3"] += d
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
                        room = max(0, P48.CAP_MERGE[0] - len(c))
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
        finally:
            ST[f"nf{nf}"] += pc() - tn0
    nf0 = got[0] if got else 4
    if got and fl["ref"]:
        t0 = pc()
        got, td = P48.REFINE(ctx, plan, 64, R, got, Cs_ok, w, opt["ref_r"], opt["ref_iter"], opt["cap2"])
        ST["ref"] += pc() - t0
        t_dp += td
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, nf0=nf0,
             lvl=lvl, rep=rep, full=int(lvl.startswith("F")), cert1=cert, **info)
    if got:
        nf, val, path = got
        t0 = pc()
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
        ST["chk"] += pc() - t0
        return r, np.array(path, np.int32)
    r.update(nf=4, joint=np.nan, ok=1)
    return r, None


# ================================================================== 一次规划
class Runner:
    def __init__(self, args, xp, log):
        self.args, self.xp, self.log = args, xp, log
        self.pre, self.cache = {}, {}

    def get_pre(self, idx):
        if idx not in self.pre:
            self.pre[idx] = E27.load_pre(GDIR, idx)
        return self.pre[idx]

    def get_cache(self, net, idx):
        key = (net, idx)
        if key not in self.cache:
            self.cache[key] = E20.read_npz(NETS[net][0] / f"terrain_{idx:04d}.npz")
        return self.cache[key]

    def run(self, idx, R, net, s, variant, mode=None):
        """mode 不给时按变体（cpu / gpu）；check 时两边都算。返回 (行, 这次的 DP 调用列表)。"""
        a = self.args
        ctx = B9.Ctx(idx)
        pre = self.get_pre(idx)
        if net == "low":
            p0 = B9.Plan(ctx, 64)
            Lz = np.tile(-p0.z, (len(ctx.W), 1))
            sc, regs, t_reg, tf = {"V": {nf: Lz for nf in V.NFS}}, (None, None, p0.near), 0.0, 0.0
        else:
            cache = self.get_cache(net, idx)
            sc = E27.scores(cache, s, R)
            t0 = pc()
            regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], P48.OPT["B"], P48.OPT["theta"])
            t_reg = pc() - t0
            tf = float(cache[f"tf_s{s}"]) if f"tf_s{s}" in cache else NAN
        if mode is None:
            mode = "cpu" if variant == "cpu" else "gpu"
        nfg = (3,) if variant in ("cpu", "gpu3") else (2, 3)
        GF.install(B9, R14, mode, nfg if mode != "cpu" else (), self.xp, a.chunk)
        P48.CAP_MERGE[0] = a.cap
        GF.CALLS.clear()
        ST = {k: 0.0 for k in STAGES}
        t0 = pc()
        r, path = plan3_timed(ctx, R, sc, regs, P48.OPT, dict(E27.FL0), lambda c: E27.GPlan(c, 64, pre), dict(TM, cap3=a.cap), ST)
        t = pc() - t0
        GF.install(B9, R14, "cpu", (), self.xp, a.chunk)
        calls = list(GF.CALLS)
        sel = lambda kind, nf: [c for c in calls if c[0] == kind and c[1] == nf]
        row = dict(scene=idx, R=R, net=net, seed=s, variant=variant, nf=int(r.get("nf", 4)), joint=fnum(r.get("joint")),
                   lvl=r.get("lvl", ""), ok=r.get("ok", ""), t=t, t_reg=t_reg, tf=tf, t_vis=float(pre["t_vis"]),
                   t_pre=float(pre["t_pre"]), los=float(r.get("t_los", 0) + r.get("t_cov", 0)), n3max=r.get("n3max", 0),
                   n_dp3=len(sel("dp", 3)), t_dp3=sum(c[4] for c in sel("dp", 3)), n_adv3=len(sel("adv", 3)),
                   t_adv3=sum(c[4] for c in sel("adv", 3)), n_dp2=len(sel("dp", 2)), t_dp2=sum(c[4] for c in sel("dp", 2)),
                   path=hashlib.md5(np.ascontiguousarray(path, np.int32).tobytes()).hexdigest()[:12] if path is not None else "")
        for s_ in STAGES:
            row[f"st_{s_}"] = ST[s_]
        return row, calls


def append(path, fields, rows):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            wr.writeheader()
        for r in rows:
            wr.writerow(r)


# ================================================================== 汇总
def q(a, p):
    a = [x for x in a if np.isfinite(x)]
    return float(np.percentile(a, p)) if a else NAN


def summarize(X, Cl, chk, nets, variants, log):
    key = lambda r: (int(r["scene"]), float(r["R"]))
    log("【自检】")
    for line in chk.get("lines", []):
        log("  " + line)
    for net, s in nets:
        edir, rank = NETS[net][1], NETS[net][2]
        e50 = {key(r): r for r in read_csv(edir / "runs.csv") if r["rank"] == rank and int(r["seed"]) == s}
        C = [r for r in X if r["net"] == net and int(r["seed"]) == s and r["variant"] == "cpu"]
        same = [r for r in C if key(r) in e50 and int(r["nf"]) == int(e50[key(r)]["nf"]) and r["lvl"] == e50[key(r)]["lvl"]
                and ((not np.isfinite(fnum(r["joint"])) and not np.isfinite(fnum(e50[key(r)]["joint"])))
                     or abs(fnum(r["joint"]) - fnum(e50[key(r)]["joint"])) < 1e-6)]
        nb = sum(1 for r in C if key(r) in e50)
        log(f"  2 CPU 版与 E50 逐个比（{net} 种子 {s}：架数、海拔、档位）：相同 {len(same)}/{nb}（应全部相同）"
            + ("" if len(same) == nb else "；不同的：" + "，".join(f"{key(r)[0]}:{key(r)[1]:g}" for r in C if key(r) in e50 and r not in same)[:300]))
        cpu = {key(r): r for r in C}
        for v in variants:
            if v == "cpu":
                continue
            G = [r for r in X if r["net"] == net and int(r["seed"]) == s and r["variant"] == v and key(r) in cpu]
            sm = [r for r in G if int(r["nf"]) == int(cpu[key(r)]["nf"]) and r["lvl"] == cpu[key(r)]["lvl"] and r["path"] == cpu[key(r)]["path"]
                  and ((not np.isfinite(fnum(r["joint"])) and not np.isfinite(fnum(cpu[key(r)]["joint"])))
                       or abs(fnum(r["joint"]) - fnum(cpu[key(r)]["joint"])) < 1e-9)]
            log(f"  3 {VNAME[v]}版与 CPU 版逐个比（{net}：架数、海拔、档位、方案）：相同 {len(sm)}/{len(G)}（应全部相同）"
                + ("" if len(sm) == len(G) else "；不同的：" + "，".join(f"{key(r)[0]}:{key(r)[1]:g}" for r in G if r not in sm)[:300]))
    log("【规划耗时】单进程、视距查 GPU 整表，秒；在线合计（估）= 规划 + 角色区域 + （网络 + 基站视域 + GPU 整表）÷ 2")
    for net, s in nets:
        for v in variants:
            S = [r for r in X if r["net"] == net and int(r["seed"]) == s and r["variant"] == v]
            if not S:
                continue
            t = [fnum(r["t"]) for r in S]
            onl = [fnum(r["t"]) + fnum(r["t_reg"]) + ((fnum(r["tf"]) if np.isfinite(fnum(r["tf"])) else 0.0)
                                                    + fnum(r["t_vis"]) + fnum(r["t_pre"])) / 2 for r in S]
            n3 = sum(1 for r in S if int(r["nf"]) == 3)
            log(f"  {net:9s} {VNAME[v]:7s}：{len(S)} 个任务（3 架排出 {n3}）；规划 中位 {q(t, 50):.2f}、平均 {np.mean(t):.2f}、"
                f"90 分位 {q(t, 90):.2f}、最大 {max(t):.2f}；在线合计 中位 {q(onl, 50):.2f}、90 分位 {q(onl, 90):.2f}；"
                f"其中网络 中位 {q([fnum(r['tf']) for r in S], 50):.2f}、整表 {q([fnum(r['t_pre']) for r in S], 50):.2f}、"
                f"基站视域 {q([fnum(r['t_vis']) for r in S], 50):.2f}、角色区域 {q([fnum(r['t_reg']) for r in S], 50):.2f}")
    log("【分段】平均秒数（占规划耗时的比例）；3 架全点阵级 = 3 架合计 − 候选 − 网络级 DP − 局部扩；其他 = 规划耗时 − 各段之和")
    for net, s in nets:
        for v in variants:
            S = [r for r in X if r["net"] == net and int(r["seed"]) == s and r["variant"] == v]
            if not S:
                continue
            tot = sum(fnum(r["t"]) for r in S)
            parts = {}
            for k in ("mk", "nf1", "nf2", "c3", "d3", "r3", "ref", "chk"):
                parts[k] = sum(fnum(r[f"st_{k}"]) for r in S)
            parts["f3"] = sum(fnum(r["st_nf3"]) - fnum(r["st_c3"]) - fnum(r["st_d3"]) - fnum(r["st_r3"]) for r in S)
            parts["oth"] = tot - sum(parts.values())
            los = sum(fnum(r["los"]) for r in S)
            order = ("mk", "nf1", "nf2", "c3", "d3", "r3", "f3", "ref", "chk", "oth")
            log(f"  {net:9s} {VNAME[v]:7s}：" + "，".join(f"{SNAME[k]} {parts[k] / len(S):.2f}（{100 * parts[k] / max(tot, 1e-9):.0f}%）" for k in order)
                + f"；其中查视距与覆盖 {los / len(S):.2f}（{100 * los / max(tot, 1e-9):.0f}%）")
            d3n = sum(int(r["n_dp3"]) for r in S)
            log(f"    3 架 DP 调用 平均每次规划 {d3n / len(S):.1f} 次、合计 {sum(fnum(r['t_dp3']) for r in S) / len(S):.2f} s；"
                f"局部扩单步 {sum(int(r['n_adv3']) for r in S) / len(S):.1f} 次、{sum(fnum(r['t_adv3']) for r in S) / len(S):.2f} s；"
                f"2 架 DP {sum(int(r['n_dp2']) for r in S) / len(S):.1f} 次、{sum(fnum(r['t_dp2']) for r in S) / len(S):.2f} s")
    log("【按排出的档位】规划耗时中位，括号里是个数")
    lv_order = ("3x1", "3x2", "3x4", "3x8", "3rep", "F3", "F3rep")
    for net, s in nets:
        for v in variants:
            S = [r for r in X if r["net"] == net and int(r["seed"]) == s and r["variant"] == v and int(r["nf"]) == 3]
            if S:
                log(f"  {net:9s} {VNAME[v]:7s}：" + "，".join(f"{lv} {q([fnum(r['t']) for r in S if r['lvl'] == lv], 50):.1f}（{sum(1 for r in S if r['lvl'] == lv)}）"
                                                         for lv in lv_order if any(r["lvl"] == lv for r in S)))
    log("【3 架 DP 单次耗时】按每步候选最多个数分档，秒（中位）；含这一次的可行性（显卡版里节点对视距仍在 CPU 上查表）")
    D = [c for c in Cl if c["kind"] == "dp" and int(c["nf"]) == 3]
    for lo, hi in ((0, 100), (100, 150), (150, 201), (201, 10 ** 6)):
        parts = []
        for v in variants:
            tt = [fnum(c["t"]) for c in D if c["variant"] == v and lo < int(c["nmax"]) <= hi]
            if tt:
                parts.append(f"{VNAME[v]} {q(tt, 50):.3f}（{len(tt)} 次）")
        if parts:
            log(f"  每步最多 {lo + 1}~{hi - 1 if hi == 201 else hi} 个：" if hi < 10 ** 6 else f"  每步最多 {lo + 1} 个以上：")
            L_ = "    " + "，".join(parts)
            log(L_)
    gv = [v for v in variants if v != "cpu"]
    if gv:
        net, s = nets[0]
        S = [r for r in X if r["net"] == net and int(r["seed"]) == s and r["variant"] == gv[0]]
        if S:
            t = [fnum(r["t"]) for r in S]
            pre3 = [fnum(r["st_nf1"]) + fnum(r["st_nf2"]) for r in S]
            n3 = [fnum(r["st_nf3"]) for r in S]
            rf = [fnum(r["st_ref"]) for r in S]
            log(f"【离一两秒还差什么】{net} {VNAME[gv[0]]}：规划耗时中位 {q(t, 50):.2f} s；其中 先试 1、2 架 中位 {q(pre3, 50):.2f} s，"
                f"3 架 中位 {q(n3, 50):.2f} s，精修 中位 {q(rf, 50):.2f} s")


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nets", default="v3rank3u:0,v3rank2:0")
    ap.add_argument("--with-low", action="store_true")
    ap.add_argument("--variants", default="cpu,gpu3")
    ap.add_argument("--check-n", type=int, default=10)
    ap.add_argument("--selftest-n", type=int, default=120)
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=1 << 24, help="显卡上一次取前驱的元素个数上限（显存紧就减半）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="torch", help="torch（正式）；numpy 只用于本地测试")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out = RES / ("70_e53_timing3_quick" if args.quick else "70_e53_timing3")
    out.mkdir(parents=True, exist_ok=True)
    L = [f"E53 3 架规划干净计时 + 分段 + 显卡 3 架 DP  {time.strftime('%Y-%m-%d %H:%M:%S')}；单进程，视距查 GPU 整表（同 E30），"
         f"规划器 tm（加档 + 并入，每步上限 {args.cap}）"]

    def log(s):
        print(s, flush=True)
        L.append(s)

    nets = []
    for part in [x.strip() for x in args.nets.split(",") if x.strip()]:
        nm, sd = (part.split(":") + ["0"])[:2]
        if nm not in NETS:
            raise SystemExit(f"不认识的网络 {nm}（可选 {', '.join(NETS)}）")
        nets.append((nm, int(sd)))
    if args.with_low:
        nets.append(("low", 0))
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if any(v not in VNAME for v in variants):
        raise SystemExit(f"不认识的变体（可选 {', '.join(VNAME)}）")
    if "cpu" not in variants:
        variants = ["cpu"] + variants
    tasks = [(int(r["scene"]), float(r["R"])) for r in read_csv(REF)]
    if args.quick:
        tasks, nets = tasks[:3], nets[:1]
        args.check_n, args.selftest_n = min(args.check_n, 2), min(args.selftest_n, 30)
    path, cpath, jpath = out / "runs.csv", out / "calls.csv", out / "check.json"
    if args.force and not args.summary_only:
        for f in (path, cpath, jpath, out / "check.csv"):
            if f.exists():
                f.unlink()
    chk = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
    X, Cl = read_csv(path), read_csv(cpath)
    if not args.summary_only:
        # ---- 0 后端和随机小实例自检
        gv = [v for v in variants if v != "cpu"]
        xp = None
        if gv:
            if args.backend == "numpy":
                xp, why = GF.NumpyXP(), "numpy 后端（只用于本地测试，时间不作数）"
            else:
                xp, why = GF.make_torch(args.device)
            log(f"显卡后端：{why}")
        lines = []
        GF.uninstall(B9, R14)
        good0, m0 = GF.selftest(GF.NumpyXP(), B9.dp_fleet, B9.feas_cost, R14.advance, args.selftest_n, 0, log=lambda s: None)
        lines.append("0 随机小实例，" + m0)
        if xp is not None and xp.name != "numpy":
            good1, m1 = GF.selftest(xp, B9.dp_fleet, B9.feas_cost, R14.advance, args.selftest_n, 0, log=lambda s: None)
            lines.append("0 随机小实例，" + m1)
            good0 = good0 and good1
        for s_ in lines:
            log(s_)
        if gv and (xp is None or not good0):
            log("显卡变体不跑：" + ("没有可用的显卡后端" if xp is None else "随机小实例自检没过") + "；CPU 计时照跑")
            variants, gv = ["cpu"], []
        # ---- 1 GPU 整表（缺的现算，同 E27 的 G 段）
        ids = sorted({i for i, _ in tasks})
        miss = [i for i in ids if not E27.gpu_ok(GDIR / f"terrain_{i:04d}.npz")]
        if miss:
            log(f"GPU 整表缺 {len(miss)} 个场景，现算（同 E27 的 G 段）")
            E27.phase_g(miss, GDIR, args.device, False)
        # ---- 网络缓存
        for net, s in list(nets):
            if net == "low":
                continue
            bad = [i for i in ids if (lambda d: d is None or f"v64_s{s}" not in d)(E20.read_npz(NETS[net][0] / f"terrain_{i:04d}.npz"))]
            if bad:
                log(f"{net} 种子 {s} 缺网络分数 {len(bad)} 个场景（{NETS[net][0]}），这个网络跳过")
                nets.remove((net, s))
        if not nets:
            raise SystemExit("没有可跑的网络")
        runner = Runner(args, xp, log)
        # ---- 2 真数据对拍（只做一次，结果记在 check.json）
        if gv and not chk.get("done"):
            net, s = nets[0]
            nfg = (2, 3) if "gpu23" in gv else (3,)
            log(f"真数据对拍：{net} 种子 {s} 前 {args.check_n} 个任务，每次 {'2、3' if 2 in nfg else '3'} 架 DP 和局部扩都两边算")
            GF.CHECK.clear()
            t0 = pc()
            for j, (idx, R) in enumerate(tasks[:args.check_n]):
                try:
                    runner.run(idx, R, net, s, "gpu23" if 2 in nfg else "gpu3", mode="check")
                except Exception:
                    log(f"  对拍出错 terrain_{idx:04d} R={R:g}：\n{traceback.format_exc()}")
                    GF.CHECK.append(("err", 0, 0, 0, 0.0, 0.0, False, False, NAN))
                print(f"  对拍 {j + 1}/{min(args.check_n, len(tasks))}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
            CK = list(GF.CHECK)
            with open(out / "check.csv", "w", newline="", encoding="utf-8-sig") as fh:
                wr = csv.writer(fh)
                wr.writerow(["kind", "nf", "nmax", "T", "t_cpu", "t_gpu", "val_same", "path_same", "maxdiff"])
                wr.writerows(CK)
            msg = []
            for kind, nm in (("dp", "DP"), ("adv", "局部扩单步")):
                for nf in (2, 3):
                    S = [c for c in CK if c[0] == kind and c[1] == nf]
                    if S:
                        sp = [c[4] / max(c[5], 1e-9) for c in S]
                        msg.append(f"{nf} 架{nm} {len(S)} 次：值相同 {sum(bool(c[6]) for c in S)}、{'方案' if kind == 'dp' else '前驱'}也相同 "
                                   f"{sum(bool(c[6]) and bool(c[7]) for c in S)}；单次 CPU 中位 {q([c[4] for c in S], 50):.3f} s、"
                                   f"显卡中位 {q([c[5] for c in S], 50):.3f} s（倍数中位 {q(sp, 50):.1f}）")
            nerr = sum(1 for c in CK if c[0] == "err")
            okk = nerr == 0 and all(bool(c[6]) and bool(c[7]) for c in CK) and len(CK) > 0
            chk = dict(done=True, ok=okk, lines=lines + [f"1 真数据对拍（{net} 种子 {s} 前 {args.check_n} 个任务）：" + "；".join(msg)
                                                        + (f"；出错 {nerr} 个任务" if nerr else "") + ("" if okk else "；没过，显卡变体不跑")])
            jpath.write_text(json.dumps(chk, ensure_ascii=False), encoding="utf-8")
            log(chk["lines"][-1])
        elif chk.get("done"):
            log("真数据对拍之前做过：" + chk["lines"][-1])
        elif not gv:
            chk = dict(done=False, ok=False, lines=lines + ["1 真数据对拍：没有显卡变体，不做"])
        if gv and not chk.get("ok"):
            variants, gv = ["cpu"], []
        # ---- 3 计时（先预热：第一个任务每个变体完整跑一遍，不计）
        done = {(int(r["scene"]), float(r["R"]), r["net"], int(r["seed"]), r["variant"]) for r in X}
        todo = [(i, R, n, s, v) for i, R in tasks for n, s in nets for v in variants if (i, R, n, s, v) not in done]
        log(f"计时：{len(tasks)} 个任务 × {len(nets)} 个网络 × {len(variants)} 个变体（{', '.join(VNAME[v] for v in variants)}），这次要跑 {len(todo)} 次")
        if todo:
            i0, R0, n0, s0, _ = todo[0]
            for v in variants:
                try:
                    runner.run(i0, R0, n0, s0, v)
                except Exception:
                    log(f"  预热出错（{v}）：\n{traceback.format_exc()}")
            if xp is not None:
                xp.sync()
        t0 = pc()
        for j, (i, R, n, s, v) in enumerate(todo):
            try:
                row, calls = runner.run(i, R, n, s, v)
                append(path, FIELDS, [row])
                X.append({k: str(row[k]) for k in FIELDS})
                cr = [dict(net=n, variant=v, scene=i, R=R, kind=c[0], nf=c[1], nmax=c[2], T=c[3], t=c[4]) for c in calls]
                append(cpath, CFIELDS, cr)
                Cl += [{k: str(c[k]) for k in CFIELDS} for c in cr]
            except Exception:
                log(f"  出错 terrain_{i:04d} R={R:g} {n} {v}：\n{traceback.format_exc()}")
            el = (pc() - t0) / 60
            print(f"  {j + 1}/{len(todo)}（{n} {VNAME[v]} terrain_{i:04d} R={R:g}：{X[-1]['t'] if X else '-'} s），"
                  f"已用 {el:.1f} 分钟，按目前速度还要约 {el / (j + 1) * (len(todo) - j - 1):.0f} 分钟", flush=True)
        log(f"计时用时 {(pc() - t0) / 60:.1f} 分钟")
        GF.uninstall(B9, R14)
    keys = set(tasks)
    X = [r for r in X if (int(r["scene"]), float(r["R"])) in keys]
    present = [v for v in VNAME if any(r["variant"] == v for r in X)]
    summarize(X, Cl, chk, nets, present, log)
    log(f"全部结束；结果在 {out}")
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
