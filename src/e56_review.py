r"""E56：审稿补充包（A 档 1~5）。新文件，不改任何旧文件；只往 results\72_e56_review\ 写，最后打包 results\pack_e56.zip。
要和 e55_overnight.py（借它的规划和统计函数）以及它用到的 e53、gpu_fleet、e48、e45 等放在同一个 src 里。
规划口径同 E55 的最终实现：单进程、视距查 GPU 整表、2、3 架 DP 在显卡上 + 2 架静态判定，网络 v3rank2，3 架用 tm。

  R0 开跑检查：显卡 DP 对拍；改写过的视距函数在“净空为 0”时与原整表逐位相同（Fresnel 变体靠它）；Fresnel 整表是原整表的子集。
  R1 1、2 架统一评估（意见：统计、消融只用种子 0、超参数敏感性）：
     本文三个种子 × 测试、难题、平缓、崎岖、两组真实地形；消融（去掉网络级、不加倍、没有全点阵级、不精修）三个种子 × 测试、难题；
     B（6、24）和 θ（0.30、0.60）敏感性 × 测试组种子 0。每次规划另记最高海拔、在岗无人机平均海拔、闲置比例。
     自检：种子 0 与 E55 S5 同一任务逐个相同（含方案）。
  R2 稳健性（意见：DEM 误差、方案贴着视距边缘、步间连续性、机间间距）：
     地形加空间相关扰动（σ = 1、2、3 m，相关长度 90 m，各 3 次），无人机和基站位置不动、车载接收点随地形走，重建整表，
     复查本文（种子 0）和去掉网络级的方案；步与步之间按 1/4、1/2、3/4 插值，车队窗口取前后两步的交集，查覆盖和连通；统计最小机间距离。
     自检：σ = 0 时全部可行；插值在步点上（t = 0）与规划器的判定全部一致。
  R3 Fresnel 净空与留余量（意见：0.6 倍第一 Fresnel 区、净空 0.5 m 没意义）：三种整表重新规划测试、难题两组：
     Fbh 回传链路要 0.6 倍 Fresnel 净空；Fall 回传和覆盖都要；M3 所有链路多留 3 m 净空。报告架数、海拔的变化，
     再在 σ = 2 m 的地形扰动下复查，看留余量换来多少稳健性。网络分数不变（网络按原模型训练）。
  R4 共频干扰的事后 SINR（意见：没有干扰、只保证连通）：本文种子 0 的方案，每个窗口路点的 SINR，三种假设：
     全部正交；接入与回传分频（只有靠近窗口的无人机互相干扰）；全部同频（含基站）。只计视距干扰、0 dBi，
     每 RE −11.1 dBm，噪声 −174 dBm/Hz + 15 kHz + 7 dB。自检：全部正交时与规划器的覆盖判定一致。
  R5 统计汇总：同架数比例的 Wilson 区间、McNemar（对消融和 PRFI、滚动时域）、高度差的符号秩检验和自助法区间、
     无条件分位（多用一架或排不出记为最差）、最高海拔与在岗海拔、B 和 θ 敏感性表。
暴露面积这次没放进来（要接 E29 的代码，我还没读过）；轨迹都存了，以后可以补算。

运行（PowerShell，整行粘贴）
  冒烟（每段 1~2 个场景，约 15~25 分钟，最后一行应是“自检通过”）：
    cd D:\papermeeting2; python src\e56_review.py --quick
  正式（建议接在 E55 后面，同一行：E55 到 07:30 收尾，E56 紧接着跑，粗估 3~4 小时）：
    cd D:\papermeeting2; python src\e55_overnight.py --until 07:30; python src\e56_review.py
其他：--only "R1,R5"；--skip "R4"；--hours 8（最多跑多久）；--force。回传 results\pack_e56.zip（冒烟是 pack_e56_quick.zip）。
"""
import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import e55_overnight as N

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
RES = ROOT / "results"
E55OUT = RES / "71_e55_night"


def out_dir(quick):
    return RES / ("72_e56_review_quick" if quick else "72_e56_review")


N.out_dir = out_dir                                   # Stage 的目录和轨迹都写到 E56 自己的目录
NAN = float("nan")
pc = time.perf_counter
fnum, q, key, read_csv, append = N.fnum, N.q, N.key, N.read_csv, N.append
GROUPS = ("test", "hard", "gentle", "rugged", "real_mid", "real_rugged")
GROUPS_ABL = ("test", "hard")
ABL = {"nonet": dict(net=False), "noexp": dict(exp=False), "nofull": dict(full=False), "noref": dict(ref=False)}
ANAME = {"ours": "本文", "nonet": "去掉网络级", "noexp": "网络级不加倍", "nofull": "没有全点阵级", "noref": "不精修"}
SENS = {"B6": dict(B=6), "B24": dict(B=24), "th30": dict(theta=0.30), "th60": dict(theta=0.60)}
SIGMAS, NREAL, CORR = (1.0, 2.0, 3.0), 3, 90.0
TFRAC = (0.25, 0.5, 0.75)
VARS = {"Fbh": dict(fa=0.6, fc=0.0, add=0.0), "Fall": dict(fa=0.6, fc=0.6, add=0.0), "M3": dict(fa=0.0, fc=0.0, add=3.0)}
VNAME = {"Fbh": "回传要 0.6 倍 Fresnel 净空", "Fall": "回传和覆盖都要 0.6 倍 Fresnel", "M3": "所有链路多留 3 m 净空"}
P_RE, RSRP_TH = -11.1, -110.0
NOISE = -174.0 + 10 * math.log10(15e3) + 7.0
FIELDS = N.FIELDS + ["zmax", "zact", "idle"]
STAGES = [("R0", "开跑检查"), ("R1", "1、2 架统一评估：三种子、消融三种子、B 和 θ 敏感性"),
          ("R2", "稳健性：DEM 扰动、步间插值、机间间距"), ("R3", "Fresnel 净空与留余量的规划变体"),
          ("R4", "共频干扰：事后 SINR"), ("R5", "统计汇总")]


# ================================================================== 小工具
def unpack(d):
    n, nr = int(d["n"]), int(d["nr"])
    return dict(lb=np.unpackbits(d["lb"], count=n).astype(bool), A=np.unpackbits(d["A"], axis=1, count=n).astype(np.int8),
                cov=np.unpackbits(d["cov"], axis=1, count=nr).astype(bool), t_vis=float(d["t_vis"]), t_pre=float(d["t_pre"]))


def noise_field(shape, sigma, corr, cell, rng):
    """均值 0、标准差 sigma 的高斯随机场，高斯相关核的空间标准差为 corr（米）。"""
    w = rng.standard_normal(shape)
    ky = np.fft.fftfreq(shape[0], d=cell)
    kx = np.fft.rfftfreq(shape[1], d=cell)
    H = np.exp(-2.0 * np.pi ** 2 * corr ** 2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    f = np.fft.irfft2(np.fft.rfft2(w) * H, s=shape)
    return f / (f.std() + 1e-12) * sigma


def wilson(k, n, z=1.96):
    if n == 0:
        return NAN, NAN
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n)


def make_vgl(GL, SG, fa, fc, add, force=False):
    """改写的视距：连线上第 i 个采样点要求地形低于连线 (0.5 + add + fa × 第一 Fresnel 半径)；覆盖要求 (add + fc × 半径)。
    fa = fc = add = 0 且 force=False 时直接用原函数；force=True 时走改写的代码（用于和原整表逐位比对）。"""
    lam = 3e8 / SG.U["freq"]
    torch = GL.torch

    class VLos(GL.GpuLos):
        def air_los(self, P, Q, K=GL.K_LOS):
            if not force and fa == 0 and add == 0:
                return super().air_los(P, Q, K)
            P = P if torch.is_tensor(P) else self.t(P)
            Q = Q if torch.is_tensor(Q) else self.t(Q)
            out = torch.zeros(len(P), dtype=torch.bool, device=self.dev)
            t = self.tvec(K)[None, :]
            step = max(1, GL.CHUNK // K)
            for a in range(0, len(P), step):
                p, q_ = P[a:a + step], Q[a:a + step]
                x = p[:, 0:1] + (q_[:, 0:1] - p[:, 0:1]) * t
                y = p[:, 1:2] + (q_[:, 1:2] - p[:, 1:2]) * t
                zs = p[:, 2:3] + (q_[:, 2:3] - p[:, 2:3]) * t
                d = self.norm3(q_ - p)[:, None]
                clr = 0.5 + add + fa * torch.sqrt(lam * d * t * (1 - t))
                out[a:a + step] = (self.dem(x, y) < zs - clr).all(dim=1)
            return out

        def min_visible_height(self, uxy, rpts, zr, K=GL.K_COV):
            if not force and fc == 0 and add == 0:
                return super().min_visible_height(uxy, rpts, zr, K)
            U_ = uxy if torch.is_tensor(uxy) else self.t(np.asarray(uxy, np.float64)[:, :2])
            Rp = self.t(np.asarray(rpts, np.float64)[:, :2])
            t = self.tvec(K)[None, None, :]
            out = torch.empty((len(U_), len(Rp)), dtype=torch.float32, device=self.dev)
            step = max(1, GL.CHUNK // (K * max(len(Rp), 1)))
            for a in range(0, len(U_), step):
                u = U_[a:a + step]
                dx = u[:, None, 0:1] - Rp[None, :, 0:1]
                dy = u[:, None, 1:2] - Rp[None, :, 1:2]
                zt = self.dem(Rp[None, :, 0:1] + dx * t, Rp[None, :, 1:2] + dy * t)
                dh = torch.hypot(dx, dy)
                skip = t * dh < 3.0
                c = add + fc * torch.sqrt(lam * dh * t * (1 - t))
                need = zr[None, :, None] + (zt + c - zr[None, :, None]) / t
                need = torch.where(skip, torch.full_like(need, -1e9), need)
                out[a:a + step] = need.amax(dim=2).to(torch.float32)
            return out

    return SimpleNamespace(GpuLos=VLos, K_LOS=GL.K_LOS, K_COV=GL.K_COV, CHUNK=GL.CHUNK, torch=torch)


def mods2():
    M = N.mods()
    import e3_pruned_exact as E3
    import e9d_eval_jnet as D9
    import gpu_los as GL
    import relay_alt as RA
    import scene_gen as SG
    import torch
    M.E3, M.D9, M.GL, M.RA, M.SG, M.torch = E3, D9, GL, RA, SG, torch
    return M


def tables(M, ctx, z, GLm):
    d, _ = M.E27.gpu_pre(GLm, M.torch, z, ctx.base, ctx.nodes[64], ctx.rpts, "cuda")
    return unpack(d)


def cov_b_of(M, ctx, z):
    b4 = np.array([[ctx.base[0], ctx.base[1], ctx.base[2], M.B9.RL["base_mast"]]])
    return M.SG.coverage_library(z, b4, ctx.rpts)[0]


def step_ok(M, plan, path, k, nf):
    Ck = np.asarray(path[k], int)
    m, _ = M.B9.feas_cost(plan, Ck, k, nf)
    ok = bool(m[0] if nf == 1 else (m[0, 1] if nf == 2 else m[0, 1, 2]))
    lb, bits, bb, need = plan.step_data(Ck, k)
    cov = int(np.bitwise_count(np.bitwise_or.reduce(np.asarray(bits, np.uint64)) | np.uint64(bb)))
    return ok, cov / max(len(plan.ctx.W[k]), 1)


def extras(M, ctx, pre, path, nf):
    plan = M.E27.GPlan(ctx, 64, pre)
    z = plan.z
    p = np.asarray(path, int)
    act, idle = [], 0
    for k in range(len(p)):
        if nf >= 2:
            for j in range(nf):
                rest = np.delete(p[k], j)
                m, _ = M.B9.feas_cost(plan, rest, k, nf - 1)
                if bool(m[0] if nf - 1 == 1 else m[0, 1]):
                    idle += 1
                else:
                    act.append(z[p[k][j]])
        else:
            act.append(z[p[k][0]])
    return float(z[p].max()), (float(np.mean(act)) if act else NAN), idle / max(len(p) * nf, 1)


# ================================================================== 规划（同 E55 的 Runner，多了：场景缓存、可换整表、可换 B 和 θ、附加指标）
class RunnerX(N.Runner):
    def __init__(self, M, xp, pre_fn=None):
        super().__init__(M, xp)
        self.pre_fn, self._ctx = pre_fn, {}

    def pre(self, idx):
        return self.pre_fn(idx) if self.pre_fn is not None else super().pre(idx)

    def ctx(self, idx):
        if idx not in self._ctx:
            if len(self._ctx) >= 4:
                self._ctx.clear()
            self._ctx[idx] = self.M.B9.Ctx(idx)
        return self._ctx[idx]

    def scores_o(self, ctx, idx, R, src, opt):
        M = self.M
        c = self.cache(src["cache"], idx)
        s = src["seeds"][0]
        if c is None or f"v64_s{s}" not in c:
            raise RuntimeError(f"terrain_{idx:04d} 缺网络分数 种子 {s}")
        sc = M.E27.scores(c, s, R)
        t0 = pc()
        regs = M.F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], opt["B"], opt["theta"])
        return sc, regs, pc() - t0, fnum(c.get(f"tf_s{s}", NAN))

    def run(self, idx, R, src, variant="cert", var=N.TM, fl=None, opt=None, lowu=0.0):
        M = self.M
        opt = opt or M.P48.OPT
        ctx = self.ctx(idx)
        pre = self.pre(idx)
        sc, regs, t_reg, tf = self.scores_o(ctx, idx, R, src, opt)
        M.GF.install(M.B9, M.R14, "gpu", (3,) if variant == "gpu3" else (2, 3), self.xp, self.chunk)
        M.P48.CAP_MERGE[0] = var["cap3"] or 200
        ST = {k: 0.0 for k in M.E53.STAGES}
        nfs0, used, tcert = M.V.NFS, None, 0.0
        t0 = pc()
        try:
            if variant == "cert":
                tc = pc()
                used = self.cert(ctx, pre)
                tcert = pc() - tc
                M.V.NFS = used
            r, path = M.E53.plan3_timed(ctx, R, sc, regs, opt, fl or dict(M.E27.FL0), lambda c: M.E27.GPlan(c, 64, pre), dict(var), ST)
        finally:
            M.V.NFS = nfs0
            M.GF.install(M.B9, M.R14, "cpu", (), self.xp, self.chunk)
        t = pc() - t0
        import hashlib
        row = dict(scene=idx, R=float(R), nf=int(r.get("nf", 4)), joint=fnum(r.get("joint")), lvl=r.get("lvl", ""), ok=r.get("ok", ""),
                   t=t, t_reg=t_reg, tf=tf, t_vis=fnum(pre.get("t_vis")), t_pre=fnum(pre.get("t_pre")), t_cert=tcert,
                   nfs="".join(map(str, used)) if used else "", n3max=r.get("n3max", 0),
                   path=hashlib.md5(np.ascontiguousarray(path, np.int32).tobytes()).hexdigest()[:12] if path is not None else "")
        row["online"] = t + t_reg + 0.5 * sum(x for x in (tf, row["t_vis"], row["t_pre"]) if math.isfinite(x))
        for s_ in N.ST_KEYS:
            row[f"st_{s_}"] = ST.get(s_, 0.0)
        if path is not None and row["nf"] <= 3:
            row["zmax"], row["zact"], row["idle"] = extras(M, ctx, pre, path, row["nf"])
        return row, path


def run_jobs(S, RN, jobs, fname="runs.csv", save=lambda j: False):
    path = S.dir / fname
    X = read_csv(path)
    done = {(r["cfg"], r["seed"], r["variant"], r["scene"], r["R"]) for r in X}
    todo = [j for j in jobs if (j["cfg"], str(j["seed"]), j.get("variant", "cert"), str(j["idx"]), str(float(j["R"]))) not in done]
    todo.sort(key=lambda j: j["idx"])
    S.log(f"  要跑 {len(todo)} 次规划（已有 {len(jobs) - len(todo)} 次）")
    t0 = pc()
    for n, j in enumerate(todo):
        if S.left() <= 0:
            S.partial(f"{fname} 还有 {len(todo) - n} 次没跑")
            break
        try:
            row, pth = RN.run(j["idx"], j["R"], j["src"], j.get("variant", "cert"), j.get("var", N.TM), j.get("fl"), j.get("opt"))
            row.update(cfg=j["cfg"], seed=j["seed"], variant=j.get("variant", "cert"))
            append(path, FIELDS, row)
            X.append({k: str(row.get(k, "")) for k in FIELDS})
            if pth is not None and row["nf"] <= 3 and save(j):
                d = out_dir(S.quick) / "traj" / f"{j['cfg']}_s{j['seed']}"
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{j['idx']:04d}_{int(j['R'])}.npy", np.asarray(pth, np.int32))
        except Exception:
            S.errors += 1
            print(f"    出错 {j['cfg']} s{j['seed']} terrain_{j['idx']:04d} R={float(j['R']):g}：\n{traceback.format_exc()[-800:]}", flush=True)
        if (n + 1) % 50 == 0 or n + 1 == len(todo):
            el = (pc() - t0) / 60
            print(f"    {n + 1}/{len(todo)}，已用 {el:.1f} 分钟，还要约 {el / (n + 1) * (len(todo) - n - 1):.0f} 分钟", flush=True)
    return X


def trajs(quick, cfg, seed=0):
    d = out_dir(quick) / "traj" / f"{cfg}_s{seed}"
    out = {}
    for f in sorted(d.glob("*.npy")) if d.exists() else []:
        a, b = f.stem.split("_")
        out[(int(a), float(b))] = np.load(f)
    return out


def scenes(M, groups, quick):
    sl = []
    for g in groups:
        x = M.F.scene_list([g], quick)
        sl += x[:1] if quick else x
    return sl


# ================================================================== R0
def r0(S):
    M = mods2()
    xp = N.gpu_setup(S, M, 30 if S.quick else 120)
    if xp is not None:
        S.check("显卡 DP 随机小实例对拍", True)
    sl = M.F.scene_list(["test"], True)[:2]
    eq = sub = 0
    for _, idx, _ in sl:
        ctx = M.B9.Ctx(idx)
        base = M.E27.load_pre(N.GDIR, idx)
        v0 = tables(M, ctx, ctx.z, make_vgl(M.GL, M.SG, 0, 0, 0, force=True))
        eq += all(np.array_equal(v0[k], base[k]) for k in ("lb", "A", "cov"))
        vf = tables(M, ctx, ctx.z, make_vgl(M.GL, M.SG, 0.6, 0.6, 3.0))
        sub += all(not np.any(vf[k].astype(bool) & ~base[k].astype(bool)) for k in ("lb", "A", "cov"))
        S.log(f"  terrain_{idx:04d}：Fresnel + 3 m 后 回传视距对 {int(base['A'].sum())} → {int(vf['A'].sum())}，"
              f"覆盖 {int(base['cov'].sum())} → {int(vf['cov'].sum())}，基站直连 {int(base['lb'].sum())} → {int(vf['lb'].sum())}")
    S.check("改写的视距函数在净空为 0 时与原整表逐位相同", eq == len(sl), f"{eq}/{len(sl)}")
    S.check("加净空后的整表是原整表的子集", sub == len(sl), f"{sub}/{len(sl)}")
    free = shutil.disk_usage(ROOT).free / 1e9
    S.check("磁盘剩余 ≥ 3 GB", free >= 3, f"剩 {free:.1f} GB")


# ================================================================== R1
def r1(S):
    M = mods2()
    xp = N.gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = RunnerX(M, xp)
    src = lambda s: dict(kind="net", cache=N.C27, seeds=[s])
    seeds = [0] if S.quick else [0, 1, 2]
    jobs = []
    for g, idx, Rs in scenes(M, GROUPS if not S.quick else ("test", "hard"), S.quick):
        miss = not M.E27.gpu_ok(N.GDIR / f"terrain_{idx:04d}.npz")
        if miss:
            M.E27.phase_g([idx], N.GDIR, "cuda", False)
        d = RN.cache(N.C27, idx)
        for R in Rs:
            for s in seeds:
                if d is not None and f"v64_s{s}" in d:
                    jobs.append(dict(cfg="ours", seed=s, idx=idx, R=float(R), src=src(s), g=g))
            if g in GROUPS_ABL:
                for a, f in ABL.items():
                    for s in ([0] if a == "nonet" else seeds):
                        if S.quick and a not in ("nonet", "noexp"):
                            continue
                        jobs.append(dict(cfg=a, seed=s, idx=idx, R=float(R), src=src(s), fl=dict(M.E27.FL0, **f), g=g))
            if g == "test":
                for c, o in SENS.items():
                    if S.quick and c != "B6":
                        continue
                    jobs.append(dict(cfg=c, seed=0, idx=idx, R=float(R), src=src(0), opt=dict(M.P48.OPT, **o), g=g))
    S.log(f"  场景组 {', '.join(GROUPS)}；共 {len(jobs)} 次规划")
    X = run_jobs(S, RN, jobs, save=lambda j: j["seed"] == 0 and j["cfg"] in ("ours", "nonet"))
    e55 = {key(r): r for r in read_csv((E55OUT.parent / (E55OUT.name + ("_quick" if S.quick else ""))) / "S5" / "runs.csv")
           if r.get("variant") == "cert"}
    A = N.pick(X, "ours", 0, "cert")
    B = {k: e55[k] for k in A if k in e55}
    if B:
        ok, n, bad = N.same_rows({k: A[k] for k in B}, B, with_path=True)
        S.check("本文种子 0 与 E55 S5 逐个相同（含方案）", ok == n, f"{ok}/{n}" + (f"，不同：{'，'.join(bad[:6])}" if bad else ""))
    else:
        S.log("  E55 S5 没有可比的行，这项不比")
    S.log(f"  做完 {len(X)} 次；按组、按配置的结果在 R5 汇总")


# ================================================================== R2 / R3 共用：地形扰动下复查
def perturb_eval(M, RN, S, plans, sigmas, nreal, label, csvf):
    """plans：{(场景, R): {名字: (路径, 架数)}}。每个场景、每个 σ、每次扰动重建一次整表，复查全部方案。"""
    have = {(r["scene"], r["R"], r["who"], r["sigma"], r["real"]) for r in read_csv(csvf)}
    by_scene = {}
    for (idx, R), d in plans.items():
        by_scene.setdefault(idx, []).append((R, d))
    fields = ["scene", "R", "who", "sigma", "real", "nf", "ok_all", "bad_steps", "T", "cov_min"]
    t0 = pc()
    for n, (idx, items) in enumerate(sorted(by_scene.items())):
        if S.left() <= 0:
            S.partial(f"{label}：还有 {len(by_scene) - n} 个场景没复查")
            break
        try:
            ctx = RN.ctx(idx)
            cb0 = ctx.cov_b
            for sg in sigmas:
                for rl in range(nreal):
                    todo = [(R, w, p, nf) for R, d in items for w, (p, nf) in d.items()
                            if (str(idx), str(float(R)), w, str(sg), str(rl)) not in have]
                    if not todo:
                        continue
                    rng = np.random.default_rng(1000003 * idx + 101 * rl + int(sg * 10))
                    zp = ctx.z + (noise_field(ctx.z.shape, sg, CORR, M.SG.CELL, rng) if sg > 0 else 0.0)
                    pre = tables(M, ctx, zp, M.GL)
                    ctx.cov_b = cov_b_of(M, ctx, zp) if sg > 0 else cb0
                    try:
                        for R, w, p, nf in todo:
                            plan = M.E27.GPlan(ctx, 64, pre)
                            res = [step_ok(M, plan, p, k, nf) for k in range(len(p))]
                            append(csvf, fields, dict(scene=idx, R=float(R), who=w, sigma=sg, real=rl, nf=nf,
                                                      ok_all=int(all(o for o, _ in res)), bad_steps=sum(not o for o, _ in res),
                                                      T=len(p), cov_min=min(c for _, c in res)))
                    finally:
                        ctx.cov_b = cb0
        except Exception:
            S.errors += 1
            print(f"    terrain_{idx:04d} 扰动复查出错：\n{traceback.format_exc()[-800:]}", flush=True)
        if (n + 1) % 20 == 0 or n + 1 == len(by_scene):
            print(f"    {label} {n + 1}/{len(by_scene)} 个场景，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
    return read_csv(csvf)


def interp_eval(M, ctx, G, path, nf):
    """返回 [(k, t, 覆盖够不够, 连不连通, 最小机间距离)]；t = 0 是步点本身。"""
    nodes = ctx.nodes[64][:, :3]
    p = np.asarray(path, int)
    T = len(p)
    items, pos = [], []
    for k in range(T):
        for t in ((0.0,) + (TFRAC if k + 1 < T else ())):
            Q = nodes[p[k]] if t == 0 else (1 - t) * nodes[p[k]] + t * nodes[p[k + 1]]
            items.append((k, t))
            pos.append(Q)
    Pall = np.concatenate(pos, 0)
    cov = G.coverage(Pall, ctx.rpts).cpu().numpy().astype(bool)
    base = np.asarray(ctx.base, float)
    Rl = M.E3.R_LINK
    out = []
    for i, (k, t) in enumerate(items):
        Q = pos[i]
        cols = ctx.W[k] if t == 0 else np.intersect1d(ctx.W[k], ctx.W[k + 1])
        if t == 0:
            need = M.RA._need(ctx.W[k])
        else:
            frac = max(M.RA._need(ctx.W[k]) / len(ctx.W[k]), M.RA._need(ctx.W[k + 1]) / len(ctx.W[k + 1]))
            need = int(math.ceil(frac * len(cols) - 1e-9))
        near = M.E3.dist_to(Q, ctx.rpts[cols]) <= M.B9.COVER
        cv = ctx.cov_b[cols].copy()
        for u in range(nf):
            if near[u]:
                cv |= cov[i * nf + u, cols]
        cov_ok = int(cv.sum()) >= need
        lb = np.array([np.linalg.norm(Q[u] - base) <= Rl and bool(G.air_los(base[None], Q[u][None]).cpu().numpy()[0]) for u in range(nf)])
        A = np.zeros((nf, nf), bool)
        for a in range(nf):
            for b in range(a + 1, nf):
                if np.linalg.norm(Q[a] - Q[b]) <= Rl:
                    A[a, b] = A[b, a] = bool(G.air_los(Q[a][None], Q[b][None]).cpu().numpy()[0])
        reach = lb.copy()
        for _ in range(nf):
            reach = reach | (A & reach[None, :]).any(axis=1)
        sep = min([np.linalg.norm(Q[a] - Q[b]) for a in range(nf) for b in range(a + 1, nf)] or [NAN])
        out.append((k, t, cov_ok, bool(reach.all()), sep))
    return out


# ================================================================== R2
def r2(S):
    M = mods2()
    xp = N.gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = RunnerX(M, xp)
    od1 = out_dir(S.quick)
    plans = {}
    rows1 = read_csv(od1 / "R1" / "runs.csv")
    nfmap = {(key(r), r["cfg"]): int(r["nf"]) for r in rows1 if r["seed"] == "0"}
    for who in ("ours", "nonet"):
        for k, p in trajs(S.quick, who).items():
            if (k, who) in nfmap:
                plans.setdefault(k, {})[who] = (p, nfmap[(k, who)])
    if S.quick:
        plans = dict(list(plans.items())[:2])
    S.log(f"  复查的方案：{sum(len(v) for v in plans.values())} 个（本文、去掉网络级，种子 0，测试和难题组）")
    if not plans:
        S.log("  没有 R1 的轨迹，跳过")
        return
    sig = (2.0,) if S.quick else SIGMAS
    X = perturb_eval(M, RN, S, plans, (0.0,) + sig, 1 if S.quick else NREAL, "地形扰动", S.dir / "perturb.csv")
    z0 = [r for r in X if r["sigma"] == "0.0"]
    S.check("σ = 0 时全部方案可行", bool(z0) and all(r["ok_all"] == "1" for r in z0), f"{sum(r['ok_all'] == '1' for r in z0)}/{len(z0)}")
    S.log("【DEM 扰动】无人机、基站位置不动，车载接收点随地形；整条仍可行 = 每一步都满足覆盖和连通；坏步 = 不满足的步数占比")
    for who in ("ours", "nonet"):
        for sg in sig:
            R_ = [r for r in X if r["who"] == who and r["sigma"] == str(sg)]
            if R_:
                ok = np.mean([r["ok_all"] == "1" for r in R_])
                bs = sum(int(r["bad_steps"]) for r in R_) / max(sum(int(r["T"]) for r in R_), 1)
                cm = [fnum(r["cov_min"]) for r in R_]
                S.log(f"  {'本文' if who == 'ours' else '去掉网络级'} σ = {sg:g} m：{len(R_)} 次，整条仍可行 {100 * ok:.1f}%，"
                      f"坏步 {100 * bs:.2f}%，最差一步覆盖率 中位 {100 * q(cm, 50):.1f}%")
    # ---- 步间插值、机间间距（原地形）
    S.log("【步间插值与机间间距】t = 0 是步点；t = 1/4、1/2、3/4 时，车队窗口取前后两步的交集")
    agree, tot, fields = 0, 0, ["scene", "R", "who", "nf", "k", "t", "cov_ok", "conn_ok", "sep"]
    csvf = S.dir / "interp.csv"
    have = {(r["scene"], r["R"], r["who"]) for r in read_csv(csvf)}
    for (idx, R), d in sorted(plans.items()):
        if S.left() <= 0:
            S.partial("步间插值没做完")
            break
        ctx = RN.ctx(idx)
        G = M.GL.GpuLos(ctx.z, "cuda")
        for who, (p, nf) in d.items():
            if (str(idx), str(float(R)), who) in have:
                continue
            try:
                for k, t, co, cn, sp in interp_eval(M, ctx, G, p, nf):
                    append(csvf, fields, dict(scene=idx, R=float(R), who=who, nf=nf, k=k, t=t, cov_ok=int(co), conn_ok=int(cn), sep=sp))
            except Exception:
                S.errors += 1
                print(f"    terrain_{idx:04d} 插值出错：\n{traceback.format_exc()[-800:]}", flush=True)
        del G
    Y = read_csv(csvf)
    t0r = [r for r in Y if float(r["t"]) == 0.0]
    S.check("插值在步点上（t = 0）与规划器的判定全部一致", bool(t0r) and all(r["cov_ok"] == "1" and r["conn_ok"] == "1" for r in t0r),
            f"{sum(r['cov_ok'] == '1' and r['conn_ok'] == '1' for r in t0r)}/{len(t0r)}")
    for who in ("ours", "nonet"):
        Z = [r for r in Y if r["who"] == who and float(r["t"]) > 0]
        if not Z:
            continue
        bad = [r for r in Z if r["cov_ok"] != "1" or r["conn_ok"] != "1"]
        tasks = {(r["scene"], r["R"]) for r in Z}
        tbad = {(r["scene"], r["R"]) for r in bad}
        sp = [fnum(r["sep"]) for r in Y if r["who"] == who]
        sp = [x for x in sp if math.isfinite(x)]
        S.log(f"  {'本文' if who == 'ours' else '去掉网络级'}：插值时刻 {len(Z)} 个，不满足 {100 * len(bad) / len(Z):.2f}%"
              f"（覆盖不够 {sum(r['cov_ok'] != '1' for r in Z)}、断链 {sum(r['conn_ok'] != '1' for r in Z)}）；至少一处不满足的任务 {len(tbad)}/{len(tasks)}；"
              + (f"最小机间距离 中位 {np.median(sp):.0f} m，最小 {min(sp):.1f} m，低于 20 m 的时刻 {sum(x < 20 for x in sp)}" if sp else "单架，没有机间距离"))


# ================================================================== R3
def r3(S):
    M = mods2()
    st0 = N.load_status(S.quick, "R0")
    xp = N.gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    if st0 and st0.get("check") == "fail":
        S.log("  R0 自检不通过（改写的视距函数不可信），这一段不跑")
        return S.finish("failed")
    cache = {}

    def pre_fn_for(v):
        def f(idx):
            k = (v, idx)
            if k not in cache:
                cache.clear()
                p = VARS[v]
                ctx = RN.ctx(idx)
                cache[k] = tables(M, ctx, ctx.z, make_vgl(M.GL, M.SG, p["fa"], p["fc"], p["add"]))
            return cache[k]
        return f

    RN = RunnerX(M, xp)
    sl = scenes(M, ("test", "hard"), S.quick)
    vs = ["Fbh"] if S.quick else list(VARS)
    for v in vs:
        RN.pre_fn = pre_fn_for(v)
        jobs = [dict(cfg=v, seed=0, idx=idx, R=float(R), src=dict(kind="net", cache=N.C27, seeds=[0])) for _, idx, Rs in sl for R in Rs]
        S.log(f"  {VNAME[v]}：{len(jobs)} 次规划")
        run_jobs(S, RN, jobs, save=lambda j: True)
    RN.pre_fn = None
    X = read_csv(S.dir / "runs.csv")
    base = N.pick(read_csv(out_dir(S.quick) / "R1" / "runs.csv"), "ours", 0)
    S.log("【规划变体】对本文（原整表，种子 0）逐个比；海拔差只比两边架数相同的任务")
    for v in vs:
        A = N.pick(X, v, 0)
        ks = [k for k in A if k in base]
        if not ks:
            continue
        dn = np.array([int(A[k]["nf"]) - int(base[k]["nf"]) for k in ks])
        dz = np.array([fnum(A[k]["joint"]) - fnum(base[k]["joint"]) for k in ks if A[k]["nf"] == base[k]["nf"] and int(A[k]["nf"]) <= 3])
        S.log(f"  {VNAME[v]}：{len(ks)} 个任务；架数 更少 {(dn < 0).sum()}、相同 {(dn == 0).sum()}、多一架 {(dn == 1).sum()}、"
              f"多两架及以上或排不出 {(dn >= 2).sum()}；同架数时海拔 平均 {dz.mean() if len(dz) else NAN:+.2f} m、"
              f"中位 {np.median(dz) if len(dz) else NAN:+.2f}、90 分位 {np.percentile(dz, 90) if len(dz) else NAN:+.2f} m")
    plans = {}
    for v in vs:
        for k, p in trajs(S.quick, v).items():
            A = N.pick(X, v, 0)
            if k in A:
                plans.setdefault(k, {})[v] = (p, int(A[k]["nf"]))
    if S.quick:
        plans = dict(list(plans.items())[:1])
    Y = perturb_eval(M, RN, S, plans, (2.0,), 1 if S.quick else NREAL, "变体扰动复查", S.dir / "perturb.csv")
    P2 = [r for r in read_csv(out_dir(S.quick) / "R2" / "perturb.csv") if r["who"] == "ours" and r["sigma"] == "2.0"]
    S.log("【留余量换稳健性】σ = 2 m 地形扰动下，按原链路判据复查；整条仍可行的比例")
    if P2:
        S.log(f"  本文（原整表）：{100 * np.mean([r['ok_all'] == '1' for r in P2]):.1f}%（{len(P2)} 次）")
    for v in vs:
        R_ = [r for r in Y if r["who"] == v]
        if R_:
            S.log(f"  {VNAME[v]}：{100 * np.mean([r['ok_all'] == '1' for r in R_]):.1f}%（{len(R_)} 次）")


# ================================================================== R4
def r4(S):
    M = mods2()
    RN = RunnerX(M, None)
    plans = trajs(S.quick, "ours")
    rows1 = N.pick(read_csv(out_dir(S.quick) / "R1" / "runs.csv"), "ours", 0)
    plans = {k: p for k, p in plans.items() if k in rows1}
    if S.quick:
        plans = dict(list(plans.items())[:2])
    S.log(f"  方案 {len(plans)} 个（本文种子 0，测试和难题组）；SNR 门限 = {RSRP_TH - NOISE:.1f} dB（RSRP −110 dBm、噪声 {NOISE:.1f} dBm/RE）")
    lam = 3e8 / M.SG.U["freq"]
    fspl = lambda d: 20 * np.log10(4 * np.pi * np.maximum(d, 1.0) / lam)
    stats = {}
    agree = tot = 0
    for (idx, R), p in sorted(plans.items()):
        if S.left() <= 0:
            S.partial("SINR 没做完")
            break
        try:
            ctx = RN.ctx(idx)
            G = M.GL.GpuLos(ctx.z, "cuda")
            p = np.asarray(p, int)
            T, nf = p.shape
            nodes = ctx.nodes[64][:, :3]
            Pu = nodes[p.reshape(-1)]
            rp = np.asarray(ctx.rpts, float)
            zr = G.dem(G.t(rp[:, 0]), G.t(rp[:, 1])).cpu().numpy() + M.SG.U["rx_h"]
            need_u = G.min_visible_height(Pu[:, :2], rp, G.t(zr)).cpu().numpy()
            vis_u = Pu[:, 2][:, None] >= need_u
            Ru = P_RE - fspl(np.sqrt(((Pu[:, None, 0] - rp[None, :, 0]) ** 2 + (Pu[:, None, 1] - rp[None, :, 1]) ** 2) + (Pu[:, None, 2] - zr[None, :]) ** 2))
            b = np.asarray(ctx.base, float)
            need_b = G.min_visible_height(b[None, :2], rp, G.t(zr)).cpu().numpy()[0]
            vis_b = b[2] >= need_b
            Rb = P_RE - fspl(np.sqrt(((b[0] - rp[:, 0]) ** 2 + (b[1] - rp[:, 1]) ** 2) + (b[2] - zr) ** 2))
            del G
            for k in range(T):
                cols = ctx.W[k]
                need = M.RA._need(cols)
                U = slice(k * nf, (k + 1) * nf)
                near = M.E3.dist_to(Pu[U], rp[cols]) <= M.B9.COVER
                vu, ru = vis_u[U][:, cols], Ru[U][:, cols]
                sig_u = np.where(vu & near[:, None] & (ru >= RSRP_TH), ru, -np.inf)
                sig_b = np.where(ctx.cov_b[cols], np.maximum(Rb[cols], RSRP_TH), -np.inf)   # 规划器认基站覆盖的路点，信号至少到门限
                allsig = np.vstack([sig_u, sig_b[None]])
                srv = np.argmax(allsig, axis=0)
                S_ = allsig[srv, np.arange(len(cols))]
                pw_u = np.where(vu, 10 ** (ru / 10), 0.0)
                pw_b = np.where(vis_b[cols], 10 ** (Rb[cols] / 10), 0.0)
                for scen in ("orth", "2ch", "1ch"):
                    I = np.zeros(len(cols))
                    if scen != "orth":
                        for u in range(nf):
                            if scen == "1ch" or near[u]:
                                I += np.where(srv != u, pw_u[u], 0.0)
                        if scen == "1ch":
                            I += np.where(srv != nf, pw_b, 0.0)
                    sinr = S_ - 10 * np.log10(10 ** (NOISE / 10) + I)
                    served = np.isfinite(S_) & (sinr >= RSRP_TH - NOISE - 1e-9)
                    d = stats.setdefault((scen, nf), dict(steps=0, ok=0, pts=0, srv=0, sinr=[]))
                    d["steps"] += 1
                    d["ok"] += int(served.sum() >= need)
                    d["pts"] += len(cols)
                    d["srv"] += int(served.sum())
                    d["sinr"] += list(np.round(sinr[np.isfinite(S_)], 2))
                    if scen == "orth":
                        tot += 1
                        agree += int(served.sum() >= need)
        except Exception:
            S.errors += 1
            print(f"    terrain_{idx:04d} SINR 出错：\n{traceback.format_exc()[-800:]}", flush=True)
    if tot:
        S.check("全部正交时与规划器的覆盖判定一致（每一步都满足）", agree == tot, f"{agree}/{tot}")
    else:
        S.log("  没有可算的方案（要先有 R1 的轨迹），这一项不比")
    S.log("【共频干扰】每行：满足覆盖比例的步数占比；达到门限的路点占比；有服务时 SINR 的 5 / 50 分位（dB）")
    nm = {"orth": "全部正交", "2ch": "接入、回传分频", "1ch": "全部同频（含基站）"}
    for scen in ("orth", "2ch", "1ch"):
        for nf in (1, 2, 3):
            d = stats.get((scen, nf))
            if d and d["steps"]:
                S.log(f"  {nm[scen]}，{nf} 架：步 {100 * d['ok'] / d['steps']:.1f}%（{d['steps']} 步）；路点 {100 * d['srv'] / max(d['pts'], 1):.1f}%；"
                      f"SINR {q(d['sinr'], 5):.1f} / {q(d['sinr'], 50):.1f} dB")
    (S.dir / "sinr.json").write_text(json.dumps({f"{a}|{b}": {k: v for k, v in d.items() if k != "sinr"} for (a, b), d in stats.items()},
                                                ensure_ascii=False), encoding="utf-8")


# ================================================================== R5
def r5(S):
    M = mods2()
    X = read_csv(out_dir(S.quick) / "R1" / "runs.csv")
    if not X:
        S.log("  没有 R1 的结果")
        return
    grp = {}
    for g in GROUPS:
        for _, i, _ in M.F.scene_list([g], False):
            grp[i] = g
    ref3 = {key(r): fnum(r["hi"]) for r in read_csv(N.REF)}
    refc = {}

    def ref(k):
        if k not in refc:
            e = M.D9.ref_e12(k[0]).get(int(k[1]))
            if e is None:
                refc[k] = (None, NAN)
            elif e["nf"] <= 2:
                refc[k] = (e["nf"], fnum(e["opt"]))
            else:
                refc[k] = (3, ref3.get(k, NAN))
        return refc[k]

    def same(r):
        nf0, _ = ref(key(r))
        return nf0 is not None and int(r["nf"]) == nf0

    def gap(r):
        nf0, o = ref(key(r))
        return fnum(r["joint"]) - o if nf0 is not None and int(r["nf"]) == nf0 and math.isfinite(o) else NAN

    def ugap(r):
        nf0, o = ref(key(r))
        if nf0 is None:
            return NAN
        return gap(r) if int(r["nf"]) == nf0 else 1e9

    S.log("【主结果】本文三个种子合起来；同架数 = 架数与精确参照相同（3 架任务 = 排出 3 架）；高度差只在同架数任务上算；"
          "无条件 = 多用一架或排不出记为最差；区间为 95%")
    for g in GROUPS:
        for R in (72.0, 144.0):
            Z = [r for r in X if r["cfg"] == "ours" and grp.get(int(r["scene"])) == g and float(r["R"]) == R and ref(key(r))[0] is not None]
            if not Z:
                continue
            ks = sum(same(r) for r in Z)
            lo, hi = wilson(ks, len(Z))
            gg = np.array([gap(r) for r in Z])
            gg = gg[np.isfinite(gg)]
            ug = np.array([ugap(r) for r in Z])
            ug = ug[np.isfinite(ug)]
            ex = sum(1 for r in Z if int(r["nf"]) > (ref(key(r))[0] or 9) and int(r["nf"]) <= 3)
            un = sum(1 for r in Z if int(r["nf"]) >= 4)
            per = [100 * np.mean([same(r) for r in Z if r["seed"] == str(s)]) for s in (0, 1, 2) if any(r["seed"] == str(s) for r in Z)]
            line = (f"  {g} R={R:g}：{len(Z)} 次（{len({key(r) for r in Z})} 个任务）；同架数 {100 * ks / len(Z):.1f}%（{100 * lo:.1f}~{100 * hi:.1f}），"
                    f"各种子 {'/'.join(f'{x:.1f}' for x in per)}；多一架 {ex}、排不出 {un}")
            if len(gg) > 2:
                m_lo, m_hi = N.boot_ci(gg, np.median)
                p_lo, p_hi = N.boot_ci(gg, lambda a: np.percentile(a, 90))
                line += (f"；高度差 中位 {np.median(gg):.2f}（{m_lo:.2f}~{m_hi:.2f}）、90 分位 {np.percentile(gg, 90):.2f}（{p_lo:.2f}~{p_hi:.2f}）m")
            if len(ug):
                u90 = np.percentile(ug, 90)
                line += f"；无条件 90 分位 {'最差' if u90 > 1e8 else f'{u90:.2f} m'}"
            tt = [fnum(r["online"]) for r in Z]
            line += f"；在线 中位 {q(tt, 50):.2f}、90 分位 {q(tt, 90):.2f} s"
            S.log(line)
    S.log("【消融】测试、难题两组；三个种子（去掉网络级只有一种）；McNemar 比同架数，符号秩比两边都同架数时的高度")
    O = {(key(r), r["seed"]): r for r in X if r["cfg"] == "ours" and grp.get(int(r["scene"])) in GROUPS_ABL}
    for a in ABL:
        A = [r for r in X if r["cfg"] == a]
        if not A:
            continue
        b = c = 0
        dz, dt = [], []
        for r in A:
            for s in ((r["seed"],) if a != "nonet" else ("0", "1", "2")):
                o = O.get((key(r), s))
                if o is None or ref(key(r))[0] is None:
                    continue
                so, sa = same(o), same(r)
                b += so and not sa
                c += sa and not so
                if so and sa and math.isfinite(gap(o)) and math.isfinite(gap(r)):
                    dz.append(gap(o) - gap(r))
                dt.append(fnum(o["online"]) - fnum(r["online"]))
        sm = [100 * np.mean([same(r) for r in A if r["seed"] == str(s) and ref(key(r))[0] is not None]) for s in (0, 1, 2)
              if any(r["seed"] == str(s) for r in A)]
        gz = [gap(r) for r in A]
        gz = [x for x in gz if math.isfinite(x)]
        S.log(f"  {ANAME[a]}：同架数 {'/'.join(f'{x:.1f}' for x in sm)}%；高度差 中位 {q(gz, 50):.2f}、90 分位 {q(gz, 90):.2f} m；"
              f"本文对它：同架数 本文独对 {b}、它独对 {c}，McNemar p = {mcnemar_p(b, c):.3g}；高度 平均 {np.mean(dz) if dz else NAN:+.2f} m，"
              f"p = {N.wilcoxon_p(np.array(dz)):.3g}；在线时间 平均 {np.mean(dt) if dt else NAN:+.2f} s")
    bl = []
    for d in (RES / "46_e28_ladder" / "rows", RES / "45_e27_final" / "rows"):
        try:
            bl += [r for r in M.E20.load_dir(d) if str(r.get("method", "")).startswith("bl_") and int(r.get("lat", 64)) == 64]
        except Exception:
            pass
    if bl:
        S.log("【对基线】PRFI、滚动时域取 E28 的结果（与种子无关）；本文三个种子各配一次")
        for m in sorted({r["method"] for r in bl}):
            Bm = {(int(r["scene"]), float(r["R"])): r for r in bl if r["method"] == m}
            b = c = 0
            dz = []
            for (k, s), o in O.items():
                r = Bm.get(k)
                if r is None or ref(k)[0] is None:
                    continue
                so, sb = same(o), int(r["nf"]) == ref(k)[0]
                b += so and not sb
                c += sb and not so
                gb = fnum(r["joint"]) - ref(k)[1] if sb and math.isfinite(ref(k)[1]) else NAN
                if so and sb and math.isfinite(gap(o)) and math.isfinite(gb):
                    dz.append(gap(o) - gb)
            S.log(f"  {m}：本文独对 {b}、它独对 {c}，McNemar p = {mcnemar_p(b, c):.3g}；两边同架数时高度 平均 {np.mean(dz) if dz else NAN:+.2f} m，"
                  f"p = {N.wilcoxon_p(np.array(dz)):.3g}（{len(dz)} 对）")
    else:
        S.log("  没找到 PRFI、滚动时域的行（46_e28_ladder\\rows），对基线的检验跳过")
    S.log("【最高海拔、在岗海拔】种子 0；在岗 = 拿掉它这一步就不满足覆盖或连通；闲置比例 = 不在岗的机步占比")
    for a in ("ours", "nonet"):
        A = [r for r in X if r["cfg"] == a and r["seed"] == "0" and r.get("zmax", "") != ""]
        for nf in ("1", "2", "3"):
            Z = [r for r in A if r["nf"] == nf]
            if Z:
                S.log(f"  {ANAME[a]} {nf} 架：{len(Z)} 个；平均海拔 中位 {q([fnum(r['joint']) for r in Z], 50):.1f} m，"
                      f"在岗平均 中位 {q([fnum(r['zact']) for r in Z], 50):.1f} m，最高 中位 {q([fnum(r['zmax']) for r in Z], 50):.1f} m，"
                      f"闲置 平均 {100 * np.mean([fnum(r['idle']) for r in Z]):.1f}%")
    S.log("【敏感性】测试组，种子 0；对本文（B = 12、θ = 0.45）")
    base0 = {key(r): r for r in X if r["cfg"] == "ours" and r["seed"] == "0" and grp.get(int(r["scene"])) == "test"}
    for c in ["ours"] + list(SENS):
        A = base0 if c == "ours" else {key(r): r for r in X if r["cfg"] == c}
        if not A:
            continue
        Z = [r for r in A.values() if ref(key(r))[0] is not None]
        gz = [gap(r) for r in Z]
        gz = [x for x in gz if math.isfinite(x)]
        tt = [fnum(r["online"]) for r in Z]
        S.log(f"  {c}：{len(Z)} 个；同架数 {100 * np.mean([same(r) for r in Z]):.1f}%；高度差 中位 {q(gz, 50):.2f}、90 分位 {q(gz, 90):.2f} m；"
              f"在线 中位 {q(tt, 50):.2f} s")


# ================================================================== 编排（同 E55）
FUN = {"R0": r0, "R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5}


def run_stage(args):
    S = N.Stage(args.stage, args.quick, float(args.until_ts))
    try:
        FUN[args.stage](S)
        if not getattr(S, "_fin", False):
            S.finish()
    except Exception:
        S.errors += 1
        S.log("这一段出错：\n" + traceback.format_exc()[-1500:])
        S.finish("failed")
    f = S.dir / "summary.txt"
    if f.exists():
        f.write_text(f.read_text(encoding="utf-8").replace(f"E55 {S.name}", f"E56 {S.name}", 1), encoding="utf-8")


def report(quick, plog):
    od = out_dir(quick)
    sts = [(n, t, N.load_status(quick, n)) for n, t in STAGES]
    fails = [f"{n} {t}" + ("（出错）" if s.get("state") == "failed" else "") for n, t, s in sts
             if s and (s.get("check") == "fail" or s.get("state") == "failed")]
    cnt = {k: sum(1 for _, _, s in sts if (s or {}).get("state", "skipped") == k) for k in ("done", "partial", "failed", "skipped")}
    head = ("自检通过" if not fails else "自检不通过：" + "；".join(fails)) + \
        f"（做完 {cnt['done']} 段，没做完 {cnt['partial']} 段，出错 {cnt['failed']} 段，没开始 {cnt['skipped']} 段）"
    L = [head, f"E56 审稿补充包  {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    for n, t, s in sts:
        s = s or {}
        L.append(f"{n} {t}：{s.get('state', '没开始')}；{s.get('verdict', '-')}" + (f"；{s['note']}" if s.get("note") else ""))
    for n, t, s in sts:
        f = od / n / "summary.txt"
        if f.exists():
            L += ["", f"======== {n} {t} ========"] + f.read_text(encoding="utf-8").splitlines()
    L += ["", head]
    (od / "report.txt").write_text("\n".join(L), encoding="utf-8")
    zf = RES / ("pack_e56_quick.zip" if quick else "pack_e56.zip")
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(od / "report.txt", "report.txt")
        if plog.exists():
            z.write(plog, "pipeline_log.txt")
        for n, _ in STAGES:
            for fn in ("summary.txt", "status.json", "runs.csv", "perturb.csv", "interp.csv", "sinr.json", "log.txt"):
                f = od / n / fn
                if f.exists():
                    z.write(f, f"{n}/{fn}")
    return head, zf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="")
    ap.add_argument("--until-ts", default="0")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--wait-e55", action="store_true", help="等 E55 正式跑完（results\\pack_e55.zip 在开始等之后更新）再开始")
    ap.add_argument("--wait-max-h", type=float, default=16.0)
    ap.add_argument("--no-smoke", action="store_true", help="等到 E55 跑完后不先冒烟，直接正式跑")
    args = ap.parse_args()
    if args.stage:
        return run_stage(args)
    if args.wait_e55:
        N.keep_awake(True)
        zf = RES / "pack_e55.zip"
        t_w = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] E56 等 E55 跑完：盯着 {zf} 更新（最多等 {args.wait_max_h:g} 小时）", flush=True)
        while not (zf.exists() and zf.stat().st_mtime >= t_w):
            if time.time() - t_w > args.wait_max_h * 3600:
                print(f"[{time.strftime('%H:%M:%S')}] 等了 {args.wait_max_h:g} 小时还没等到，直接开始", flush=True)
                break
            time.sleep(60)
        else:
            print(f"[{time.strftime('%H:%M:%S')}] E55 已结束，60 秒后开始 E56", flush=True)
            time.sleep(60)
        if not args.quick and not args.no_smoke:
            env0 = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
            print(f"[{time.strftime('%H:%M:%S')}] 先跑 E56 冒烟（约 10~15 分钟），自检通过才接着跑正式", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--quick", "--force"], cwd=str(ROOT), env=env0)
            rep = out_dir(True) / "report.txt"
            first = rep.read_text(encoding="utf-8").splitlines()[0] if rep.exists() else "冒烟没有写出报告"
            if not first.startswith("自检通过"):
                msg = f"E56 冒烟没过，正式不跑：{first}"
                print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
                out_dir(False).mkdir(parents=True, exist_ok=True)
                (out_dir(False) / "NOT_RUN.txt").write_text(msg, encoding="utf-8")
                N.keep_awake(False)
                return
            print(f"[{time.strftime('%H:%M:%S')}] E56 冒烟自检通过，开始正式", flush=True)
    od = out_dir(args.quick)
    if args.force and od.exists():
        shutil.rmtree(od, ignore_errors=True)
    od.mkdir(parents=True, exist_ok=True)
    plog = od / "pipeline_log.txt"
    until = time.time() + (1.5 if args.quick else args.hours) * 3600

    def P(s):
        s = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(s, flush=True)
        with open(plog, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    skip = {x.strip() for x in args.skip.split(",") if x.strip()}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    N.keep_awake(True)
    P(f"E56 开始（{'冒烟' if args.quick else '正式'}），最晚 {datetime.datetime.fromtimestamp(until):%m-%d %H:%M} 收尾；结果在 {od}")
    try:
        for name, title in STAGES:
            if (only and name not in only) or name in skip:
                continue
            st = N.load_status(args.quick, name)
            if st and st.get("state") == "done":
                P(f"{name} {title}：已做完，跳过（{st.get('verdict')}）")
                continue
            if time.time() > until and name != "R5":
                P(f"{name} {title}：已到时间，不跑")
                continue
            P(f"{name} {title}：开始")
            t0 = time.time()
            cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", name, "--until-ts", str(until)] + (["--quick"] if args.quick else [])
            (od / name).mkdir(parents=True, exist_ok=True)
            with open(od / name / "log.txt", "a", encoding="utf-8") as lf:
                pr = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace")
                wd = threading.Timer(max(60.0, until + 900 - time.time()) if name != "R5" else 1800.0, pr.kill)
                wd.start()
                for line in pr.stdout:
                    print(line, end="", flush=True)
                    lf.write(line)
                pr.wait()
                wd.cancel()
            st = N.load_status(args.quick, name) or {}
            P(f"{name} {title}：{st.get('state', '没写状态')}，{st.get('verdict', '-')}，用时 {(time.time() - t0) / 60:.1f} 分钟"
              + (f"；{st['note']}" if st.get("note") else ""))
    finally:
        head, zf = report(args.quick, plog)
        N.keep_awake(False)
        P(f"打包 {zf}")
        P("E56 全部结束：" + head)


if __name__ == "__main__":
    main()
