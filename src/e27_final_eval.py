r"""E27：最终评估（A 方案定稿）。方法 = v4 规划器（λ = 0，全点阵级不用网络引导）+ v3rank2 网络（排序损失，三个种子）+ GPU 视距引擎。
新文件。读 data\、data\models\v3rank2*.pt、results\41_train_rank\（训练日志，确认训完），以及 E15 / E16 / E17 / E20 / E21 已有的结果
（基线不重算）；只往 results\45_e27_final\ 里写（--quick 时写 45_e27_final_quick）。旧文件一个都不改。

方法（每个任务、每个 R 规划一次）：
  0. GPU 视距引擎（主进程，每个场景一次）：基站视域图（网络第 4 个输入通道）、64 m 点阵全部节点的基站视距、
     节点两两视距（链路距离内）、节点 x 整条路线的覆盖。float64，公式同 CPU 版（E25 已逐条核对一致）。
  1. 网络（v3rank2，主进程 GPU）：每一步出各架数的价值图、覆盖角色图、中继角色图。
  2. 网络级：架数 1 → 2 → 3；每档候选 = 该架数价值图前 b 个 ∪ 角色图区域 ∪ 停靠点，并上前后各 w 步；
     b = B、2B、4B、8B（3 架为 B、2B），每档做一次编队 DP（整条任务、整个编队一起，先少架数再低海拔）；
     最大一档还排不出，就在断链的那一步局部扩候选（同 E14）。
  3. 全点阵级（网络级到 3 架都排不出才进）：整片点阵的时间展开图上一架一架做最短路（PRFI 的可行初始化，不用网络），
     沿路线左右各 2 格（3 架 1 格）、前后各 1 步取候选，两架以内再并上网络级 2 架最大一档的候选，做同一个编队 DP，断链再局部扩。
  4. 局部精修：方案周围 2 格内加候选，重做编队 DP，能少一架或海拔更低就换，最多 3 轮（同 E9h / E16）。
  规划器逐行同 E21 的 plan_v4（λ = 0）。唯一区别：视距和覆盖从 GPU 预先算好的整表里取，不在 CPU 上现算。

GPU 引擎怎么接进规划器（保证和 CPU 版逐个相同）：
  子进程里的 GPlan 和原来的 Plan 一模一样地"按需取"，只把"现算"换成"查 GPU 整表"，
  所以规划器看到的视距、覆盖、调用顺序、视距条数计数都和 CPU 版相同（视距条数仍是"规划器要用到的"条数，和基线可比）。
  正式评估前先核对：--check-n 个场景（默认 20：测试集 16 + 难题组 4）x 两个 R x 两种设置（完整方法、只走全点阵级），
  CPU 版和 GPU 版各规划一遍，架数、海拔、档位、整条轨迹、视距条数逐个比；有一处不同就停，不跑正式评估。
  另外每个场景都比一次 GPU 算的基站视域图和数据集里存的（网络输入用的那张），不同的格子数写进汇总。

方法名：fin_s0 / s1 / s2（三个种子）；fin_c2f32（开发集，64 m 出方案再到 32 m 精修，32 m 部分仍在 CPU 上现算）；
  消融（种子 0，只在 --abl-groups 默认 test、hard、rugged 上跑）：
    abl_noexp（网络级只用 B，不加倍、不局部扩）、abl_nofull（没有全点阵级）、abl_nonet（没有网络级，等同 E17 只用播种）、abl_noref（不精修）。

运行（PowerShell，整行粘贴）：
  冒烟（只用种子 0，每组 2 个场景、核对 2 个场景，写到 45_e27_final_quick，几分钟；种子 1、2 还在训练时也能跑）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e27_final_eval.py --quick --seeds 0 --workers 10
  正式（三个种子都训完以后；核对 + 全部组 + 消融，约 1 小时）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e27_final_eval.py --workers 10
  随时 Ctrl+C，再跑同一条命令就接着算（按场景、按方法补算）。只出汇总：--summary-only。
  没有显卡或想和 E21 口径对照：--los cpu（视距、覆盖在 CPU 上现算，同 E21）。
  换网络（B 线以后出了更好的网络）：--tag <新网络名>，结果写到 45_e27_final_<新网络名>，其余全同；只支持没有覆盖输入通道的网络。
输出：summary.txt（发回这个）、per_scene.csv、check.json、rows\、traj\、cache\（网络分数）、gpu\（GPU 整表）、check\
"""
import argparse
import csv
import json
import time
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
import e21_v4 as E21
import relay_alt as RA
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TAG = "v3rank2"
LOGD = RES / "41_train_rank"
E21_ROWS = RES / "39_e21_v4" / "rows"
GVER = 1                                         # GPU 整表的格式版本，改了公式就加一
MULT = E20.MULT
FL0 = dict(net=True, exp=True, full=True, ref=True)
ABLS = {"abl_noexp": dict(exp=False), "abl_nofull": dict(full=False), "abl_nonet": dict(net=False), "abl_noref": dict(ref=False)}
NAME = {"fin_s0": "本文（种子0）", "fin_s1": "本文（种子1）", "fin_s2": "本文（种子2）", "fin_c2f32": "本文 64m+32m精修",
        "abl_noexp": "消融：网络级不加倍", "abl_nofull": "消融：没有全点阵级", "abl_nonet": "消融：没有网络级",
        "abl_noref": "消融：不精修",
        "ours_v4_s0": "E21 v4（v3网络，种子0）", "ours_v3_s0": "E20 v3（种子0）", "ours_fb_s0": "旧方法+兜底(种子0)",
        "seed_only": "只用播种(E17)", "prfi": "PRFI 改编", "random": "随机+修补+精修(E15)", "rh8": "滚动时域 H=8",
        "joint": "轨迹感知标签(上限)", "exact": "精确参照", "ours_v4_c2f32": "E21 v4 64m+32m精修", "c2f32": "64m精确+32m精修"}
BASE64 = ["ours_v4_s0", "ours_v3_s0", "ours_fb_s0", "seed_only", "prfi", "random", "rh8", "joint", "exact"]
pc = time.perf_counter


def model_path(s):
    return ROOT / "data" / "models" / (f"{TAG}.pt" if s == 0 else f"{TAG}_s{s}.pt")


def model_mt(s):
    p = model_path(s)
    return round(p.stat().st_mtime, 1) if p.exists() else None


def finished(s):
    f = LOGD / f"{model_path(s).stem}_train_log.txt"
    return f.exists() and "选用第" in f.read_text(encoding="utf-8", errors="ignore")


def method_seed(m):
    return int(m[len("fin_s"):]) if m.startswith("fin_s") else 0


def scores(cache, s, R):
    v = cache[f"v64_s{s}"]
    cs = cache[f"cs64_s{s}"].astype(np.float64)
    return dict(V={nf: v[V.VCH[(int(R), nf)]].astype(np.float64) for nf in V.NFS}, cs=cs,
                rs=cache[f"rs64_s{s}"].astype(np.float64), prob=1.0 / (1.0 + np.exp(-cs)))


# ================================================================== A 段：网络分数（主进程，GPU）
def phase_a(need_map, cache_dir, device, chunk, force):
    """need_map：{场景号: 要的种子集合}。缓存里没有或模型换过的才算。"""
    need = []
    for idx, seeds in sorted(need_map.items()):
        d = None if force else E20.read_npz(cache_dir / f"terrain_{idx:04d}.npz")
        mis = sorted(s for s in seeds if d is None or f"v64_s{s}" not in d or f"mt_s{s}" not in d
                     or float(d[f"mt_s{s}"]) != model_mt(s))
        if mis:
            need.append((idx, mis))
    if not need:
        print("A 段：网络分数都在，跳过", flush=True)
        return
    import e24_diag_rank2 as E242                  # 只在主进程里用（子进程不碰显卡、不 import torch）
    import relay_net as RN
    nets = {}
    for s in sorted({s for _, ms in need for s in ms}):
        nets[s] = E242.load_net(model_path(s), device)
        n = nets[s]
        if n["cov"] != "none":
            raise SystemExit(f"{model_path(s).name} 带覆盖输入通道，不是 v3rank2 的配方")
        print(f"  模型 {model_path(s).name}：第 {n['epoch']} 轮，损失 {n['loss']}，输入 {n['inputs']} 通道，设备 {n['dev']}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"A 段：{len(need)} 个场景要过网络", flush=True)
    t0 = pc()
    for j, (idx, ms) in enumerate(need):
        f = cache_dir / f"terrain_{idx:04d}.npz"
        out = {} if force else (E20.read_npz(f) or {})
        sc = RA.SceneV2(idx)
        T, nd = len(sc.win), sc.nodes
        for s in ms:
            net = nets[s]
            t1 = pc()
            route = V.route_mask(sc) if net["route"] else None
            X = np.stack([V.v3_input(sc, k, net["ctx"], route) for k in range(T)])
            if X.shape[1] != net["inputs"]:
                raise SystemExit(f"输入拼出来 {X.shape[1]} 个通道，模型要 {net['inputs']} 个")
            t_in = pc() - t1
            maps, t_net = net["run"](X, chunk)
            sl = B9.block_scores(list(maps.reshape(-1, RN.NC, RN.NC)), nd, 64.0)
            arr = np.stack(sl).reshape(T, maps.shape[1], len(nd)).astype(np.float32)
            out[f"v64_s{s}"] = np.ascontiguousarray(arr[:, :V.N_VAL].transpose(1, 0, 2))
            out[f"cs64_s{s}"] = arr[:, V.CH_COV]
            out[f"rs64_s{s}"] = arr[:, V.CH_REL]
            out[f"tf_s{s}"] = np.float64(t_in + t_net)
            out[f"mt_s{s}"] = np.float64(model_mt(s))
        E20.save_npz(f, out)
        if (j + 1) % 20 == 0 or j + 1 == len(need):
            print(f"  A 段 {j + 1}/{len(need)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)


# ================================================================== G 段：GPU 整表（主进程，每个场景一次）
def gpu_ok(f):
    d = E20.read_npz(f)
    return d is not None and int(d.get("ver", -1)) == GVER


def gpu_pre(GL, torch, z, base, nodes, rpts, device):
    """全部 64 m 节点：基站视距、两两视距、x 整条路线的覆盖；外加基站视域图。返回打包好的整表和耗时（含 CPU 上算距离的部分）。
    链路距离判断多留 1e-6 m 的余量：整表只会多算，不会漏算；规划时用不用由 GPlan 按 CPU 版同一个式子判。"""
    on_gpu = torch.device(device).type == "cuda" and torch.cuda.is_available()
    sync = (lambda: torch.cuda.synchronize()) if on_gpu else (lambda: None)
    P = np.asarray(nodes[:, :3], np.float64)
    n = len(P)
    sync()
    t0 = pc()
    G = GL.GpuLos(z, device)
    bv = G.base_vis_map(base).cpu().numpy()
    sync()
    t_vis = pc() - t0
    t1 = pc()
    rl = E3.R_LINK + 1e-6
    nb = np.linalg.norm(P - base[None], axis=1) <= rl
    lb = np.zeros(n, bool)
    if nb.any():
        lb[nb] = G.air_los(np.repeat(base[None], int(nb.sum()), 0), P[nb]).cpu().numpy()
    ia, ib = [], []
    for i0 in range(0, n, 256):
        i1 = min(n, i0 + 256)
        D = np.linalg.norm(P[i0:i1, None, :] - P[None, :, :], axis=2)
        ii, jj = np.nonzero(D <= rl)
        ii = ii + i0
        keep = jj > ii
        ia.append(ii[keep])
        ib.append(jj[keep])
    a, b = np.concatenate(ia), np.concatenate(ib)
    A = np.zeros((n, n), bool)
    if len(a):
        v = G.air_los(P[a], P[b]).cpu().numpy()                     # 方向同 CPU：从编号小的看编号大的
        A[a, b] = v
        A[b, a] = v
    A[np.arange(n), np.arange(n)] = G.air_los(P, P).cpu().numpy()   # 对角：CPU 版遇到同一个点也会算，这里照算
    cov = G.coverage(nodes, rpts).cpu().numpy().astype(bool)
    sync()
    t_pre = pc() - t1
    del G
    return dict(n=np.int64(n), nr=np.int64(len(rpts)), lb=np.packbits(lb), A=np.packbits(A, axis=1),
                cov=np.packbits(cov, axis=1), t_vis=np.float64(t_vis), t_pre=np.float64(t_pre),
                n_pre_pairs=np.int64(len(a)), n_pre_rays=np.int64(nb.sum()), ver=np.int64(GVER)), bv


def phase_g(ids, gdir, device, force):
    need = [i for i in ids if force or not gpu_ok(gdir / f"terrain_{i:04d}.npz")]
    if not need:
        print("G 段：GPU 整表都在，跳过", flush=True)
        return
    import torch
    import gpu_los as GL
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("没有可用的显卡；可以加 --los cpu 在 CPU 上现算（同 E21）")
    gdir.mkdir(parents=True, exist_ok=True)
    print(f"G 段：{len(need)} 个场景要在 GPU 上算整表（float64）", flush=True)
    t0 = pc()
    for j, idx in enumerate(need):
        z, _, rpts = E3.load_route(idx)
        sc = RA.SceneV2(idx)
        if not np.allclose(rpts, sc.rpts, atol=1e-2):
            raise RuntimeError(f"terrain_{idx:04d}：路线与数据集不一致")
        base = np.asarray(sc.base[:3], float)
        nodes = E3.lattice_nodes(z, 64.0)
        if j == 0:
            gpu_pre(GL, torch, z, base, nodes, rpts, device)                 # 预热（第一次有初始化开销），不计时
        d, bv = gpu_pre(GL, torch, z, base, nodes, rpts, device)
        d["mis_vis"] = np.int64(np.sum(np.asarray(bv, bool) != (np.asarray(sc.base_vis) > 0.5)))
        E20.save_npz(gdir / f"terrain_{idx:04d}.npz", d)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (j + 1) % 20 == 0 or j + 1 == len(need):
            print(f"  G 段 {j + 1}/{len(need)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)


def load_pre(gdir, idx):
    d = E20.read_npz(Path(gdir) / f"terrain_{idx:04d}.npz")
    if d is None or int(d.get("ver", -1)) != GVER:
        raise RuntimeError(f"terrain_{idx:04d} 没有 GPU 整表（{gdir}）")
    n, nr = int(d["n"]), int(d["nr"])
    return dict(lb=np.unpackbits(d["lb"], count=n).astype(bool), A=np.unpackbits(d["A"], axis=1, count=n).astype(np.int8),
                cov=np.unpackbits(d["cov"], axis=1, count=nr).astype(bool), t_vis=float(d["t_vis"]), t_pre=float(d["t_pre"]),
                n_pre=int(d["n_pre_pairs"]) + int(d["n_pre_rays"]), mis_vis=int(d.get("mis_vis", -1)))


class GPlan(B9.Plan):
    """和 B9.Plan 逐行相同地按需填缓存、计数，只是值从 GPU 整表里取（不现算）。"""

    def __init__(self, ctx, lat, pre):
        super().__init__(ctx, lat)
        if lat != 64 or len(pre["lb"]) != len(self.P) or pre["cov"].shape != self.cov.shape:
            raise RuntimeError(f"terrain_{ctx.idx:04d}：GPU 整表和点阵对不上")
        self.LbF, self.AF, self.CovF = pre["lb"], pre["A"], pre["cov"]

    def ensure(self, Ck, k):
        t0 = pc()
        new = Ck[self.lb[Ck] < 0]
        if len(new):
            m = np.linalg.norm(self.P[new] - self.ctx.base[None], axis=1) <= E3.R_LINK   # 同 E3.base_links
            self.lb[new] = self.LbF[new] & m
            self.n_rays += int(m.sum())
        self.t_los += pc() - t0
        t0 = pc()
        cols = self.ctx.W[k]
        cv = Ck[self.near[k][Ck]]
        if len(cv):
            sub = self.done[np.ix_(cv, cols)]
            new_n = cv[~sub.any(axis=1)]
            part = sub.any(axis=1) & ~sub.all(axis=1)
            if len(new_n):
                self.cov[np.ix_(new_n, cols)] = self.CovF[np.ix_(new_n, cols)]
                self.done[np.ix_(new_n, cols)] = True
            if part.any():
                old_n = cv[part]
                mc = cols[~sub[part].all(axis=0)]
                self.cov[np.ix_(old_n, mc)] = self.CovF[np.ix_(old_n, mc)]
                self.done[np.ix_(old_n, mc)] = True
        self.t_cov += pc() - t0

    def pairs(self, a, b):
        t0 = pc()
        m = self.A[a, b] < 0
        if m.any():
            a, b = a[m], b[m]
            key = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
            a, b = key[:, 0], key[:, 1]
            near = np.linalg.norm(self.P[a] - self.P[b], axis=1) <= B9.R_LINK                # 同 B9.Plan.pairs
            val = np.zeros(len(a), np.int8)
            if near.any():
                val[near] = self.AF[a[near], b[near]]
            self.A[a, b] = val
            self.A[b, a] = val
            self.n_pairs += int(near.sum())
        self.t_los += pc() - t0


# ================================================================== 规划器（同 E21.plan_v4，λ = 0；mk 决定视距从哪来）
def plan_final(ctx, R, sc, regs, opt, fl, mk):
    plan = mk(ctx)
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
            t0, c0 = pc(), plan.t_los + plan.t_cov
            Qt = E21.seq_guided(ctx, plan, R, nf, None, 0.0)
            t_dp += (pc() - t0) - (plan.t_los + plan.t_cov - c0)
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


def plan_maker(opt, ctx_idx):
    """返回 (建 Plan 的函数, 基站视域耗时或 None（用 CPU 的）, GPU 整表耗时, 基站视域图不同的格子数或 -1)。"""
    if opt["los"] == "gpu":
        pre = load_pre(opt["gdir"], ctx_idx)
        return (lambda c: GPlan(c, 64, pre)), pre["t_vis"], pre["t_pre"], pre["mis_vis"]
    return (lambda c: B9.Plan(c, 64)), None, 0.0, -1


# ================================================================== 核对：CPU 版 vs GPU 版，逐个相同才往下走
CHECK_SET = (("完整方法", FL0), ("只走全点阵级", dict(FL0, net=False)))


def run_check(task):
    g, idx, Rs, opt = task
    t0 = pc()
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(Path(opt["cache"]) / f"terrain_{idx:04d}.npz")
    pre = load_pre(opt["gdir"], idx)
    regs, out = None, []
    for R in Rs:
        sc = scores(cache, 0, R)
        if regs is None:
            regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], opt["B"], opt["theta"])
        for name, fl in CHECK_SET:
            rc, pcpu = plan_final(ctx, R, sc, regs, opt, fl, lambda c: B9.Plan(c, 64))
            rg, pgpu = plan_final(ctx, R, sc, regs, opt, fl, lambda c: GPlan(c, 64, pre))
            diff = [f"{k} {rc.get(k)} / {rg.get(k)}" for k in ("nf", "nf0", "lvl", "rep", "full", "ok", "n_pairs", "n_rays")
                    if rc.get(k) != rg.get(k)]
            jc, jg = float(rc["joint"]), float(rg["joint"])
            if not ((np.isnan(jc) and np.isnan(jg)) or jc == jg):
                diff.append(f"海拔 {jc!r} / {jg!r}")
            if (pcpu is None) != (pgpu is None) or (pcpu is not None and not np.array_equal(pcpu, pgpu)):
                diff.append("轨迹不同")
            out.append(dict(group=g, scene=idx, R=R, setting=name, diff=diff, lvl=rc["lvl"], nf=rc["nf"],
                            t_cpu=ctx.t_vis + rc["t_los"] + rc["t_cov"], t_gpu=pre["t_vis"] + pre["t_pre"] + rg["t_los"] + rg["t_cov"],
                            t_dp_cpu=rc["t_dp"], t_dp_gpu=rg["t_dp"], los_cpu=rc["n_pairs"] + rc["n_rays"], los_gpu=pre["n_pre"]))
    d = Path(opt["out"]) / "check"
    d.mkdir(parents=True, exist_ok=True)
    E20.save_json(d / f"terrain_{idx:04d}.json", out)
    return g, idx, len(out), pc() - t0


def check_scenes(n, quick):
    if quick:
        return F.scene_list(["test"], True)[:1] + F.scene_list(["hard"], True)[:1]
    nh = max(1, n // 5)
    return F.scene_list(["test"], False)[:n - nh] + F.scene_list(["hard"], False)[:nh]


def check_lines(ck):
    if not ck:
        return ["", "【GPU 引擎核对】没有核对记录（--los cpu 时视距在 CPU 上现算，不需要核对）"]
    rows = ck["rows"]
    bad = [r for r in rows if r["diff"]]
    L = ["", f"【GPU 引擎核对】{len({r['scene'] for r in rows})} 个场景 x 两个 R x 两种设置 = {len(rows)} 次规划，CPU 版和 GPU 版逐个比"
              f"（架数、海拔、档位、整条轨迹、视距条数）：不同 {len(bad)} 处" + ("，通过" if not bad else "，没通过")]
    for r in bad[:20]:
        L.append(f"   terrain_{r['scene']:04d} R={r['R']:g} {r['setting']}：{'；'.join(r['diff'])}")
    nfl = sum(1 for r in rows if str(r["lvl"]).startswith("F"))
    L.append(f"   其中走到全点阵级的 {nfl} 次；视距 + 覆盖 + 基站视域 耗时中位：CPU 现算 {B9.pct([r['t_cpu'] for r in rows], 50):.2f} s，"
             f"GPU 整表 + 查表 {B9.pct([r['t_gpu'] for r in rows], 50):.2f} s（核对时多进程并行，只看相对大小）")
    L.append(f"   视距条数中位：CPU 现算（规划器要用到的）{B9.pct([r['los_cpu'] for r in rows], 50) / 1e4:.2f} 万，"
             f"GPU 整表（全部节点）{B9.pct([r['los_gpu'] for r in rows], 50) / 1e4:.2f} 万")
    return L


# ================================================================== 正式评估：一个场景
def run_scene(task):
    g, idx, Rs, todo_m, opt = task
    t_scene = pc()
    out = Path(opt["out"])
    rows_f, traj_f = out / "rows" / f"terrain_{idx:04d}.json", out / "traj" / f"terrain_{idx:04d}.npz"
    rows = [r for r in E20.read_json(rows_f) if r["method"] not in todo_m]
    traj = {k: v for k, v in (E20.read_npz(traj_f) or {}).items() if k.split("|")[0] not in todo_m}
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(Path(opt["cache"]) / f"terrain_{idx:04d}.npz")
    if cache is None:
        raise RuntimeError(f"terrain_{idx:04d} 没有网络分数缓存")
    mk, t_vis, t_pre, mis_vis = plan_maker(opt, idx)
    t_vis = ctx.t_vis if t_vis is None else t_vis
    ref64 = D9.ref_e12(idx)
    T = len(ctx.W)
    regs_s = {}

    def add(method, lat, R, r, path, exact_nf, opt_val, mt):
        r = dict(r)
        r.update(group=g, scene=idx, method=method, lat=lat, R=R, steps=T, exact_nf=exact_nf, mt=mt, mode=opt["los"], lam=0.0,
                 mis_vis=mis_vis)
        r["gap_same"] = (r["joint"] - opt_val) if (np.isfinite(opt_val) and r["nf"] == exact_nf) else np.nan
        rows.append(E20.clean(r))
        if path is not None:
            traj[f"{method}|{lat}|{int(R)}"] = np.asarray(path, np.int32)

    for R in Rs:
        enf, eopt = E21.ref_of(ref64[int(R)])
        for m in todo_m:
            if m == "fin_c2f32":
                continue
            fl = dict(FL0)
            fl.update(ABLS.get(m, {}))
            s = method_seed(m)
            sc = scores(cache, s, R)
            if s not in regs_s:
                regs_s[s] = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], opt["B"], opt["theta"])
            r, path = plan_final(ctx, R, sc, regs_s[s], opt, fl, mk)
            r.update(t_fwd=float(cache[f"tf_s{s}"]) if fl["net"] else 0.0, t_vis=t_vis, t_pre=t_pre)
            r["t_total"] = t_vis + r["t_fwd"] + t_pre + r["t_los"] + r["t_cov"] + r["t_dp"]
            add(m, 64, R, r, path, enf, eopt, opt["mt"].get(m))
    if "fin_c2f32" in todo_m and 72.0 in Rs:
        ref = B9.read_exact()
        r0 = next((r for r in rows if r["method"] == "fin_s0" and int(r["lat"]) == 64 and float(r["R"]) == 72.0), None)
        p0 = traj.get("fin_s0|64|72")
        if (idx, 32, 72) in ref and r0 is not None and p0 is not None and int(r0["nf"]) < 4:
            e32 = ref[(idx, 32, 72)]
            enf = e32["nf"]
            eopt = e32["joint1"] if enf == 1 else e32["joint2"]
            r, path = F.refine32(ctx, 72.0, int(r0["nf"]), np.asarray(p0).tolist(), 5, 2, 1)
            r["t_total"] = F.f(r0.get("t_total")) + r["t_ref"]
            for key in ("t_los", "t_cov", "n_pairs", "n_rays"):
                r[key] += F.f(r0.get(key, 0.0))
            add("fin_c2f32", 32, 72.0, r, path, enf, eopt, opt["mt"].get("fin_c2f32"))
    (out / "rows").mkdir(parents=True, exist_ok=True)
    (out / "traj").mkdir(parents=True, exist_ok=True)
    traj["nodes64"] = ctx.nodes[64][:, :3].astype(np.float32)
    if "fin_c2f32|32|72" in traj:
        traj["nodes32"] = ctx.nodes[32][:, :3].astype(np.float32)
    E20.save_npz(traj_f, traj)
    E20.save_json(rows_f, rows)
    return g, idx, len(todo_m), pc() - t_scene


# ================================================================== 汇总
def lvl_line(name, X):
    lv = [r.get("lvl") or "" for r in X]
    n = max(len(X), 1)
    base = 100 * sum(l.endswith("x1") for l in lv) / n
    mid = 100 * sum(l.endswith("x2") for l in lv) / n
    big = 100 * sum(l.endswith("x4") or l.endswith("x8") for l in lv) / n
    rep = 100 * sum(l.endswith("rep") and not l.startswith("F") for l in lv) / n
    full = 100 * sum(l.startswith("F") for l in lv) / n
    return (f"   {name}（{len(X)} 次）：第一级 B 就排出 {base:.0f}%，加到 2 倍 {mid:.0f}%，加到 4~8 倍 {big:.0f}%，"
            f"局部扩 {rep:.0f}%，进全点阵级 {full:.0f}%")


def summarize(out, ck, t_all):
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
            + E20.load_dir(E20.out_dir("v3") / "rows") + E20.load_dir(E21_ROWS)
            if (r["group"], r["scene"], r["lat"], r["R"]) in keyset]
    seeds = sorted({method_seed(r["method"]) for r in new if r["method"].startswith("fin_s")})
    fm = [f"fin_s{s}" for s in seeds]
    modes = sorted({r.get("mode", "?") for r in new})
    L = [f"E27 最终评估（A 方案定稿：v4 规划器 λ=0 + {TAG} 网络 + GPU 视距引擎）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；视距和覆盖：{'、'.join('GPU 整表' if m == 'gpu' else 'CPU 现算' for m in modes)}；多进程并行，耗时只看相对大小",
         "本文的耗时 = 基站视域 + 网络 + GPU 整表 + 查表 + 编队 DP 与精修；基线（E15~E21）的耗时是 CPU 现算的，不同口径，公平对比等干净计时",
         "列同 E15：架数同精确 / 多用 / 排不出（精确 <= 2 架）；同架数海拔差 中位/90分位/最大；<=3 m 比例；"
         "3 架 = 精确至少 3 架的场景里排出 3 架的个数；视距条数（规划器要用到的）；耗时 中位/最长；复核"]
    L += check_lines(ck)
    mis = {}
    for r in new:
        if int(r.get("mis_vis", -1)) >= 0:
            mis[r["scene"]] = int(r["mis_vis"])
    mis = list(mis.values())
    if mis:
        L.append(f"   基站视域图（GPU 算的 vs 数据集里网络输入用的）：{len(mis)} 个场景，不同的格子合计 {sum(mis)}")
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
                for m, src in (("fin_c2f32", X0), ("ours_v4_c2f32", Bx), ("c2f32", Bx)):
                    X = [r for r in src if r["method"] == m]
                    if X:
                        L.append(F.stat_line(NAME[m], X))
                continue
            for m in fm + list(ABLS):
                X = [r for r in X0 if r["method"] == m]
                if X:
                    L.append(F.stat_line(NAME[m], X))
            per = [E20.seed_stats([r for r in X0 if r["method"] == m]) for m in fm if any(r["method"] == m for r in X0)]
            if len(per) > 1:
                a = np.array(per, float)
                L.append(f"   本文 {len(per)} 个种子：架数同精确 {E20.mean_sd(a[:, 0])} %，海拔差中位 {E20.mean_sd(a[:, 1])} m，"
                         f"90 分位 {E20.mean_sd(a[:, 2])} m，排不出 {'/'.join(str(int(x)) for x in a[:, 3])}"
                         + (f"，3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}" if a[0, 5] else ""))
            for m in BASE64:
                X = [r for r in Bx if r["method"] == m]
                if X:
                    L.append(F.stat_line(NAME[m], X))
            v4 = [E20.seed_stats([r for r in Bx if r["method"] == f"ours_v4_s{s}"]) for s in (0, 1, 2)
                  if any(r["method"] == f"ours_v4_s{s}" for r in Bx)]
            if len(v4) > 1:
                a = np.array(v4, float)
                L.append(f"   E21 v4 {len(v4)} 个种子：架数同精确 {E20.mean_sd(a[:, 0])} %，90 分位 {E20.mean_sd(a[:, 2])} m")
            Xs = [r for r in X0 if r["method"] in fm]
            if Xs:
                L.append(lvl_line(f"本文 {len(fm)} 个种子合计", Xs))
                Y = [r for r in Bx if r["method"].startswith("ours_v4_s")]
                if Y:
                    L.append(lvl_line("E21 v4（v3 网络）", Y))
                L.append(f"      本文耗时拆分（中位，秒）：基站视域 {B9.pct([r['t_vis'] for r in Xs], 50):.2f}、网络 {B9.pct([r['t_fwd'] for r in Xs], 50):.2f}、"
                         f"GPU 整表 {B9.pct([F.f(r.get('t_pre')) for r in Xs], 50):.2f}、视距 {B9.pct([r['t_los'] for r in Xs], 50):.2f}、"
                         f"覆盖 {B9.pct([r['t_cov'] for r in Xs], 50):.2f}、规划 {B9.pct([r['t_dp'] for r in Xs], 50):.2f}")
    L += accept(new, base, seeds)
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）；轨迹在 {out / 'traj'}"]
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {out}")


def accept(new, base, seeds):
    def sel(rows, g, R, m):
        return [r for r in rows if r["group"] == g and r["lat"] == 64 and r["R"] == R and r["method"] == m]

    def lv_base(X):
        return 100 * np.mean([(r.get("lvl") or "").endswith("x1") for r in X]) if X else np.nan

    ok = lambda c: "达标" if c else "未达标"
    L = ["", "【验收线（交接文档 7.4，按三个种子均值判；耗时口径不同，只列出不判）】"]
    st = {s: E20.seed_stats(sel(new, "test", 72.0, f"fin_s{s}")) for s in seeds if sel(new, "test", 72.0, f"fin_s{s}")}
    h72 = {s: E20.seed_stats(sel(new, "hard", 72.0, f"fin_s{s}")) for s in seeds if sel(new, "hard", 72.0, f"fin_s{s}")}
    h144 = {s: E20.seed_stats(sel(new, "hard", 144.0, f"fin_s{s}")) for s in seeds if sel(new, "hard", 144.0, f"fin_s{s}")}
    so_t, so_h = E20.seed_stats(sel(base, "test", 72.0, "seed_only")), E20.seed_stats(sel(base, "hard", 72.0, "seed_only"))
    pr_t = E20.seed_stats(sel(base, "test", 72.0, "prfi"))
    fb_t = [E20.seed_stats(sel(base, "test", 72.0, f"ours_fb_s{s}")) for s in (0, 1, 2) if sel(base, "test", 72.0, f"ours_fb_s{s}")]
    v4_t = [E20.seed_stats(sel(base, "test", 72.0, f"ours_v4_s{s}")) for s in (0, 1, 2) if sel(base, "test", 72.0, f"ours_v4_s{s}")]
    if st:
        a = np.array(list(st.values()), float)
        L.append(f"  留出集 R=72 架数同精确 {'/'.join(f'{x:.1f}' for x in a[:, 0])} %，均值 {np.mean(a[:, 0]):.1f}（线 99.0）：{ok(np.mean(a[:, 0]) >= 99.0)}")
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
        if v4_t:
            b = np.array(v4_t, float)
            fl_new = np.mean([lv_base(sel(new, "test", 72.0, f"fin_s{s}")) for s in st])
            fl_old = np.mean([lv_base(sel(base, "test", 72.0, f"ours_v4_s{s}")) for s in (0, 1, 2) if sel(base, "test", 72.0, f"ours_v4_s{s}")])
            L.append(f"  对 E21 v4（v3 网络，留出集 R=72，均值）：架数同精确 {np.mean(a[:, 0]):.1f} vs {np.mean(b[:, 0]):.1f} %；"
                     f"海拔差 90 分位 {np.nanmean(a[:, 2]):.2f} vs {np.nanmean(b[:, 2]):.2f} m；第一级 B 就排出 {fl_new:.0f} vs {fl_old:.0f}%；"
                     f"视距中位 {np.mean(a[:, 7]) / 1e4:.2f} vs {np.mean(b[:, 7]) / 1e4:.2f} 万")
    if h72:
        a = np.array(list(h72.values()), float)
        L.append(f"  难题组 R=72 排出 3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}（线 25）：{ok(np.mean(a[:, 4]) >= 25)}")
        if np.isfinite(so_h[6]):
            L.append(f"  难题组 R=72 对只用播种：3 架 {np.mean(a[:, 4]):.1f} vs {so_h[4]}；视距中位 {np.mean(a[:, 7]) / 1e4:.2f} vs {so_h[7] / 1e4:.2f} 万")
    if h144:
        a = np.array(list(h144.values()), float)
        L.append(f"  难题组 R=144 排出 3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}（线 全部）：{ok(a[:, 4].min() >= a[0, 5])}")
    return L


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="v3rank2", help="网络名（data\\models\\<tag>.pt、<tag>_s1.pt、<tag>_s2.pt）")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="结果全部重算（网络分数和 GPU 整表不动）")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--groups", default="dev,test,hard,gentle,rugged,real_mid,real_rugged")
    ap.add_argument("--abl-groups", default="test,hard,rugged")
    ap.add_argument("--no-abl", action="store_true", help="不跑消融")
    ap.add_argument("--los", default="gpu", choices=("gpu", "cpu"))
    ap.add_argument("--check-n", type=int, default=20)
    ap.add_argument("--recheck", action="store_true")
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
    global TAG
    TAG = args.tag
    t_all = pc()
    out = RES / (("45_e27_final" if TAG == "v3rank2" else f"45_e27_final_{TAG}") + ("_quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    ck_f = out / "check.json"
    if args.summary_only:
        ck = json.loads(ck_f.read_text(encoding="utf-8")) if ck_f.exists() else None
        summarize(out, ck, t_all)
        return
    seeds = sorted({int(x) for x in args.seeds.split(",") if x.strip()} | {0})
    for s in seeds:
        if not model_path(s).exists() or not finished(s):
            raise SystemExit(f"模型 {model_path(s).name} 不在或还没训完（{LOGD} 里的日志没有\"选用第 N 轮\"）；"
                             f"种子 1、2 没训完时可以先加 --seeds 0")
    methods = [f"fin_s{s}" for s in seeds] + ["fin_c2f32"] + ([] if args.no_abl else list(ABLS))
    mt = {m: model_mt(method_seed(m)) for m in methods}
    mt0 = model_mt(0)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    abl_groups = {g.strip() for g in args.abl_groups.split(",") if g.strip()}
    opt = dict(out=str(out), cache=str(out / "cache"), gdir=str(out / "gpu"), los=args.los, mt=mt, mt0=mt0,
               B=args.base_b, park=args.park, w=args.w, theta=args.theta, fb_r=args.fb_r, ref_r=args.ref_r,
               ref_iter=args.ref_iter, back=args.back, cap2=args.cap2, cap3=args.cap3)

    # ---- 要算的：正式评估 + 核对
    todo = []
    for g, idx, Rs in F.scene_list(groups, args.quick):
        have = set() if args.force else {r["method"] for r in E20.read_json(out / "rows" / f"terrain_{idx:04d}.json")
                                         if r.get("mt") == mt.get(r["method"]) and r.get("mode") == args.los}
        ms = [m for m in methods if m not in have and (m != "fin_c2f32" or g == "dev") and (m not in ABLS or g in abl_groups)]
        if ms:
            todo.append((g, idx, Rs, ms))
    ck = None
    ck_sc = []
    if args.los == "gpu":
        if ck_f.exists() and not args.recheck:
            ck = json.loads(ck_f.read_text(encoding="utf-8"))
            if ck.get("mt0") != mt0 or ck.get("gver") != GVER or ck.get("n") != args.check_n:
                ck = None
        if ck is None:
            ck_sc = check_scenes(args.check_n, args.quick)
    need = {}
    for g, idx, Rs, ms in todo:
        need.setdefault(idx, set()).update(method_seed(m) for m in ms)
    for g, idx, Rs in ck_sc:
        need.setdefault(idx, set()).add(0)
    print(f"正式评估要算的场景 {len(todo)}；核对场景 {len(ck_sc)}；种子 {seeds}；视距 {args.los}；{args.workers} 个进程", flush=True)

    # ---- A 段（网络）、G 段（GPU 整表），都在主进程
    phase_a(need, out / "cache", args.device, args.chunk, False)
    if args.los == "gpu":
        phase_g(sorted(need), out / "gpu", args.device, False)

    # ---- 核对：CPU 版 vs GPU 版
    if args.los == "gpu" and ck is None:
        E21.run_pool(run_check, [(g, i, Rs, opt) for g, i, Rs in ck_sc], args.workers, "核对 CPU 版 vs GPU 版")
        rows = []
        for g, i, Rs in ck_sc:
            rows += E20.read_json(out / "check" / f"terrain_{i:04d}.json")
        ck = dict(mt0=mt0, gver=GVER, n=args.check_n, rows=rows, mismatch=sum(1 for r in rows if r["diff"]))
        E20.save_json(ck_f, ck)
    if ck is not None and ck["mismatch"]:
        print("\n".join(check_lines(ck)))
        raise SystemExit("GPU 版和 CPU 版有不同，正式评估没跑。把 check.json 发回来；或者先用 --los cpu 跑")
    if ck is not None:
        print("\n".join(check_lines(ck)), flush=True)

    # ---- 正式评估
    E21.run_pool(run_scene, [(g, idx, Rs, ms, opt) for g, idx, Rs, ms in todo], args.workers, "正式评估")
    summarize(out, ck, t_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
