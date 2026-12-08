"""E3：裁剪版精确解 —— 回答审稿人"精确解自己裁剪候选、只算需要的视距，不就快了吗"。
新文件。只读 data\\scenes（有 data\\relay_ds_v2 时顺带核对），只往 results\\14_e3_pruned_exact\\ 里写。

同一个问题（先架数最少、再平均海拔最低；覆盖、链路、避障判定全部沿用 relay / relay_alt / scene_gen），
四种精确求解器：
  full      全图：核心区全部候选两两视距，再逐步穷举。就是论文现在的"最优"（生成标签的那套）。
  corr1000  走廊 1000 m：只保留离整条路线 500 m 以内的候选，在走廊里建全图（中继也限在走廊里）。
  corr600   走廊 600 m：离路线 300 m 以内。覆盖无人机本来就限在窗口道路 300 m 内，所以只多限制了中继。
  lazy      按需视距：不建全图，只算"基站 -> 全部候选"和"本窗口覆盖候选 -> 基站直视候选"之间的视距，
            算过的缓存复用。对"架数 <= 2"严格精确：架数、平均海拔与 full 完全相同。
            某一步 2 架以内无解时，该场景退回 full 补算（耗时记在 lazy 头上，汇总里报次数）。
  走廊版可能丢最优（最优中继在走廊外时）；lazy 不丢，回答的是"最聪明的精确解要多久"。
点阵：64 m（论文配置）和 32 m。32 m 用嵌套点阵：起点与 64 m 对齐（-992 m），64 m 的节点全在其中，
      所以 32 m 的最优一定不比 64 m 差，两者之差就是"候选加密本身带来的好处"。可选 48 m（不嵌套，只看耗时）。
另测本方法的基站视域图（与点阵无关）作对照。网络不在这里跑；本方法每步耗时见 13_exact_timing（54 ms）。

计时口径（秒）：
  一次性建图  点阵 + 避障、候选间视距、候选连回基站、最少跳数、中继链动态规划；lazy 只有"基站 -> 全部候选"
  第一个布设  到一个新区域给出第 1 步布设的总耗时 = 一次性建图 + 第 1 个窗口的覆盖 + 第 1 步求解
              （lazy 另加第 1 个窗口要用的视距）
  全程合计    一次性建图 + 路线附近候选的覆盖 + 每一步求解（lazy 另加逐步补算的视距）
  每步        已建好图之后每一步的求解；full 和走廊用 relay_alt.step_labels_alt（含软标签，是上界）
另报"视距点对数"：与机器快慢、有没有别的程序抢 CPU 都无关，算比值最稳。

运行（在 D:\\papermeeting2 下，用平时跑 eval_relay_v3.py 的环境；只用 CPU，不需要 GPU）：
    python src\\e3_pruned_exact.py --quick          # 2 个测试场景，64 m + 32 m，先确认能跑，约 5~8 分钟
    python src\\e3_pruned_exact.py                  # 正式：30 个测试场景，64 m + 32 m，约 1~1.5 小时
可中断：每算完一个场景就存进 results\\14_e3_pruned_exact\\cache\\，再运行同一条命令会跳过已算的；加 --fresh 全部重算。
其他参数：--lattices 64（只跑 64 m，约 5 分钟）；--scenes 270-279；--variants full,lazy；--widths 600,1000
输出 results\\14_e3_pruned_exact\\：
  summary.txt            发回这个就行
  per_scene.csv          逐场景、逐点阵、逐求解器的耗时和点对数
  per_step.csv           逐步的架数、平均海拔和耗时
  ref_L64\\、ref_L32\\    每个场景每一步的精确最优布设（节点坐标、架数、平均海拔），E2 直接拿来当参照
"""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

import convoy as CV
import relay as RY
import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "14_e3_pruned_exact"
U, RL, C = RA.U, RA.RL, RA.C
TC = RA.CFG["relay_train"]
K_LOS = int(RL["los_samples"])
R_LINK = float(RY.R_LINK)
COVER = float(RL["cover_dist"])
BIG = RA.BIG
NEAR = RA.NEAR_OPT
X0 = -SG.HALF_CORE + 32.0           # 64 m 点阵的第一个节点（relay.build：-1024 + 64/2），各点阵都从这里起
W_SEL = 8
pc = time.perf_counter
NAME = {"full": "全图", "corr1000": "走廊1000", "corr600": "走廊600", "lazy": "按需视距"}


# ------------------------------------------------------------------ 场景、路线、窗口（与 relay.build / bench_exact_timing 相同）
def load_route(idx):
    z, meta, polys = CV.load_scene(idx)
    rng = np.random.default_rng([idx, 2026])
    route, rkind = CV.make_route(polys, rng)
    rpts, L = SG.resample(route, C["sample"])
    return z, rkind, rpts


def windows(n_rpts):
    nw = int(round(C["window"] / C["sample"]))
    steps = list(range(0, max(1, n_rpts - nw + 1), int(round(C["step"] / C["sample"]))))
    return [np.arange(k0, min(k0 + nw, n_rpts)) for k0 in steps]


def lattice_nodes(z, lat):
    """点阵候选 + 避障（判定同 relay.build）。起点与 64 m 点阵对齐：64 m 时与 relay.build 逐个相同，32 m 时包含全部 64 m 节点。"""
    m = int(np.floor((SG.HALF_CORE - X0 - 1e-6) / lat)) + 1
    xs = X0 + lat * np.arange(m)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    zg = SG.sample_dem(z, P[:, 0], P[:, 1])
    r = U["clear_r"]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = [SG.sample_dem(z, P[:, 0] + rr * np.cos(a), P[:, 1] + rr * np.sin(a)) for rr in (r / 2, r) for a in ang]
    ok = np.maximum(zg, np.max(ring, axis=0)) < zg + RL["agl"] - U["clear_dh"]
    return np.stack([P[ok, 0], P[ok, 1], zg[ok] + RL["agl"], np.full(ok.sum(), RL["agl"])], 1)


def dist_to(P, Q, blk=256):
    """每个候选到点集 Q 的最小水平距离。"""
    d = np.full(len(P), np.inf)
    for k0 in range(0, len(Q), blk):
        q = Q[k0:k0 + blk]
        d = np.minimum(d, np.min(np.hypot(P[:, 0:1] - q[None, :, 0], P[:, 1:2] - q[None, :, 1]), axis=1))
    return d


# ------------------------------------------------------------------ 视距与图（判定与 relay.build 相同：链路距离内、air_los 通畅）
def pair_graph(z, P, blk_pairs=1_500_000):
    """候选两两之间的链路。按行分块算（结果与 relay.build 逐对相同），32 m 点阵也不占太多内存。"""
    n = len(P)
    A = np.zeros((n, n), bool)
    n_pairs = 0
    rows = max(1, blk_pairs // max(n, 1))
    for i0 in range(0, n, rows):
        i1 = min(n, i0 + rows)
        I, J = np.nonzero(np.triu(np.ones((i1 - i0, n), bool), k=i0 + 1))
        I = I + i0
        near = np.linalg.norm(P[I] - P[J], axis=1) <= R_LINK
        I, J = I[near], J[near]
        n_pairs += len(I)
        if len(I):
            los = RY.air_los(z, P[I], P[J], K_LOS)
            A[I[los], J[los]] = True
    A |= A.T
    return A, n_pairs


def base_links(z, P, base):
    db = np.linalg.norm(P - base[None], axis=1)
    Lb = np.zeros(len(P), bool)
    m = db <= R_LINK
    if m.any():
        Lb[m] = RY.air_los(z, np.repeat(base[None], m.sum(), 0), P[m], K_LOS)
    return Lb, int(m.sum())


def bfs_hops(A, Lb):
    n = len(Lb)
    hop, pred = np.full(n, np.inf), np.full(n, -1)
    dq = deque()
    for u in np.nonzero(Lb)[0]:
        hop[u] = 1; dq.append(u)
    nbrs = [np.nonzero(A[u])[0] for u in range(n)]
    while dq:
        u = dq.popleft()
        for v in nbrs[u]:
            if hop[v] == np.inf:
                hop[v] = hop[u] + 1; pred[v] = u; dq.append(v)
    return hop, pred


def build_graph(z, nodes, base, keep):
    """在 keep 选中的候选上建全图（full：全部候选；走廊：走廊内）。返回图和分项耗时。"""
    T = {}
    idx = np.nonzero(keep)[0]
    P = nodes[idx, :3]
    t0 = pc(); A, npairs = pair_graph(z, P); T["pairs"] = pc() - t0
    t0 = pc(); Lb, nb = base_links(z, P, base); T["Lb"] = pc() - t0
    t0 = pc(); hop, pred = bfs_hops(A, Lb); T["bfs"] = pc() - t0
    t0 = pc(); cost, pred2 = RA.chain_alt(dict(nodes=nodes[idx], hop=hop, A=A)); T["chain"] = pc() - t0
    T["build"] = T["pairs"] + T["Lb"] + T["bfs"] + T["chain"]
    G = dict(idx=idx, A=A, Lb=Lb, hop=hop, pred=pred, cost=cost, pred2=pred2, n_pairs=npairs, n_rays=nb)
    return G, T


def step_med(t_cov, ts):
    """第 2 步起每一步的耗时中位（毫秒）：本步补算的覆盖 + 求解（lazy 的求解里含本步补算的视距）。"""
    t = np.asarray(t_cov) + np.asarray(ts)
    return float(np.median(t[1:] if len(t) > 1 else t)) * 1e3


def graph_solver(G, nodes, cov, cov_b, rpts):
    S = dict(nodes=nodes[G["idx"]], hop=G["hop"], A=G["A"], cov=cov[G["idx"]], cov_b=cov_b, rpts=rpts)

    def solve(cols):
        L = RA.step_labels_alt(S, cols, G["cost"], G["pred2"])
        sel = [int(G["idx"][i]) for i in L["opt_cov"] + L["opt_rel"]]
        return int(L["n_opt"]), float(L["m_opt"]), sel, len(L["opt_cov"])
    return solve


# ------------------------------------------------------------------ 按需视距的精确解
class Lazy:
    """架数 <= 2 时严格精确：
         1 架  覆盖无人机直视基站；
         2 架  (a) 覆盖无人机 + 一架直视基站的中继；(b) 两架覆盖都直视基站；(c) 一架直视基站、另一架与它互通。
       所以只需要"基站 -> 全部候选"和"覆盖候选 -> 基站直视候选"的视距。目标与 step_labels_alt 相同（字典序：架数，海拔之和）。"""

    def __init__(self, z, nodes, base):
        self.z, self.nodes = z, nodes
        self.P = nodes[:, :3]
        self.alt = nodes[:, 2].astype(np.float64)
        t0 = pc()
        self.Lb, self.n_rays = base_links(z, self.P, base)
        self.t_Lb = pc() - t0
        self.H1 = np.nonzero(self.Lb)[0]
        self.pos = np.full(len(nodes), -1)
        self.pos[self.H1] = np.arange(len(self.H1))
        self.link = np.full((len(nodes), len(self.H1)), -1, np.int8)      # -1 未算，0 不通，1 通
        self.n_pairs = 0

    def ensure(self, cand):
        """补算 cand × 基站直视候选 里还没算过的视距，返回新算的点对数。"""
        ii, jj = np.nonzero(self.link[cand] == -1)
        if len(ii) == 0:
            return 0
        u, h = cand[ii], self.H1[jj]
        val = np.zeros(len(u), np.int8)
        rev = self.pos[u] >= 0                      # (h, u) 若已作为 h 那一行算过，直接用
        known = np.zeros(len(u), bool)
        if rev.any():
            r = np.nonzero(rev)[0]
            v = self.link[h[r], self.pos[u[r]]]
            m = v >= 0
            val[r[m]] = v[m]; known[r[m]] = True
        todo = np.nonzero(~known & (u != h))[0]
        if len(todo):
            near = np.linalg.norm(self.P[u[todo]] - self.P[h[todo]], axis=1) <= R_LINK
            t = todo[near]
            if len(t):
                val[t] = RY.air_los(self.z, self.P[u[t]], self.P[h[t]], K_LOS).astype(np.int8)
            new = len(t)
        else:
            new = 0
        self.link[u, jj] = val
        back = self.pos[u] >= 0
        self.link[h[back], self.pos[u[back]]] = val[back]
        self.n_pairs += new
        return new

    def solve(self, cov, cov_b, rpts, cols):
        """返回 (架数, 平均海拔, 节点, 覆盖架数, 新算点对数)；2 架以内无解但覆盖可行时返回 None（交给 full）。"""
        need = RA._need(cols)
        base_cov = cov_b[cols]
        if base_cov.sum() >= need:
            return 0, float("nan"), [], 0, 0
        w = rpts[cols]
        dmin = np.min(np.hypot(self.nodes[:, 0:1] - w[None, :, 0], self.nodes[:, 1:2] - w[None, :, 1]), axis=1)
        cand = np.nonzero(dmin <= COVER)[0]
        if len(cand) == 0:
            return -1, float("nan"), [], 0, 0
        new = self.ensure(cand)
        lb = self.Lb[cand]
        Lk = self.link[cand] == 1                                           # [nc, nh]
        ac = self.alt[cand]
        cw = cov[np.ix_(cand, cols)] | base_cov[None, :]
        single = cw.sum(axis=1) >= need
        best_key, best = np.inf, None
        m1 = lb & single                                                    # 1 架
        if m1.any():
            i = np.nonzero(m1)[0]
            i = int(i[np.argmin(ac[i])])
            best_key, best = BIG + ac[i], ([int(cand[i])], 1)
        hop2 = (~lb) & Lk.any(axis=1)                                       # 2 架 (a)
        m2 = hop2 & single
        if m2.any():
            rc = np.where(Lk, self.alt[self.H1][None, :], np.inf)
            jr = rc.argmin(axis=1)
            rmin = rc[np.arange(len(cand)), jr]
            i = np.nonzero(m2)[0]
            i = int(i[np.argmin(ac[i] + rmin[i])])
            key = 2 * BIG + ac[i] + rmin[i]
            if key < best_key:
                best_key, best = key, ([int(cand[i]), int(self.H1[jr[i]])], 1)
        a = CV.pack(cw)                                                     # 2 架 (b)(c)
        okp = np.bitwise_count(a[:, None] | a[None, :]) >= need
        np.fill_diagonal(okp, False)
        inH = self.pos[cand] >= 0
        Acc = np.zeros((len(cand), len(cand)), bool)
        if inH.any():
            Acc[:, inH] = Lk[:, self.pos[cand[inH]]]
            Acc |= Acc.T
        valid = okp & ((lb[:, None] & lb[None, :]) | ((lb[:, None] | lb[None, :]) & Acc))
        if valid.any():
            S2 = np.where(valid, ac[:, None] + ac[None, :], np.inf)
            k = int(np.argmin(S2))
            i, j = divmod(k, len(cand))
            key = 2 * BIG + S2[i, j]
            if key < best_key:
                best_key, best = key, ([int(cand[i]), int(cand[j])], 2)
        if best is None:
            if not (single.any() or okp.any()):          # 连覆盖都做不到（与连通无关），与 full 一样判无解
                return -1, float("nan"), [], 0, new
            return None
        n = int(best_key // BIG)
        return n, float((best_key - n * BIG) / n), best[0], best[1], new


# ------------------------------------------------------------------ 一个场景、一种点阵
def run_one(idx, lat, variants, check_build=False, t_vis=None):
    z, rkind, rpts = load_route(idx)
    W = windows(len(rpts))
    b = rpts[0]
    base = np.array([b[0], b[1], SG.sample_dem(z, b[0], b[1]) + RL["base_mast"]])
    rows, chk = [], {}
    t0 = pc()
    nodes = lattice_nodes(z, lat)
    t_nodes = pc() - t0
    d_route = dist_to(nodes, rpts)
    near = d_route <= COVER + 1e-6                     # 任何窗口的覆盖候选都在这里面
    # 覆盖：逐窗口补算，只算求解真正要读的部分（新进窗口的候选 × 整个窗口；老候选 × 新进窗口的道路点）。
    # 覆盖与求解器无关，算一次，各求解器按同样的逐步耗时记账。
    base4 = np.array([[base[0], base[1], base[2], RL["base_mast"]]])
    cov = np.zeros((len(nodes), len(rpts)), bool)
    done = np.zeros((len(nodes), len(rpts)), bool)
    t_cov = []
    for k, cols in enumerate(W):
        t0 = pc()
        if k == 0:
            cov_b = SG.coverage_library(z, base4, rpts)[0]
        cand = np.nonzero(dist_to(nodes, rpts[cols]) <= COVER)[0]
        if len(cand):
            sub = done[np.ix_(cand, cols)]
            new_n = cand[~sub.any(axis=1)]
            part = sub.any(axis=1) & ~sub.all(axis=1)
            if len(new_n):
                cov[np.ix_(new_n, cols)] = SG.coverage_library(z, nodes[new_n], rpts[cols])
                done[np.ix_(new_n, cols)] = True
            if part.any():
                old_n = cand[part]
                mc = cols[~sub[part].all(axis=0)]
                cov[np.ix_(old_n, mc)] = SG.coverage_library(z, nodes[old_n], rpts[mc])
                done[np.ix_(old_n, mc)] = True
        t_cov.append(pc() - t0)
    t_cov = np.array(t_cov)

    sol = {}                                            # variant -> list of (n, m, sel, ncov)
    lazy_pairs = None
    tstep = {}
    full_G, full_T = None, None
    graph_variants = [v for v in variants if v != "lazy"]
    for v in graph_variants:
        keep = np.ones(len(nodes), bool) if v == "full" else (d_route <= int(v[4:]) / 2 + 1e-6)
        G, T = build_graph(z, nodes, base, keep)
        solve = graph_solver(G, nodes, cov, cov_b, rpts)
        res, ts = [], []
        for cols in W:
            t1 = pc()
            res.append(solve(cols))
            ts.append(pc() - t1)
        sol[v], tstep[v] = res, ts
        rows.append(dict(scene=idx, lattice=lat, variant=v, route=rkind, n_nodes=len(nodes), n_near=int(near.sum()),
                         n_keep=int(keep.sum()), n_steps=len(W), n_pairs=G["n_pairs"], n_rays=G["n_rays"],
                         t_nodes=t_nodes, t_pairs=T["pairs"], t_Lb=T["Lb"], t_bfs=T["bfs"], t_chain=T["chain"],
                         t_build=t_nodes + T["build"], t_cov_all=float(t_cov.sum()), t_cov_w0=float(t_cov[0]),
                         t_first=t_nodes + T["build"] + t_cov[0] + ts[0],
                         t_route=t_nodes + T["build"] + float(t_cov.sum()) + float(np.sum(ts)),
                         t_step_med_ms=step_med(t_cov, ts), n_fallback=0))
        if v == "full":
            full_G, full_T = G, T
            if check_build:                             # 计时版建图与 relay.build 逐项核对（64 m、第一个场景）
                R0 = RY.build(idx)
                chk["build_same"] = bool(np.array_equal(R0["nodes"], nodes) and np.array_equal(R0["A"], G["A"])
                                         and np.array_equal(R0["Lb"], G["Lb"]) and np.array_equal(R0["hop"], G["hop"])
                                         and np.array_equal(R0["cov"][done], cov[done]) and np.array_equal(R0["cov_b"], cov_b))
                del R0
        else:
            del G
    if "lazy" in variants:
        LZ = Lazy(z, nodes, base)
        res, ts, tl, newp = [], [], [], []
        n_fb, t_fb, fb_solve = 0, 0.0, None
        for cols in W:
            t1 = pc()
            r = LZ.solve(cov, cov_b, rpts, cols)
            if r is None:                               # 2 架以内无解：退回全图
                n_fb += 1
                if fb_solve is None:
                    tf = pc()
                    G = full_G
                    if G is None:
                        G, _ = build_graph(z, nodes, base, np.ones(len(nodes), bool))
                        t_fb += pc() - tf
                    else:
                        t_fb += full_T["build"]
                    fb_solve = graph_solver(G, nodes, cov, cov_b, rpts)
                n, m, sel, nc = fb_solve(cols)
                r = (n, m, sel, nc, 0)
            ts.append(pc() - t1)
            res.append(r[:4]); newp.append(r[4])
        sol["lazy"], tstep["lazy"] = res, ts
        lazy_pairs = newp
        rows.append(dict(scene=idx, lattice=lat, variant="lazy", route=rkind, n_nodes=len(nodes), n_near=int(near.sum()),
                         n_keep=len(nodes), n_steps=len(W), n_pairs=LZ.n_pairs, n_rays=LZ.n_rays, n_H1=len(LZ.H1),
                         n_pairs_first=newp[0], t_nodes=t_nodes, t_pairs=float("nan"), t_Lb=LZ.t_Lb,
                         t_bfs=0.0, t_chain=0.0, t_build=t_nodes + LZ.t_Lb, t_cov_all=float(t_cov.sum()),
                         t_cov_w0=float(t_cov[0]), t_first=t_nodes + LZ.t_Lb + t_cov[0] + ts[0],
                         t_route=t_nodes + LZ.t_Lb + float(t_cov.sum()) + float(np.sum(ts)) + t_fb,
                         t_step_med_ms=step_med(t_cov, ts), n_fallback=n_fb))
        del LZ
    full_G = None
    ref = "full" if "full" in sol else ("lazy" if "lazy" in sol else None)
    steps = []
    for k, cols in enumerate(W):
        r = dict(scene=idx, lattice=lat, step=k, n_cand=int((dist_to(nodes, rpts[cols]) <= COVER).sum()),
                 t_cov_ms=t_cov[k] * 1e3)
        for v in sol:
            n, m, sel, nc = sol[v][k]
            r[f"n_{v}"], r[f"m_{v}"], r[f"t_{v}_ms"] = n, m, (tstep[v][k] + t_cov[k]) * 1e3
        if lazy_pairs is not None:
            r["pairs_lazy"] = int(lazy_pairs[k])                # 这一步新算的视距点对（按需视距）
        steps.append(r)
    for row in rows:
        row["t_vis"] = t_vis
        row.update(chk)
    if ref is not None:                                 # 存参照解（E2 用）
        d = OUT / f"ref_L{lat}"
        d.mkdir(parents=True, exist_ok=True)
        S = sol[ref]
        sel = np.full((len(W), W_SEL), -1, np.int32)
        for k, (n, m, s, nc) in enumerate(S):
            sel[k, :len(s)] = s[:W_SEL]
        np.savez_compressed(d / f"terrain_{idx:04d}.npz", lattice=lat, solver=ref, nodes=nodes.astype(np.float32),
                            base=base.astype(np.float32), rpts=rpts.astype(np.float32),
                            win=np.array([(c[0], c[-1] + 1) for c in W], np.int32),
                            n_opt=np.array([s[0] for s in S], np.int16), m_opt=np.array([s[1] for s in S], np.float32),
                            opt_sel=sel, opt_ncov=np.array([s[3] for s in S], np.int8))
    return rows, steps


# ------------------------------------------------------------------ 环境信息
def cpu_name():
    try:
        if sys.platform.startswith("win"):
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "未知"


def load_snapshot():
    """GPU 占用和 CPU 占用的快照（尽力而为，查不到就写查不到）。计时如果是在 GPU 训练时测的，汇总里能看出来。"""
    s = []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        s.append("GPU " + (r.stdout.strip().replace("\n", "; ") or "查不到"))
    except Exception:
        s.append("GPU 查不到（没有 nvidia-smi）")
    try:
        import psutil
        s.append(f"CPU 总占用 {psutil.cpu_percent(interval=1.0):.0f}%")
    except Exception:
        pass
    return "，".join(s)


# ------------------------------------------------------------------ 汇总
def st(a, fmt="{:.2f}"):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return "—"
    return " / ".join(fmt.format(x) for x in (a.mean(), np.median(a), np.percentile(a, 95), a.max()))


def acc_stats(steps, v, ref):
    """v 相对 ref 的准确度（只算 ref 有可行方案的步）。"""
    R = [r for r in steps if f"n_{v}" in r and f"n_{ref}" in r and r[f"n_{ref}"] >= 0]
    if not R:
        return None
    nr = np.array([r[f"n_{ref}"] for r in R]); nv = np.array([r[f"n_{v}"] for r in R])
    mr = np.array([r[f"m_{ref}"] for r in R], float); mv = np.array([r[f"m_{v}"] for r in R], float)
    same = nv == nr
    gap = np.where(same & (nr >= 1), mv - mr, np.nan)
    full_opt = same & ((nr == 0) | (gap <= NEAR + 1e-6))
    equal = same & ((nr == 0) | (np.abs(gap) < 0.05))
    feas = nv >= 0
    g = gap[np.isfinite(gap)]
    return dict(n=len(R), same=same.mean() * 100, extra=float(np.mean((nv - nr)[feas])) if feas.any() else np.nan,
                infeas=int((~feas).sum()), gap_mean=g.mean() if len(g) else np.nan,
                gap_med=np.median(g) if len(g) else np.nan, gap_max=g.max() if len(g) else np.nan,
                full=full_opt.mean() * 100, equal=equal.mean() * 100)


def summarize(scene_rows, step_rows, lats, variants, quick, t_all, snap0, snap1):
    L = []
    W = L.append
    W(f"E3 裁剪版精确解  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式，数字不作数】" if quick else ""))
    W(f"CPU {cpu_name()}（{os.cpu_count()} 线程）；Python {platform.python_version()}；NumPy {np.__version__}；"
      f"视距采样点数 {K_LOS}；链路距离上限 {R_LINK:.0f} m")
    W(f"开始时 {snap0}；结束时 {snap1}")
    sc = sorted({r["scene"] for r in scene_rows})
    W(f"场景 {len(sc)} 个（{sc[0]}~{sc[-1]}）；求解器 {', '.join(NAME[v] for v in variants)}；点阵 {', '.join(f'{l} m' for l in lats)}")
    vis = [r["t_vis"] for r in scene_rows if r.get("t_vis") is not None and r["lattice"] == lats[0] and r["variant"] == variants[0]]
    W(f"本方法基站视域图（与点阵无关）：{st(vis)} s（均值 / 中位 / 95 分位 / 最长）；本方法每步耗时见 13_exact_timing")
    sec = iter("一二三四五六七八九十")
    for li, lat in enumerate(lats):
        SR = [r for r in scene_rows if r["lattice"] == lat]
        TR = [r for r in step_rows if r["lattice"] == lat]
        ref = "full" if "full" in variants else "lazy"
        W("")
        W(f"{next(sec)}、{lat} m 点阵" + ("（论文配置）" if lat == 64 else ("（嵌套：含全部 64 m 节点）" if lat == 32 else "（不嵌套，只看耗时）")))
        r0 = [r for r in SR if r["variant"] == variants[0]]
        W(f"   每个场景平均：候选 {np.mean([r['n_nodes'] for r in r0]):.0f} 个，其中离路线 {COVER:.0f} m 内 "
          f"{np.mean([r['n_near'] for r in r0]):.0f} 个；步数 {np.mean([r['n_steps'] for r in r0]):.1f}")
        W(f"   耗时取中位（秒，每步为毫秒）；准确度相对{NAME[ref]}，只算有可行方案的步")
        W(f"   {'求解器':8s}{'保留候选':>8s}{'视距点对':>10s}{'一次性建图':>10s}{'第一个布设':>10s}{'全程合计':>9s}{'每步':>8s}"
          f"{'架数相同':>9s}{'多用':>7s}{'无解':>5s}{'海拔差(均/中/最大)':>20s}{'完全最优':>9s}{'完全一致':>9s}")
        for v in variants:
            R = [r for r in SR if r["variant"] == v]
            if not R:
                continue
            a = acc_stats(TR, v, ref)
            pairs = np.mean([r["n_pairs"] for r in R])
            ps = f"{pairs/1e4:8.1f} 万"
            acc = (f"{a['same']:8.1f}%{a['extra']:7.2f}{a['infeas']:5d}  {a['gap_mean']:5.1f}/{a['gap_med']:4.1f}/{a['gap_max']:5.1f} m"
                   f"{a['full']:8.1f}%{a['equal']:8.1f}%") if a else ""
            W(f"   {NAME[v]:8s}{np.mean([r['n_keep'] for r in R]):8.0f}{ps:>10s}{np.median([r['t_build'] for r in R]):10.2f}"
              f"{np.median([r['t_first'] for r in R]):10.2f}{np.median([r['t_route'] for r in R]):9.1f}"
              f"{np.median([r['t_step_med_ms'] for r in R]):7.1f}ms{acc}")
        RL_ = [r for r in SR if r["variant"] == "lazy"]
        if RL_:
            W(f"   按需视距：基站直视的候选平均 {np.mean([r['n_H1'] for r in RL_]):.0f} 个；第一个布设要算的视距点对平均 "
              f"{np.mean([r['n_pairs_first'] for r in RL_])/1e4:.1f} 万；退回全图的步共 {int(np.sum([r['n_fallback'] for r in RL_]))} 步")
        RF = [r for r in SR if r["variant"] == "full"]
        if RF:
            W(f"   全图分项（中位，秒）：点阵+避障 {np.median([r['t_nodes'] for r in RF]):.2f}，两两视距 {np.median([r['t_pairs'] for r in RF]):.2f}，"
              f"连回基站 {np.median([r['t_Lb'] for r in RF]):.2f}，最少跳数 {np.median([r['t_bfs'] for r in RF]):.2f}，"
              f"中继链 {np.median([r['t_chain'] for r in RF]):.2f}；全程逐窗口补算的覆盖 {np.median([r['t_cov_all'] for r in RF]):.2f}，"
              f"其中第 1 个窗口 {np.median([r['t_cov_w0'] for r in RF]):.2f}")
        nr = [r[f"n_{ref}"] for r in TR]
        W(f"   最优架数分布（{NAME[ref]}）：{dict(zip(*[x.tolist() for x in np.unique(nr, return_counts=True)]))}")
    # 跨点阵：候选加密本身的好处
    if 64 in lats and 32 in lats:
        ref = "full" if "full" in variants else "lazy"
        A = {(r["scene"], r["step"]): r for r in step_rows if r["lattice"] == 64}
        B = {(r["scene"], r["step"]): r for r in step_rows if r["lattice"] == 32}
        keys = [k for k in A if k in B and A[k][f"n_{ref}"] >= 0 and B[k][f"n_{ref}"] >= 0]
        if keys:
            n64 = np.array([A[k][f"n_{ref}"] for k in keys]); n32 = np.array([B[k][f"n_{ref}"] for k in keys])
            m64 = np.array([A[k][f"m_{ref}"] for k in keys], float); m32 = np.array([B[k][f"m_{ref}"] for k in keys], float)
            same = (n64 == n32) & (n64 >= 1)
            dm = (m64 - m32)[same]
            W("")
            W(f"{next(sec)}、候选加密本身带来多少好处（32 m 的最优对 64 m 的最优，同一场景同一步，{len(keys)} 步）")
            W(f"   架数：32 m 更少的 {np.mean(n32 < n64)*100:.1f}%，相同的 {np.mean(n32 == n64)*100:.1f}%，更多的 {np.mean(n32 > n64)*100:.1f}%（嵌套点阵应为 0）")
            if len(dm):
                W(f"   架数相同且需要无人机的 {same.sum()} 步上，平均海拔降低（m）：均值 / 中位 / 95 分位 / 最大 = {st(dm, '{:.1f}')}")
                W(f"   降低超过 10 m（64 m 的最优按 32 m 的口径就不算完全最优）的步占 {np.mean(dm > NEAR)*100:.1f}%；"
                  f"降低超过 5 m 的占 {np.mean(dm > 5)*100:.1f}%")
            for v in variants:
                a = [r["n_pairs"] for r in scene_rows if r["lattice"] == 64 and r["variant"] == v]
                b = [r["n_pairs"] for r in scene_rows if r["lattice"] == 32 and r["variant"] == v]
                ta = [r["t_first"] for r in scene_rows if r["lattice"] == 64 and r["variant"] == v]
                tb = [r["t_first"] for r in scene_rows if r["lattice"] == 32 and r["variant"] == v]
                if a and b:
                    W(f"   {NAME[v]}：视距点对 64 -> 32 m 增长 {np.mean(b)/max(np.mean(a),1):.1f} 倍，第一个布设耗时增长 "
                      f"{np.median(tb)/max(np.median(ta),1e-9):.1f} 倍")
    W("")
    W(f"{next(sec)}、正确性校验")
    chk = [r for r in scene_rows if "build_same" in r]
    if chk:
        W(f"   64 m 全图与 relay.build 逐项一致（第一个场景）：{'是' if chk[0]['build_same'] else '否'}")
    for lat in lats:
        TR = [r for r in step_rows if r["lattice"] == lat]
        if "full" in variants and "lazy" in variants:
            m = [r for r in TR if r["n_full"] >= 0]
            ok = sum(1 for r in m if r["n_lazy"] == r["n_full"] and (r["n_full"] == 0 or abs(r["m_lazy"] - r["m_full"]) < 1e-6))
            bad = sum(1 for r in TR if r["n_full"] < 0 and r["n_lazy"] >= 0)
            W(f"   {lat} m：按需视距与全图的架数和平均海拔一致 {ok}/{len(m)} 步；全图无解而按需视距有解的 {bad} 步（应为 0）")
    ds = [r for r in scene_rows if "ds_n_ok" in r]
    if ds:
        W(f"   64 m 精确解与数据集 data\\relay_ds_v2 的最优标签一致：架数 {sum(r['ds_n_ok'] for r in ds)}/{sum(r['ds_n'] for r in ds)} 步，"
          f"平均海拔 {sum(r['ds_m_ok'] for r in ds)}/{sum(r['ds_n'] for r in ds)} 步（{len(ds)} 个场景有数据集文件）")
    else:
        W("   没有找到 data\\relay_ds_v2 的对应文件，跳过与数据集标签的核对")
    W("")
    W(f"本次运行用时 {t_all/60:.1f} 分钟（续跑时只算新场景）")
    return L


def check_dataset(idx, steps, ref):
    f = RA.DS2 / f"terrain_{idx:04d}.npz"
    if not f.exists() or not steps or f"n_{ref}" not in steps[0]:
        return {}
    d = np.load(f)
    n_ds, m_ds = d["n_opt"], d["m_opt"]
    if len(n_ds) != len(steps):
        return dict(ds_n=len(steps), ds_n_ok=0, ds_m_ok=0)
    n_ok = sum(int(r[f"n_{ref}"] == int(n_ds[k])) for k, r in enumerate(steps))
    m_ok = sum(int(r[f"n_{ref}"] <= 0 or abs(r[f"m_{ref}"] - float(m_ds[k])) < 0.05) for k, r in enumerate(steps))
    return dict(ds_n=len(steps), ds_n_ok=n_ok, ds_m_ok=m_ok)


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader(); w.writerows(rows)


def to_py(o):
    if isinstance(o, dict):
        return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑 2 个测试场景，确认能跑")
    ap.add_argument("--scenes", default=None, help="例如 270-299；默认用 config.yaml 里的测试集")
    ap.add_argument("--lattices", default="64,32", help="点阵间距，逗号分隔，默认 64,32")
    ap.add_argument("--variants", default="full,corr1000,corr600,lazy", help="求解器，默认四种都跑")
    ap.add_argument("--widths", default=None, help="走廊宽度（m），例如 600,1000；给了就覆盖 --variants 里的走廊")
    ap.add_argument("--fresh", action="store_true", help="不用缓存，全部重算")
    args = ap.parse_args()
    lats = [int(x) for x in args.lattices.split(",") if x.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if args.widths:
        variants = [v for v in variants if not v.startswith("corr")]
        variants = [v for v in variants if v == "full"] + [f"corr{int(w)}" for w in sorted(
            [int(x) for x in args.widths.split(",")], reverse=True)] + [v for v in variants if v == "lazy"]
    for v in variants:
        if v not in NAME:
            NAME[v] = f"走廊{v[4:]}"
    if args.scenes:
        a, b = (args.scenes.split("-") + [None])[:2]
        ids = list(range(int(a), int(b) + 1)) if b else [int(a)]
    else:
        ids = list(range(TC["test"][0], TC["test"][1] + 1))
    ids = [i for i in ids if (ROOT / "data" / "scenes" / f"terrain_{i:04d}" / "meta.json").exists()]
    if args.quick:
        ids = ids[:2]
    if not ids:
        print("没有找到场景（data\\scenes），先运行 scene_gen.py"); raise SystemExit(1)
    cache = OUT / "cache"
    if args.fresh and OUT.exists():
        shutil.rmtree(cache, ignore_errors=True)
    cache.mkdir(parents=True, exist_ok=True)
    tag = "_".join(variants)
    snap0 = load_snapshot()
    print(f"场景 {ids[0]}~{ids[-1]}，共 {len(ids)} 个；点阵 {lats}；求解器 {variants}；结果写到 {OUT}", flush=True)
    print(f"开始时 {snap0}", flush=True)
    scene_rows, step_rows = [], []
    t_start = pc()
    todo = [(i, l) for l in lats for i in ids]
    n_new, t_new, checked = 0, 0.0, False
    for j, (idx, lat) in enumerate(todo):
        cf = cache / f"terrain_{idx:04d}_L{lat}_{tag}.json"
        if cf.exists():
            d = json.loads(cf.read_text(encoding="utf-8"))
            scene_rows += d["rows"]; step_rows += d["steps"]
            continue
        t0 = pc()
        t_vis = None
        if lat == lats[0]:
            z = CV.load_scene(idx)[0]
            _, _, rp = load_route(idx)
            b0 = rp[0]
            base = np.array([b0[0], b0[1], SG.sample_dem(z, b0[0], b0[1]) + RL["base_mast"]])
            t1 = pc(); RA.base_vis_map(z, base); t_vis = pc() - t1
        do_check = (lat == 64 and "full" in variants and not checked and n_new == 0)
        rows, steps = run_one(idx, lat, variants, check_build=do_check, t_vis=t_vis)
        checked = checked or do_check
        if lat == 64:
            ds = check_dataset(idx, steps, "full" if "full" in variants else "lazy")
            for r in rows:
                r.update(ds)
        cf.write_text(json.dumps(to_py(dict(rows=rows, steps=steps)), ensure_ascii=False), encoding="utf-8")
        scene_rows += rows; step_rows += steps
        n_new += 1; t_new += pc() - t0
        left = sum(1 for (i2, l2) in todo[j + 1:] if not (cache / f"terrain_{i2:04d}_L{l2}_{tag}.json").exists())
        same_lat = [pc() - t0]
        R = {r["variant"]: r for r in rows}
        msg = "，".join(f"{NAME[v]} {R[v]['t_first']:.2f} s（{R[v]['n_pairs']/1e4:.1f} 万对）" for v in variants if v in R)
        print(f"  terrain_{idx:04d} {lat} m：候选 {rows[0]['n_nodes']}；第一个布设 {msg}；本场景 {same_lat[0]:.0f} s；"
              f"已用 {(pc()-t_start)/60:.1f} 分钟，还剩 {left} 个", flush=True)
    snap1 = load_snapshot()
    write_csv(OUT / "per_scene.csv", scene_rows)
    write_csv(OUT / "per_step.csv", step_rows)
    L = summarize(scene_rows, step_rows, lats, variants, args.quick, pc() - t_start, snap0, snap1)
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
