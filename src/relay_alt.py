"""姊妹篇第二版（海拔目标）的公共部分：标签、数据读取、解码、高度调整。新文件，旧脚本都不动。

问题定义（2026-11-15 与用户商定）：
  硬约束  窗口道路 95% 覆盖；全部无人机经视距链路连回指挥所；离地高度 30~50 m；避障。
  第一目标  架数最少。
  第二目标  架数相同时，平均海拔（绝对飞行高度）最低：贴着山谷飞，不冒到山头上。
  高度调整  位置定好后，在约束仍满足的前提下，逐架把离地高度以 5 m 一步往 30 m 降（同城市篇）。
选位置时无人机都在离地 50 m（上限），所以第二目标就是"所在地面越低越好"。

被 relay_dataset_v2.py、train_relay_v2.py、eval_relay_v3.py 调用。
"""
import time
from pathlib import Path

import numpy as np
import yaml

import convoy as CV
import relay as RY
import relay_net as RN
import relay_net_v2 as R2
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
U, RL, C = CFG["uav"], CFG["relay"], CFG["convoy"]
DS2 = ROOT / "data" / "relay_ds_v2"

TAU_ALT = 20.0       # 软标签里海拔差的尺度（m）：架数最优、但平均海拔高 20 m 的位置，标签从 1 降到约 0.68
NEAR_OPT = 10.0      # 架数相同、平均海拔比最优高不超过 10 m，算"最优"（评估和中继标签用）
AGL_MAX = float(RL["agl"])   # 50 m，选位置时的离地高度
AGL_MIN = 30.0
AGL_STEP = 5.0
BIG = 1e5            # 字典序编码：架数 * BIG + 海拔之和
KS_ADAPT = (6, 12, 24, 48)


# ------------------------------------------------------------------ 最少跳数链里，海拔之和最小的那条
def chain_alt(S):
    """返回 cost[v]：从 v 沿最少跳数链连回指挥所时，链上各机（含 v）海拔之和的最小值；pred[v]：链上下一架。"""
    hop, A = S["hop"], S["A"]
    alt = S["nodes"][:, 2].astype(np.float64)
    n = len(alt)
    cost, pred = np.full(n, np.inf), np.full(n, -1)
    fin = np.isfinite(hop)
    if not fin.any():
        return cost, pred
    cur = np.nonzero(hop == 1)[0]
    cost[cur] = alt[cur]
    for h in range(2, int(hop[fin].max()) + 1):
        prev, cur = np.nonzero(hop == h - 1)[0], np.nonzero(hop == h)[0]
        if len(cur) == 0:
            continue
        M = np.where(A[np.ix_(prev, cur)], cost[prev][:, None], np.inf)
        j = np.argmin(M, axis=0)
        cost[cur] = alt[cur] + M[j, np.arange(len(cur))]
        pred[cur] = prev[j]
    return cost, pred


def chain2(pred, u):
    out = [int(u)]
    while pred[out[-1]] != -1:
        out.append(int(pred[out[-1]]))
    return out                                        # u, 中继…, 直连指挥所的那一架


def _need(cols):
    return int(np.ceil(U["target"] * len(cols) - 1e-9))


# ------------------------------------------------------------------ 每一步的标签（最优方法）
def step_labels_alt(S, cols, cost, pred):
    """先架数最少、再平均海拔最低。返回 dict。
    cover_n[u] / cover_m[u]：以 u 为覆盖无人机时能达到的最好方案的架数 / 平均海拔（不可行为 -1 / nan）。
    架数按"两条中继链不共用"计，是上界（同 v1）。"""
    nodes, hop, A = S["nodes"], S["hop"], S["A"]
    alt = nodes[:, 2].astype(np.float64)
    M = len(nodes)
    out = dict(n_opt=-1, m_opt=np.nan, cover_lab=np.zeros(M, np.float32), relay_lab=np.zeros(M, np.uint8),
               cover_n=np.full(M, -1, np.int8), cover_m=np.full(M, np.nan, np.float32), opt_cov=[], opt_rel=[],
               n_near=0, n_tie=0, spread=np.nan)
    need = _need(cols)
    base_cov = S["cov_b"][cols]
    if base_cov.sum() >= need:
        out["n_opt"] = 0
        return out
    w = S["rpts"][cols]
    dmin = np.min(np.hypot(nodes[:, 0:1] - w[None, :, 0], nodes[:, 1:2] - w[None, :, 1]), axis=1)
    cand = np.nonzero((dmin <= RL["cover_dist"]) & np.isfinite(hop))[0]
    if len(cand) == 0:
        return out
    cw = S["cov"][np.ix_(cand, cols)] | base_cov[None, :]
    hc, cc, ac = hop[cand], cost[cand], alt[cand]
    key1 = np.where(cw.sum(axis=1) >= need, hc * BIG + cc, np.inf)              # 一架覆盖 + 它的链
    a = CV.pack(cw)
    ok = np.bitwise_count(a[:, None] | a[None, :]) >= need
    Auv = A[np.ix_(cand, cand)]
    k_qu = (1 + hc[:, None]) * BIG + cc[:, None] + ac[None, :]                   # 两架互通，用 u 的链
    k_qv = (1 + hc[None, :]) * BIG + cc[None, :] + ac[:, None]                   # 两架互通，用 v 的链
    k_sep = (hc[:, None] + hc[None, :]) * BIG + cc[:, None] + cc[None, :]        # 各自一条链
    key2 = np.where(Auv, np.minimum(k_qu, k_qv), k_sep)
    key2 = np.where(ok, key2, np.inf)
    np.fill_diagonal(key2, np.inf)
    bp, partner = key2.min(axis=1), key2.argmin(axis=1)
    key_u = np.minimum(key1, bp)
    kmin = key_u.min()
    if not np.isfinite(kmin):
        return out
    n_opt = int(kmin // BIG)
    m_opt = (kmin - n_opt * BIG) / n_opt
    fin = np.isfinite(key_u)
    Nu = (key_u[fin] // BIG).astype(int)
    mu = (key_u[fin] - Nu * BIG) / Nu
    out["cover_n"][cand[fin]] = Nu
    out["cover_m"][cand[fin]] = mu
    out["cover_lab"][cand[fin]] = 0.4 ** (Nu - n_opt) * (0.5 + 0.5 * np.exp(-np.maximum(0.0, mu - m_opt) / TAU_ALT))

    def solution(ki):
        u = int(cand[ki])
        if key1[ki] <= bp[ki]:
            ch = chain2(pred, u)
            return [u], ch[1:]
        kv = int(partner[ki]); v = int(cand[kv])
        if Auv[ki, kv]:
            q = u if k_qu[ki, kv] <= k_qv[ki, kv] else v
            rel = [x for x in chain2(pred, q)[1:] if x not in (u, v)]
        else:
            rel = [x for x in chain2(pred, u)[1:] + chain2(pred, v)[1:] if x not in (u, v)]
        return [u, v], list(dict.fromkeys(rel))

    fi = np.nonzero(fin)[0]
    tie = fi[Nu == n_opt]
    near = fi[(Nu == n_opt) & (mu - m_opt <= NEAR_OPT)]
    for ki in near:
        _, rel = solution(ki)
        out["relay_lab"][rel] = 1
    ko = int(np.argmin(key_u))
    out["opt_cov"], out["opt_rel"] = solution(ko)
    out.update(n_opt=n_opt, m_opt=float(m_opt), n_near=len(near), n_tie=len(tie),
               spread=float(mu[Nu == n_opt].max() - m_opt))
    return out


def escort_alt(S, cols, cost, pred):
    """沿路伴随（同 relay.escort_step 的布法），中继链取最少跳数里海拔最低的那条。返回 (N, 覆盖节点, 中继节点)。"""
    nodes, hop, A = S["nodes"], S["hop"], S["A"]
    alt = nodes[:, 2]
    w = S["rpts"][cols]
    base_cov = S["cov_b"][cols]
    need = _need(cols)
    if base_cov.sum() >= need:
        return 0, [], []

    def above(q):
        p = w[int(q * (len(w) - 1))]
        return int(np.argmin(np.hypot(nodes[:, 0] - p[0], nodes[:, 1] - p[1])))

    m = above(0.5)
    if np.isfinite(hop[m]) and (S["cov"][m, cols] | base_cov).sum() >= need:
        ch = chain2(pred, m)
        return len(ch), [m], ch[1:]
    u, v = above(0.25), above(0.75)
    if not (np.isfinite(hop[u]) and np.isfinite(hop[v])):
        return -1, [], []
    if (np.any(S["cov"][np.ix_([u, v], cols)], axis=0) | base_cov).sum() < need:
        return -1, [], []
    covs = list(dict.fromkeys([u, v]))
    if A[u, v]:
        q = u if (hop[u], cost[u] + alt[v]) <= (hop[v], cost[v] + alt[u]) else v
        rel = [x for x in chain2(pred, q)[1:] if x not in covs]
    else:
        rel = [x for x in chain2(pred, u)[1:] + chain2(pred, v)[1:] if x not in covs]
    rel = list(dict.fromkeys(rel))
    return len(covs) + len(rel), covs, rel


def base_vis_map(z, base):
    """网络的第 4 个输入通道：核心区每个 8 m 格子上方离地 50 m 处，能否与指挥所视距直通（且在链路距离内）。
    只是从指挥所做一次视域扫描，成本与格子数成正比。"""
    c = -SG.HALF_CORE + SG.CELL * (np.arange(SG.NC) + 0.5)
    X, Y = np.meshgrid(c, c)                                   # [iy, ix]
    zg = SG.sample_dem(z, X.ravel(), Y.ravel())
    Q = np.stack([X.ravel(), Y.ravel(), zg + AGL_MAX], 1)
    d = np.linalg.norm(Q - base[None], axis=1)
    m = d <= RY.R_LINK
    v = np.zeros(len(Q), bool)
    v[m] = RY.air_los(z, np.repeat(base[None], m.sum(), 0), Q[m], RL["los_samples"])
    return v.reshape(SG.NC, SG.NC)


# ------------------------------------------------------------------ 数据读取
class SceneV2(RN.Scene):
    """读 data\\relay_ds_v2 的场景。sample() 返回 (输入, 标签, 覆盖损失的掩码)。"""

    def __init__(self, idx):
        d = np.load(DS2 / f"terrain_{idx:04d}.npz")
        self.idx = idx
        z = d["dem_core"]
        zc = 0.25 * (z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:])
        self.terrain = ((zc - zc.min()) / 200.0).astype(np.float32)
        self.nodes, self.base, self.rpts = d["nodes"], d["base"], d["rpts"]
        self.win, self.n_opt, self.n_esc, self.m_opt = d["win"], d["n_opt"], d["n_esc"], d["m_opt"]
        self.cover_lab, self.relay_lab = d["cover_lab"].astype(np.float32), d["relay_lab"].astype(np.float32)
        self.cover_n, self.cover_m = d["cover_n"], d["cover_m"].astype(np.float32)
        self.opt_sel, self.opt_ncov = d["opt_sel"], d["opt_ncov"]
        self.esc_sel, self.esc_ncov = d["esc_sel"], d["esc_ncov"]
        self.base_vis = d["base_vis"].astype(np.float32)
        self.kx, self.ky = RN.node_block(self.nodes)
        yy, xx = np.mgrid[0:SG.NC, 0:SG.NC]
        bx, by = (self.base[0] + RN.H) / RN.CELL - 0.5, (self.base[1] + RN.H) / RN.CELL - 0.5
        self.base_map = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * 2.0 ** 2)).astype(np.float32)

    def allowed(self, k):
        return R2.allowed_mask(self, k, RL["cover_dist"])

    def near_opt(self, k):
        return (self.cover_n[k] == self.n_opt[k]) & (self.cover_m[k] - self.m_opt[k] <= NEAR_OPT)

    def sample(self, k, vis=False):
        ch = [self.terrain, self.window_mask(k), self.base_map] + ([self.base_vis] if vis else [])
        x = np.stack(ch)
        y = np.stack([self.node_map(self.cover_lab[k]), self.node_map(self.relay_lab[k])])
        mask = self.node_map(self.allowed(k).astype(np.float32))
        return x, y, mask

    def sel(self, k, which="opt"):
        s = self.opt_sel[k] if which == "opt" else self.esc_sel[k]
        nc = int(self.opt_ncov[k] if which == "opt" else self.esc_ncov[k])
        return [int(i) for i in s if i >= 0], nc


# ------------------------------------------------------------------ 解码：先架数最少，再平均海拔最低
def decode_alt(sc, k, cover_score, relay_score, z_full, kc=6, kr=6, max_n=3, _pre=None):
    """候选与可行性判定同 relay_net_v2.decode_v2；在可行方案里先取架数最少，再取海拔之和最小（再并列按分数和）。
    返回 (N, 节点列表[覆盖在前], 覆盖架数, 用时秒)；N = -1 表示找不到可行方案。"""
    t0 = time.time()
    _, _, _, wp, need, cov_b = _pre if _pre is not None else R2._base_setup(sc, k, z_full, CFG)
    if cov_b.sum() >= need:
        return 0, [], 0, time.time() - t0
    d = np.min(np.hypot(sc.nodes[:, 0:1] - wp[None, :, 0], sc.nodes[:, 1:2] - wp[None, :, 1]), axis=1)
    cs = np.where(d <= RL["cover_dist"], cover_score, -np.inf)
    covers = [int(i) for i in np.argsort(-cs)[:kc] if np.isfinite(cs[i])]
    relays = [int(i) for i in np.argsort(-relay_score)[:kr] if int(i) not in covers]
    pool = covers + relays
    n_pool, n_cov = len(pool), len(covers)
    if n_cov == 0:
        return -1, [], 0, time.time() - t0
    P = sc.nodes[pool]
    cov = np.zeros((n_pool, len(wp)), bool)
    cov[:n_cov] = SG.coverage_library(z_full, P[:n_cov], wp)
    is_cover = np.arange(n_pool) < n_cov
    pts = np.vstack([P[:, :3], sc.base[None, :3]])
    n = len(pts)
    I, J = np.triu_indices(n, 1)
    ok = np.linalg.norm(pts[I] - pts[J], axis=1) <= RY.R_LINK
    link = np.zeros((n, n), bool)
    if ok.any():
        los = RY.air_los(z_full, pts[I[ok]], pts[J[ok]], RL["los_samples"])
        link[I[ok][los], J[ok][los]] = True
    link |= link.T
    score = np.concatenate([cs[covers], relay_score[relays]])
    alt = P[:, 2].astype(np.float64)
    bits, base_bits, B = np.packbits(cov, axis=1), np.packbits(cov_b), n - 1
    for N in range(1, min(max_n, n_pool) + 1):
        Cm = R2._combos(n_pool, N)
        Uo = np.bitwise_or.reduce(bits[Cm], axis=1) | base_bits[None, :]
        cnt = np.bitwise_count(Uo).sum(axis=1, dtype=np.int32)
        cand = np.nonzero(is_cover[Cm].any(axis=1) & (cnt >= need))[0]
        if len(cand) == 0:
            continue
        Cc = Cm[cand]
        idx = np.concatenate([Cc, np.full((len(Cc), 1), B, np.int32)], axis=1)
        A = link[idx[:, :, None], idx[:, None, :]]
        r = np.zeros(idx.shape, bool); r[:, -1] = True
        for _ in range(N):
            r = r | np.any(r[:, :, None] & A, axis=1)
        feas = r.all(axis=1)
        if feas.any():
            fi = np.nonzero(feas)[0]
            o = np.lexsort((-score[Cc[fi]].sum(axis=1), alt[Cc[fi]].sum(axis=1)))
            ch = Cc[fi[o[0]]]
            cv = [pool[j] for j in ch if is_cover[j]]
            rl = [pool[j] for j in ch if not is_cover[j]]
            return N, cv + rl, len(cv), time.time() - t0
    return -1, [], 0, time.time() - t0


def decode_alt_adaptive(sc, k, cover_score, relay_score, z_full, ks=KS_ADAPT):
    """兜底：候选数从 6 起逐级翻倍，找到可行方案就停。返回 (N, 节点, 覆盖架数, 累计用时秒, 最终候选数)。"""
    t0 = time.time()
    pre = R2._base_setup(sc, k, z_full, CFG)
    t_all = time.time() - t0
    for kk in ks:
        n, sel, nc, t = decode_alt(sc, k, cover_score, relay_score, z_full, kc=kk, kr=kk, _pre=pre)
        t_all += t
        if n >= 0:
            return n, sel, nc, t_all, kk
    return -1, [], 0, t_all, ks[-1]


# ------------------------------------------------------------------ 高度调整
def _links(z, pts):
    n = len(pts)
    I, J = np.triu_indices(n, 1)
    ok = np.linalg.norm(pts[I] - pts[J], axis=1) <= RY.R_LINK
    L = np.zeros((n, n), bool)
    if ok.any():
        los = RY.air_los(z, pts[I[ok]], pts[J[ok]], RL["los_samples"])
        L[I[ok][los], J[ok][los]] = True
    return L | L.T


def _connected(L):
    n = len(L)
    seen, st = {n - 1}, [n - 1]
    while st:
        u = st.pop()
        for v in np.nonzero(L[u])[0]:
            if v not in seen:
                seen.add(int(v)); st.append(int(v))
    return len(seen) == n


def adjust_altitude(sc, k, z_full, sel, ncov):
    """位置不动，逐步把离地高度以 5 m 一步往 30 m 降：每一轮在"降了仍满足覆盖、连通、避障"的无人机里，
    降海拔最高的那一架；没有能降的就停。返回 (各机离地高度, 各机海拔)。sel 前 ncov 个是覆盖无人机。"""
    if not sel:
        return np.array([]), np.array([])
    P = sc.nodes[sel].astype(np.float64)
    xy, zg = P[:, :2], P[:, 2] - P[:, 3]
    agl = P[:, 3].copy()
    w0, w1 = sc.win[k]
    wp = sc.rpts[w0:w1].astype(np.float64)
    zr = SG.sample_dem(z_full, wp[:, 0], wp[:, 1]) + U["rx_h"]
    need = int(np.ceil(U["target"] * len(wp) - 1e-9))
    base = sc.base.astype(np.float64)
    cov_b = SG.coverage_library(z_full, np.array([[base[0], base[1], base[2], RL["base_mast"]]]), wp)[0]
    nh = SG.min_visible_height(z_full, xy[:ncov], wp, zr) if ncov else np.zeros((0, len(wp)))
    lam = 3e8 / U["freq"]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    r = U["clear_r"]
    gmax = np.max([np.maximum(zg, SG.sample_dem(z_full, xy[:, 0] + rr * np.cos(a), xy[:, 1] + rr * np.sin(a)))
                   for rr in (r / 2, r) for a in ang], axis=0)

    def cov_ok(ag):
        if ncov == 0:
            return cov_b.sum() >= need
        zz = zg[:ncov] + ag[:ncov]
        dist = np.sqrt((xy[:ncov, 0:1] - wp[None, :, 0]) ** 2 + (xy[:ncov, 1:2] - wp[None, :, 1]) ** 2
                       + (zz[:, None] - zr[None, :]) ** 2)
        vis = (zz[:, None] >= nh) & (-20 * np.log10(4 * np.pi * dist / lam) >= U["th_db"])
        return (vis.any(axis=0) | cov_b).sum() >= need

    def conn_ok(ag):
        pts = np.vstack([np.column_stack([xy, zg + ag]), base[None]])
        return _connected(_links(z_full, pts))

    if not (cov_ok(agl) and conn_ok(agl)):
        return agl, zg + agl                                   # 理论上不会发生：原方案在 50 m 可行
    while True:
        moved = False
        for i in np.argsort(-(zg + agl)):                      # 先试海拔最高的
            a = agl[i] - AGL_STEP
            if a < AGL_MIN - 1e-6 or not (gmax[i] < zg[i] + a - U["clear_dh"]):
                continue
            t = agl.copy(); t[i] = a
            if (i >= ncov or cov_ok(t)) and conn_ok(t):
                agl = t; moved = True
                break
        if not moved:
            break
    return agl, zg + agl
