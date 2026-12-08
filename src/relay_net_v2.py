"""布设网络的解码 v2。

由 relay_net.py 改来，relay_net.py 本身不动。改了什么：
  1. decode_v2：与 relay_net.decode 规则完全相同（同样的候选、同样的覆盖与连通判定、同样按分数和挑方案），
     但把"逐个组合检查"改成向量化枚举，候选数放大到 24、48 时也只要几十毫秒。
     只对覆盖候选算道路覆盖（中继候选的覆盖本来就不计入），结果不变。
  2. decode_adaptive：兜底解码。先用前 6 个候选，找不到可行方案就把候选数翻倍（6 -> 12 -> 24 -> 48），
     保证绝大多数步都有解；报告最终用到的候选数和累计耗时。
  3. rank_of_first_opt：网络排名里第一个最优覆盖位排在第几（不做视距检查，纯看排序质量）。
Scene、数据读取等沿用 relay_net。
"""
import itertools
import time
from functools import lru_cache

import numpy as np

import relay_net as RN
import scene_gen as SG

KS_ADAPT = (6, 12, 24, 48)


@lru_cache(maxsize=None)
def _combos(n, r):
    return np.array(list(itertools.combinations(range(n), r)), dtype=np.int32).reshape(-1, r)


def _window(sc, k):
    w0, w1 = sc.win[k]
    return sc.rpts[w0:w1]


def allowed_mask(sc, k, cover_dist):
    """覆盖无人机允许的节点：离窗口道路水平距离 <= cover_dist。"""
    wp = _window(sc, k)
    d = np.min(np.hypot(sc.nodes[:, 0:1] - wp[None, :, 0], sc.nodes[:, 1:2] - wp[None, :, 1]), axis=1)
    return d <= cover_dist


def rank_of_first_opt(sc, k, cover_score, cover_dist):
    """允许区域内按网络分数排序，第一个最优覆盖位（标签 >= 0.99）的名次（从 0 起）。无最优覆盖位返回 -1。"""
    lab = sc.cover_lab[k]
    m = allowed_mask(sc, k, cover_dist)
    idx = np.nonzero(m)[0]
    if len(idx) == 0 or not (lab[idx] >= 0.99).any():
        return -1
    order = idx[np.argsort(-cover_score[idx], kind="stable")]
    return int(np.argmax(lab[order] >= 0.99))


def relay_hit(sc, k, relay_score, kr):
    """前 kr 个中继候选里是否至少有一个在某个最优方案的中继链上（只对有中继标签的步有意义）。"""
    lab = sc.relay_lab[k]
    if lab.sum() == 0:
        return -1
    top = np.argsort(-relay_score, kind="stable")[:kr]
    return int(lab[top].any())


def _base_setup(sc, k, z_full, cfg):
    import relay as RY
    U, RL = cfg["uav"], cfg["relay"]
    wp = _window(sc, k)
    need = int(np.ceil(U["target"] * len(wp) - 1e-9))
    base4 = np.array([[sc.base[0], sc.base[1], sc.base[2], RL["base_mast"]]])
    cov_b = SG.coverage_library(z_full, base4, wp)[0]
    return RY, U, RL, wp, need, cov_b


def decode_v2(sc, k, cover_score, relay_score, z_full, cfg, kc=6, kr=6, max_n=3, _pre=None):
    """规则同 relay_net.decode。返回 (N, 选中的节点, 用时秒)；N = -1 表示 max_n 架以内找不到可行方案。"""
    t0 = time.time()
    RY, U, RL, wp, need, cov_b = _pre if _pre is not None else _base_setup(sc, k, z_full, cfg)
    if cov_b.sum() >= need:
        return 0, [], time.time() - t0
    d = np.min(np.hypot(sc.nodes[:, 0:1] - wp[None, :, 0], sc.nodes[:, 1:2] - wp[None, :, 1]), axis=1)
    cs = np.where(d <= RL["cover_dist"], cover_score, -np.inf)
    covers = [int(i) for i in np.argsort(-cs)[:kc] if np.isfinite(cs[i])]
    relays = [int(i) for i in np.argsort(-relay_score)[:kr] if int(i) not in covers]
    pool = covers + relays
    n_pool, n_cov = len(pool), len(covers)
    if n_cov == 0:
        return -1, [], time.time() - t0
    P = sc.nodes[pool]
    # 道路覆盖：只算覆盖候选；中继候选的覆盖不计入（与 v1 相同）
    cov = np.zeros((n_pool, len(wp)), bool)
    cov[:n_cov] = SG.coverage_library(z_full, P[:n_cov], wp)
    is_cover = np.arange(n_pool) < n_cov
    # 链路：候选 + 指挥所（最后一个）
    pts = np.vstack([P[:, :3], sc.base[None, :3]])
    n = len(pts)
    I, J = np.triu_indices(n, 1)
    dist = np.linalg.norm(pts[I] - pts[J], axis=1)
    ok = dist <= RY.R_LINK
    link = np.zeros((n, n), bool)
    if ok.any():
        los = RY.air_los(z_full, pts[I[ok]], pts[J[ok]], RL["los_samples"])
        link[I[ok][los], J[ok][los]] = True
    link |= link.T
    score = np.concatenate([cs[covers], relay_score[relays]])
    bits = np.packbits(cov, axis=1)                        # [n_pool, B] uint8
    base_bits = np.packbits(cov_b)
    B = n - 1
    for N in range(1, min(max_n, n_pool) + 1):
        C = _combos(n_pool, N)                             # 与 itertools.combinations 顺序相同
        has_cover = is_cover[C].any(axis=1)
        U_ = np.bitwise_or.reduce(bits[C], axis=1) | base_bits[None, :]
        cnt = np.bitwise_count(U_).sum(axis=1, dtype=np.int32)
        cand = np.nonzero(has_cover & (cnt >= need))[0]
        if len(cand) == 0:
            continue
        Cc = C[cand]
        idx = np.concatenate([Cc, np.full((len(Cc), 1), B, np.int32)], axis=1)   # 子集 + 指挥所
        A = link[idx[:, :, None], idx[:, None, :]]                               # [T, N+1, N+1]
        r = np.zeros(idx.shape, bool); r[:, -1] = True                          # 从指挥所出发
        for _ in range(N):
            r = r | np.any(r[:, :, None] & A, axis=1)
        feas = r.all(axis=1)
        if feas.any():
            fi = np.nonzero(feas)[0]
            s = score[Cc[fi]].sum(axis=1)
            best = fi[int(np.argmax(s))]                                         # 并列取第一个（同 v1）
            return N, [pool[j] for j in Cc[best]], time.time() - t0
    return -1, [], time.time() - t0


def decode_adaptive(sc, k, cover_score, relay_score, z_full, cfg, ks=KS_ADAPT, max_n=3):
    """逐级扩大候选数：找到可行方案就停。返回 (N, 选中节点, 累计用时秒, 最终候选数)。"""
    t0 = time.time()
    pre = _base_setup(sc, k, z_full, cfg)
    t_all = time.time() - t0                               # 指挥所覆盖只算一次，计入耗时
    for kk in ks:
        n, sel, t = decode_v2(sc, k, cover_score, relay_score, z_full, cfg, kc=kk, kr=kk, max_n=max_n, _pre=pre)
        t_all += t
        if n >= 0:
            return n, sel, t_all, kk
    return -1, [], t_all, ks[-1]
