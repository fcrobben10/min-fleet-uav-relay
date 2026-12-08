"""布设网络：数据读取、网络、解码（不依赖 torch 的部分可单独使用）。

输入 3 通道（256x256，8 m 格子，核心区）：
  0 地形相对高度 (z - z_min) / 200
  1 窗口道路掩码（窗口内路点所在格子及其 8 邻域）
  2 指挥所位置（σ = 2 格的高斯斑）
输出 2 通道（logits）：
  0 覆盖位价值图   标签 = exp(-(N_u - N_opt))，按 64 m 节点块铺开
  1 中继位图       标签 = 节点在某个最优方案的中继链上
"""
import itertools
import time
from pathlib import Path

import numpy as np

import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "data" / "relay_ds"
NC, CELL, H = SG.NC, SG.CELL, SG.HALF_CORE
BLK = 8                                   # 64 m 节点 = 8x8 个 8 m 格子


def to_px(x):
    return np.clip(((np.asarray(x) + H) / CELL).astype(int), 0, NC - 1)


def node_block(nodes):
    kx = np.clip(np.round((nodes[:, 0] + H - 32) / 64).astype(int), 0, NC // BLK - 1)
    ky = np.clip(np.round((nodes[:, 1] + H - 32) / 64).astype(int), 0, NC // BLK - 1)
    return kx, ky


class Scene:
    """一个场景的全部样本（只存节点级标签，输入/标签图按需现画）。"""

    def __init__(self, idx):
        d = np.load(DS / f"terrain_{idx:04d}.npz")
        self.idx = idx
        z = d["dem_core"]
        zc = 0.25 * (z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:])
        self.terrain = ((zc - zc.min()) / 200.0).astype(np.float32)
        self.nodes, self.base, self.rpts = d["nodes"], d["base"], d["rpts"]
        self.win, self.n_opt, self.n_esc = d["win"], d["n_opt"], d["n_esc"]
        self.cover_lab, self.relay_lab = d["cover_lab"].astype(np.float32), d["relay_lab"].astype(np.float32)
        self.kx, self.ky = node_block(self.nodes)
        yy, xx = np.mgrid[0:NC, 0:NC]
        bx, by = (self.base[0] + H) / CELL - 0.5, (self.base[1] + H) / CELL - 0.5
        self.base_map = np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * 2.0 ** 2)).astype(np.float32)

    def __len__(self):
        return len(self.win)

    def window_mask(self, k):
        w0, w1 = self.win[k]
        p = self.rpts[w0:w1]
        m = np.zeros((NC, NC), np.float32)
        ix, iy = to_px(p[:, 0]), to_px(p[:, 1])
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                m[np.clip(iy + dy, 0, NC - 1), np.clip(ix + dx, 0, NC - 1)] = 1.0
        return m

    def node_map(self, v):
        g = np.zeros((NC // BLK, NC // BLK), np.float32)
        g[self.ky, self.kx] = v
        return np.kron(g, np.ones((BLK, BLK), np.float32))

    def sample(self, k):
        x = np.stack([self.terrain, self.window_mask(k), self.base_map])
        y = np.stack([self.node_map(self.cover_lab[k]), self.node_map(self.relay_lab[k])])
        return x, y

    def node_scores(self, pred_map):
        """预测图 [NC,NC] -> 每个节点块的平均值。"""
        blk = pred_map.reshape(NC // BLK, BLK, NC // BLK, BLK).mean(axis=(1, 3))
        return blk[self.ky, self.kx]


# ------------------------------------------------------------------ 解码：只做少量局部视距检查
def decode(sc, k, cover_score, relay_score, z_full, cfg, kc=6, kr=6, max_n=3):
    """从网络给的两张节点分数图里挑出最少架数的可行方案。
    只对候选（前 kc 个覆盖位 + 前 kr 个中继位）做覆盖和链路检查，不建全图。
    返回 (N, 选中的节点, 用时秒)。N = -1 表示 max_n 架以内找不到可行方案。"""
    import relay as RY
    t0 = time.time()
    U, RL = cfg["uav"], cfg["relay"]
    w0, w1 = sc.win[k]
    wp = sc.rpts[w0:w1]
    need = int(np.ceil(U["target"] * len(wp) - 1e-9))
    base4 = np.array([[sc.base[0], sc.base[1], sc.base[2], RL["base_mast"]]])
    cov_b = SG.coverage_library(z_full, base4, wp)[0]
    if cov_b.sum() >= need:
        return 0, [], time.time() - t0
    d = np.min(np.hypot(sc.nodes[:, 0:1] - wp[None, :, 0], sc.nodes[:, 1:2] - wp[None, :, 1]), axis=1)
    cs = np.where(d <= RL["cover_dist"], cover_score, -np.inf)
    covers = [int(i) for i in np.argsort(-cs)[:kc] if np.isfinite(cs[i])]
    relays = [int(i) for i in np.argsort(-relay_score)[:kr] if int(i) not in covers]
    pool = covers + relays
    P = sc.nodes[pool]
    cov = SG.coverage_library(z_full, P, wp)                     # 只算候选
    is_cover = np.array([i < len(covers) for i in range(len(pool))])
    pts = np.vstack([P[:, :3], sc.base[None, :3]])               # 最后一个是指挥所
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
    for N in range(1, max_n + 1):
        best = None
        for sub in itertools.combinations(range(len(pool)), N):
            sub = list(sub)
            if not is_cover[sub].any():
                continue
            covered = cov_b.copy()
            for s in sub:
                if is_cover[s]:
                    covered |= cov[s]
            if covered.sum() < need:
                continue
            # 连通：子集 + 指挥所 构成连通图
            nodes_ = sub + [n - 1]
            seen, stack = {n - 1}, [n - 1]
            while stack:
                u = stack.pop()
                for v in nodes_:
                    if v not in seen and link[u, v]:
                        seen.add(v); stack.append(v)
            if len(seen) == len(nodes_):
                sc_ = float(np.sum(score[sub]))
                if best is None or sc_ > best[0]:
                    best = (sc_, [pool[s] for s in sub])
        if best is not None:
            return N, best[1], time.time() - t0
    return -1, [], time.time() - t0
