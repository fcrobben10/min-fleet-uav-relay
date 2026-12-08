"""轨迹感知价值网络的公共部分（不依赖 torch）：输入通道和标签。
训练（train_joint.py）和评估（e9c_joint_oracle.py 的 jnet）都从这里取，保证两边完全一致。

输入 6 个通道（256x256，8 m 格子，核心区；前 4 个与 relay_alt_vis 相同）：
  0 地形相对高度    1 当前窗口道路    2 基站位置（高斯斑）    3 基站视域
  4 往前 CTX 步的窗口道路（车队要去哪）    5 往后 CTX 步的窗口道路（编队从哪来）
输出 2 个通道：分别对应一步飞行距离 R = 72 m、144 m 的轨迹感知价值图。
标签：E12 的 delta（这一步用到该位置时整条任务平均海拔最少高多少，m）→ exp(-delta / TAU)，不可行为 0，按 64 m 节点块铺开。
      该场景该 R 下最少要 3 架以上（E12 没有标签）时，这个通道不参与训练。
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DSJ = ROOT / "data" / "joint_ds"
CTX = 4
REACH = (72, 144)
TAU = 2.0


def joint_input(sc, k, ctx=CTX):
    """sc 是 relay_alt.SceneV2（需要 base_vis）；返回 [6, NC, NC] float32。"""
    T = len(sc.win)
    ch = [sc.terrain, sc.window_mask(k), sc.base_map, sc.base_vis,
          sc.window_mask(min(k + ctx, T - 1)), sc.window_mask(max(k - ctx, 0))]
    return np.stack(ch).astype(np.float32)


def load_labels(idx, n_steps, n_nodes, tau=TAU):
    """返回 (labels[len(REACH)] 各 [T, n] float32, ok[len(REACH)] bool, delta[len(REACH)] 各 [T, n] float32)；文件缺失返回 None。"""
    f = DSJ / f"terrain_{idx:04d}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    Rs = [int(round(float(r))) for r in d["R"]]
    labs, oks, deltas = [], [], []
    for R in REACH:
        key = f"delta_R{R}"
        ok = R in Rs and key in d.files
        if ok:
            de = d[key].astype(np.float32)
            nf = int(d["nf"][Rs.index(R)])
            ok = nf <= 2 and de.shape == (n_steps, n_nodes) and bool(np.isfinite(de).any())
        if ok:
            lab = np.where(np.isfinite(de), np.exp(-np.maximum(de, 0.0) / tau), 0.0).astype(np.float32)
        else:
            de = np.full((n_steps, n_nodes), np.inf, np.float32)
            lab = np.zeros((n_steps, n_nodes), np.float32)
        labs.append(lab); oks.append(ok); deltas.append(de)
    return labs, oks, deltas
