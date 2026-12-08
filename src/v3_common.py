r"""v3 多头网络的公共部分。e19_train_v3.py（训练）和 e20_eval_v3.py（规划与评估）都从这里取，保证两边输入、通道顺序完全一致。
numpy 部分不依赖 torch；网络结构在 build_model() 里按需导入 torch（多进程规划时子进程不必加载 torch）。

输入 7 个通道（256x256，8 m 格子，核心区）。前 6 个同 joint_v2（joint_common.joint_input），第 7 个新加：
  0 地形相对高度  1 当前窗口道路  2 基站位置（高斯斑）  3 基站视域  4 往前 ctx 步的窗口道路  5 往后 ctx 步的窗口道路
  6 整条路线（让每一步都看得到整条任务，架数头和轨迹价值图都用得上；--no-route 可去掉）
输出：
  价值图 6 个通道，按 (R, 架数)：R72 的 1/2/3 架、R144 的 1/2/3 架，下标见 VCH。
      1~2 架：E12 的 delta → exp(-delta / tau)；3 架：E18 伪轨迹，每步每架位置放高斯团（sigma 默认 64 m，即一个点阵格）。
      每个场景、每个 R 只训它真实架数的那个通道。
  角色图 2 个通道（取代旧的每步网络 relay_alt_vis.pt）：
      6 能单独覆盖当前窗口的位置（relay_ds_v2 的 cover_lab，只在窗口道路 300 m 内算损失）
      7 适合中继的位置（relay_ds_v2 的 relay_lab）
  架数头：每个 R 一个 3 分类（1、2、>=3 架）；瓶颈层全局平均 + 全局最大池化后接两层全连接。
      训练时每一步都给场景级标签；推理时整条任务各步的概率取平均。
"""
import time
from pathlib import Path

import numpy as np

import relay_net as RN

ROOT = Path(__file__).resolve().parent.parent
DSJ = ROOT / "data" / "joint_ds"
PDS = ROOT / "data" / "pseudo_ds"
REACH = (72, 144)
NFS = (1, 2, 3)
VCH = {(R, nf): i * len(NFS) + (nf - 1) for i, R in enumerate(REACH) for nf in NFS}
N_VAL = len(REACH) * len(NFS)
CH_COV, CH_REL = N_VAL, N_VAL + 1
N_MAPS = N_VAL + 2
N_CLS = 3
CTX, TAU, SIG3 = 8, 5.0, 64.0
G32 = RN.NC // RN.BLK


# ------------------------------------------------------------------ 输入
def route_mask(sc):
    """整条路线所在格子及其 8 邻域（画法同 relay_net.Scene.window_mask）。"""
    p = sc.rpts
    m = np.zeros((RN.NC, RN.NC), np.float32)
    ix, iy = RN.to_px(p[:, 0]), RN.to_px(p[:, 1])
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            m[np.clip(iy + dy, 0, RN.NC - 1), np.clip(ix + dx, 0, RN.NC - 1)] = 1.0
    return m


def v3_input(sc, k, ctx=CTX, route=None):
    """sc 是 relay_alt.SceneV2（或同样有 terrain、base_map、base_vis、window_mask 的对象）；route 为 None 时只出前 6 个通道。"""
    T = len(sc.win)
    ch = [sc.terrain, sc.window_mask(k), sc.base_map, sc.base_vis,
          sc.window_mask(min(k + ctx, T - 1)), sc.window_mask(max(k - ctx, 0))]
    if route is not None:
        ch.append(route)
    return np.stack([np.asarray(c, np.float32) for c in ch])


# ------------------------------------------------------------------ 标签
def scene_nf(idx):
    """E12 给出的最少架数 {72: nf, 144: nf}（3 表示 2 架不可行）；没有文件返回 {}。"""
    f = DSJ / f"terrain_{idx:04d}.npz"
    if not f.exists():
        return {}
    d = np.load(f)
    return {int(round(float(R))): int(d["nf"][i]) for i, R in enumerate(d["R"])}


def nf_class(nf):
    """架数 → 架数头的类别：0 = 1 架（含 0 架），1 = 2 架，2 = >= 3 架。"""
    return int(np.clip(nf, 1, 3)) - 1


def value_labels(idx, nodes, T, tau=TAU, sig3=SIG3, keep_delta=False):
    """每个 R 的价值标签。返回 {R: dict(nf, cls, ch, lab, src, delta, pos)}：
    lab 为 [T, n] float32（没有标签时为 None）；src 为 "exact"（E12）、"pseudo"（E18）或 ""；
    delta（keep_delta 时，<= 2 架）为 [T, n]；pos（3 架）为伪轨迹 [T, 3] 节点号。"""
    n = len(nodes)
    nfs = scene_nf(idx)
    out = {}
    dj = np.load(DSJ / f"terrain_{idx:04d}.npz") if (DSJ / f"terrain_{idx:04d}.npz").exists() else None
    fp = PDS / f"terrain_{idx:04d}.npz"
    dp = np.load(fp) if fp.exists() else None
    P2 = np.asarray(nodes, np.float64)[:, :2]
    for R in REACH:
        nf = nfs.get(R)
        rec = dict(nf=nf, cls=None if nf is None else nf_class(nf), ch=None, lab=None, src="", delta=None, pos=None)
        if nf is None:
            out[R] = rec
            continue
        if nf <= 2:
            key = f"delta_R{R}"
            if dj is not None and key in dj.files:
                de = dj[key].astype(np.float32)
                if de.shape == (T, n) and bool(np.isfinite(de).any()):
                    rec.update(ch=VCH[(R, max(nf, 1))], src="exact",
                               lab=np.where(np.isfinite(de), np.exp(-np.maximum(de, 0.0) / tau), 0.0).astype(np.float32))
                    if keep_delta:
                        rec["delta"] = de
        elif dp is not None and f"nf_R{R}" in dp.files and int(dp[f"nf_R{R}"]) == 3 and f"path_R{R}" in dp.files:
            path = np.asarray(dp[f"path_R{R}"], int)
            if path.ndim == 2 and path.shape[0] == T and path.shape[1] == 3 and path.min() >= 0 and path.max() < n:
                lab = np.zeros((T, n), np.float32)
                for k in range(T):
                    if sig3 > 0:
                        d2 = ((P2[:, None, :] - P2[path[k]][None, :, :]) ** 2).sum(-1).min(axis=1)
                        lab[k] = np.exp(-d2 / (2.0 * sig3 ** 2))
                    else:
                        lab[k, path[k]] = 1.0
                rec.update(ch=VCH[(R, 3)], src="pseudo", lab=lab, pos=path)
        out[R] = rec
    return out


# ------------------------------------------------------------------ 网络（按需导入 torch）
def build_model(inputs=7, maps=N_MAPS, n_reach=len(REACH), n_cls=N_CLS):
    import torch
    import torch.nn as nn
    from train_relay import RadioUNet

    class V3Net(RadioUNet):
        """RadioUNet 第一级 U（同 joint_v2），输出 maps 张图；瓶颈层（500 通道、4x4）池化后接架数头。"""

        def __init__(self):
            super().__init__(inputs=inputs, outputs=maps)
            self.n_reach, self.n_cls = n_reach, n_cls
            self.count = nn.Sequential(nn.Linear(1000, 128), nn.ReLU(inplace=True), nn.Linear(128, n_reach * n_cls))

        def forward(self, x):
            l00 = self.layer00(x); l0 = self.layer0(l00); l1 = self.layer1(l0); l10 = self.layer10(l1)
            l2 = self.layer2(l10); l20 = self.layer20(l2); l3 = self.layer3(l20); l4 = self.layer4(l3); l5 = self.layer5(l4)
            u = torch.cat([self.conv_up5(l5), l4], 1)
            u = torch.cat([self.conv_up4(u), l3], 1)
            u = torch.cat([self.conv_up3(u), l20], 1)
            u = torch.cat([self.conv_up20(u), l2], 1)
            u = torch.cat([self.conv_up2(u), l10], 1)
            u = torch.cat([self.conv_up10(u), l1], 1)
            u = torch.cat([self.conv_up1(u), l0], 1)
            u = torch.cat([self.conv_up0(u), l00, x], 1)
            u = torch.cat([self.conv_up00(u), x], 1)
            g = torch.cat([l5.mean(dim=(2, 3)), l5.amax(dim=(2, 3))], 1)
            return self.conv_up000(u), self.count(g)

    return V3Net()


def make_predictor(path, dev_name="cuda"):
    """读训好的 v3 网络。predict(x) -> (maps[N_MAPS, NC, NC] logits, 架数概率[len(REACH), 3], 秒)；没有模型返回 None。"""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return None
    import torch
    dev = torch.device(dev_name if (dev_name != "cuda" or torch.cuda.is_available()) else "cpu")
    sd = torch.load(p, map_location=dev, weights_only=False)
    model = build_model(sd["inputs"], sd["maps"], len(sd["reach"]), sd["n_cls"]).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()
    nr, nc = len(sd["reach"]), sd["n_cls"]

    @torch.no_grad()
    def predict(x):
        t0 = time.perf_counter()
        lo, cl = model(torch.from_numpy(np.ascontiguousarray(x, np.float32)[None]).to(dev))
        maps = lo[0].float().cpu().numpy()
        prob = torch.softmax(cl[0].float().view(nr, nc), dim=-1).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return maps, prob, time.perf_counter() - t0

    return dict(predict=predict, reach=[int(r) for r in sd["reach"]], ctx=int(sd["ctx"]), route=bool(sd["route"]),
                dev=str(dev), epoch=sd.get("epoch"), path=str(p), meta=sd.get("args", {}))
