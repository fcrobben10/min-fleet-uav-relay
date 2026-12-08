r"""E26（B 计划第 3 步的数据）：用 GPU 视距引擎给每个场景算覆盖输入通道，存 data\cov_ds\terrain_XXXX.npz。
新文件。读 data\scenes（全幅 DEM）、data\relay_ds_v2（基站、窗口；路线和节点按 e9b Ctx 的办法重建并核对）；
只写 data\cov_ds\ 和 results\44_e26_cov_channels\。不改任何旧文件。

每个场景先在显卡上算全集（float64，E25 已核对和 CPU 逐条一致）：全部节点对整条路线的覆盖、基站的覆盖、全部节点两两视距。
再按每一步的窗口得到两张节点级的图（[步数, 节点数]，float16）：
  frac：只派一架放在这个节点，连同基站，当前窗口道路能覆盖多少（0~1）。离窗口道路超过 300 m 的节点按规划器的口径不算它的覆盖，
        只剩基站那部分。>= 0.95 就是一架能单独完成这一步。
  relay：从这个节点能直视（链路距离内且视距通）的其他节点里，frac 最大是多少。说明在这里放中继能不能连上一个好的覆盖位。
训练和诊断用本文件的 cov_channels()（e23_train_rank3、e24_diag_rank2 都从这里取，保证两边一样）：
  full（默认）：frac 的第 k、k+ctx、k-ctx 步和 relay 的第 k 步，4 个输入通道；k：frac、relay 各取第 k 步，2 个通道。
开头 --check 个场景（默认 3）另用 CPU 现有函数从头算一遍，两张图必须逐个相等才往下算。
可中断续跑：已有文件的场景跳过（--force 重算）；文件先写临时文件再改名。

运行（PowerShell，整行粘贴；默认 0~999 和 4000~5999 共约 3000 个场景；单独跑约 15 分钟，和训练一起跑会慢一些，两边都不会出错）：
  cd D:\papermeeting2; python src\e26_cov_channels.py
其他：--scenes "0-999,4000-5999"（以后评估难题组、迁移组时再补 "1000-1999,2000-2159,3000-3145"）  --check 3  --force
输出：data\cov_ds\terrain_XXXX.npz；results\44_e26_cov_channels\summary.txt
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import relay as RY
import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
DSC = ROOT / "data" / "cov_ds"
OUT = ROOT / "results" / "44_e26_cov_channels"
COVER = float(RA.RL["cover_dist"])
VERSION = 1
N_COV = {"none": 0, "k": 2, "full": 4}
pc = time.perf_counter


def parse_ranges(s):
    ids = []
    for part in s.split(","):
        part = part.strip()
        if part:
            a, b = (part.split("-") + [part])[:2]
            ids += list(range(int(a), int(b) + 1))
    return ids


# ------------------------------------------------------------------ 训练和诊断共用（不依赖 torch）
def load_cov(idx):
    """一个场景的两张图 dict(frac, relay)，各 [步数, 节点数] float16；没有或损坏返回 None。"""
    f = DSC / f"terrain_{idx:04d}.npz"
    if not f.exists():
        return None
    try:
        with np.load(f) as d:
            if int(d["version"]) != VERSION:
                return None
            return dict(frac=d["frac"], relay=d["relay"])
    except Exception:
        return None


def cov_channels(sc, k, ctx, mode, cv):
    """铺成输入通道 [N_COV[mode], NC, NC] float32；sc 要有 node_map（relay_alt.SceneV2）。mode = none 返回 None。"""
    if mode == "none":
        return None
    fr, rl = cv["frac"], cv["relay"]
    T = len(fr)
    ch = [fr[k]]
    if mode == "full":
        ch += [fr[min(k + ctx, T - 1)], fr[max(k - ctx, 0)]]
    ch.append(rl[k])
    return np.stack([sc.node_map(np.asarray(c, np.float32)) for c in ch])


# ------------------------------------------------------------------ 场景几何（同 e9b Ctx 的取法）
def scene_geom(idx):
    d = np.load(RA.DS2 / f"terrain_{idx:04d}.npz")
    z, _, rpts = E3.load_route(idx)
    if not np.allclose(rpts, d["rpts"], atol=1e-2):
        raise RuntimeError(f"terrain_{idx:04d}：路线与数据集不一致")
    nodes = E3.lattice_nodes(z, 64.0)
    if len(nodes) != len(d["nodes"]) or not np.allclose(nodes[:, :3], d["nodes"][:, :3], atol=0.01):
        raise RuntimeError(f"terrain_{idx:04d}：64 m 候选与数据集不一致")
    base = np.asarray(d["base"][:3], float)
    W = [np.arange(int(a), int(b)) for a, b in d["win"]]
    near = np.stack([E3.dist_to(nodes, rpts[c]) <= COVER for c in W])
    b4 = np.array([[base[0], base[1], base[2], RA.RL["base_mast"]]])
    return z, nodes, b4, rpts, W, near


def maps_np(cov, covb, A, near, W):
    """CPU 版：由覆盖矩阵、基站覆盖、两两视距得到 frac、relay（float32 [步数, 节点数]）。"""
    T, n = len(W), cov.shape[0]
    frac, relay = np.zeros((T, n), np.float32), np.zeros((T, n), np.float32)
    Ab = A > 0
    for k, cols in enumerate(W):
        u = (cov[:, cols] & near[k][:, None]) | covb[cols][None, :]
        f = u.sum(1).astype(np.float32) / np.float32(len(cols))
        frac[k] = f
        relay[k] = np.maximum(np.where(Ab, f[None, :], np.float32(-1.0)).max(1), np.float32(0.0))
    return frac, relay


def maps_gpu(G, nodes, b4, rpts, W, near):
    """GPU 版，和 maps_np 逐个相同。"""
    import torch
    cov = G.coverage(nodes, rpts)
    covb = G.coverage(b4, rpts)[0]
    A, _ = G.pair_los(nodes)
    Ab = A > 0
    nearT = torch.as_tensor(near, device=G.dev)
    frac, relay = [], []
    for k, cols in enumerate(W):
        c = torch.as_tensor(cols, device=G.dev, dtype=torch.long)
        u = (cov[:, c] & nearT[k][:, None]) | covb[c][None, :]
        f = u.sum(1).to(torch.float32) / float(len(cols))
        frac.append(f)
        relay.append(torch.where(Ab, f[None, :], torch.full_like(f, -1.0)[None, :]).amax(1).clamp(min=0.0))
    return torch.stack(frac).cpu().numpy(), torch.stack(relay).cpu().numpy()


def cpu_pairs(z, P):
    n = len(P)
    a, b = np.triu_indices(n, 1)
    near = np.linalg.norm(P[a] - P[b], axis=1) <= float(RY.R_LINK)
    val = np.zeros(len(a), np.int8)
    if near.any():
        val[near] = RY.air_los(z, P[a[near]], P[b[near]], int(RA.RL["los_samples"])).astype(np.int8)
    A = np.zeros((n, n), np.int8)
    A[a, b] = val
    A[b, a] = val
    return A


def save(idx, frac, relay):
    f = DSC / f"terrain_{idx:04d}.npz"
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, frac=frac.astype(np.float16), relay=relay.astype(np.float16), version=np.int64(VERSION))
    os.replace(tmp, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="0-999,4000-5999")
    ap.add_argument("--check", type=int, default=3, help="开头几个场景另用 CPU 从头算一遍核对")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import torch
    import gpu_los as GL
    DSC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ids = [i for i in parse_ranges(args.scenes) if (RA.DS2 / f"terrain_{i:04d}.npz").exists()]
    todo = [i for i in ids if args.force or load_cov(i) is None]
    print(f"覆盖通道：{len(ids)} 个场景，要算 {len(todo)} 个；设备 {dev}；开头 {min(args.check, len(todo))} 个另用 CPU 核对", flush=True)
    t0, n_chk, st = pc(), 0, []
    for j, idx in enumerate(todo):
        z, nodes, b4, rpts, W, near = scene_geom(idx)
        G = GL.GpuLos(z, str(dev), torch.float64)
        t1 = pc()
        frac, relay = maps_gpu(G, nodes, b4, rpts, W, near)
        tg = pc() - t1
        if n_chk < args.check:
            fc, rc = maps_np(SG.coverage_library(z, nodes, rpts), SG.coverage_library(z, b4, rpts)[0],
                             cpu_pairs(z, nodes[:, :3]), near, W)
            if not (np.array_equal(frac, fc) and np.array_equal(relay, rc)):
                raise SystemExit(f"terrain_{idx:04d}：GPU 和 CPU 算出的通道不一致（frac 最大差 {np.abs(frac - fc).max():.3g}，"
                                 f"relay 最大差 {np.abs(relay - rc).max():.3g}），停止；把这几行发我")
            n_chk += 1
            print(f"  核对 terrain_{idx:04d}：GPU 和 CPU 两张图逐个相同", flush=True)
        save(idx, frac, relay)
        st.append((len(W), len(nodes), tg, float((frac >= 0.95).mean()), float((relay >= 0.95).mean())))
        if (j + 1) % 100 == 0 or j + 1 == len(todo):
            print(f"  {j + 1}/{len(todo)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
    a = np.array(st, float) if st else np.zeros((0, 5))
    L = [f"E26 覆盖输入通道  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"场景 {args.scenes}：共 {len(ids)} 个，这次算了 {len(todo)} 个，写进 {DSC}",
         f"GPU float64；开头 {n_chk} 个场景另用 CPU 现有函数从头算，两张图逐个相同" if n_chk else "这次没有做 CPU 核对（都已算过）"]
    if len(a):
        L += [f"每个场景平均 {a[:, 0].mean():.1f} 步、{a[:, 1].mean():.0f} 个节点；显卡上每个场景 {np.median(a[:, 2]) * 1000:.0f} ms（中位）",
              f"一架就能单独覆盖当前窗口（frac >= 0.95）的节点占比 {100 * a[:, 3].mean():.1f}%；"
              f"能直视这样一个节点的位置占比 {100 * a[:, 4].mean():.1f}%"]
    L.append(f"总用时 {(pc() - t0) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
