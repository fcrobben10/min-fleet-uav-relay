r"""E12：轨迹感知标签 —— 在精确联合规划上做前向 + 后向动态规划，得到"这一步必须用到这个位置时，整条任务最优平均海拔高多少"。
新文件。只读 data\scenes，写 data\joint_ds\terrain_XXXX.npz（标签）和 results\21_e12_joint_labels\summary.txt。纯 CPU。

问题同 E8（64 m 点阵、离地 50 m、固定编队、每步覆盖 + 连通、相邻两步每架三维位移 <= R）。对每个场景、每个 R：
  1. 求最少架数 N_f（1 或 2；2 架都不行记为 3，不出标签）。
  2. 在 N_f 架的状态空间上做前向动态规划 V_k 和后向动态规划 B_k（位移约束对称，后向用同一套转移），
     最小边际 M_k(s) = V_k(s) + B_k(s) 是"第 k 步编队处在状态 s 的最好整条任务代价"；
     对每个位置 u 取它出现在编队里的最好值（两架时对另一架取最小、两个角色取最小），
     delta_k(u) = (M_k(u) - 最优) / (N_f x 步数)，单位 m：这一步用到 u，整条任务平均海拔最少高多少；不可行为 inf。
  3. 软标签以后训练时再定（例如 exp(-delta / tau)），这里只存 delta。
存的字段：nodes（64 m 候选，与 relay_ds_v2 同序）、win（窗口）、R、nf（每个 R 的最少架数）、
          delta_R72 / delta_R144（[步数, 节点数] float16，inf 表示不可行）、opt_R72 / opt_R144（最优平均海拔）。
运行（PowerShell，整行粘贴）：
    cd D:\papermeeting2; python src\e12_joint_labels.py
默认 300 个场景（先测试集 270~299，再 0~269），6 个进程，约 25~40 分钟；已算过的场景自动跳过，可中断续跑。
其他：--scenes 270-299（只算测试集，约 5 分钟）；--workers 6；--reach "72,144"
回传 results\21_e12_joint_labels\summary.txt。
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import convoy as CV
import relay as RY
import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
DSJ = ROOT / "data" / "joint_ds"
OUT = ROOT / "results" / "21_e12_joint_labels"
C, RL = RA.C, RA.RL
COVER = float(RL["cover_dist"])
LAT = float(RL["lattice"])
X0 = -SG.HALF_CORE + LAT / 2
G = int(round(2 * SG.HALF_CORE / LAT))
INF = np.float32(np.inf)
pc = time.perf_counter


def windows(n):
    nw = int(round(C["window"] / C["sample"]))
    st = int(round(C["step"] / C["sample"]))
    return [np.arange(k0, min(k0 + nw, n)) for k0 in range(0, max(1, n - nw + 1), st)]


def shift(A, dx, dy, ax):
    B = np.full_like(A, INF)
    n0, n1 = A.shape[ax], A.shape[ax + 1]
    dst = [slice(None)] * A.ndim
    src = [slice(None)] * A.ndim
    dst[ax], src[ax] = slice(max(0, dx), n0 + min(0, dx)), slice(max(0, -dx), n0 + min(0, -dx))
    dst[ax + 1], src[ax + 1] = slice(max(0, dy), n1 + min(0, dy)), slice(max(0, -dy), n1 + min(0, -dy))
    B[tuple(dst)] = A[tuple(src)]
    return B


def offsets(R):
    r = int(np.floor(R / LAT + 1e-9))
    return [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if LAT * np.hypot(dx, dy) <= R + 1e-6]


def valid_moves(zg, exist, offs, R):
    out = []
    for dx, dy in offs:
        v = np.zeros((G, G), bool)
        i0, i1 = max(0, -dx), G - max(0, dx)
        j0, j1 = max(0, -dy), G - max(0, dy)
        a, b = zg[i0:i1, j0:j1], zg[i0 + dx:i1 + dx, j0 + dy:j1 + dy]
        ok = exist[i0:i1, j0:j1] & exist[i0 + dx:i1 + dx, j0 + dy:j1 + dy]
        dz = np.zeros_like(a)
        dz[ok] = a[ok] - b[ok]
        v[i0:i1, j0:j1] = ok & (np.sqrt((LAT * dx) ** 2 + (LAT * dy) ** 2 + dz ** 2) <= R + 1e-6)
        out.append(v)
    return out


def minfilter(V, offs, valid, ax):
    """V'(t) = min over s 可一步到 t 的 V(s)。位移约束对称，所以后向也用它。"""
    best = np.full_like(V, INF)
    shape = [1] * V.ndim
    shape[ax], shape[ax + 1] = G, G
    for oi, (dx, dy) in enumerate(offs):
        np.minimum(best, shift(np.where(valid[oi].reshape(shape), V, INF), dx, dy, ax), out=best)
    return best


def trans(V, offs, valid, nf):
    return minfilter(V, offs, valid, 0) if nf == 1 else minfilter(minfilter(V, offs, valid, 0), offs, valid, 2)


def marginals(F, cost, offs, valid, nf, T):
    """前向 + 后向，返回 (最优总代价, 每步每个格点的最好总代价 [T, G*G])。"""
    shp = (G, G) if nf == 1 else (G, G, G, G)
    Vs = []
    V = np.where(F[0].reshape(shp), cost, INF).astype(np.float32)
    Vs.append(V)
    for k in range(1, T):
        V = np.where(F[k].reshape(shp), cost + trans(V, offs, valid, nf), INF).astype(np.float32)
        Vs.append(V)
    best = float(V.min())
    if not np.isfinite(best):
        return best, None
    out = np.full((T, G * G), np.inf, np.float32)
    B = np.zeros(shp, np.float32)
    for k in range(T - 1, -1, -1):
        M = Vs[k] + B
        if nf == 1:
            out[k] = M.reshape(-1)
        else:
            out[k] = np.minimum(M.min(axis=(2, 3)), M.min(axis=(0, 1))).reshape(-1)
        if k:
            X = np.where(F[k].reshape(shp), cost + B, INF).astype(np.float32)
            B = trans(X, offs, valid, nf)
        Vs[k] = None
    return best, out


def run_scene(task):
    idx, reaches = task
    f = DSJ / f"terrain_{idx:04d}.npz"
    if f.exists():
        d = np.load(f)
        return dict(scene=idx, skipped=True, nf={R: int(d["nf"][i]) for i, R in enumerate(d["R"])}, t=0.0,
                    T=int(len(d["win"])), size={R: d[f"delta_R{int(R)}"] for R in d["R"]})
    t0 = pc()
    S = RY.build(idx)
    nodes, rpts = S["nodes"], S["rpts"]
    W = windows(len(rpts))
    T = len(W)
    gi = np.round((nodes[:, 0] - X0) / LAT).astype(int)
    gj = np.round((nodes[:, 1] - X0) / LAT).astype(int)
    flat = gi * G + gj
    M = G * G
    exist = np.zeros(M, bool); exist[flat] = True
    zf = np.full(M, np.inf, np.float32); zf[flat] = nodes[:, 2]
    Lb = np.zeros(M, bool); Lb[flat] = S["Lb"]
    A = np.zeros((M, M), bool); A[np.ix_(flat, flat)] = S["A"]
    conn = (Lb[:, None] & Lb[None, :]) | ((Lb[:, None] | Lb[None, :]) & A)
    conn &= exist[:, None] & exist[None, :]
    np.fill_diagonal(conn, False)
    del A
    cost2 = (zf[:, None] + zf[None, :]).reshape(G, G, G, G).astype(np.float32)
    zg, eg = zf.reshape(G, G), exist.reshape(G, G)
    F1, F2 = [], []
    for cols in W:
        need = RA._need(cols)
        w = rpts[cols]
        dmin = np.min(np.hypot(nodes[:, 0:1] - w[None, :, 0], nodes[:, 1:2] - w[None, :, 1]), axis=1)
        c = np.zeros(M, np.uint64)
        cn = CV.pack(S["cov"][:, cols])
        cn[dmin > COVER] = 0
        c[flat] = cn
        b = CV.pack(S["cov_b"][cols][None, :])[0]
        F1.append(exist & Lb & (np.bitwise_count(c | b) >= need))
        F2.append(conn & (np.bitwise_count(c[:, None] | c[None, :] | b) >= need))
    save = dict(idx=idx, nodes=nodes.astype(np.float32), win=np.array([(c[0], c[-1] + 1) for c in W], np.int32),
                R=np.array(reaches, np.float32))
    nfs, size = [], {}
    for R in reaches:
        offs = offsets(R)
        valid = valid_moves(zg, eg, offs, R)
        best, mm, nf = np.inf, None, 3
        for n_, F, cost in ((1, F1, zg), (2, F2, cost2)):
            best, mm = marginals(F, cost, offs, valid, n_, T)
            if mm is not None:
                nf = n_
                break
        nfs.append(nf)
        if mm is None:
            delta = np.full((T, len(nodes)), np.inf, np.float16)
            save[f"opt_R{int(R)}"] = np.float32(np.nan)
        else:
            delta = ((mm[:, flat] - best) / (nf * T)).astype(np.float16)
            save[f"opt_R{int(R)}"] = np.float32(best / (nf * T))
        save[f"delta_R{int(R)}"] = delta
        size[R] = delta
    save["nf"] = np.array(nfs, np.int8)
    DSJ.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **save)
    return dict(scene=idx, skipped=False, nf=dict(zip(reaches, nfs)), t=pc() - t0, T=T, size=size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=None, help="例如 270-299；默认全部 300 个（先测试集）")
    ap.add_argument("--reach", default="72,144", help="一步内能飞多远（m），逗号分隔，要加引号")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    reaches = [float(x) for x in args.reach.split(",") if x.strip()]
    if args.scenes:
        a, b = (args.scenes.split("-") + [None])[:2]
        ids = list(range(int(a), int(b) + 1)) if b else [int(a)]
    else:
        tc = RA.CFG["relay_train"]
        ids = list(range(tc["test"][0], tc["test"][1] + 1)) + list(range(0, tc["test"][0]))
    ids = [i for i in ids if (ROOT / "data" / "scenes" / f"terrain_{i:04d}" / "meta.json").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"场景 {len(ids)} 个；R = {reaches}；{args.workers} 个进程；标签写到 {DSJ}", flush=True)
    t0 = pc()
    rows = []
    tasks = [(i, reaches) for i in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, r in enumerate(ex.map(run_scene, tasks)):
            rows.append(r)
            if not r["skipped"]:
                print(f"  terrain_{r['scene']:04d}：" + "，".join(f"R={R:g} 最少 {r['nf'][R]} 架" for R in reaches)
                      + f"；{r['t']:.0f} s；{j + 1}/{len(ids)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
    L = [f"E12 轨迹感知标签  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"场景 {len(rows)} 个（本次新算 {sum(not r['skipped'] for r in rows)} 个）；64 m 点阵；R = {' / '.join(f'{R:g}' for R in reaches)} m；"
         f"标签在 {DSJ}", ""]
    for R in reaches:
        nf = [r["nf"][R] for r in rows]
        L.append(f"R = {R:g} m：最少架数 1 架 {nf.count(1)} 个场景、2 架 {nf.count(2)} 个、>= 3 架（无标签）{nf.count(3)} 个")
        ok = [r for r in rows if r["nf"][R] <= 2]
        if ok:
            def per_step(th):
                return float(np.mean([(r["size"][R].astype(np.float32) <= th).sum(axis=1).mean() for r in ok]))
            n_feas = float(np.mean([np.isfinite(r["size"][R].astype(np.float32)).sum(axis=1).mean() for r in ok]))
            L.append(f"   每步平均：整条任务里还能用到的位置 {n_feas:.0f} 个；其中让整条任务平均海拔高不超过 1 m 的 "
                     f"{per_step(1.0):.1f} 个、2 m {per_step(2.0):.1f} 个、5 m {per_step(5.0):.1f} 个、10 m {per_step(10.0):.1f} 个")
    tt = [r["t"] for r in rows if not r["skipped"]]
    if tt:
        L.append("")
        L.append(f"每个场景用时 中位 {np.median(tt):.0f} s、最长 {np.max(tt):.0f} s（单进程）；本次总用时 {(pc() - t0) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
