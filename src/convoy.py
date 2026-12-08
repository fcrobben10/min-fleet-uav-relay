"""车队移动窗口：每前进一步，在窗口道路附近为 N 架无人机选位置，使窗口道路覆盖最大。

运行（在 D:\\papermeeting2 下，先用 scene_gen.py 生成场景）：
    python src\\convoy.py                    # 默认场景 0~5
    python src\\convoy.py --scenes 0-19      # 指定范围

覆盖模型：几何视距 + 1 GHz 自由空间门限（与 scene_gen 的检查一致），不含连通约束。
每一步的方法：
    opt      穷举所有两架组合，取窗口覆盖最大的一对；并列时取离上一步位置最近的一对
    greedy   贪心逐架挑选
    escort   沿路伴随：两架分别在窗口 1/4、3/4 处的道路正上方，飞到最高允许高度
    hilltop  制高点：允许区域内最高的点，再取离它 300 m 以外最高的点
输出 results\\03_convoy_preview\\：每个场景一张 6 帧拼图、一个 GIF、一条覆盖率曲线，外加 summary.txt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
C, U = CFG["convoy"], CFG["uav"]
OUT = ROOT / "results" / "03_convoy_preview"


# ------------------------------------------------------------------ 路线与候选
def load_scene(idx):
    d = ROOT / "data" / "scenes" / f"terrain_{idx:04d}"
    z = np.load(d / "dem.npy").astype(np.float64)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    polys = [np.array(p) for p in meta["road_polylines"]]
    return z, meta, polys


def make_route(polys, rng):
    """单条路：走主路。Y 字：一半概率走主路，一半走"主路到岔口再转支路"。"""
    main = polys[0]
    if len(polys) < 2 or rng.random() < 0.5:
        return main, "main"
    br = polys[1]
    k = int(np.argmin(np.hypot(main[:, 0] - br[0, 0], main[:, 1] - br[0, 1])))
    return np.vstack([main[:k + 1], br[1:]]), "branch"


def lattice_candidates(z, route_pts, lat, dmax):
    """点阵候选，只保留离整条路线不超过 dmax 的位置；再按离地高度展开并做避障检查。"""
    xs = -SG.HALF_CORE + lat / 2 + lat * np.arange(int(2 * SG.HALF_CORE / lat))
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    d = np.full(len(P), np.inf)
    for k0 in range(0, len(route_pts), 256):
        rp = route_pts[k0:k0 + 256]
        d = np.minimum(d, np.min(np.hypot(P[:, 0:1] - rp[None, :, 0], P[:, 1:2] - rp[None, :, 1]), axis=1))
    P = P[d <= dmax]
    zg = SG.sample_dem(z, P[:, 0], P[:, 1])
    r = U["clear_r"]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = [SG.sample_dem(z, P[:, 0] + rr * np.cos(a), P[:, 1] + rr * np.sin(a)) for rr in (r / 2, r) for a in ang]
    zmax = np.maximum(zg, np.max(ring, axis=0))
    rows = []
    for h in U["agl"]:
        ok = zmax < zg + h - U["clear_dh"]
        rows.append(np.stack([P[ok, 0], P[ok, 1], (zg + h)[ok], np.full(ok.sum(), h)], 1))
    return np.vstack(rows)


def coverage_matrix(z, cands, rpts):
    """cands × 路点 的几何视距覆盖（同 scene_gen.coverage_library）。"""
    return SG.coverage_library(z, cands, rpts)


# ------------------------------------------------------------------ 每一步的布设
def pack(bits):
    """bool [M, n<=64] -> uint64 [M]"""
    b = np.zeros((bits.shape[0], 64), bool)
    b[:, :bits.shape[1]] = bits
    return np.packbits(b, axis=1, bitorder="little").view(np.uint64).ravel()


def best_pair(cov_w, xy, prev):
    """穷举两架组合。cov_w: bool [M, n]，n<=64。并列时取离上一步位置最近的一对。"""
    a = pack(cov_w)
    cnt = np.bitwise_count(a[:, None] | a[None, :]).astype(np.int32)
    best = cnt.max()
    I, J = np.nonzero(np.triu(cnt == best))
    if prev is None or len(I) == 1:
        k = 0
    else:
        p1, p2 = prev
        d1 = np.hypot(*(xy[I] - p1).T) + np.hypot(*(xy[J] - p2).T)
        d2 = np.hypot(*(xy[I] - p2).T) + np.hypot(*(xy[J] - p1).T)
        k = int(np.argmin(np.minimum(d1, d2)))
    i, j = int(I[k]), int(J[k])
    if prev is not None:     # 让编号和上一步对应，便于画轨迹
        p1, p2 = prev
        if np.hypot(*(xy[i] - p1)) + np.hypot(*(xy[j] - p2)) > np.hypot(*(xy[i] - p2)) + np.hypot(*(xy[j] - p1)):
            i, j = j, i
    return [i, j], best / cov_w.shape[1]


def greedy(cov_w, n):
    covered = np.zeros(cov_w.shape[1], bool)
    ch = []
    for _ in range(n):
        g = (cov_w & ~covered).sum(axis=1)
        j = int(np.argmax(g))
        ch.append(j); covered |= cov_w[j]
    return ch, covered.mean()


def escort(cands, allowed, wpts):
    """窗口 1/4、3/4 处道路正上方（取最近的允许候选里最高的那一档）。"""
    ch = []
    for q in (0.25, 0.75):
        p = wpts[int(q * (len(wpts) - 1))]
        idx = np.nonzero(allowed)[0]
        d = np.hypot(cands[idx, 0] - p[0], cands[idx, 1] - p[1])
        near = idx[d <= d.min() + 1e-6]
        ch.append(int(near[np.argmax(cands[near, 3])]))
    return ch


def hilltop(cands, allowed):
    idx = np.nonzero(allowed)[0]
    first = int(idx[np.argmax(cands[idx, 2])])
    far = idx[np.hypot(cands[idx, 0] - cands[first, 0], cands[idx, 1] - cands[first, 1]) >= 300]
    second = int(far[np.argmax(cands[far, 2])]) if len(far) else first
    return [first, second]


# ------------------------------------------------------------------ 一次行进
def run_scene(idx, rng_seed=0):
    z, meta, polys = load_scene(idx)
    rng = np.random.default_rng([idx, 2026 + rng_seed])
    route, rkind = make_route(polys, rng)
    rpts, Ltot = SG.resample(route, C["sample"])                  # 路线取点（16 m）
    t0 = time.time()
    cands = lattice_candidates(z, rpts, C["lattice"], C["max_dist"])
    cov = coverage_matrix(z, cands, rpts)                           # [M, 路点]
    t_lib = time.time() - t0
    nw = int(round(C["window"] / C["sample"]))
    steps = list(range(0, max(1, len(rpts) - nw + 1), int(round(C["step"] / C["sample"]))))
    xy = cands[:, :2]
    hist, prev = [], None
    for k0 in steps:
        cols = np.arange(k0, min(k0 + nw, len(rpts)))
        wpts = rpts[cols]
        dmin = np.full(len(cands), np.inf)
        for k1 in range(0, len(wpts), 64):
            w = wpts[k1:k1 + 64]
            dmin = np.minimum(dmin, np.min(np.hypot(xy[:, 0:1] - w[None, :, 0], xy[:, 1:2] - w[None, :, 1]), axis=1))
        allowed = dmin <= C["max_dist"]
        aidx = np.nonzero(allowed)[0]
        cw = cov[np.ix_(aidx, cols)]
        t1 = time.time()
        pair, c_opt = best_pair(cw, xy[aidx], prev)
        t_pair = time.time() - t1
        opt = [int(aidx[p]) for p in pair]
        g, c_g = greedy(cw, C["n_uav"])
        es = escort(cands, allowed, wpts)
        ht = hilltop(cands, allowed)
        cv = lambda ch: float(np.any(cov[np.ix_(ch, cols)], axis=0).mean())
        move = 0.0 if prev is None else float(np.hypot(*(xy[opt[0]] - prev[0])) + np.hypot(*(xy[opt[1]] - prev[1])))
        hist.append(dict(s=k0 * C["sample"], cols=cols, allowed=allowed, opt=opt, c_opt=c_opt,
                         c_greedy=c_g, c_escort=cv(es), c_hilltop=cv(ht), escort=es, hilltop=ht,
                         move=move, t_pair=t_pair, n_allowed=len(aidx)))
        prev = (xy[opt[0]], xy[opt[1]])
    return dict(idx=idx, z=z, polys=polys, route=route, rkind=rkind, rpts=rpts, L=Ltot, cands=cands,
                cov=cov, hist=hist, t_lib=t_lib)


# ------------------------------------------------------------------ 画图
def frame(ax, R, h, show_baseline=False):
    from matplotlib.colors import LightSource
    import matplotlib.cm as cm
    NB, NC = SG.NB, SG.NC
    zc = R["z"][NB:NB + NC + 1, NB:NB + NC + 1]
    ext = [-SG.HALF_CORE, SG.HALF_CORE, -SG.HALF_CORE, SG.HALF_CORE]
    ax.imshow(LightSource(315, 40).shade(zc, cmap=cm.gist_earth, vert_exag=2, blend_mode="soft"),
              origin="lower", extent=ext)
    rp = R["rpts"]
    ax.plot(R["route"][:, 0], R["route"][:, 1], color="0.35", lw=1.0)
    cols = h["cols"]
    a = R["cands"][h["allowed"]]
    ax.scatter(a[:, 0], a[:, 1], s=1.2, c="white", alpha=0.25, lw=0)
    covered = np.any(R["cov"][np.ix_(h["opt"], cols)], axis=0)
    ax.scatter(rp[cols][covered, 0], rp[cols][covered, 1], s=7, c="#d62728", zorder=3)
    ax.scatter(rp[cols][~covered, 0], rp[cols][~covered, 1], s=9, c="k", zorder=3)
    ax.plot(rp[cols[0], 0], rp[cols[0], 1], "s", ms=7, mfc="yellow", mec="k", zorder=5)
    o = R["cands"][h["opt"]]
    ax.scatter(o[:, 0], o[:, 1], marker="^", s=70, c="cyan", edgecolors="k", lw=0.8, zorder=6)
    if show_baseline:
        e = R["cands"][h["hilltop"]]
        ax.scatter(e[:, 0], e[:, 1], marker="x", s=40, c="m", zorder=6)
    ax.set_title(f"s={h['s']:.0f} m | opt {h['c_opt']*100:.0f}% | escort {h['c_escort']*100:.0f}% | hilltop {h['c_hilltop']*100:.0f}%",
                 fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])


def save_outputs(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    tag = f"terrain_{R['idx']:04d}"
    H = R["hist"]
    pick = np.unique(np.linspace(0, len(H) - 1, 6).round().astype(int))
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, k in zip(axes.ravel(), pick):
        frame(ax, R, H[k], show_baseline=True)
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle(f"{tag} | route {R['rkind']} {R['L']/1000:.1f} km | yellow: convoy | red/black: window road covered/uncovered | "
                 f"cyan: 2 UAVs (opt) | magenta x: hilltop baseline", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(OUT / f"{tag}_frames.png", dpi=85); plt.close(fig)
    imgs = []
    for h in H:
        f, ax = plt.subplots(figsize=(4.6, 4.8))
        frame(ax, R, h)
        f.tight_layout(); f.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(f.canvas.buffer_rgba())[..., :3]))
        plt.close(f)
    imgs[0].save(OUT / f"{tag}.gif", save_all=True, append_images=imgs[1:], duration=350, loop=0)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    s = [h["s"] for h in H]
    for key, lab in (("c_opt", "opt (pair search)"), ("c_greedy", "greedy"), ("c_escort", "escort above road"), ("c_hilltop", "hilltop")):
        ax.plot(s, [h[key] * 100 for h in H], label=lab)
    ax.set_xlabel("convoy position along route (m)"); ax.set_ylabel("window road coverage (%)")
    ax.set_ylim(0, 102); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_coverage.png", dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="0-5")
    args = ap.parse_args()
    a, b = (args.scenes.split("-") + [None])[:2]
    ids = range(int(a), int(b) + 1) if b else [int(a)]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"convoy 预览  {time.strftime('%Y-%m-%d %H:%M:%S')}  窗口 {C['window']:.0f} m，步长 {C['step']:.0f} m，"
             f"离路 ≤{C['max_dist']:.0f} m，{C['n_uav']} 架，点阵 {C['lattice']:.0f} m，离地 {U['agl']} m", ""]
    allc = {k: [] for k in ("c_opt", "c_greedy", "c_escort", "c_hilltop")}
    for i in ids:
        t0 = time.time()
        R = run_scene(i)
        save_outputs(R)
        H = R["hist"]
        for k in allc:
            allc[k] += [h[k] for h in H]
        mv = [h["move"] for h in H[1:]]
        line = (f"terrain_{i:04d}  路线 {R['rkind']:6s} {R['L']/1000:4.1f} km  步数 {len(H):3d}  候选 {len(R['cands'])}  "
                f"窗口覆盖 平均/最差：opt {np.mean([h['c_opt'] for h in H])*100:5.1f}/{min(h['c_opt'] for h in H)*100:5.1f}  "
                f"greedy {np.mean([h['c_greedy'] for h in H])*100:5.1f}  escort {np.mean([h['c_escort'] for h in H])*100:5.1f}  "
                f"hilltop {np.mean([h['c_hilltop'] for h in H])*100:5.1f}  每步移动中位 {np.median(mv) if mv else 0:4.0f} m  "
                f"两架穷举每步 {np.median([h['t_pair'] for h in H])*1000:4.0f} ms  建库 {R['t_lib']:.1f} s  总 {time.time()-t0:.0f} s")
        print(line, flush=True)
        lines.append(line)
    lines.append("")
    lines.append("全部步数汇总（平均 / 第 5 百分位）：" + "；".join(
        f"{k[2:]} {np.mean(v)*100:.1f}/{np.percentile(v, 5)*100:.1f}%" for k, v in allc.items()))
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + lines[-1])
    print(f"\n结果在: {OUT}")


if __name__ == "__main__":
    main()
