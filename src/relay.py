"""中继链 + 移动窗口覆盖：车队每前进一步，求"窗口道路 95% 覆盖、且全部无人机经视距链路连回指挥所"的最少架数。

运行（在 D:\\papermeeting2 下）：
    python src\\relay.py                 # 默认场景 0~5
    python src\\relay.py --scenes 0-19

模型（几何视距，1 GHz，门限 -98.9 dB；同 scene_gen / convoy）：
  指挥所：路线起点，天线离地 10 m；它本身也能覆盖看得见的路段。
  无人机：64 m 点阵、离地 50 m；覆盖无人机须在窗口道路 300 m 内，中继无人机不限。
  链路：两点之间视距通畅且自由空间增益不低于门限（约 2.1 km）。
每一步的方法：
  opt     联合选择 1~2 架覆盖无人机和它们的中继链，使总架数最少
          （覆盖用穷举；中继按到指挥所的最少跳数计，两条链不共用时按各自跳数相加，是上界）
  escort  沿路伴随：先试一架在窗口中点道路上方，不够再用 1/4、3/4 两架；再用最短中继链连回指挥所
输出 results\\04_relay_preview\\：每个场景的架数曲线、6 帧拼图、GIF，以及 summary.txt
"""
import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

import scene_gen as SG
import convoy as CV

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
C, U, RL = CFG["convoy"], CFG["uav"], CFG["relay"]
OUT = ROOT / "results" / "04_relay_preview"
LAM = 3e8 / U["freq"]
R_LINK = (LAM / (4 * np.pi)) * 10 ** (-U["th_db"] / 20)          # 自由空间门限对应的距离


def air_los(z, P, Q, K):
    """点对 P[i]–Q[i] 之间视距是否通畅（地形低于连线 0.5 m 以上）。"""
    t = (np.arange(1, K + 1) / (K + 1))[None, :]
    out = np.empty(len(P), bool)
    for k0 in range(0, len(P), 4096):
        p, q = P[k0:k0 + 4096], Q[k0:k0 + 4096]
        x = p[:, 0:1] + (q[:, 0:1] - p[:, 0:1]) * t
        y = p[:, 1:2] + (q[:, 1:2] - p[:, 1:2]) * t
        zs = p[:, 2:3] + (q[:, 2:3] - p[:, 2:3]) * t
        out[k0:k0 + 4096] = np.all(SG.sample_dem(z, x, y) < zs - 0.5, axis=1)
    return out


def build(idx):
    z, meta, polys = CV.load_scene(idx)
    rng = np.random.default_rng([idx, 2026])        # 路线选择（Y 字路走主路或支路）
    route, rkind = CV.make_route(polys, rng)
    rpts, L = SG.resample(route, C["sample"])
    # 无人机候选：全核心区点阵，离地 50 m，过避障检查
    lat = RL["lattice"]
    xs = -SG.HALF_CORE + lat / 2 + lat * np.arange(int(2 * SG.HALF_CORE / lat))
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    zg = SG.sample_dem(z, P[:, 0], P[:, 1])
    r = U["clear_r"]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = [SG.sample_dem(z, P[:, 0] + rr * np.cos(a), P[:, 1] + rr * np.sin(a)) for rr in (r / 2, r) for a in ang]
    ok = np.maximum(zg, np.max(ring, axis=0)) < zg + RL["agl"] - U["clear_dh"]
    nodes = np.stack([P[ok, 0], P[ok, 1], zg[ok] + RL["agl"], np.full(ok.sum(), RL["agl"])], 1)
    # 指挥所
    b = rpts[0]
    base = np.array([b[0], b[1], SG.sample_dem(z, b[0], b[1]) + RL["base_mast"]])
    # 覆盖：无人机 -> 路点；指挥所 -> 路点
    cov = SG.coverage_library(z, nodes, rpts)
    cov_b = SG.coverage_library(z, np.array([[base[0], base[1], base[2], RL["base_mast"]]]), rpts)[0]
    # 链路：无人机 <-> 无人机，指挥所 <-> 无人机
    n = len(nodes)
    I, J = np.triu_indices(n, 1)
    d = np.linalg.norm(nodes[I, :3] - nodes[J, :3], axis=1)
    near = d <= R_LINK
    los = np.zeros(len(I), bool)
    los[near] = air_los(z, nodes[I[near], :3], nodes[J[near], :3], RL["los_samples"])
    A = np.zeros((n, n), bool)
    A[I[los], J[los]] = True
    A |= A.T
    db = np.linalg.norm(nodes[:, :3] - base[None], axis=1)
    Lb = np.zeros(n, bool)
    m = db <= R_LINK
    Lb[m] = air_los(z, np.repeat(base[None], m.sum(), 0), nodes[m, :3], RL["los_samples"])
    # 到指挥所的最少跳数（直连为 1）与前驱
    hop = np.full(n, np.inf)
    pred = np.full(n, -1)
    dq = deque()
    for u in np.nonzero(Lb)[0]:
        hop[u] = 1; dq.append(u)
    nbrs = [np.nonzero(A[u])[0] for u in range(n)]
    while dq:
        u = dq.popleft()
        for v in nbrs[u]:
            if hop[v] == np.inf:
                hop[v] = hop[u] + 1; pred[v] = u; dq.append(v)
    return dict(idx=idx, z=z, route=route, rkind=rkind, rpts=rpts, L=L, nodes=nodes, base=base,
                cov=cov, cov_b=cov_b, A=A, Lb=Lb, hop=hop, pred=pred)


def chain(S, u):
    out = []
    while u != -1:
        out.append(int(u)); u = S["pred"][u]
    return out                                           # u, …, 直连指挥所的那一架


def solve_step(S, cols, target=None):
    target = U["target"] if target is None else target
    nodes, hop, A = S["nodes"], S["hop"], S["A"]
    nw = len(cols)
    need = int(np.ceil(target * nw - 1e-9))
    base_cov = S["cov_b"][cols]
    if base_cov.sum() >= need:
        return 0, [], [], base_cov
    w = S["rpts"][cols]
    dmin = np.min(np.hypot(nodes[:, 0:1] - w[None, :, 0], nodes[:, 1:2] - w[None, :, 1]), axis=1)
    cand = np.nonzero((dmin <= RL["cover_dist"]) & np.isfinite(hop))[0]
    if len(cand) == 0:
        return None, [], [], base_cov
    cw = S["cov"][np.ix_(cand, cols)] | base_cov[None, :]
    best = (np.inf, None)
    # 一架覆盖
    one = cw.sum(axis=1) >= need
    if one.any():
        k = cand[one][np.argmin(hop[cand[one]])]
        best = (hop[k], (int(k),))
    # 两架覆盖
    a = CV.pack(cw)
    cnt = np.bitwise_count(a[:, None] | a[None, :])
    ii, jj = np.nonzero(np.triu(cnt >= need, 1))
    if len(ii):
        u, v = cand[ii], cand[jj]
        hu, hv = hop[u], hop[v]
        cost = np.where(A[u, v], 2 + np.minimum(hu, hv) - 1, hu + hv)
        k = int(np.argmin(cost))
        if cost[k] < best[0]:
            best = (cost[k], (int(u[k]), int(v[k])))
    if best[1] is None:
        return None, [], [], base_cov
    cover = list(best[1])
    relays = set()
    if len(cover) == 2 and A[cover[0], cover[1]]:
        far, nearu = sorted(cover, key=lambda q: hop[q], reverse=True)
        relays |= set(chain(S, nearu)[1:])
    else:
        for q in cover:
            relays |= set(chain(S, q)[1:])
    relays -= set(cover)
    covered = np.any(S["cov"][np.ix_(cover, cols)], axis=0) | base_cov
    return int(best[0]), cover, sorted(relays), covered


def escort_step(S, cols):
    """沿路伴随 + 最短中继链：先试一架悬停在窗口中点道路上方，不够再用 1/4、3/4 两架。"""
    nodes, hop, A = S["nodes"], S["hop"], S["A"]
    w = S["rpts"][cols]
    base_cov = S["cov_b"][cols]
    need = int(np.ceil(U["target"] * len(cols) - 1e-9))
    if base_cov.sum() >= need:
        return 0

    def above(q):
        p = w[int(q * (len(w) - 1))]
        return int(np.argmin(np.hypot(nodes[:, 0] - p[0], nodes[:, 1] - p[1])))

    m = above(0.5)
    if np.isfinite(hop[m]) and (S["cov"][m, cols] | base_cov).sum() >= need:
        return int(hop[m])
    u, v = above(0.25), above(0.75)
    if not (np.isfinite(hop[u]) and np.isfinite(hop[v])):
        return None
    if (np.any(S["cov"][np.ix_([u, v], cols)], axis=0) | base_cov).sum() < need:
        return None
    return int(2 + (min(hop[u], hop[v]) - 1 if A[u, v] else hop[u] - 1 + hop[v] - 1))


def run(idx):
    t0 = time.time()
    S = build(idx)
    t_build = time.time() - t0
    nw = int(round(C["window"] / C["sample"]))
    steps = list(range(0, max(1, len(S["rpts"]) - nw + 1), int(round(C["step"] / C["sample"]))))
    hist = []
    for k0 in steps:
        cols = np.arange(k0, min(k0 + nw, len(S["rpts"])))
        t1 = time.time()
        n_opt, cover, relays, covered = solve_step(S, cols)
        t_s = time.time() - t1
        hist.append(dict(s=k0 * C["sample"], cols=cols, n_opt=n_opt, cover=cover, relays=relays,
                         covered=covered, n_esc=escort_step(S, cols), t=t_s))
    S["hist"], S["t_build"] = hist, t_build
    return S


# ------------------------------------------------------------------ 画图
def frame(ax, S, h):
    from matplotlib.colors import LightSource
    import matplotlib.cm as cm
    NB, NC = SG.NB, SG.NC
    zc = S["z"][NB:NB + NC + 1, NB:NB + NC + 1]
    ax.imshow(LightSource(315, 40).shade(zc, cmap=cm.gist_earth, vert_exag=2, blend_mode="soft"),
              origin="lower", extent=[-SG.HALF_CORE, SG.HALF_CORE, -SG.HALF_CORE, SG.HALF_CORE])
    rp = S["rpts"]
    ax.plot(S["route"][:, 0], S["route"][:, 1], color="0.35", lw=1.0)
    cols = h["cols"]
    cv = h["covered"]
    ax.scatter(rp[cols][cv, 0], rp[cols][cv, 1], s=7, c="#d62728", zorder=3)
    ax.scatter(rp[cols][~cv, 0], rp[cols][~cv, 1], s=9, c="k", zorder=3)
    ax.plot(rp[cols[0], 0], rp[cols[0], 1], "s", ms=7, mfc="yellow", mec="k", zorder=5)
    b = S["base"]
    ax.plot(b[0], b[1], "*", ms=14, mfc="white", mec="k", zorder=6)
    nd = S["nodes"]
    # 画链路：覆盖无人机沿前驱连回指挥所
    for q in h["cover"]:
        ch = chain(S, q)
        pts = [nd[c, :2] for c in ch] + [b[:2]]
        pts = np.array(pts)
        ax.plot(pts[:, 0], pts[:, 1], color="cyan", lw=1.0, ls="--", zorder=4)
    if h["relays"]:
        r = nd[h["relays"]]
        ax.scatter(r[:, 0], r[:, 1], marker="o", s=45, c="orange", edgecolors="k", lw=0.7, zorder=6)
    if h["cover"]:
        c = nd[h["cover"]]
        ax.scatter(c[:, 0], c[:, 1], marker="^", s=70, c="cyan", edgecolors="k", lw=0.8, zorder=7)
    ax.set_title(f"s={h['s']:.0f} m | N opt={h['n_opt']} | N escort={h['n_esc']}", fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def save(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    tag = f"terrain_{S['idx']:04d}"
    H = S["hist"]
    fig, ax = plt.subplots(figsize=(7, 3))
    s = [h["s"] for h in H]
    ax.step(s, [np.nan if h["n_opt"] is None else h["n_opt"] for h in H], where="post", label="opt (joint cover + relay)")
    ax.step(s, [np.nan if h["n_esc"] is None else h["n_esc"] for h in H], where="post", ls="--", label="escort + shortest relay chain")
    ax.set_xlabel("convoy position along route (m)"); ax.set_ylabel("UAVs needed"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / f"{tag}_n_curve.png", dpi=100); plt.close(fig)
    pick = np.unique(np.linspace(0, len(H) - 1, 6).round().astype(int))
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, k in zip(axes.ravel(), pick):
        frame(ax, S, H[k])
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle(f"{tag} | star: command post | yellow: convoy | red/black: window road covered/uncovered | "
                 f"cyan: covering UAVs | orange: relays | dashed: relay chain", fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(OUT / f"{tag}_frames.png", dpi=85); plt.close(fig)
    imgs = []
    for h in H:
        f, ax = plt.subplots(figsize=(4.6, 4.8))
        frame(ax, S, h)
        f.tight_layout(); f.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(f.canvas.buffer_rgba())[..., :3]))
        plt.close(f)
    imgs[0].save(OUT / f"{tag}.gif", save_all=True, append_images=imgs[1:], duration=350, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="0-5")
    args = ap.parse_args()
    a, b = (args.scenes.split("-") + [None])[:2]
    ids = range(int(a), int(b) + 1) if b else [int(a)]
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"relay 预览  {time.strftime('%Y-%m-%d %H:%M:%S')}  窗口 {C['window']:.0f} m，步长 {C['step']:.0f} m，"
             f"目标 {U['target']*100:.0f}%，无人机离地 {RL['agl']:.0f} m，链路距离上限 {R_LINK:.0f} m", ""]
    all_opt, all_esc, diff = [], [], []
    for i in ids:
        t0 = time.time()
        S = run(i)
        save(S)
        H = S["hist"]
        no = [h["n_opt"] for h in H]
        ne = [h["n_esc"] for h in H]
        all_opt += [v for v in no if v is not None]
        all_esc += [v for v in ne if v is not None]
        diff += [e - o for o, e in zip(no, ne) if o is not None and e is not None]
        line = (f"terrain_{i:04d}  {S['rkind']:6s} {S['L']/1000:4.1f} km  步数 {len(H):3d}  节点 {len(S['nodes'])}  "
                f"直连指挥所的路段 {S['cov_b'].mean()*100:4.0f}%  架数 opt 最大 {max([v for v in no if v is not None], default=-1)}，"
                f"分布 {dict(zip(*np.unique([v for v in no if v is not None], return_counts=True)))}；"
                f"escort 不可行 {ne.count(None)} 步  opt 不可行 {no.count(None)} 步  "
                f"每步求解中位 {np.median([h['t'] for h in H])*1000:.0f} ms  建图 {S['t_build']:.1f} s  总 {time.time()-t0:.0f} s")
        print(line, flush=True)
        lines.append(line)
    lines.append("")
    if all_opt:
        lines.append(f"全部步数：opt 架数分布 {dict(zip(*np.unique(all_opt, return_counts=True)))}；"
                     f"escort 架数分布 {dict(zip(*np.unique(all_esc, return_counts=True)))}；"
                     f"同一步 escort 比 opt 多用的架数 平均 {np.mean(diff):.2f}，多用 ≥1 架的步数占 {np.mean(np.array(diff) >= 1)*100:.0f}%")
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + lines[-1])
    print(f"\n结果在: {OUT}")


if __name__ == "__main__":
    main()
