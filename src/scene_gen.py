"""随机丘陵地形 + 随机道路（单条弯路 / Y 字岔路）生成，附几何视距覆盖的快速检查。

运行（在 D:\\papermeeting2 下）：
    python src\\scene_gen.py --n 40            # 生成 40 个预览场景并出俯视图
    python src\\scene_gen.py --n 40 --start 0  # 续跑/指定编号

输出：
    data\\scenes\\terrain_XXXX\\   dem.npy（全幅节点高程）、road_pts.npy、road_mask.npy、meta.json、
                                  scene.xml + meshes\\terrain.ply（留给后面的 Sionna 复核）
    results\\02_scene_preview\\    page_XX.png（每页 20 个场景）、summary.txt

坐标约定：核心区中心为原点，x 向东、y 向北；数组 [iy, ix]；
节点 i 的坐标 = -L_full/2 + cell*i；核心区格子 (iy, ix) 的中心 = -1024 + cell*(i+0.5)。
"""
import argparse
import heapq
import json
import time
from pathlib import Path

import numpy as np
import yaml
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
G, T, R, U = CFG["grid"], CFG["terrain"], CFG["road"], CFG["uav"]
CELL = float(G["cell"])
NC, NB = int(G["core_cells"]), int(G["buffer_cells"])
NF = NC + 2 * NB                      # 全幅格子数
NN = NF + 1                           # 全幅节点数
L_FULL = NF * CELL
HALF_CORE = NC * CELL / 2


# ------------------------------------------------------------------ 地形
def gen_terrain(rng, relief):
    """谱合成：在更大的周期网格上生成再裁剪，避免周期边界的接缝。"""
    n = int(2 ** np.ceil(np.log2(NN * 1.25)))
    k1 = np.fft.fftfreq(n, d=CELL)
    k = np.sqrt(k1[None, :] ** 2 + k1[:, None] ** 2)
    k[0, 0] = 1e9
    amp = k ** (-T["beta"] / 2.0)
    amp[(k < 1.0 / T["wl_max"]) | (k > 1.0 / T["wl_min"])] = 0.0
    spec = amp * np.exp(2j * np.pi * rng.random((n, n)))
    z = np.real(np.fft.ifft2(spec))[:NN, :NN]
    core = z[NB:NB + NC + 1, NB:NB + NC + 1]
    z = (z - core.min()) / (core.max() - core.min()) * relief + T["base_elev"]
    return z.astype(np.float64)


def node_xy(i):
    return -L_FULL / 2 + CELL * np.asarray(i, dtype=np.float64)


def sample_dem(z, x, y):
    """全幅节点高程的双线性插值，x、y 为任意形状数组（m）。"""
    fx = (np.asarray(x) + L_FULL / 2) / CELL
    fy = (np.asarray(y) + L_FULL / 2) / CELL
    fx = np.clip(fx, 0, NN - 1.000001)
    fy = np.clip(fy, 0, NN - 1.000001)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    tx, ty = fx - x0, fy - y0
    z00, z10 = z[y0, x0], z[y0, x0 + 1]
    z01, z11 = z[y0 + 1, x0], z[y0 + 1, x0 + 1]
    return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty


# ------------------------------------------------------------------ 道路
NB16 = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
        (2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]


def road_graph(z, rng, gmax):
    """核心区上 graph_step 间距的粗网格，16 邻接；纵坡超过 gmax 的边删去。"""
    step = R["graph_step"]
    m = int(round(2 * HALF_CORE / step)) + 1
    xs = -HALF_CORE + step * np.arange(m)
    X, Y = np.meshgrid(xs, xs)
    Z = sample_dem(z, X, Y)
    zmin, zrng = Z.min(), max(Z.max() - Z.min(), 1.0)
    noise = ndimage.gaussian_filter(rng.standard_normal((m, m)), sigma=6)
    noise = 1.0 + R["noise"] * noise / (np.abs(noise).max() + 1e-9)
    db = np.minimum(np.minimum(X + HALF_CORE, HALF_CORE - X), np.minimum(Y + HALF_CORE, HALF_CORE - Y))
    noise = noise * (1.0 + R.get("w_edge", 0.0) * np.clip(1 - db / 120.0, 0, 1))
    rows, cols, w = [], [], []
    idx = np.arange(m * m).reshape(m, m)
    for dx, dy in NB16:
        sy0, sy1 = max(0, -dy), m - max(0, dy)
        sx0, sx1 = max(0, -dx), m - max(0, dx)
        a = idx[sy0:sy1, sx0:sx1]
        b = idx[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]
        za = Z[sy0:sy1, sx0:sx1]
        zb = Z[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]
        L = step * np.hypot(dx, dy)
        # 长边中点也查一次，防止跨过小山包
        zm = sample_dem(z, (X[sy0:sy1, sx0:sx1] + X[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]) / 2,
                        (Y[sy0:sy1, sx0:sx1] + Y[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]) / 2)
        grade = np.maximum(np.abs(zb - za), 2 * np.maximum(np.abs(zm - za), np.abs(zb - zm))) / L
        elev = ((za + zb) / 2 - zmin) / zrng
        nz = (noise[sy0:sy1, sx0:sx1] + noise[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx]) / 2
        cost = L * (1 + R["w_grade"] * (grade / gmax) ** 2 + R["w_elev"] * elev) * nz
        ok = grade <= gmax
        rows.append(a[ok]); cols.append(b[ok]); w.append(cost[ok])
    A = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(m * m, m * m)).tocsr()
    return A, xs, Z, m


def boundary_nodes(m, side):
    i = np.arange(m)
    if side == 0: return np.stack([np.zeros(m, int), i], 1)          # 南边 (iy=0)
    if side == 1: return np.stack([i, np.full(m, m - 1)], 1)         # 东边
    if side == 2: return np.stack([np.full(m, m - 1), i], 1)         # 北边
    return np.stack([i, np.zeros(m, int)], 1)                        # 西边


def pick_endpoint(rng, Z, m, side):
    nodes = boundary_nodes(m, side)[3:-3]                            # 不取角上
    zz = Z[nodes[:, 0], nodes[:, 1]]
    low = nodes[zz <= np.quantile(zz, 0.35)]
    iy, ix = low[rng.integers(len(low))]
    return int(iy * m + ix)


def shortest(A, s, t):
    d, pred = dijkstra(A, indices=s, return_predecessors=True)
    if not np.isfinite(d[t]):
        return None
    path, v = [], t
    while v != s:
        path.append(v); v = pred[v]
    path.append(s)
    return path[::-1]


def chaikin(P, it=2):
    for _ in range(it):
        Q = np.empty((2 * (len(P) - 1), 2))
        Q[0::2] = 0.75 * P[:-1] + 0.25 * P[1:]
        Q[1::2] = 0.25 * P[:-1] + 0.75 * P[1:]
        P = np.vstack([P[:1], Q, P[-1:]])
    return P


def resample(P, ds):
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.arange(0, s[-1], ds)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1), s[-1]


def gen_roads(z, rng):
    kind = "Y" if rng.random() < R["p_y"] else "single"
    for gmax in R["grade_max"]:
        A, xs, Z, m = road_graph(z, rng, gmax)
        sa = int(rng.integers(4))
        sb = (sa + 2) % 4 if rng.random() < 0.7 else (sa + rng.choice([1, 3])) % 4
        a, b = pick_endpoint(rng, Z, m, sa), pick_endpoint(rng, Z, m, sb)
        main = shortest(A, a, b)
        if main is None:
            continue
        paths = [main]
        if kind == "Y":
            sides = [s for s in range(4) if s not in (sa, sb)]
            sc_ = int(rng.choice(sides))
            j = main[int(len(main) * rng.uniform(0.3, 0.7))]
            br = shortest(A, j, pick_endpoint(rng, Z, m, sc_))
            if br is None:
                kind = "single"
            else:
                paths.append(br)
        polys = []
        for p in paths:
            iy, ix = np.divmod(np.array(p), m)
            P = np.stack([xs[ix], xs[iy]], 1)
            polys.append(chaikin(P, 2))
        return kind, gmax, polys
    return None, None, None


def road_stats(z, polys):
    pts, length, gr = [], 0.0, []
    for P in polys:
        Q, L = resample(P, R["sample"])
        pts.append(Q); length += L
        F, _ = resample(P, 4.0)
        zf = sample_dem(z, F[:, 0], F[:, 1])
        win = 5                                           # 20 m 窗口内的平均纵坡
        if len(zf) > win:
            gr.append(np.abs(zf[win:] - zf[:-win]) / (4.0 * win))
    pts = np.vstack(pts)
    return pts, length, float(np.max(np.concatenate(gr))) if gr else 0.0


def road_mask(polys):
    """核心区 256x256：格子中心到道路折线距离 <= half_width 的格子记 1。"""
    c = -HALF_CORE + CELL * (np.arange(NC) + 0.5)
    X, Y = np.meshgrid(c, c)
    mask = np.zeros((NC, NC), np.uint8)
    for P in polys:
        F, _ = resample(P, 2.0)
        ix = np.clip(((F[:, 0] + HALF_CORE) / CELL).astype(int), 0, NC - 1)
        iy = np.clip(((F[:, 1] + HALF_CORE) / CELL).astype(int), 0, NC - 1)
        mask[iy, ix] = 1
    r = int(np.ceil(R["half_width"] / CELL))
    if r > 0:
        mask = ndimage.binary_dilation(mask, iterations=1).astype(np.uint8) if R["half_width"] > CELL / 2 else mask
    return mask


# ------------------------------------------------------------------ 几何视距覆盖（检查用）
def candidates(z):
    lat = U["lattice"]
    xs = -HALF_CORE + lat / 2 + lat * np.arange(int(2 * HALF_CORE / lat))
    X, Y = np.meshgrid(xs, xs)
    X, Y = X.ravel(), Y.ravel()
    zg = sample_dem(z, X, Y)
    r = U["clear_r"]
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = [sample_dem(z, X + rr * np.cos(a), Y + rr * np.sin(a)) for rr in (r / 2, r) for a in ang]
    zmax = np.maximum(zg, np.max(ring, axis=0))
    out = []
    for h in U["agl"]:
        ok = zmax < zg + h - U["clear_dh"]
        out.append(np.stack([X[ok], Y[ok], (zg + h)[ok], np.full(ok.sum(), h)], 1))
    return np.vstack(out)                                  # (M, 4): x, y, z 绝对高度, 离地高度


def min_visible_height(z, uxy, rpts, zr, K=192):
    """每个水平位置 u 对每个路点 r：u 处需要的最低绝对高度才能看见 r（离地 1.5 m）。
    返回 (Npos, Nroad)。沿线段取 K 个点，跳过接收点脚下 3 m。"""
    t = (np.arange(1, K + 1) / (K + 1))[None, None, :]           # 从接收点出发的比例
    out = np.empty((len(uxy), len(rpts)), np.float32)
    for k0 in range(0, len(uxy), 64):
        u = uxy[k0:k0 + 64]
        dx = u[:, None, 0:1] - rpts[None, :, 0:1]
        dy = u[:, None, 1:2] - rpts[None, :, 1:2]
        xs = rpts[None, :, 0:1] + dx * t
        ys = rpts[None, :, 1:2] + dy * t
        zt = sample_dem(z, xs, ys)
        dist = np.hypot(dx, dy)
        skip = t * dist < 3.0
        need = zr[None, :, None] + (zt - zr[None, :, None]) / t
        need = np.where(skip, -1e9, need)
        out[k0:k0 + 64] = need.max(axis=2)
    return out


def coverage_library(z, cands, rpts):
    zr = sample_dem(z, rpts[:, 0], rpts[:, 1]) + U["rx_h"]
    pos, inv = np.unique(cands[:, :2], axis=0, return_inverse=True)
    need = min_visible_height(z, pos, rpts, zr)
    vis = cands[:, 2][:, None] >= need[inv.ravel()]
    d = np.sqrt((cands[:, 0:1] - rpts[None, :, 0]) ** 2 + (cands[:, 1:2] - rpts[None, :, 1]) ** 2
                + (cands[:, 2:3] - zr[None, :]) ** 2)
    lam = 3e8 / U["freq"]
    fs = -20 * np.log10(4 * np.pi * d / lam)
    return vis & (fs >= U["th_db"])


def greedy_n(cov, target):
    covered = np.zeros(cov.shape[1], bool)
    chosen = []
    while covered.mean() < target and len(chosen) < 30:
        gain = (cov & ~covered).sum(axis=1)
        j = int(np.argmax(gain))
        if gain[j] == 0:
            break
        chosen.append(j); covered |= cov[j]
    return chosen, covered


# ------------------------------------------------------------------ 写出
def write_ply(path, verts, faces):
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(verts)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              f"element face {len(faces)}\n"
              "property list uchar int vertex_indices\n"
              "end_header\n")
    fdt = np.dtype([("n", "u1"), ("i", "<i4", (3,))])
    f = np.empty(len(faces), dtype=fdt)
    f["n"] = 3
    f["i"] = faces
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(verts.astype("<f4").tobytes())
        fh.write(f.tobytes())


def write_sionna(d, z):
    xs = node_xy(np.arange(NN))
    X, Y = np.meshgrid(xs, xs)
    verts = np.stack([X.ravel(), Y.ravel(), z.ravel()], 1)
    j, i = np.mgrid[0:NF, 0:NF]
    v00 = (j * NN + i).ravel()
    faces = np.empty((NF * NF * 2, 3), np.int32)
    faces[0::2] = np.stack([v00, v00 + 1, v00 + NN + 1], 1)
    faces[1::2] = np.stack([v00, v00 + NN + 1, v00 + NN], 1)
    (d / "meshes").mkdir(parents=True, exist_ok=True)
    write_ply(d / "meshes" / "terrain.ply", verts, faces)
    (d / "scene.xml").write_text("""<scene version="2.1.0">
    <bsdf type="itu-radio-material" id="mat-itu_medium_dry_ground">
        <string name="type" value="medium_dry_ground"/>
        <float name="thickness" value="0.1"/>
    </bsdf>
    <shape type="ply" id="mesh-terrain">
        <string name="filename" value="meshes/terrain.ply"/>
        <boolean name="face_normals" value="true"/>
        <ref id="mat-itu_medium_dry_ground" name="bsdf"/>
    </shape>
</scene>
""", encoding="utf-8")


def make_scene(idx, seed_base, with_cov=True):
    rng = np.random.default_rng(seed_base * 100003 + idx)
    for attempt in range(20):
        relief = float(rng.uniform(*T["relief"]))
        z = gen_terrain(rng, relief)
        kind, gmax, polys = gen_roads(z, rng)
        if polys is not None:
            break
    if polys is None:
        raise RuntimeError("20 次都没生成出符合纵坡的道路")
    rpts, length, maxg = road_stats(z, polys)
    info = dict(name=f"terrain_{idx:04d}", seed=seed_base * 100003 + idx, relief=relief, road_kind=kind,
                grade_limit=gmax, road_len=length, road_max_grade_20m=maxg, n_road_pts=len(rpts))
    res = dict(z=z, polys=polys, rpts=rpts, info=info)
    if with_cov:
        t0 = time.time()
        cands = candidates(z)
        cov = coverage_library(z, cands, rpts)
        chosen, covered = greedy_n(cov, U["target"])
        info.update(n_cands=len(cands), n95=len(chosen) if covered.mean() >= U["target"] else None,
                    cov_reached=float(covered.mean()), cov_1uav_best=float(cov.mean(axis=1).max()),
                    t_cov=time.time() - t0)
        res.update(cands=cands, chosen=chosen, covered=covered)
    return res


def save_scene(res, d):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "dem.npy", res["z"].astype(np.float32))
    np.save(d / "road_pts.npy", res["rpts"].astype(np.float32))
    np.save(d / "road_mask.npy", road_mask(res["polys"]))
    meta = dict(res["info"])
    meta["road_polylines"] = [P.round(2).tolist() for P in res["polys"]]
    if "chosen" in res:
        meta["preview_greedy_uavs"] = res["cands"][res["chosen"]].round(1).tolist()
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    write_sionna(d, res["z"])


def draw(ax, res):
    from matplotlib.colors import LightSource
    z = res["z"][NB:NB + NC + 1, NB:NB + NC + 1]
    ext = [-HALF_CORE, HALF_CORE, -HALF_CORE, HALF_CORE]
    ls = LightSource(azdeg=315, altdeg=40)
    ax.imshow(ls.shade(z, cmap=__import__("matplotlib").cm.gist_earth, vert_exag=3, blend_mode="soft"),
              origin="lower", extent=ext)
    ax.contour(z, levels=np.arange(np.floor(z.min() / 10) * 10, z.max(), 10), colors="k",
               linewidths=0.25, alpha=0.4, origin="lower", extent=ext)
    for P in res["polys"]:
        ax.plot(P[:, 0], P[:, 1], color="#d62728", lw=1.6)
    inf = res["info"]
    if "covered" in res:
        rp, cv = res["rpts"], res["covered"]
        ax.scatter(rp[~cv, 0], rp[~cv, 1], s=5, c="k", zorder=3)
        c = res["cands"][res["chosen"]]
        ax.scatter(c[:, 0], c[:, 1], marker="^", s=40, c="cyan", edgecolors="k", lw=0.6, zorder=4)
    n95 = inf.get("n95")
    ax.set_title(f"#{inf['name'][-4:]} relief {inf['relief']:.0f} m | {inf['road_kind']} {inf['road_len']/1000:.1f} km"
                 f" | max grade {inf['road_max_grade_20m']*100:.0f}% | N95={n95 if n95 else '>30'}", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cov", action="store_true", help="不做几何视距覆盖检查（更快）")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_res = ROOT / "results" / "02_scene_preview"
    out_res.mkdir(parents=True, exist_ok=True)
    rows, page, k_on_page, t_all = [], 1, 0, time.time()
    fig, axes = None, None
    for idx in range(args.start, args.start + args.n):
        t0 = time.time()
        try:
            res = make_scene(idx, args.seed, not args.no_cov)
        except RuntimeError as e:
            print(f"terrain_{idx:04d}: 跳过（{e}）", flush=True)
            continue
        save_scene(res, ROOT / "data" / "scenes" / res["info"]["name"])
        inf = res["info"]
        rows.append(inf)
        print(f"{inf['name']}: 起伏 {inf['relief']:.0f} m，{inf['road_kind']}，路长 {inf['road_len']/1000:.2f} km，"
              f"纵坡上限 {inf['grade_limit']*100:.0f}%（实测 20 m 平均最大 {inf['road_max_grade_20m']*100:.1f}%），"
              f"N95={inf.get('n95')}，耗时 {time.time()-t0:.1f} s", flush=True)
        if k_on_page == 0:
            fig, axes = plt.subplots(4, 5, figsize=(20, 16.5))
        draw(axes.ravel()[k_on_page], res)
        k_on_page += 1
        if k_on_page == 20 or idx == args.start + args.n - 1:
            for a in axes.ravel()[k_on_page:]:
                a.axis("off")
            fig.suptitle("red: road | cyan: greedy UAVs (geometric LoS, 1 GHz, no connectivity) | black dots: uncovered road", fontsize=11)
            fig.tight_layout(rect=[0, 0, 1, 0.98])
            fig.savefig(out_res / f"page_{page:02d}.png", dpi=80)
            plt.close(fig)
            page += 1; k_on_page = 0
    # 汇总
    lines = [f"scene_gen 预览  {time.strftime('%Y-%m-%d %H:%M:%S')}  场景 {len(rows)} 个，总耗时 {time.time()-t_all:.0f} s", ""]
    rel = np.array([r["relief"] for r in rows]); L = np.array([r["road_len"] for r in rows])
    mg = np.array([r["road_max_grade_20m"] for r in rows])
    kinds = [r["road_kind"] for r in rows]
    lines.append(f"起伏 {rel.min():.0f}~{rel.max():.0f} m；路长 {L.min()/1000:.2f}~{L.max()/1000:.2f} km（中位 {np.median(L)/1000:.2f}）；"
                 f"Y 字 {kinds.count('Y')} 个、单条 {kinds.count('single')} 个")
    lines.append(f"20 m 平均纵坡最大值：中位 {np.median(mg)*100:.1f}%，最大 {mg.max()*100:.1f}%；"
                 f"需要放宽纵坡上限的场景 {sum(r['grade_limit'] > R['grade_max'][0] for r in rows)} 个")
    if not args.no_cov:
        n = [r["n95"] for r in rows]
        ok = [v for v in n if v is not None]
        hist = {k: ok.count(k) for k in sorted(set(ok))}
        lines.append(f"道路 95% 覆盖所需架数（几何视距、不含连通约束、仅供预览）：{hist}；达不到的 {n.count(None)} 个")
        lines.append(f"单架最好能覆盖的道路比例：中位 {np.median([r['cov_1uav_best'] for r in rows]):.2f}")
        lines.append(f"每个场景覆盖检查耗时：中位 {np.median([r['t_cov'] for r in rows]):.1f} s")
    lines.append("")
    for r in rows:
        lines.append(f"{r['name']}  起伏 {r['relief']:6.1f}  {r['road_kind']:6s}  路长 {r['road_len']:6.0f}  "
                     f"坡度上限 {r['grade_limit']:.2f}  实测 {r['road_max_grade_20m']*100:4.1f}%  N95 {r.get('n95')}")
    (out_res / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"\n图和汇总在: {out_res}")


if __name__ == "__main__":
    main()
