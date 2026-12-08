r"""E11b：真实地形零样本测试集 —— 从 FABDEM 真实高程瓦片里截取丘陵地块，接进我们自己的仿真管线。

新文件。只新建 data\scenes\terrain_3000.../terrain_3100...、data\relay_ds_v2\、data\joint_ds\ 里对应编号，
结果写 results\32_e11b_real_dem\；不动任何已有文件，已存在自动跳过，可中断续跑。

与 E11a（make_ood_pool.py，生成器造新地形统计）的区别只有一个：
    地形不是造出来的，是从真实 DEM 里截的；道路仍用 scene_gen.gen_roads 在真实地形上铺。

两组：
    real_mid     起伏 100~180 m（与训练同档，考"真实地貌纹理"的迁移）  编号 3000 起
    real_rugged  起伏 180~250 m（更崎岖，同时考起伏外推）              编号 3100 起

用法（PowerShell，整行粘贴）：
    cd D:\papermeeting2
    python src\make_real_pool.py --select                       # 只扫瓦片、出候选 CSV，不建场景
    python src\make_real_pool.py --kind real_mid                # 建场景（默认 40 个）
    python src\make_real_pool.py --kind real_rugged --n 30
    python src\make_real_pool.py --kind real_mid --quick        # 冒烟：只建 2 个
"""
import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
DEM_DIR = Path(r"E:\data\dem\fabdem_cn")
OUT = ROOT / "results" / "32_e11b_real_dem"
REACH = (72.0, 144.0)
EARTH_R = 6371000.0
CORE_M = SG.NC * SG.CELL                      # 2048 m
HALF_M = CORE_M / 2.0
STEP_M = 3.0e3                                # 粗筛候选的步长
MIN_SEP_M = 6.0e3                             # 地块之间最小间距
MAX_PER_TILE = 2
SEED = 2026

KINDS = {
    "real_mid": dict(relief=[100.0, 180.0], start=3000, end=3099, name="真实·中等起伏", target=40),
    "real_rugged": dict(relief=[180.0, 250.0], start=3100, end=3199, name="真实·崎岖", target=30),
}


# ------------------------------------------------------------------ DEM 读取
def read_tile(path):
    with rasterio.open(path) as s:
        a = s.read(1).astype(np.float32)
        nod = s.nodata if s.nodata is not None else -9999.0
        return a, s.transform, float(nod)


def px_per_m(transform, lat, axis):
    """每米对应多少像元。经向按 cos(lat) 修正。"""
    deg_per_px = abs(transform.a)
    m_per_deg_lat = EARTH_R * math.pi / 180.0
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(lat))
    return 1.0 / (deg_per_px * (m_per_deg_lon if axis == "x" else m_per_deg_lat))


def candidates_from_tile(path):
    """返回该瓦片内所有满足条件的候选：[(lat, lon, relief), ...]"""
    a, T, nod = read_tile(path)
    H, W = a.shape
    lat_tile = T.f + T.e * 0  # 瓦片南边界纬度
    lat_c = lat_tile + abs(T.e) * H / 2
    ky = int(round(CORE_M * px_per_m(T, lat_c, "y")))
    kx = int(round(CORE_M * px_per_m(T, lat_c, "x")))
    ky, kx = max(ky, 3), max(kx, 3)
    valid = (a > nod + 1.0) & np.isfinite(a)
    rel = ndimage.maximum_filter(a, size=(ky, kx), mode="nearest") - \
          ndimage.minimum_filter(a, size=(ky, kx), mode="nearest")
    # 窗口内全部有效：对 valid 做最小值滤波，1 表示全是有效像元
    allok = ndimage.minimum_filter(valid.astype(np.uint8), size=(ky, kx), mode="nearest") == 1
    lowmin = ndimage.minimum_filter(a, size=(ky, kx), mode="nearest")

    poor = (rel < 100.0) | (rel > 250.0) | (~allok) | (lowmin <= 1.0)
    # 边缘留足：地块半宽 + 1 像元
    m = int(math.ceil(max(ky, kx) / 2)) + 1
    poor[:m, :] = True
    poor[-m:, :] = True
    poor[:, :m] = True
    poor[:, -m:] = True

    sy = max(int(round(STEP_M * px_per_m(T, lat_c, "y"))), 1)
    sx = max(int(round(STEP_M * px_per_m(T, lat_c, "x"))), 1)
    out = []
    for row in range(m, H - m, sy):
        for col in range(m, W - m, sx):
            if poor[row, col]:
                continue
            lon, lat = T * (col + 0.5, row + 0.5)
            out.append((float(lat), float(lon), float(rel[row, col])))
    return out


# ------------------------------------------------------------------ 截取地块
def extract_scene(path, lat0, lon0):
    """把 2560 m×2560 m 的地块插值成 SG 的场景节点阵 z（321×321，i 向北为正）。"""
    a, T, nod = read_tile(path)
    inv = ~T
    xs = -SG.L_FULL / 2 + SG.CELL * np.arange(SG.NN)      # 西→东
    ys = -SG.L_FULL / 2 + SG.CELL * np.arange(SG.NN)      # 南→北
    X, Y = np.meshgrid(xs, ys)                            # [i, j] = [y, x]

    dlat = np.degrees(Y / EARTH_R)
    dlon = np.degrees(X / (EARTH_R * math.cos(math.radians(lat0))))
    lat = lat0 + dlat
    lon = lon0 + dlon

    col, row = inv * (lon, lat)
    u = col - 0.5
    v = row - 0.5
    if u.min() < 0 or v.min() < 0 or u.max() > a.shape[1] - 2 or v.max() > a.shape[0] - 2:
        raise RuntimeError("地块越出瓦片范围")
    i0 = np.floor(v).astype(np.int64)
    j0 = np.floor(u).astype(np.int64)
    tv = (v - i0).astype(np.float32)
    tu = (u - j0).astype(np.float32)
    z00 = a[i0, j0]
    z01 = a[i0, j0 + 1]
    z10 = a[i0 + 1, j0]
    z11 = a[i0 + 1, j0 + 1]
    z = (z00 * (1 - tu) + z01 * tu) * (1 - tv) + (z10 * (1 - tu) + z11 * tu) * tv
    if not np.all(np.isfinite(z)) or (z <= nod + 1.0).any():
        raise RuntimeError("地块内出现 nodata")
    core = z[SG.NB:SG.NB + SG.NC + 1, SG.NB:SG.NB + SG.NC + 1]
    e0, e1 = float(core.min()), float(core.max())
    # 平地占比：核心区格心坡度 < 1% 的比例（水面在 FABDEM 里被压平，铺路会跑到水面上）
    cc = core[:SG.NC, :SG.NC]
    gy, gx = np.gradient(cc, SG.CELL)
    slope = np.hypot(gx, gy)
    flat_frac = float((slope < 0.01).mean())
    if flat_frac > 0.15:
        raise RuntimeError(f"平地占比 {flat_frac*100:.0f}% > 15%，疑似水面")
    z = (z - e0 + SG.T["base_elev"]).astype(np.float64)
    return z, e0, e1, flat_frac


# ------------------------------------------------------------------ 建一个场景
def one(task):
    idx, kind, path, lat0, lon0, relief = task
    t0 = time.time()
    d = ROOT / "data" / "scenes" / f"terrain_{idx:04d}"
    info_extra = dict(dem_source="FABDEM V1-2", tile=Path(path).stem.split("_FABDEM")[0],
                      center_lat=round(lat0, 6), center_lon=round(lon0, 6), ood_kind=kind)
    if not (d / "meta.json").exists():
        try:
            z, e0, e1, flat_frac = extract_scene(path, lat0, lon0)
        except RuntimeError as e:
            return dict(scene=idx, ok=False, msg=f"跳过（{e}）", t=time.time() - t0)
        rng = np.random.default_rng(idx)
        kind_r, gmax, polys = None, None, None
        for _ in range(20):
            kind_r, gmax, polys = SG.gen_roads(z, rng)
            if polys is not None:
                break
        if polys is None:
            return dict(scene=idx, ok=False, msg="跳过（道路生成不出）", t=time.time() - t0)
        rpts, length, maxg = SG.road_stats(z, polys)
        # 车队实际走的是 make_route 选出的那条（Y 字可能选到短支路），这里按它验长度
        import convoy as CV
        _rng = np.random.default_rng([idx, 2026])
        _route, _ = CV.make_route(polys, _rng)
        _, _Lr = SG.resample(_route, SG.R["sample"])
        if _Lr < 1900.0:
            return dict(scene=idx, ok=False, msg=f"跳过（选中路线只有 {_Lr:.0f} m）", t=time.time() - t0)
        core = z[SG.NB:SG.NB + SG.NC + 1, SG.NB:SG.NB + SG.NC + 1]
        info = dict(name=f"terrain_{idx:04d}", seed=idx, relief=float(core.max() - core.min()),
                    road_kind=kind_r, grade_limit=gmax, road_len=length,
                    road_max_grade_20m=maxg, n_road_pts=len(rpts),
                    elev_min_raw=e0, elev_max_raw=e1, flat_frac=round(flat_frac, 4), **info_extra)
        SG.save_scene(dict(z=z, polys=polys, rpts=rpts, info=info), d)
    if not (RA.DS2 / f"terrain_{idx:04d}.npz").exists():
        import relay_dataset_v2 as DS
        RA.DS2.mkdir(parents=True, exist_ok=True)
        DS.do_scene(idx)
    import e12_joint_labels as L12
    r = L12.run_scene((idx, list(REACH)))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return dict(scene=idx, ok=True, msg="", t=time.time() - t0, relief=float(meta.get("relief", np.nan)),
                road_kind=meta.get("road_kind", ""), steps=int(r["T"]),
                nf={float(k): int(v) for k, v in r["nf"].items()},
                tile=meta.get("tile", ""), lat=meta.get("center_lat"), lon=meta.get("center_lon"),
                flat=float(meta.get("flat_frac", np.nan)))


# ------------------------------------------------------------------ 候选筛选
def sep_ok(a, b):
    dlat = (a[0] - b[0]) * EARTH_R * math.pi / 180
    dlon = (a[1] - b[1]) * EARTH_R * math.pi / 180 * math.cos(math.radians((a[0] + b[0]) / 2))
    return math.hypot(dlat, dlon) >= MIN_SEP_M


def pick(pool, lo, hi, need):
    """从候选池里挑：尊重每组起伏区间、每瓦片上限、6 km 间距、随机种子。"""
    rng = np.random.default_rng(SEED)
    cand = [c for c in pool if lo <= c[2] < hi]
    rng.shuffle(cand)
    chosen, per_tile = [], {}
    for lat, lon, rel, tile in cand:
        if len(chosen) >= need:
            break
        if per_tile.get(tile, 0) >= MAX_PER_TILE:
            continue
        if any(not sep_ok((lat, lon), (c[0], c[1])) for c in chosen):
            continue
        chosen.append((lat, lon, rel, tile))
        per_tile[tile] = per_tile.get(tile, 0) + 1
    return chosen


POOL = OUT / "candidate_pool.npz"


def do_select(args):
    OUT.mkdir(parents=True, exist_ok=True)
    if args.use_cache and POOL.exists():
        d = np.load(POOL, allow_pickle=True)
        pool = [tuple(x) for x in d["pool"]]
        print(f"用缓存候选池：{len(pool)} 个（{POOL}）", flush=True)
        return pick_all(pool, args.mult)

    tiles = sorted(DEM_DIR.glob("*.tif"))
    print(f"扫描 {len(tiles)} 块 FABDEM 瓦片…", flush=True)
    pool, t0 = [], time.time()
    for i, p in enumerate(tiles, 1):
        try:
            cs = candidates_from_tile(p)
        except Exception as e:
            print(f"  {p.name}: 读取失败（{e}）", flush=True)
            continue
        name = p.stem.split("_FABDEM")[0]
        pool += [(lat, lon, rel, name) for lat, lon, rel in cs]
        if i % 50 == 0:
            print(f"  {i}/{len(tiles)}，累计候选 {len(pool)}，已用 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    print(f"候选总数 {len(pool)}，用时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    np.savez_compressed(POOL, pool=np.array(pool, dtype=object))
    pick_all(pool, args.mult)


def pick_all(pool, mult):
    for kind, p in KINDS.items():
        lo, hi = p["relief"]
        sel = pick(pool, lo, hi, int(p["target"] * mult))
        f = OUT / f"candidates_{kind}.csv"
        with open(f, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["tile", "lat", "lon", "relief_m", "kind"])
            for lat, lon, rel, tile in sel:
                w.writerow([tile, f"{lat:.6f}", f"{lon:.6f}", f"{rel:.1f}", kind])
        print(f"{kind}: 候选 {len(sel)} 个 → {f}", flush=True)
    print("下一步：先人工看一眼 CSV，再跑 --kind real_mid / real_rugged", flush=True)


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="只扫瓦片出候选 CSV")
    ap.add_argument("--mult", type=float, default=1.5, help="候选倍数（目标数的几倍）")
    ap.add_argument("--use-cache", action="store_true", help="复用已扫好的候选池")
    ap.add_argument("--kind", choices=sorted(KINDS))
    ap.add_argument("--n", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true", help="每组只建 2 个，冒烟用")
    args = ap.parse_args()

    if args.select:
        do_select(args)
        return
    if not args.kind:
        ap.error("要么 --select，要么给 --kind")

    p = KINDS[args.kind]
    lo, hi = p["relief"]
    n_target = 2 if args.quick else (args.n or p["target"])
    cf = OUT / f"candidates_{args.kind}.csv"
    if not cf.exists():
        raise SystemExit(f"没有候选清单 {cf}，先跑 --select")
    rows = list(csv.DictReader(open(cf, encoding="utf-8-sig")))
    cand = [(float(r["lat"]), float(r["lon"]), float(r["relief_m"]), r["tile"]) for r in rows]
    need = int(math.ceil(n_target * args.mult))
    if len(cand) < n_target:
        raise SystemExit("候选只有 %d 个，不足目标 %d 个；请重新 --select 或放宽条件"
                         % (len(cand), n_target))

    tiles_idx = {t: i for i, t in enumerate(sorted({c[3] for c in cand}))}
    paths = {t: str(DEM_DIR / f"{t}_FABDEM_V1-2.tif") for t in tiles_idx}
    ids = [p["start"] + k for k in range(min(len(cand), need))]
    ids = [i for i in ids if i <= p["end"]]
    if not ids:
        raise SystemExit("编号已用尽（上限 %d），请扩大候选或调整编号段" % p["end"])
    tasks = [(ids[k], args.kind, paths[c[3]], c[0], c[1], c[2]) for k, c in enumerate(cand[:len(ids)])]

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{p['name']}（{args.kind}）：目标 {n_target} 个，候选 {len(tasks)} 个，{args.workers} 个进程，"
          f"编号 {p['start']} 起", flush=True)
    t_all, ok, rows_out = time.time(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, r in enumerate(ex.map(one, tasks)):
            rows_out.append(r)
            if r["ok"]:
                ok.append(r)
                print(f"  terrain_{r['scene']:04d}：{r['tile']} 起伏 {r['relief']:.0f} m，{r['steps']} 步，"
                      + "，".join(f"R={R:g} 最少 {r['nf'][R]} 架" for R in REACH)
                      + f"；{r['t']:.0f} s；{len(ok)}/{n_target}", flush=True)
                if len(ok) >= n_target:
                    break
            else:
                print(f"  terrain_{r['scene']:04d}：{r['msg']}；{j+1}/{len(tasks)}", flush=True)

    man = ROOT / "data" / "ood_pools.json"
    allm = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
    allm[args.kind] = dict(params=dict(relief=p["relief"], source="FABDEM V1-2", sep_km=MIN_SEP_M / 1000,
                                       max_per_tile=MAX_PER_TILE, seed=SEED),
                           scenes=[r["scene"] for r in ok])
    man.write_text(json.dumps(allm, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(OUT / f"index_{args.kind}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "tile", "lat", "lon", "relief_m", "flat_frac", "road_kind", "steps"] +
                   [f"nf_R{int(R)}" for R in REACH])
        for r in ok:
            w.writerow([f"terrain_{r['scene']:04d}", r["tile"], f"{r['lat']:.6f}", f"{r['lon']:.6f}",
                        f"{r['relief']:.1f}", f"{r['flat']:.3f}", r["road_kind"], r["steps"]] +
                       [r["nf"][R] for R in REACH])

    L = [f"E11b 真实地形零样本测试集：{p['name']}（{args.kind}）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"地形来源：FABDEM V1-2（E:\\data\\dem\\fabdem_cn），起伏 {lo:.0f}~{hi:.0f} m，"
         f"地块间最小间距 {MIN_SEP_M/1000:g} km，每瓦片最多 {MAX_PER_TILE} 个，随机种子 {SEED}",
         f"目标 {n_target} 个，成功 {len(ok)} 个，跳过 {len(rows_out) - len(ok)} 个"]
    if ok:
        L.append(f"起伏 中位 {np.median([r['relief'] for r in ok]):.0f} m；步数 中位 "
                 f"{np.median([r['steps'] for r in ok]):.0f}；Y 字路 {sum(r['road_kind'] == 'Y' for r in ok)} 个；"
                 f"覆盖瓦片 {len({r['tile'] for r in ok})} 块")
        for R in REACH:
            nf = [r["nf"][R] for r in ok]
            L.append(f"R = {R:g} m：精确最少架数 1 架 {nf.count(1)} 个、2 架 {nf.count(2)} 个、>= 3 架 {nf.count(3)} 个")
    L += [f"清单写在 {man}（评估脚本按它找场景）", f"总用时 {(time.time()-t_all)/60:.1f} 分钟"]
    (OUT / f"summary_{args.kind}.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))

    if ok:
        quicklook(args.kind, ok)


def quicklook(kind, ok):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    rng = np.random.default_rng(SEED)
    pick_n = min(12, len(ok))
    sel = [ok[i] for i in rng.choice(len(ok), pick_n, replace=False)] if len(ok) > pick_n else ok
    ncol = 4
    nrow = int(math.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.0 * nrow))
    axes = np.atleast_2d(axes)
    ls = LightSource(azdeg=315, altdeg=40)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), sel):
        d = ROOT / "data" / "scenes" / f"terrain_{r['scene']:04d}"
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        z = np.load(d / "dem.npy")
        core = z[SG.NB:SG.NB + SG.NC + 1, SG.NB:SG.NB + SG.NC + 1]
        ext = [-SG.HALF_CORE, SG.HALF_CORE, -SG.HALF_CORE, SG.HALF_CORE]
        ax.imshow(ls.hillshade(core, vert_exag=2.0, dx=SG.CELL, dy=SG.CELL),
                  cmap="gray", origin="lower", extent=ext)
        for P in meta.get("road_polylines", []):
            P = np.asarray(P)
            ax.plot(P[:, 0], P[:, 1], color="#d62728", lw=1.4)
        ax.set_title(f"#{r['scene']:04d}  {r['tile']}  relief {r['relief']:.0f} m  {r['road_kind']}",
                     fontsize=8)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"E11b real-DEM patches ({kind}): hillshade + generated roads", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    f = OUT / f"quicklook_{kind}.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    print("quicklook ->", f)


if __name__ == "__main__":
    main()






