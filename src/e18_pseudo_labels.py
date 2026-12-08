r"""E18（新方法第 2 步）：给"精确解至少要 3 架"的训练场景造伪标签 —— 思路同 SIL（自我改进学习）：
用当前最好的规划器（本方法 + 逐架播种兜底，三个种子取最好）排出、并经过独立复核的轨迹当标签，
让下一版网络自己学会 3 架怎么排，从而把兜底从方法里拿掉。
新文件。只新建 data\pseudo_ds\terrain_XXXX.npz 和 results\36_pseudo_labels\；不动任何已有文件。

只处理训练 / 验证范围里的场景，测试用的 270~499、1000~1999、2000~、3000~ 一律不碰：
  默认 0~269（原训练 + 验证）、500~999（v2 的额外训练集）、4000~5999（第 1 步新造的）。
每个（场景, R）只在 E12 判定"2 架不可行"时才算；1~2 架的场景继续用 E12 的精确标签，这里不管。

两段跑（同 E15）：A 段用 GPU 过网络（缓存放 results\36_pseudo_labels\cache），B 段多进程排轨迹。可中断续跑。
每个结果文件里存：每个 R 的最好轨迹 path_R72 [T, 架数]（64 m 点阵节点号）、架数 nf_R72、平均海拔 val_R72、
来自哪个种子 seed_R72、是否靠兜底 fb_R72；排不出的记 nf = 4、没有轨迹。

运行（PowerShell，整行粘贴）：必须在第 1 步（4000~5999 的场景和 E12 标签）跑完之后
    cd D:\papermeeting2; python src\e18_pseudo_labels.py --quick --device cuda
    cd D:\papermeeting2; python src\e18_pseudo_labels.py --device cuda
第二条估计 20~40 分钟。其他：--scenes "4000-5999"；--seeds "0,1,2"；--workers 6；--summary-only
输出：data\pseudo_ds\、results\36_pseudo_labels\summary.txt（发回这个）
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e15_final_eval as F
import e16_fallback as G16
import joint_common as JC
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "36_pseudo_labels"
PDS = ROOT / "data" / "pseudo_ds"
CACHE = OUT / "cache"
pc = time.perf_counter


def parse_ranges(s):
    ids = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        a, b = (part.split("-") + [part])[:2]
        ids += list(range(int(a), int(b) + 1))
    return ids


def run_scene(task):
    idx, Rs, opt = task
    F.CACHE = Path(opt["cache"])
    t0 = pc()
    ctx = B9.Ctx(idx)
    cache = np.load(F.CACHE / f"terrain_{idx:04d}.npz")
    B, P, w = opt["B"], opt["park"], opt["w"]
    r1, r2, near = F.regions(ctx, 64, cache["cs64"], cache["rs64"], cache["prob64"], B, opt["theta"])
    z64 = ctx.nodes[64][:, 2]
    out = {"idx": np.int32(idx), "T": np.int32(len(ctx.W)), "n64": np.int32(len(ctx.nodes[64]))}
    info = []
    for R in Rs:
        best = None
        for s in opt["seeds"]:
            c = list(cache[f"reach_s{s}"]).index(int(R))
            js = cache[f"js64_s{s}"][c]
            lad = F.final_ladder(js, z64, near, r1, r2, B)
            r, path = F.plan_ladder(ctx, 64, R, lad, P, w, True, opt["ref_r"], opt["ref_iter"], True, opt["back"],
                                    opt["cap2"], opt["cap3"])
            fb = 0
            if r["nf"] >= 4:
                last2 = G16.C9_last(ctx, B9.Plan(ctx, 64), lad, P, w)
                r, path = G16.fallback(ctx, R, last2, opt)
                fb = 1
            if path is None or not r.get("ok", 0):
                continue
            key = (r["nf"], r["joint"])
            if best is None or key < best[0]:
                best = (key, path, s, fb)
        tag = f"R{int(R)}"
        if best is None:
            out[f"nf_{tag}"] = np.int32(4)
            info.append((R, 4, np.nan, -1, -1))
        else:
            (nf, val), path, s, fb = best
            out[f"nf_{tag}"] = np.int32(nf)
            out[f"val_{tag}"] = np.float32(val)
            out[f"path_{tag}"] = np.asarray(path, np.int32)
            out[f"seed_{tag}"] = np.int32(s)
            out[f"fb_{tag}"] = np.int32(fb)
            info.append((R, nf, float(val), s, fb))
    PDS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PDS / f"terrain_{idx:04d}.npz", **out)
    return idx, info, pc() - t0


def summarize(ids_all, t_all):
    rows = []
    for idx in ids_all:
        f = PDS / f"terrain_{idx:04d}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        for R in (72, 144):
            if f"nf_R{R}" in d.files:
                rows.append(dict(idx=idx, R=R, nf=int(d[f"nf_R{R}"]), fb=int(d[f"fb_R{R}"]) if f"fb_R{R}" in d.files else -1))
    if not rows:
        print("还没有结果")
        return
    L = [f"E18 伪标签（3 架训练场景）  {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    for name, lo, hi in (("原训练+验证 0~269", 0, 269), ("额外训练 500~999", 500, 999), ("新造 4000~5999", 4000, 5999)):
        for R in (72, 144):
            X = [r for r in rows if lo <= r["idx"] <= hi and r["R"] == R]
            if not X:
                continue
            n3 = sum(r["nf"] == 3 for r in X)
            fail = sum(r["nf"] >= 4 for r in X)
            fb = sum(r["fb"] == 1 for r in X if r["nf"] < 4)
            L.append(f"  {name}  R = {R}：要 >= 3 架的 {len(X)} 个；排出 3 架 {n3} 个（其中靠兜底 {fb} 个）；排不出 {fail} 个")
    tot = [r for r in rows if r["nf"] == 3]
    L += [f"合计可用的 3 架伪标签 {len(tot)} 条（场景 x R）", f"结果在 {PDS}", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scenes", default="0-269,500-999,4000-5999")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fb-r", type=int, default=2)
    ap.add_argument("--base-b", type=int, default=12)
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--theta", type=float, default=0.45)
    ap.add_argument("--ref-r", type=int, default=2)
    ap.add_argument("--ref-iter", type=int, default=3)
    ap.add_argument("--back", type=int, default=3)
    ap.add_argument("--cap2", type=int, default=1200)
    ap.add_argument("--cap3", type=int, default=200)
    args = ap.parse_args()
    t_all = pc()
    ids_all = parse_ranges(args.scenes)
    if args.summary_only:
        summarize(ids_all, t_all)
        return
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    todo = []
    for i in ids_all:
        if not has(i):
            continue
        ref = D9.ref_e12(i)
        Rs = [R for R in F.REACH if int(R) in ref and ref[int(R)]["nf"] >= 3]
        if Rs:
            todo.append(("train", i, Rs))
    if args.quick:
        todo = todo[:2]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"要 >= 3 架的训练场景 {len(todo)} 个（场景 x R 共 {sum(len(x[2]) for x in todo)} 条）；种子 {seeds}", flush=True)
    F.CACHE = CACHE
    F.phase_a(todo, seeds, args.device, args.force)
    opt = dict(cache=str(CACHE), seeds=seeds, B=args.base_b, park=args.park, w=args.w, theta=args.theta,
               ref_r=args.ref_r, ref_iter=args.ref_iter, back=args.back, cap2=args.cap2, cap3=args.cap3, fb_r=args.fb_r)
    tasks = [(i, Rs, opt) for g, i, Rs in todo if args.force or not (PDS / f"terrain_{i:04d}.npz").exists()]
    print(f"B 段：{len(tasks)} 个场景要算", flush=True)
    t0 = pc()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, (idx, info, dt) in enumerate(ex.map(run_scene, tasks)):
            desc = "；".join(f"R={int(R)} {'排不出' if nf >= 4 else f'{nf} 架'}" + ("（兜底）" if fb == 1 else "")
                            for R, nf, val, s, fb in info)
            print(f"  terrain_{idx:04d}：{desc}；{dt:.0f} s；{j + 1}/{len(tasks)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
    summarize(ids_all, t_all)


if __name__ == "__main__":
    main()
