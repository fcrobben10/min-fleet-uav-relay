r"""E45：新网络在 3 架参照任务上的评估。新文件，只往 results\61_eval3_<tag>\ 写。
规划器 = 定稿方法：v5（每个架数内先网络级、后全点阵级）+ E39 的两处 3 架修正（精修不再跳过、3 架候选放宽），
和 E39 正式重跑完全相同，唯一的区别是网络换成 <tag>（data\models\<tag>.pt、<tag>_s1.pt、<tag>_s2.pt）。
任务 = E42 参照表里的 47 个 3 架任务（留出集 8 个、难题组 39 个）；参照 = ref3.csv 的 [参照下, 参照上]。
对照 = E39 正式重跑（57_e39_three_fix\runs.csv）里现有网络的三个种子和去掉网络级，同一批任务、同一口径。
指标：3 架排出个数；至少差 = 方案 − 参照上（中位、90 分位、最大、1 m / 3 m 以上个数、与参照上相同个数）；
      停在网络级直接排出的比例；耗时（多进程，只看相对）；三种子取最好；离参照最远的任务。

运行：python src\e45_eval3.py --tag v3rank3t --seeds 0,1,2 --workers 6        （先在显卡上过网络，再在 CPU 上规划）
     冒烟：python src\e45_eval3.py --tag v3rank3t --seeds 0 --quick
"""
import argparse
import csv
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import e27_final_eval as E27
import planner_v5 as P5
import e39_three_fix_rerun as E39          # 导入即打上两处 3 架修正
import e9b_learned_joint as B9
import e15_final_eval as F
import e20_eval_v3 as E20

E27.plan_final = P5.plan_v5                # v5；Windows 子进程重新导入本文件时同样生效

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
REF = RES / "60_e42_exact3_more" / "ref3.csv"
BASE = RES / "57_e39_three_fix" / "runs.csv"
OPT = dict(E39.OPT)
NAN = float("nan")
pc = time.perf_counter


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else NAN
    except (TypeError, ValueError):
        return NAN


def job(task):
    idx, R, s, tag, cache_dir = task
    E27.TAG = tag
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(Path(cache_dir) / f"terrain_{idx:04d}.npz")
    sc = E27.scores(cache, s, R)
    regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], OPT["B"], OPT["theta"])
    t0 = pc()
    r, _ = E27.plan_final(ctx, R, sc, regs, OPT, dict(E27.FL0), lambda c: B9.Plan(c, 64))
    return dict(scene=idx, R=R, seed=s, nf=int(r.get("nf", 4)), joint=fnum(r.get("joint")), lvl=r.get("lvl", ""), t=pc() - t0)


def stats(vals, ref, lvls=None, tt=None):
    """vals {(scene,R): 平均海拔 或 nan（没排出）}。"""
    keys = [k for k in ref if k in vals]
    sol = [k for k in keys if np.isfinite(vals[k])]
    d = np.array([vals[k] - ref[k][1] for k in sol])
    out = dict(n=len(keys), solved=len(sol))
    if len(d):
        out.update(med=float(np.median(d)), p90=float(np.percentile(d, 90)), mx=float(d.max()),
                   ge1=int((d >= 1).sum()), ge3=int((d >= 3).sum()), same=int((d < 0.01).sum()))
    if lvls is not None:
        out["net"] = sum(1 for k in sol if not str(lvls.get(k, "F")).startswith("F"))
    if tt is not None and len(tt):
        out["t"] = float(np.median(tt))
    return out


def fmt(name, s):
    if "med" not in s:
        return f"  {name:16s}：排出 {s['solved']}/{s['n']}"
    return (f"  {name:16s}：排出 {s['solved']}/{s['n']}" + (f"，停在网络级 {s['net']}" if "net" in s else "")
            + f"；至少差 中位 {s['med']:.2f}、90 分位 {s['p90']:.2f}、最大 {s['mx']:.2f} m；1 m 以上 {s['ge1']}、3 m 以上 {s['ge3']}、"
            f"与参照上相同 {s['same']}" + (f"；耗时中位 {s['t']:.1f} s" if "t" in s else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3rank3t")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = RES / (f"61_eval3_{args.tag}" + ("_quick" if args.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    L = [f"E45 新网络 {args.tag} 在 3 架参照任务上的评估  {time.strftime('%Y-%m-%d %H:%M:%S')}"]

    def log(s):
        print(s, flush=True)
        L.append(s)

    ref = {}
    with open(REF, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            ref[(int(r["scene"]), float(r["R"]))] = (fnum(r["lo"]), fnum(r["hi"]), r.get("exact", ""))
    if args.quick:
        ref = dict(list(ref.items())[:2])
    E27.TAG = args.tag
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() and E27.model_path(int(s)).exists()]
    if not seeds:
        raise SystemExit(f"没有找到 {args.tag} 的模型（data\\models\\{args.tag}.pt 等）")
    log(f"任务 {len(ref)} 个；种子 {seeds}")
    import torch
    cache_dir = out / "cache"
    E27.phase_a({k[0]: set(seeds) for k in ref}, cache_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                16, args.force)
    path = out / "runs.csv"
    fields = ["scene", "R", "seed", "nf", "joint", "lvl", "t"]
    have = []
    if path.exists() and not args.force:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            have = list(csv.DictReader(fh))
    done = {(int(r["scene"]), float(r["R"]), int(r["seed"])) for r in have}
    todo = [(k[0], k[1], s, args.tag, str(cache_dir)) for k in ref for s in seeds if (k[0], k[1], s) not in done]
    log(f"规划 {len(todo)} 次（{args.workers} 个进程）")
    t0 = pc()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(job, t) for t in todo]
        for j, f in enumerate(as_completed(futs)):
            try:
                row = f.result()
                new = not path.exists()
                with open(path, "a", newline="", encoding="utf-8-sig") as fh:
                    wr = csv.DictWriter(fh, fieldnames=fields)
                    if new:
                        wr.writeheader()
                    wr.writerow(row)
                have.append({k: str(row[k]) for k in fields})
            except Exception:
                log(f"  一次规划出错：\n{traceback.format_exc()}")
            if (j + 1) % 10 == 0 or j + 1 == len(todo):
                el = (pc() - t0) / 60
                print(f"  {j + 1}/{len(todo)}，已用 {el:.1f} 分钟，还要约 {el / (j + 1) * (len(todo) - j - 1):.0f} 分钟", flush=True)
    # ---- 汇总
    new_v, new_l, new_t = {}, {}, {}
    for r in have:
        k, s = (int(r["scene"]), float(r["R"])), int(r["seed"])
        new_v.setdefault(s, {})[k] = fnum(r["joint"]) if int(r["nf"]) == 3 else NAN
        new_l.setdefault(s, {})[k] = r["lvl"]
        new_t.setdefault(s, []).append(fnum(r["t"]))
    base_v, base_l, base_t = {}, {}, {}
    if BASE.exists():
        with open(BASE, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                k = (int(r["scene"]), float(r["R"]))
                if k in ref and r["method"] in ("fin_s0", "fin_s1", "fin_s2", "abl_nonet"):
                    base_v.setdefault(r["method"], {})[k] = fnum(r["joint"]) if int(r["nf"]) == 3 else NAN
                    base_l.setdefault(r["method"], {})[k] = r["lvl"]
                    base_t.setdefault(r["method"], []).append(fnum(r["t_total"]))

    def bestof(dd):
        out_ = {}
        for k in ref:
            v = [d[k] for d in dd if k in d and np.isfinite(d[k])]
            out_[k] = min(v) if v else NAN
        return out_

    for grp, Rs in (("全部", (72.0, 144.0)), ("R=72", (72.0,)), ("R=144", (144.0,))):
        rr = {k: v for k, v in ref.items() if k[1] in Rs}
        if not rr:
            continue
        log(f"【{grp}，{len(rr)} 个任务，其中精确 {sum(1 for v in rr.values() if v[0] >= v[1] - 1e-6)}】")
        for s in sorted(new_v):
            log(fmt(f"新网络 种子 {s}", stats(new_v[s], rr, new_l[s], new_t[s])))
        if len(new_v) > 1:
            log(fmt("新网络 三种子最好", stats(bestof(list(new_v.values())), rr)))
        for m, name in (("fin_s0", "现网络 种子 0"), ("fin_s1", "现网络 种子 1"), ("fin_s2", "现网络 种子 2"), ("abl_nonet", "去掉网络级")):
            if m in base_v:
                log(fmt(name, stats(base_v[m], rr, base_l[m], base_t[m])))
        bb = [base_v[m] for m in ("fin_s0", "fin_s1", "fin_s2") if m in base_v]
        if len(bb) > 1:
            log(fmt("现网络 三种子最好", stats(bestof(bb), rr)))
    if new_v:
        nb = bestof(list(new_v.values()))
        ob = bestof([base_v[m] for m in ("fin_s0", "fin_s1", "fin_s2") if m in base_v]) if base_v else {}
        log("【离参照最远的 10 个任务（新网络，各种子取最好）】至少差，括号里是现网络各种子取最好")
        rows = sorted([k for k in ref if np.isfinite(nb.get(k, NAN))], key=lambda k: -(nb[k] - ref[k][1]))[:10]
        for k in rows:
            o = ob.get(k, NAN)
            log(f"  terrain_{k[0]:04d} R={k[1]:g}：{nb[k] - ref[k][1]:.2f} m（现网络 {o - ref[k][1]:.2f} m）；参照 [{ref[k][0]:.2f}, {ref[k][1]:.2f}]")
    log(f"全部结束，用时 {(pc() - t0) / 60:.1f} 分钟；结果在 {out}")
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
