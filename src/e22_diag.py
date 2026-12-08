r"""E22 诊断：网络学得会吗？差在泛化，还是差在网络本身？
新文件。只读 data\、results\38_e20_v3\cache（缺的训练场景会用 GPU 补算网络分数，写进同一个缓存目录，不影响别的结果），
只往 results\40_e22_diag\ 里写。不改任何旧文件。

做法：同一个 v4 规划器（λ = 0，两级候选 + 精修），在两组场景上各跑两种价值图：
  网络图：v3 网络（种子 0）给的价值图。
  标签图：把 E12 的精确标签（3 架训练场景用 E18 伪标签）直接当价值图，即上限。角色图两种都用网络的，只换价值图。
  训练场景 0~99：网络训练时见过它们的答案。测试场景 300~399：没见过（是留出集 300~499 的前一半）。
看四样：第一级用基础预算 B 就排出的比例、同架数海拔差、只算规划部分的耗时（不含基站视域和网络推理）、
  网络逐步命中（每一步前 12 / 24 个候选里有没有近似最优位置），以及整条任务每一步都命中的场景比例。
怎么读：
  训练场景上网络图已接近标签图，而测试场景上差得远 → 网络学得会，差在泛化，加数据有希望（走 B）。
  训练场景上网络图也离标签图很远 → 网络结构或损失本身的问题，B 风险大。

运行（PowerShell，整行粘贴；约 10~15 分钟，前几分钟用 GPU 给训练场景补算网络分数）：
  cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e22_diag.py --workers 10
其他：--train "0-99"  --test "300-399"  --force；随时 Ctrl+C，再跑同一条命令接着算
输出：summary.txt（发回这个）、rows\
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e15_final_eval as F
import e20_eval_v3 as E20
import e21_v4 as E21
import joint_common as JC
import relay_alt as RA
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "40_e22_diag"
CACHE = E21.CACHE
TAG = "v3"
FL = dict(net=True, exp=True, full=True, guide=False, ref=True)
GNAME = {"train": "训练场景（网络见过答案）", "test": "测试场景（网络没见过）"}
MNAME = {"net": "网络图", "oracle": "标签图（上限）"}
pc = time.perf_counter


def parse_ranges(s):
    ids = []
    for part in s.split(","):
        part = part.strip()
        if part:
            a, b = (part.split("-") + [part])[:2]
            ids += list(range(int(a), int(b) + 1))
    return ids


def scene_list(g, ids):
    out = []
    for i in ids:
        if not ((RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()):
            continue
        ref = D9.ref_e12(i)
        Rs = [R for R in F.REACH if int(R) in ref]
        if Rs:
            out.append((g, i, Rs))
    return out


def step_hits(v, de):
    """v [T, n] 网络分数，de [T, n] delta。返回每一步前 12、前 24 是否含 delta <= 1 m 的位置。"""
    h12, h24 = [], []
    for k in range(len(v)):
        o = np.argsort(-v[k], kind="stable")
        d12, d24 = de[k][o[:12]], de[k][o[:24]]
        h12.append(bool((np.isfinite(d12) & (d12 <= 1.0)).any()))
        h24.append(bool((np.isfinite(d24) & (d24 <= 1.0)).any()))
    return np.array(h12), np.array(h24)


def run_diag(task):
    g, idx, Rs, opt = task
    t0 = pc()
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(CACHE / f"terrain_{idx:04d}.npz")
    if cache is None:
        raise RuntimeError(f"terrain_{idx:04d} 没有网络分数缓存")
    ref64 = D9.ref_e12(idx)
    T = len(ctx.W)
    labs = V.value_labels(idx, ctx.nodes[64], T, V.TAU, V.SIG3, keep_delta=True)
    rows, regs = [], None
    for R in Rs:
        enf, eopt = E21.ref_of(ref64[int(R)])
        sc = E20.scores(cache, 0, R)
        if regs is None:
            regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], opt["B"], opt["theta"])
        lab = labs[int(R)]
        hit = {}
        if lab["src"] == "exact" and lab["delta"] is not None:
            h12, h24 = step_hits(sc["V"][max(enf, 1)], lab["delta"])
            hit = dict(hit12=float(h12.mean()), hit24=float(h24.mean()), allhit24=int(h24.all()))
        for m in ("net", "oracle"):
            s2 = sc
            if m == "oracle":
                if lab["lab"] is None:
                    continue
                nf_lab = 3 if lab["src"] == "pseudo" else max(enf, 1)
                s2 = dict(sc)
                s2["V"] = dict(sc["V"])
                s2["V"][nf_lab] = lab["lab"].astype(np.float64)
            r, _ = E21.plan_v4(ctx, R, s2, regs, opt, FL, 0.0)
            r.update(group=g, scene=idx, method=m, lat=64, R=R, steps=T, exact_nf=enf, mt=opt["mt0"], src=lab["src"],
                     t_plan=r["t_los"] + r["t_cov"] + r["t_dp"])
            r["gap_same"] = (r["joint"] - eopt) if (np.isfinite(eopt) and r["nf"] == enf) else np.nan
            if m == "net":
                r.update(hit)
            rows.append(E20.clean(r))
    OUT.joinpath("rows").mkdir(parents=True, exist_ok=True)
    E20.save_json(OUT / "rows" / f"terrain_{idx:04d}.json", rows)
    return g, idx, len(rows), pc() - t0


# ------------------------------------------------------------------ 汇总
def stats(X):
    two = [r for r in X if r["exact_nf"] <= 2]
    gg = [F.f(r.get("gap_same")) for r in two]
    lv = [r.get("lvl") or "" for r in X]
    n = max(len(X), 1)
    return dict(
        n=len(X), n2=len(two), same=sum(r["nf"] == r["exact_nf"] for r in two),
        extra=sum(r["exact_nf"] < r["nf"] < 4 for r in two), un=sum(r["nf"] >= 4 for r in two),
        n3=sum(r["exact_nf"] >= 3 for r in X), ok3=sum(r["exact_nf"] >= 3 and r["nf"] == 3 for r in X),
        g50=B9.pct(gg, 50), g90=B9.pct(gg, 90),
        base=100 * sum(l.endswith("x1") for l in lv) / n,
        big=100 * sum(l.endswith("x4") or l.endswith("x8") for l in lv) / n,
        rep=100 * sum(l.endswith("rep") and not l.startswith("F") for l in lv) / n,
        full=100 * sum(l.startswith("F") for l in lv) / n,
        los=B9.pct([F.f(r.get("n_pairs", 0)) + F.f(r.get("n_rays", 0)) for r in X], 50),
        tp=B9.pct([F.f(r.get("t_plan")) for r in X], 50),
        h12=100 * np.mean([r["hit12"] for r in X if r.get("hit12") is not None]) if any(r.get("hit12") is not None for r in X) else np.nan,
        h24=100 * np.mean([r["hit24"] for r in X if r.get("hit24") is not None]) if any(r.get("hit24") is not None for r in X) else np.nan,
        hall=100 * np.mean([r["allhit24"] for r in X if r.get("allhit24") is not None]) if any(r.get("allhit24") is not None for r in X) else np.nan)


def line(name, s):
    t3 = f"，3 架 {s['ok3']}/{s['n3']}" if s["n3"] else ""
    return (f"   {name:10s} 架数同精确 {s['same']}/{s['n2']}（多用 {s['extra']}、排不出 {s['un']}）{t3}；海拔差 中位/90分位 "
            f"{s['g50']:.1f}/{s['g90']:.1f} m；第一级 B 就排出 {s['base']:.0f}%，加到 4~8 倍 {s['big']:.0f}%，"
            f"局部扩 {s['rep']:.0f}%，进全点阵级 {s['full']:.0f}%；视距 {s['los'] / 1e4:.2f} 万；规划耗时 {s['tp']:.2f} s")


def summarize(t_all):
    rows = E20.load_dir(OUT / "rows")
    for r in rows:
        r["t_plan"] = F.f(r.get("t_plan"))
    L = [f"E22 诊断：网络图 vs 标签图（上限），训练场景 vs 测试场景  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；同一个 v4 规划器（λ = 0），种子 0 的网络；耗时只算规划部分（视距 + 覆盖 + 编队 DP + 精修），多进程下测",
         "网络逐步命中：每一步价值图前 12 / 24 个候选里有没有 delta <= 1 m 的位置；整条任务都命中：每一步前 24 都命中的场景比例"]
    big = {}
    for g in ("train", "test"):
        G = [r for r in rows if r["group"] == g]
        if not G:
            continue
        L += ["", f"【{GNAME[g]}】（{len({r['scene'] for r in G})} 个场景）"]
        for R in F.REACH:
            L.append(f"  R = {R:g} m")
            for m in ("net", "oracle"):
                X = [r for r in G if r["R"] == R and r["method"] == m]
                if X:
                    L.append(line(MNAME[m], stats(X)))
            s = stats([r for r in G if r["R"] == R and r["method"] == "net"])
            L.append(f"   网络逐步命中：前 12 {s['h12']:.1f}%，前 24 {s['h24']:.1f}%；整条任务每一步前 24 都命中 {s['hall']:.0f}%")
        for m in ("net", "oracle"):
            big[(g, m)] = stats([r for r in G if r["method"] == m])
    if big:
        L += ["", "【对照】两个 R 合并", "                       第一级B就排出  加到4~8倍  进全点阵级  海拔差90分位  规划耗时  每步前24命中  整条都命中"]
        for g in ("train", "test"):
            for m in ("net", "oracle"):
                s = big.get((g, m))
                if s:
                    hh = f"{s['h24']:6.1f}%      {s['hall']:5.0f}%" if m == "net" else "     —            —"
                    L.append(f"  {GNAME[g][:4]} {MNAME[m]:8s}       {s['base']:5.0f}%     {s['big']:5.0f}%    {s['full']:5.0f}%     "
                             f"{s['g90']:6.1f} m   {s['tp']:5.2f} s   {hh}")
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）"]
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="0-99")
    ap.add_argument("--test", default="300-399")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    t_all = pc()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        summarize(t_all)
        return
    tr, te = parse_ranges(args.train), parse_ranges(args.test)
    if any(270 <= i <= 2999 for i in tr):
        raise SystemExit("--train 里混进了测试场景")
    if not E20.model_path(TAG, 0).exists() or not E20.finished(TAG, 0):
        raise SystemExit("v3.pt 不在或没训完")
    mt0 = E20.model_mt(TAG, 0)
    sc = scene_list("train", tr) + scene_list("test", te)
    todo = [(g, i, Rs) for g, i, Rs in sc
            if args.force or not E20.read_json(OUT / "rows" / f"terrain_{i:04d}.json")
            or any(r.get("mt") != mt0 for r in E20.read_json(OUT / "rows" / f"terrain_{i:04d}.json"))]
    print(f"场景：训练 {sum(1 for x in sc if x[0] == 'train')}、测试 {sum(1 for x in sc if x[0] == 'test')}；要算 {len(todo)}；"
          f"{args.workers} 个进程", flush=True)
    E20.phase_a([(g, i, Rs, ["ours_v3_s0"]) for g, i, Rs in todo], TAG, CACHE, args.device, args.chunk, False)
    opt = dict(mt0=mt0, B=12, park=12, w=1, theta=0.45, fb_r=2, ref_r=2, ref_iter=3, back=3, cap2=1200, cap3=200)
    E21.run_pool(run_diag, [(g, i, Rs, opt) for g, i, Rs in todo], args.workers, "诊断")
    summarize(t_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
