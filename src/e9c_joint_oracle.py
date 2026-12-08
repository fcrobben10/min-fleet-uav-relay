r"""E9c：候选数相同时，哪种排序最能让"候选上的联合规划"接近精确 —— 重训网络之前的判据。
新文件。读 data\scenes、data\relay_ds_v2、data\joint_ds（E12 的轨迹感知标签）、data\models\relay_alt_vis.pt、E8 的 per_scene.csv，
只往 results\22_e9c_joint_oracle\ 里写。纯 CPU（网络也在 CPU 上推理）。依赖同目录的 e9b_learned_joint.py。

问题同 E8（64 m 点阵、固定编队、每步覆盖 + 连通、相邻两步每架三维位移 <= R）；规划框架同 E9b（只在候选间算视距、候选上做动态规划，
架数 1 → 2 → 3 依次试，3 架只用一半候选）。不同之处：**每种排序都给同样多的候选**，不再用概率区域，也不再翻倍——
每步候选 = 排序分数前 B 个 ∪ 同一组停靠候选（基站视域里最低的 12 个可见位置），再并上前后各 1 步。
排序来源：
  joint   轨迹感知标签（E12 的 delta，越小越好；分数 = -delta）——"网络若学会它"的上限；不分覆盖、中继，取前 B 个
  oracle  精确每步标签：覆盖前 B/2（窗口 300 m 内）+ 中继前 B/2
  net     现在的网络（每步价值图）：同上
  random  随机：同上
B 默认 12、24、48。
看什么：同样的 B 下，joint 能不能架数全对、海拔接近精确；它比 random、oracle 好多少；B 要多大 random 才追得上。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e9c_joint_oracle.py --quick
    cd D:\papermeeting2; python src\e9c_joint_oracle.py
第一条 2 个场景，约 1~2 分钟；第二条 30 个测试场景，约 20~30 分钟（单进程）。
其他参数：--budgets "12,24,48"  --sources "joint,oracle,net,random"  --reach "72,144"  --park 12  --w 1
输出 results\22_e9c_joint_oracle\：summary.txt（发回这个）、per_scene.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "22_e9c_joint_oracle"
DSJ = ROOT / "data" / "joint_ds"
TC = RA.CFG["relay_train"]
NAME = {"joint": "轨迹感知标签", "oracle": "精确每步标签", "net": "网络（每步）", "random": "随机"}
pc = time.perf_counter


def park_set(ctx, plan, P):
    vis = B9.block_scores([ctx.sc.base_vis], ctx.nodes[plan.lat], plan.lat)[0] >= 0.5
    vi = np.nonzero(vis)[0]
    return vi[np.argsort(plan.z[vi], kind="stable")][:P]


def cands(ctx, plan, scores, B, P, w, joint):
    """每步：前 B 个（joint 不分角色；其余覆盖 B/2 + 中继 B/2）∪ 停靠候选；并上前后各 w 步。"""
    z = plan.z
    park = park_set(ctx, plan, P)
    base = []
    for k, sc in enumerate(scores):
        if joint:
            top = np.lexsort((z, -sc))[:B]
        else:
            cs, rs = sc[0], sc[1]
            ci = np.nonzero(plan.near[k])[0]
            top = np.union1d(ci[np.lexsort((z[ci], -cs[ci]))[:B // 2]], np.lexsort((z, -rs))[:B - B // 2])
        base.append(np.union1d(top, park))
    T = len(base)
    return [np.unique(np.concatenate(base[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]


def plan_budget(ctx, scores, R, B, P, w, joint):
    plan = B9.Plan(ctx, 64)
    t_dp = 0.0
    got = None
    for nf, bb in ((1, B), (2, B), (3, max(2, B // 2))):
        Cs = cands(ctx, plan, scores, bb, P if nf < 3 else P // 2, w, joint)
        t0 = pc()
        val, path = B9.dp_fleet(plan, Cs, R, nf)
        t_dp += pc() - t0
        if np.isfinite(val):
            got = (nf, val, path)
            break
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays,
             n_cand=float(np.mean([len(c) for c in cands(ctx, plan, scores, B, P, w, joint)])))
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenes", default=None, help="例如 270-299 或 \"270,271\"")
    ap.add_argument("--sources", default="joint,oracle,net,random")
    ap.add_argument("--budgets", default="12,24,48")
    ap.add_argument("--reach", default="72,144")
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    reaches = [float(x) for x in args.reach.split(",") if x.strip()]
    if args.scenes:
        ids = ([int(x) for x in args.scenes.split(",")] if "," in args.scenes else
               (lambda a, b: list(range(int(a), int(b) + 1)) if b else [int(a)])(*(args.scenes.split("-") + [None])[:2]))
    else:
        ids = list(range(TC["test"][0], TC["test"][1] + 1))
    if args.quick:
        ids = ids[:2]
    ids = [i for i in ids if (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (DSJ / f"terrain_{i:04d}.npz").exists()]
    if not ids:
        print(r"没有同时找到 data\relay_ds_v2 和 data\joint_ds 的场景文件（先跑 E12）"); raise SystemExit(1)
    pred, dev = None, "—"
    if "net" in srcs:
        import eval_relay_v3 as EV
        pred = EV.make_predictor("vis", args.device)
        if pred is None:
            print(r"没有找到 data\models\relay_alt_vis.pt，跳过网络"); srcs.remove("net")
        else:
            dev = pred["dev"]
    ref = B9.read_exact()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"场景 {len(ids)} 个；排序 {srcs}；候选数 {budgets}；R {reaches}；网络设备 {dev}", flush=True)
    rows = []
    t_all = pc()
    for si, idx in enumerate(ids):
        ctx = B9.Ctx(idx)
        dj = np.load(DSJ / f"terrain_{idx:04d}.npz")
        rng = np.random.default_rng([idx, 9])
        per = {}
        for src in srcs:
            if src == "joint":
                continue
            sco, t_fwd = ctx.scores(src, pred, rng, [64])
            per[src] = ([(cs, rs) for cs, rs, _ in sco[64]], t_fwd)
        for R in reaches:
            key = f"delta_R{int(R)}"
            jscore = None
            if key in dj.files and len(dj[key]) == len(ctx.W) and dj[key].shape[1] == len(ctx.nodes[64]):
                de = dj[key].astype(np.float64)
                jscore = [np.where(np.isfinite(d), -d, -1e9) for d in de]
            e = ref.get((idx, 64, int(R)))
            for src in srcs:
                if src == "joint" and jscore is None:
                    continue
                scores, t_fwd = (jscore, 0.0) if src == "joint" else per[src]
                for B in budgets:
                    r = dict(scene=idx, src=src, R=R, B=B, steps=len(ctx.W), exact_nf=e["nf"] if e else np.nan,
                             t_vis=ctx.t_vis, t_fwd=t_fwd)
                    r.update(plan_budget(ctx, scores, R, B, args.park, args.w, src == "joint"))
                    r["t_total"] = ctx.t_vis + t_fwd + r["t_los"] + r["t_cov"] + r["t_dp"]
                    if e:
                        ex = e["joint1"] if r["nf"] == 1 else (e["joint2"] if r["nf"] == 2 else np.nan)
                        r["gap_same"] = (r["joint"] - ex) if r["nf"] == e["nf"] else np.nan
                    rows.append(r)
        print(f"  terrain_{idx:04d}（{si + 1}/{len(ids)}）：" + "；".join(
            f"R{R:g} 精确 {ref.get((idx, 64, int(R)), {}).get('nf', '?')} 架 / " + " ".join(
                f"{s}:" + ",".join(str(r["nf"]) for r in rows if r["scene"] == idx and r["src"] == s and r["R"] == R)
                for s in srcs) for R in reaches) + f"；已用 {(pc() - t_all) / 60:.1f} 分钟", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    L = [f"E9c 候选数相同时各种排序的对比  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""),
         f"CPU {E3.cpu_name()}；网络推理设备 {dev}；场景 {len(ids)} 个；64 m 点阵；每步候选 = 排序前 B 个 ∪ 停靠 {args.park} 个，"
         f"并上前后各 {args.w} 步；精确解来自 E8"]
    for R in reaches:
        L.append("")
        L.append(f"R = {R:g} m")
        L.append(f"   {'候选数 B':8s}{'排序来源':12s}{'架数同精确':>9s}{'多用':>5s}{'少用':>5s}   同架数时海拔差(中位/90分位/最大)"
                 f"{'每步候选(均)':>12s}{'视距条数(中位)':>14s}{'耗时(中位)':>10s}{'复核':>6s}")
        for B in budgets:
            for src in srcs:
                R_ = [r for r in rows if r["src"] == src and r["R"] == R and r["B"] == B]
                if not R_:
                    continue
                ex = [r for r in R_ if np.isfinite(r["exact_nf"])]
                same = sum(1 for r in ex if r["nf"] == r["exact_nf"])
                more = sum(1 for r in ex if r["nf"] > r["exact_nf"])
                less = sum(1 for r in ex if r["nf"] < r["exact_nf"])
                g = [r.get("gap_same", np.nan) for r in ex]
                L.append(f"   {B:>6d}  {NAME[src]:12s}{same:>6d}/{len(ex):<3d}{more:>5d}{less:>5d}   "
                         f"{B9.pct(g, 50):7.1f} /{B9.pct(g, 90):6.1f} /{B9.pct(g, 100):6.1f} m"
                         f"{np.mean([r['n_cand'] for r in R_]):>12.0f}{B9.pct([r['n_pairs'] + r['n_rays'] for r in R_], 50) / 1e4:>11.2f} 万"
                         f"{B9.pct([r['t_total'] for r in R_], 50):>9.1f} s{sum(r['ok'] for r in R_):>4d}/{len(R_)}")
            L.append("")
    L.append("说明：多用 / 少用 = 比精确解多 / 少用的架数（少用应为 0）；同架数时海拔差 = 架数与精确相同的场景里平均海拔之差；"
             "每步候选 = 并上前后步之后的平均个数；复核 = 轨迹逐步重查全部满足的场景数。")
    L.append(f"总用时 {(pc() - t_all) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
