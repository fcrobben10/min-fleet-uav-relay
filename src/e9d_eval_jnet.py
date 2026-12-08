r"""E9d：评估训好的轨迹感知价值网络（jnet），兼做 E10（要 3 架以上的场景）。
新文件。读 data\scenes、data\relay_ds_v2、data\joint_ds（E12）、data\models\joint_net.pt（train_joint.py 训出的）、
data\models\relay_alt_vis.pt（旧的每步网络，作对照）、E8b 的 per_scene.csv（32 m 参照），只往 results\24_e9d_eval_jnet\ 里写。

规划框架同 E9c：每步候选 = 排序前 B 个 ∪ 同一组停靠候选（基站视域里最低的 12 个可见位置），并上前后各 1 步；
只在候选间算视距、候选上做固定编队动态规划，架数 1 → 2 → 3（3 架只用一半候选），轨迹逐步独立复核。
排序来源（--sources）：
  jnet    训好的轨迹感知价值网络（本方法）：取与 R 对应的那张输出图，按节点方块平均
  joint   E12 的轨迹感知标签（"网络学得完全准确"的上限）
  net     旧的每步价值网络（覆盖前 B/2 + 中继前 B/2）
  random  随机（同上）
场景组（--groups）：
  test    原测试集 270~299（64 m 参照来自 E12；32 m 参照来自 E8b）
  pool    新场景池 300~499（训练从没见过；64 m 参照来自 E12，没有 32 m 参照）
  hard    E10：test、pool 里精确解至少要 3 架的 (场景, R)——精确解在 2 架内证明不可行、3 架又算不动；
          看各方法能否排出 3 架的可行方案、平均海拔多少（没有精确参照）
点阵（--lattices）：64（R = 72、144）和 32（只 R = 72，只 test 组有参照）——看"64 m 上训练、32 m 上直接用"。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e9d_eval_jnet.py --quick
    cd D:\papermeeting2; python src\e9d_eval_jnet.py --device cuda
第一条 test 组 2 个场景 + hard 组 1 个，约 2 分钟；第二条全部（test 30 + pool 200 + hard 9），GPU 推理约 1~1.5 小时、CPU 推理再多约 20 分钟。
分开跑：--groups test（约 15 分钟）、--groups pool、--groups hard；--lattices 64；--budgets "12,24,48"；--jnet data\models\joint_net.pt
输出 results\24_e9d_eval_jnet\：summary.txt（发回这个）、per_scene.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9c_joint_oracle as C9
import joint_common as JC
import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "24_e9d_eval_jnet"
TC = RA.CFG["relay_train"]
NAME = {"jnet": "轨迹感知网络（本方法）", "joint": "轨迹感知标签（上限）", "net": "旧网络（每步）", "random": "随机", "high": "海拔高优先"}
GROUP = {"test": "原测试集 270~299", "pool": "新场景池 300~499（训练没见过）", "hard": "E10：精确解至少要 3 架"}
pc = time.perf_counter


def make_jnet(path, dev_name):
    """读训好的轨迹感知网络。返回 predict(x[6,NC,NC]) -> (logits[2,NC,NC], 秒) 和 R 列表；没有模型返回 None。"""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        return None
    import torch
    from train_relay import RadioUNet
    dev = torch.device(dev_name if dev_name != "cuda" or torch.cuda.is_available() else "cpu")
    sd = torch.load(p, map_location=dev, weights_only=False)
    model = RadioUNet(inputs=sd["inputs"], outputs=sd["outputs"]).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()

    @torch.no_grad()
    def predict(x):
        t0 = time.perf_counter()
        lo = model(torch.from_numpy(x[None]).to(dev))[0].float().cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return lo, time.perf_counter() - t0

    return dict(predict=predict, reach=[int(r) for r in sd.get("reach", JC.REACH)], dev=str(dev), ctx=int(sd.get("ctx", JC.CTX)),
                epoch=sd.get("epoch"), path=str(p))


def ref_e12(idx):
    """64 m 精确参照：E12 文件里的最少架数和最优平均海拔。"""
    f = JC.DSJ / f"terrain_{idx:04d}.npz"
    if not f.exists():
        return {}
    d = np.load(f)
    out = {}
    for i, R in enumerate(d["R"]):
        R = int(round(float(R)))
        nf = int(d["nf"][i])
        opt = float(d[f"opt_R{R}"]) if f"opt_R{R}" in d.files else np.nan
        out[R] = dict(nf=nf, opt=opt)
    return out


def joint_scores_32(ctx, delta):
    """64 m 的 delta 铺到 8 m 格子，再按 32 m 方块取平均（不可行记 1000 m）。"""
    out = []
    for d in delta:
        m = ctx.sc.node_map(np.where(np.isfinite(d), d, 1000.0).astype(np.float32))
        out.append(-B9.block_scores([m], ctx.nodes[32], 32.0)[0])
    return out


def run_scene(ctx, idx, group, srcs, budgets, lat_R, jp, pred, ref64, ref_all, park, w):
    rows = []
    rng = np.random.default_rng([idx, 9])
    lats = sorted({l for l, _ in lat_R})
    per, t_fwd_old = {}, 0.0
    for src in ("net", "random", "high"):
        if src in srcs:
            sco, t = ctx.scores(src, pred, rng, lats)
            per[src] = {l: [(cs, rs) for cs, rs, _ in sco[l]] for l in lats}
            if src == "net":
                t_fwd_old = t
    jmaps, t_fwd_j = None, 0.0
    if "jnet" in srcs and jp is not None:
        jmaps = []
        for k in range(len(ctx.W)):
            lo, t = jp["predict"](JC.joint_input(ctx.sc, k, jp["ctx"]))
            jmaps.append(lo)
            t_fwd_j += t
    dj = JC.load_labels(idx, len(ctx.W), len(ctx.nodes[64]))
    for lat, R in lat_R:
        if group != "hard":
            e = ref64.get(int(R)) if lat == 64 else ref_all.get((idx, 32, int(R)))
            if lat == 64 and e is not None:
                e = dict(nf=e["nf"], joint1=e["opt"] if e["nf"] == 1 else np.nan, joint2=e["opt"] if e["nf"] == 2 else np.nan)
            if e is None or e["nf"] >= 3:
                continue
        else:
            if lat != 64 or ref64.get(int(R), {}).get("nf", 0) < 3:
                continue
            e = None
        for src in srcs:
            joint = src in ("jnet", "joint")
            if src == "jnet":
                if jmaps is None or int(R) not in jp["reach"]:
                    continue
                c = jp["reach"].index(int(R))
                scores = [B9.block_scores([m[c]], ctx.nodes[lat], lat)[0] for m in jmaps]
                t_fwd = t_fwd_j
            elif src == "joint":
                if dj is None or int(R) not in JC.REACH:
                    continue
                c = JC.REACH.index(int(R))
                if not dj[1][c]:
                    continue
                delta = dj[2][c]
                scores = ([np.where(np.isfinite(d), -d, -1e9) for d in delta] if lat == 64 else joint_scores_32(ctx, delta))
                t_fwd = 0.0
            else:
                scores, t_fwd = per[src][lat], (t_fwd_old if src == "net" else 0.0)
            for B in budgets:
                r = dict(group=group, scene=idx, src=src, lat=lat, R=R, B=B, steps=len(ctx.W),
                         exact_nf=e["nf"] if e else np.nan, t_vis=ctx.t_vis, t_fwd=t_fwd)
                r.update(plan_lat(ctx, scores, lat, R, B, park, w, joint))
                r["t_total"] = ctx.t_vis + t_fwd + r["t_los"] + r["t_cov"] + r["t_dp"]
                if e:
                    ex = e["joint1"] if r["nf"] == 1 else (e["joint2"] if r["nf"] == 2 else np.nan)
                    r["gap_same"] = (r["joint"] - ex) if r["nf"] == e["nf"] else np.nan
                rows.append(r)
    return rows


def plan_lat(ctx, scores, lat, R, B, P, w, joint):
    """同 e9c.plan_budget，但点阵可选。"""
    plan = B9.Plan(ctx, lat)
    t_dp = 0.0
    got = None
    for nf, bb in ((1, B), (2, B), (3, max(2, B // 2))):
        Cs = C9.cands(ctx, plan, scores, bb, P if nf < 3 else P // 2, w, joint)
        t0 = pc()
        val, path = B9.dp_fleet(plan, Cs, R, nf)
        t_dp += pc() - t0
        if np.isfinite(val):
            got = (nf, val, path)
            break
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays,
             n_cand=float(np.mean([len(c) for c in C9.cands(ctx, plan, scores, B, P, w, joint)])))
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    return r


def table(rows, group, lat, R, srcs, budgets):
    L = []
    R_ = [r for r in rows if r["group"] == group and r["lat"] == lat and r["R"] == R]
    if not R_:
        return L
    n_sc = len({r["scene"] for r in R_})
    L.append(f"   {lat} m 点阵，R = {R:g} m（{n_sc} 个场景）")
    if group == "hard":
        L.append(f"   {'候选数 B':8s}{'排序来源':16s}{'排出 3 架可行方案':>14s}{'排出时的平均海拔(中位)':>20s}{'耗时(中位)':>10s}{'视距条数':>9s}{'复核':>6s}")
        for B in budgets:
            for src in srcs:
                X = [r for r in R_ if r["src"] == src and r["B"] == B]
                if not X:
                    continue
                got = [r for r in X if r["nf"] == 3]
                L.append(f"   {B:>6d}  {NAME[src]:16s}{len(got):>9d}/{len(X):<4d}{B9.pct([r['joint'] for r in got], 50):>18.1f} m"
                         f"{B9.pct([r['t_total'] for r in X], 50):>9.1f} s{B9.pct([r['n_pairs'] + r['n_rays'] for r in X], 50) / 1e4:>6.2f} 万"
                         f"{sum(r['ok'] for r in X):>4d}/{len(X)}")
            L.append("")
        return L
    L.append(f"   {'候选数 B':8s}{'排序来源':16s}{'架数同精确':>9s}{'多用':>5s}{'少用':>5s}   同架数时海拔差(中位/90分位/最大)"
             f"{'每步候选':>9s}{'视距条数':>9s}{'耗时(中位)':>10s}{'复核':>6s}")
    for B in budgets:
        for src in srcs:
            X = [r for r in R_ if r["src"] == src and r["B"] == B]
            if not X:
                continue
            same = sum(1 for r in X if r["nf"] == r["exact_nf"])
            more = sum(1 for r in X if r["nf"] > r["exact_nf"])
            less = sum(1 for r in X if r["nf"] < r["exact_nf"])
            g = [r.get("gap_same", np.nan) for r in X]
            L.append(f"   {B:>6d}  {NAME[src]:16s}{same:>6d}/{len(X):<3d}{more:>5d}{less:>5d}   "
                     f"{B9.pct(g, 50):7.1f} /{B9.pct(g, 90):6.1f} /{B9.pct(g, 100):6.1f} m"
                     f"{np.mean([r['n_cand'] for r in X]):>9.0f}{B9.pct([r['n_pairs'] + r['n_rays'] for r in X], 50) / 1e4:>7.2f} 万"
                     f"{B9.pct([r['t_total'] for r in X], 50):>9.1f} s{sum(r['ok'] for r in X):>4d}/{len(X)}")
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--groups", default="test,pool,hard")
    ap.add_argument("--sources", default="jnet,joint,net,random")
    ap.add_argument("--budgets", default="12,24,48")
    ap.add_argument("--lattices", default="64,32")
    ap.add_argument("--park", type=int, default=12)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--jnet", default=str(Path("data") / "models" / "joint_net.pt"))
    args = ap.parse_args()
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    lats = [int(x) for x in args.lattices.split(",") if x.strip()]
    lat_R = [(64, 72.0), (64, 144.0)] * (64 in lats) + [(32, 72.0)] * (32 in lats)
    jp = None
    if "jnet" in srcs:
        jp = make_jnet(args.jnet, args.device)
        if jp is None:
            print(f"没有找到训好的轨迹感知网络 {args.jnet}，跳过 jnet（先跑 train_joint.py）")
            srcs.remove("jnet")
    pred = None
    if "net" in srcs:
        import eval_relay_v3 as EV
        pred = EV.make_predictor("vis", args.device)
        if pred is None:
            srcs.remove("net")
    ref_all = B9.read_exact()
    has = lambda i: (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (JC.DSJ / f"terrain_{i:04d}.npz").exists()
    test = [i for i in range(TC["test"][0], TC["test"][1] + 1) if has(i)]
    pool = [i for i in range(300, 500) if has(i)]
    hard = [i for i in test + pool if any(v["nf"] >= 3 for v in ref_e12(i).values())]
    todo = []
    for g in groups:
        ids = {"test": test, "pool": pool, "hard": hard}[g]
        if args.quick:
            ids = ids[:2] if g != "hard" else ids[:1]
        todo += [(g, i) for i in ids]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"组 {groups}（test {len(test)}、pool {len(pool)}、hard {len(hard)} 个场景）；排序 {srcs}；候选数 {budgets}；"
          f"点阵与 R {lat_R}；jnet {jp['path'] + '（第 ' + str(jp['epoch']) + ' 轮，' + jp['dev'] + '）' if jp else '无'}", flush=True)
    rows = []
    t_all = pc()
    cache = {}
    for j, (g, idx) in enumerate(todo):
        if idx not in cache:
            cache.clear()
            cache[idx] = B9.Ctx(idx)
        ctx = cache[idx]
        lr = [(l, R) for l, R in lat_R if not (g == "pool" and l == 32)]
        rows += run_scene(ctx, idx, g, srcs, budgets, lr, jp, pred, ref_e12(idx), ref_all, args.park, args.w)
        if (j + 1) % 5 == 0 or j + 1 == len(todo):
            print(f"  {j + 1}/{len(todo)}（{g} terrain_{idx:04d}），已用 {(pc() - t_all) / 60:.1f} 分钟", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(rows)
    L = [f"E9d 轨迹感知网络评估（兼 E10）  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""),
         f"CPU {E3.cpu_name()}；jnet {jp['path'] + '（第 ' + str(jp['epoch']) + ' 轮，推理设备 ' + jp['dev'] + '）' if jp else '无'}；"
         f"每步候选 = 排序前 B 个 ∪ 停靠 {args.park} 个，并上前后各 {args.w} 步"]
    for g in groups:
        L.append("")
        L.append(f"【{GROUP[g]}】" + ("  64 m 参照来自 E12、32 m 参照来自 E8b" if g == "test" else ("  参照来自 E12" if g == "pool" else "")))
        for lat, R in lat_R:
            L += table(rows, g, lat, R, srcs, budgets)
    jr = [r for r in rows if r["src"] == "jnet"]
    if jr:
        L.append(f"jnet 每条路线网络前向合计 中位 {B9.pct([r['t_fwd'] for r in jr], 50):.2f} s（{jp['dev']}）")
    L.append("说明：多用 / 少用 = 比精确解多 / 少用的架数（少用应为 0）；同架数时海拔差 = 架数与精确相同的场景里平均海拔之差；"
             "每步候选 = 并上前后步之后的平均个数；复核 = 轨迹逐步重查全部满足的场景数。")
    L.append(f"总用时 {(pc() - t_all) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
