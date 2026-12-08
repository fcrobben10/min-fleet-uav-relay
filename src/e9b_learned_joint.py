r"""E9b：学习型联合规划第二版 —— 修 E9 第一版"架数多用"的毛病；和精确联合规划（E8 / E8b）比。
新文件（E9 第一版的结果不动）。读 data\scenes、data\relay_ds_v2、data\models\relay_alt_vis.pt，以及 E8、E8b 的 per_scene.csv，
只往 results\20_e9b_learned_joint\ 里写。默认全部用 CPU（网络也在 CPU 上推理）。

问题同 E8：全程同一批 N_f 架；每步整个编队覆盖 >= 95%、全部连回基站；相邻两步每架三维位移 <= R；
字典序：N_f 最少 → 全程平均海拔最低。
和第一版的区别：
  1. 覆盖候选 = 网络认为"这一步架数最优"的整片区域（概率 >= --theta，默认 0.45；软标签里架数最优的位置都在 0.5 以上），
     个数夹在 K 到 4K 之间。第一版只取前 K 个，全是最低的点，相邻步之间连不成飞得到的轨迹，只好多派一架。
     没有概率的排序（海拔高优先、随机等）给同样上限 4K 个，不吃亏。
  2. 中继候选仍取前 K；停靠候选（基站视域里最低的 K/2 个可见位置）不变；同分时低的优先；并上前后各 w 步。
  3. 视距只算需要的：两架的连通只有"一架直视基站、另一架不直视、且两架合起来覆盖够"时才要它俩之间的视距。
  4. 每个 R 单独从零算（耗时和点对数各算各的）；为对比而额外跑的"固定 2 架"不计入本方法成本。
  5. 报表加"同架数时海拔差"（本方法架数与精确相同的场景，用各自的架数比平均海拔）。
排序来源（--sources）：net（本方法）、oracle（精确每步标签，看框架上限）、high、random。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
    cd D:\papermeeting2; python src\e9b_learned_joint.py --quick
    cd D:\papermeeting2; python src\e9b_learned_joint.py
第一条 2 个场景，约 2~3 分钟；第二条 30 个测试场景，约 30~45 分钟（单进程；网络在 CPU 上推理）。
其他参数：--theta 0.45  --k64 24  --k32 48  --w 1  --sources "net,oracle,high,random"  --device cuda（GPU 空了再用）
输出 results\20_e9b_learned_joint\：summary.txt（发回这个）、per_scene.csv
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import convoy as CV
import e3_pruned_exact as E3
import relay as RY
import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "20_e9b_learned_joint"
E8CSV = ROOT / "results" / "17_e8_joint_exact" / "per_scene.csv"
E8BCSV = ROOT / "results" / "18_e8b_joint_32m" / "per_scene.csv"
C, RL, U = RA.C, RA.RL, RA.U
TC = RA.CFG["relay_train"]
COVER = float(RL["cover_dist"])
R_LINK = float(RY.R_LINK)
K_LOS = int(RL["los_samples"])
NC, CELL, H = SG.NC, SG.CELL, SG.HALF_CORE
NAME = {"net": "网络（本方法）", "high": "海拔高优先", "low": "海拔低优先", "random": "随机", "oracle": "精确每步标签"}
pc = time.perf_counter


# ------------------------------------------------------------------ 节点分数
def block_scores(maps, nodes, lat):
    """maps: [c, NC, NC]，行是 y、列是 x（同 relay_net）；每个节点取以它为中心、边长 lat 的方块平均。"""
    b = int(round(lat / CELL))
    px = np.clip(np.round((nodes[:, 0] - lat / 2 + H) / CELL).astype(int), 0, NC - b)
    py = np.clip(np.round((nodes[:, 1] - lat / 2 + H) / CELL).astype(int), 0, NC - b)
    out = []
    for m in maps:
        S = np.zeros((NC + 1, NC + 1))
        S[1:, 1:] = np.asarray(m, np.float64).cumsum(0).cumsum(1)
        out.append((S[py + b, px + b] - S[py, px + b] - S[py + b, px] + S[py, px]) / (b * b))
    return out


class Ctx:
    """一个场景：数据集里的输入、两种点阵的候选、基站覆盖。"""

    def __init__(self, idx):
        self.idx = idx
        self.sc = RA.SceneV2(idx)
        z, _, rpts = E3.load_route(idx)
        if not np.allclose(rpts, self.sc.rpts, atol=1e-2):
            raise RuntimeError(f"terrain_{idx:04d}：路线与数据集不一致")
        self.z, self.rpts = z, rpts
        self.base = np.asarray(self.sc.base[:3], float)
        self.W = [np.arange(int(a), int(b)) for a, b in self.sc.win]
        t0 = pc()
        self.sc.base_vis = RA.base_vis_map(z, self.base).astype(np.float32)   # 计时用（应与数据集里存的一致）
        self.t_vis = pc() - t0
        b4 = np.array([[self.base[0], self.base[1], self.base[2], RL["base_mast"]]])
        self.cov_b = SG.coverage_library(z, b4, rpts)[0]
        n64 = E3.lattice_nodes(z, 64.0)
        if not np.allclose(n64[:, :3], self.sc.nodes[:, :3], atol=0.01):
            raise RuntimeError(f"terrain_{idx:04d}：64 m 候选与数据集不一致")
        self.nodes = {64: n64, 32: E3.lattice_nodes(z, 32.0)}

    def scores(self, src, pred, rng, lats):
        """每步每种点阵的 (覆盖分数, 中继分数, 覆盖概率或 None)，以及网络前向总耗时。"""
        out = {lat: [] for lat in lats}
        t_fwd = 0.0
        for k in range(len(self.W)):
            maps = None
            if src == "net":
                x = self.sc.sample(k, vis=pred["vis"])[0]
                lo, t = pred["predict"](x)
                t_fwd += t
                maps = [lo[0], lo[1]]
            elif src == "oracle":
                maps = [self.sc.node_map(self.sc.cover_lab[k]), self.sc.node_map(self.sc.relay_lab[k])]
            for lat in lats:
                nd = self.nodes[lat]
                if src in ("net", "oracle"):
                    if src == "oracle" and lat == 64:
                        cs, rs = self.sc.cover_lab[k].astype(float), self.sc.relay_lab[k].astype(float)
                    else:
                        cs, rs = block_scores(maps, nd, lat)
                elif src == "high":
                    cs = rs = nd[:, 2]
                elif src == "low":
                    cs = rs = -nd[:, 2]
                else:
                    cs, rs = rng.random(len(nd)), rng.random(len(nd))
                cs, rs = np.asarray(cs, float), np.asarray(rs, float)
                prob = 1 / (1 + np.exp(-cs)) if src == "net" else (cs if src == "oracle" else None)
                out[lat].append((cs, rs, prob))
        return out, t_fwd


# ------------------------------------------------------------------ 只在候选上算视距和覆盖（缓存）
class Plan:
    def __init__(self, ctx, lat):
        self.ctx, self.lat = ctx, lat
        self.P = ctx.nodes[lat][:, :3]
        self.z = self.P[:, 2].astype(np.float64)
        n = len(self.P)
        self.lb = np.full(n, -1, np.int8)
        self.A = np.full((n, n), -1, np.int8)
        self.cov = np.zeros((n, len(ctx.rpts)), bool)
        self.done = np.zeros((n, len(ctx.rpts)), bool)
        self.near = [E3.dist_to(self.P, ctx.rpts[cols]) <= COVER for cols in ctx.W]
        self.n_rays = self.n_pairs = 0
        self.t_los = self.t_cov = 0.0

    def ensure(self, Ck, k):
        """基站视距和覆盖（候选之间的视距按需另算）。"""
        t0 = pc()
        new = Ck[self.lb[Ck] < 0]
        if len(new):
            v, nr = E3.base_links(self.ctx.z, self.P[new], self.ctx.base)
            self.lb[new] = v
            self.n_rays += nr
        self.t_los += pc() - t0
        t0 = pc()
        cols = self.ctx.W[k]
        cv = Ck[self.near[k][Ck]]
        if len(cv):                                          # 只补缺的：新候选 x 整个窗口；老候选 x 新进窗口的道路点
            sub = self.done[np.ix_(cv, cols)]
            nd = self.ctx.nodes[self.lat]
            new_n = cv[~sub.any(axis=1)]
            part = sub.any(axis=1) & ~sub.all(axis=1)
            if len(new_n):
                self.cov[np.ix_(new_n, cols)] = SG.coverage_library(self.ctx.z, nd[new_n], self.ctx.rpts[cols])
                self.done[np.ix_(new_n, cols)] = True
            if part.any():
                old_n = cv[part]
                mc = cols[~sub[part].all(axis=0)]
                self.cov[np.ix_(old_n, mc)] = SG.coverage_library(self.ctx.z, nd[old_n], self.ctx.rpts[mc])
                self.done[np.ix_(old_n, mc)] = True
        self.t_cov += pc() - t0

    def pairs(self, a, b):
        """补算节点对 (a[i], b[i]) 里还没算过的视距。"""
        t0 = pc()
        m = self.A[a, b] < 0
        if m.any():
            a, b = a[m], b[m]
            key = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
            a, b = key[:, 0], key[:, 1]
            near = np.linalg.norm(self.P[a] - self.P[b], axis=1) <= R_LINK
            val = np.zeros(len(a), np.int8)
            if near.any():
                val[near] = RY.air_los(self.ctx.z, self.P[a[near]], self.P[b[near]], K_LOS).astype(np.int8)
            self.A[a, b] = val
            self.A[b, a] = val
            self.n_pairs += int(near.sum())
        self.t_los += pc() - t0

    def step_data(self, Ck, k):
        self.ensure(Ck, k)
        cols = self.ctx.W[k]
        bits = np.where(self.near[k][Ck], CV.pack(self.cov[np.ix_(Ck, cols)]), np.uint64(0))
        bb = CV.pack(self.ctx.cov_b[cols][None, :])[0]
        return self.lb[Ck] > 0, bits, bb, RA._need(cols)


def feas_cost(plan, Ck, k, nf):
    lb, bits, bb, need = plan.step_data(Ck, k)
    z = plan.z[Ck]
    if nf == 1:
        return lb & (np.bitwise_count(bits | bb) >= need), z
    if nf == 2:
        covok = np.bitwise_count(bits[:, None] | bits[None, :] | bb) >= need
        np.fill_diagonal(covok, False)
        needA = np.triu(covok & (lb[:, None] ^ lb[None, :]), 1)       # 只有这种组合要看两架之间的视距
        ii, jj = np.nonzero(needA)
        if len(ii):
            plan.pairs(Ck[ii], Ck[jj])
        A = plan.A[np.ix_(Ck, Ck)] > 0
        conn = (lb[:, None] & lb[None, :]) | ((lb[:, None] | lb[None, :]) & A)
        return covok & conn, z[:, None] + z[None, :]
    n = len(Ck)
    ii, jj = np.triu_indices(n, 1)
    plan.pairs(Ck[ii], Ck[jj])
    A = plan.A[np.ix_(Ck, Ck)] > 0
    la, lb_, lc = lb[:, None, None], lb[None, :, None], lb[None, None, :]
    Aab, Aac, Abc = A[:, :, None], A[:, None, :], A[None, :, :]
    ca = la | (Aab & lb_) | (Aac & lc) | (Aab & Abc & lc) | (Aac & Abc & lb_)
    cb = lb_ | (Aab & la) | (Abc & lc) | (Aab & Aac & lc) | (Abc & Aac & la)
    cc = lc | (Aac & la) | (Abc & lb_) | (Aac & Aab & lb_) | (Abc & Aab & la)
    i = np.arange(n)
    dist = (i[:, None, None] != i[None, :, None]) & (i[:, None, None] != i[None, None, :]) & (i[None, :, None] != i[None, None, :])
    cov = np.bitwise_count(bits[:, None, None] | bits[None, :, None] | bits[None, None, :] | bb) >= need
    return ca & cb & cc & dist & cov, z[:, None, None] + z[None, :, None] + z[None, None, :]


def dp_fleet(plan, Cs, R, nf):
    """候选上的固定编队动态规划。返回 (全程平均海拔或 nan, 轨迹[每步每架的节点号] 或 None)。"""
    T = len(Cs)
    F, cost = feas_cost(plan, Cs[0], 0, nf)
    V = np.where(F, cost, np.inf)
    backs = []
    for k in range(1, T):
        Pp, Pc = plan.P[Cs[k - 1]], plan.P[Cs[k]]
        D = np.linalg.norm(Pp[:, None, :] - Pc[None, :, :], axis=2) <= R + 1e-6
        preds = [np.nonzero(D[:, j])[0] for j in range(len(Cs[k]))]
        bk = []
        for ax in range(nf):
            Vm = np.moveaxis(V, ax, 0)
            Wm = np.full((len(Cs[k]),) + Vm.shape[1:], np.inf)
            Bm = np.zeros((len(Cs[k]),) + Vm.shape[1:], np.int32)
            for j, pr in enumerate(preds):
                if len(pr):
                    sub = Vm[pr]
                    a = sub.argmin(axis=0)
                    Wm[j] = np.take_along_axis(sub, a[None], 0)[0]
                    Bm[j] = pr[a]
            V = np.moveaxis(Wm, 0, ax)
            bk.append(np.moveaxis(Bm, 0, ax))
        F, cost = feas_cost(plan, Cs[k], k, nf)
        V = np.where(F, cost + V, np.inf)
        backs.append(bk)
    best = float(V.min())
    if not np.isfinite(best):
        return np.nan, None
    st = list(np.unravel_index(int(np.argmin(V)), V.shape))
    path = [[int(Cs[T - 1][s]) for s in st]]
    for k in range(T - 1, 0, -1):
        for ax in range(nf - 1, -1, -1):
            st[ax] = int(backs[k - 1][ax][tuple(st)])
        path.append([int(Cs[k - 1][s]) for s in st])
    return best / (nf * T), path[::-1]


def cand_sets(ctx, plan, sc_list, K, w, theta, Kc=None):
    """每步候选 = 覆盖候选 ∪ 中继分数前 K ∪ 停靠候选；同分时海拔低的优先；再并上前后各 w 步。
    覆盖候选：有概率的排序取"概率 >= theta"的整片区域，个数夹在 K 到 4K 之间；没有概率的取前 4K 个。
    停靠候选：基站视域图里能看到基站的位置中最低的 K/2 个。"""
    z = plan.z
    if not hasattr(plan, "park"):
        vis = block_scores([ctx.sc.base_vis], ctx.nodes[plan.lat], plan.lat)[0] >= 0.5
        vi = np.nonzero(vis)[0]
        plan.park = vi[np.argsort(z[vi], kind="stable")]
    park = plan.park[:max(1, K // 2)]
    Kc = Kc or 4 * K
    base = []
    for k, (cs, rs, prob) in enumerate(sc_list):
        ci = np.nonzero(plan.near[k])[0]
        order = ci[np.lexsort((z[ci], -cs[ci]))]
        nc = Kc if prob is None else int(np.clip((prob[ci] >= theta).sum(), K, Kc))
        top_r = np.lexsort((z, -rs))[:K]
        base.append(np.union1d(np.union1d(order[:nc], top_r), park))
    T = len(base)
    return [np.unique(np.concatenate(base[max(0, k - w):min(T, k + w + 1)])) for k in range(T)]


def check_path(plan, path, R, nf):
    """独立复核：每步覆盖、连通，相邻两步位移。"""
    for k, q in enumerate(path):
        Ck = np.array(q)
        F, _ = feas_cost(plan, Ck, k, nf)
        if not bool(F[tuple(range(nf))]):
            return False
        if k and np.any(np.linalg.norm(plan.P[path[k - 1]] - plan.P[q], axis=1) > R + 1e-6):
            return False
    return True


def plan_one(ctx, lat, scores, R, K, w, theta):
    """一个 R：从零开始（缓存不跨 R），先按字典序找本方法的方案，再（只为对比）补算固定 2 架。"""
    plan = Plan(ctx, lat)
    t_dp = 0.0
    got = None
    for nf, mults in ((1, (1, 2)), (2, (1, 2)), (3, (0.5,))):
        for m in mults:
            Kk = max(2, int(K * m))
            Cs = cand_sets(ctx, plan, scores, Kk, w, theta)
            t0 = pc()
            val, path = dp_fleet(plan, Cs, R, nf)
            t_dp += pc() - t0
            if np.isfinite(val):
                got = (nf, val, path)
                break
        if got:
            break
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(check_path(plan, path, R, nf)))
    else:
        r.update(nf=4, joint=np.nan, ok=1)
    if r["nf"] == 2:
        r["joint2"] = r["joint"]
    else:
        v2 = np.nan
        for m in (1, 2):
            v2, _ = dp_fleet(plan, cand_sets(ctx, plan, scores, int(K * m), w, theta), R, 2)
            if np.isfinite(v2):
                break
        r["joint2"] = v2
    return r


# ------------------------------------------------------------------ 精确解参照
def read_exact():
    ref = {}
    if E8CSV.exists():
        for r in csv.DictReader(open(E8CSV, encoding="utf-8-sig")):
            s = int(r["scene"])
            for R in (72, 144):
                if f"R{R}_nf" in r and r[f"R{R}_nf"] != "":
                    ref[(s, 64, R)] = dict(nf=int(float(r[f"R{R}_nf"])), joint1=float(r[f"R{R}_joint1"] or "nan"),
                                           joint2=float(r[f"R{R}_joint2"] or "nan"),
                                           t=float(r["t_build"]) + float(r[f"R{R}_t2"]))
    if E8BCSV.exists():
        for r in csv.DictReader(open(E8BCSV, encoding="utf-8-sig")):
            s = int(r["scene"])
            for lat in (64, 32):
                for key in r:
                    if key.startswith(f"L{lat}_R") and key.endswith("_nf"):
                        R = int(float(key[len(f"L{lat}_R"):-3]))
                        if (s, lat, R) in ref:
                            continue
                        g = lambda k: float(r.get(f"L{lat}_R{R}_{k}", "nan") or "nan")
                        t = g("t2") + (float(r["t_graph32"]) + float(r["t_cov"]) if lat == 32 else 0.0)
                        ref[(s, lat, R)] = dict(nf=int(g("nf")), joint1=g("joint1"), joint2=g("joint2"), t=t)
    return ref


def pct(a, q):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if len(a) else float("nan")


def summarize(rows, ref, args, srcs, lat_R, t_all, dev):
    L = []
    W = L.append
    W(f"E9b 学习型联合规划（第二版）  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式】" if args.quick else ""))
    W(f"CPU {E3.cpu_name()}；网络推理设备 {dev}；场景 {len(sorted({r['scene'] for r in rows}))} 个；"
      f"候选 K = {args.k64}（64 m）/ {args.k32}（32 m），覆盖候选取概率 >= {args.theta} 的区域（K~4K 个），并上前后各 {args.w} 步")
    vis = [r["t_vis"] for r in rows if r["src"] == srcs[0] and r["lat"] == lat_R[0][0] and r["R"] == lat_R[0][1]]
    W(f"基站视域（本方法输入之一，每个场景一次）中位 {pct(vis, 50):.2f} s")
    for lat, R in lat_R:
        W("")
        W(f"{lat} m 点阵，R = {R:g} m（精确联合规划来自 {'E8' if lat == 64 else 'E8b'}）")
        W(f"   {'排序来源':10s}{'架数同精确':>9s}{'多用':>5s}{'少用':>5s}  同架数时海拔差(中位/最大)  固定2架海拔差(中位/90分位/最大, 可行场景)"
          f"{'耗时(中位)':>10s}{'视距条数':>9s}{'复核':>6s}")
        for src in srcs:
            R_ = [r for r in rows if r["src"] == src and r["lat"] == lat and r["R"] == R]
            if not R_:
                continue
            ex = [(r, ref.get((r["scene"], lat, int(R)))) for r in R_]
            ex = [(r, e) for r, e in ex if e is not None]
            same = sum(1 for r, e in ex if r["nf"] == e["nf"])
            more = sum(1 for r, e in ex if r["nf"] > e["nf"])
            less = sum(1 for r, e in ex if r["nf"] < e["nf"])
            gap = [r["joint2"] - e["joint2"] for r, e in ex]
            sg = [r["joint"] - (e["joint1"] if e["nf"] == 1 else e["joint2"]) for r, e in ex if r["nf"] == e["nf"] and e["nf"] <= 2]
            tt = [r["t_total"] for r in R_]
            W(f"   {NAME[src]:10s}{same:>6d}/{len(ex):<3d}{more:>5d}{less:>5d}  {pct(sg, 50):8.1f} / {pct(sg, 100):5.1f} m        "
              f"{pct(gap, 50):6.1f} /{pct(gap, 90):5.1f} /{pct(gap, 100):5.1f} m, {int(np.isfinite(gap).sum()):2d}/{len(ex)}"
              f"{pct(tt, 50):>9.1f} s{pct([r['n_pairs'] + r['n_rays'] for r in R_], 50) / 1e4:>6.2f} 万{sum(r['ok'] for r in R_):>4d}/{len(R_)}")
        E = [ref.get((s, lat, int(R))) for s in sorted({r['scene'] for r in rows})]
        E = [e for e in E if e]
        if E:
            W(f"   精确联合规划：{lat} m 建图 + 规划 中位 {pct([e['t'] for e in E], 50):.1f} s（单进程，来自 E8/E8b）；"
              f"架数分布 " + "，".join(f"{k} 架 {[e['nf'] for e in E].count(k)}" for k in (1, 2, 3)))
        nr = [r for r in rows if r["src"] == "net" and r["lat"] == lat and r["R"] == R]
        if nr:
            W(f"   本方法耗时拆分（中位，秒）：网络前向 {pct([r['t_fwd'] for r in nr], 50):.2f}（{dev}，每条路线合计）、"
              f"视距 {pct([r['t_los'] for r in nr], 50):.2f}、覆盖 {pct([r['t_cov'] for r in nr], 50):.2f}、规划 {pct([r['t_dp'] for r in nr], 50):.2f}")
    W("")
    W("说明：多用 / 少用 = 本方法要的架数比精确解多 / 少（少用应为 0）；同架数时海拔差 = 架数与精确相同的场景里，各自架数下的平均海拔之差；")
    W("      固定 2 架海拔差只统计本方法能排出 2 架轨迹的场景（后面是场景数）；视距条数 = 机间视距 + 基站视线（本方法实际算的）；")
    W("      复核 = 规划出的轨迹逐步重查覆盖、连通、位移全部满足的场景数。")
    W(f"总用时 {t_all / 60:.1f} 分钟")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenes", default=None, help="例如 270-299 或 \"271,298\"")
    ap.add_argument("--sources", default="net,oracle,high,random")
    ap.add_argument("--lattices", default="64,32")
    ap.add_argument("--reach64", default="72,144")
    ap.add_argument("--reach32", default="72")
    ap.add_argument("--k64", type=int, default=24)
    ap.add_argument("--k32", type=int, default=48)
    ap.add_argument("--w", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--theta", type=float, default=0.45, help="覆盖概率门槛：>= 它算\"这一步架数最优的区域\"")
    args = ap.parse_args()
    srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
    lats = [int(x) for x in args.lattices.split(",") if x.strip()]
    lat_R = [(64, float(r)) for r in args.reach64.split(",") if r.strip() and 64 in lats] + \
            [(32, float(r)) for r in args.reach32.split(",") if r.strip() and 32 in lats]
    if args.scenes:
        if "," in args.scenes:
            ids = [int(x) for x in args.scenes.split(",")]
        else:
            a, b = (args.scenes.split("-") + [None])[:2]
            ids = list(range(int(a), int(b) + 1)) if b else [int(a)]
    else:
        ids = list(range(TC["test"][0], TC["test"][1] + 1))
    if args.quick:
        ids = ids[:2]
    ids = [i for i in ids if (RA.DS2 / f"terrain_{i:04d}.npz").exists()]
    if not ids:
        print(r"没有找到 data\relay_ds_v2 里的场景文件"); raise SystemExit(1)
    pred, dev = None, "—"
    if "net" in srcs:
        import eval_relay_v3 as EV
        pred = EV.make_predictor("vis", args.device)
        if pred is None:
            print(r"没有找到 data\models\relay_alt_vis.pt，跳过网络"); srcs.remove("net")
        else:
            dev = pred["dev"]
    ref = read_exact()
    if not ref:
        print("提示：没找到 E8 / E8b 的 per_scene.csv，只出本方法自己的结果，不和精确解比")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"场景 {ids[0]}~{ids[-1]}，共 {len(ids)} 个；排序来源 {srcs}；点阵与 R {lat_R}；网络设备 {dev}", flush=True)
    rows = []
    t_all = pc()
    for si, idx in enumerate(ids):
        ctx = Ctx(idx)
        rng = np.random.default_rng([idx, 9])
        for src in srcs:
            sco, t_fwd = ctx.scores(src, pred, rng, lats)
            for lat in lats:
                Rs = [R for (l, R) in lat_R if l == lat]
                if not Rs:
                    continue
                K = args.k64 if lat == 64 else args.k32
                for R in Rs:
                    r = dict(scene=idx, src=src, lat=lat, R=R, steps=len(ctx.W), t_vis=ctx.t_vis, t_fwd=t_fwd)
                    r.update(plan_one(ctx, lat, sco[lat], R, K, args.w, args.theta))
                    r["t_total"] = ctx.t_vis + t_fwd + r["t_los"] + r["t_cov"] + r["t_dp"]
                    rows.append(r)
        msg = []
        for (lat, R) in lat_R:
            e = ref.get((idx, lat, int(R)))
            got = {r["src"]: r for r in rows if r["scene"] == idx and r["lat"] == lat and r["R"] == R}
            msg.append(f"{lat}m/R{R:g}：精确 {e['nf'] if e else '?'} 架；" + " ".join(f"{s} {got[s]['nf']} 架" for s in srcs if s in got))
        print(f"  terrain_{idx:04d}（{si + 1}/{len(ids)}）" + "；".join(msg) + f"；已用 {(pc() - t_all) / 60:.1f} 分钟", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    L = summarize(rows, ref, args, srcs, lat_R, pc() - t_all, dev)
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
