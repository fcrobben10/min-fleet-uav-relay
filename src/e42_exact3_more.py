r"""E42：3 架参照补强，并给 47 个 3 架任务出一张完整的参照表。新文件，不改旧文件；只往 results\60_e42_exact3_more\ 写。
依赖 exact3_core.py、e41_b1b_exact3.py（同在 src 里），读 results\59_b1b_exact3\ 的结果。

要回答的三件事：
  ① 老师稳不稳。E41 的 32 个有界任务，用更大的 smax（默认 704，E41 是 448）重算，看找到的方案会不会变。
     基本不变，说明截断递推找到的就是（或几乎是）最优，B2 可以直接用它打标签。
  ② 精确的任务能多几个。递推的转移改成省显存的写法（与原写法逐元素相同，启动时自检），smax 才放得到 704。
  ③ 在线规划器离 3 架参照多远，按全部 47 个任务算，不再只看 E41 里容易算精确的 15 个。
     参照：上 = 所有来源里最低的可行方案（E27、E38、E39、E40、E41、E42），下 = 松弛下界；精确的任务上下相等。
     每个方法给两个数：至少差 = 方法 - 上，至多差 = 方法 - 下。真实差距一定在这两个数之间。

自检（任何一项不对，后面的数都不能信）：
  ⓪ 省显存的转移与原写法逐元素相同（随机张量 + 一个小的合成实例上整条递推、两种松弛都比一遍）。
  ① 已知 3 架轨迹（含 E41 找到的）在本模型下可行、代价与记录相同；下界不越界。
  ② 下界与 E41 相同（同一套松弛，应逐个相同）。
  ③ 重算的结果不高于 E41 找到的方案（E41 的轨迹就在候选里，应为 0 个更高）；最优轨迹经规划器 check_path。

运行（PowerShell，整行粘贴；主要用显卡，可以和 CPU 上的造数据同时跑）
  先出参照表（只读已有结果，几秒）：
    cd D:\papermeeting2; python src\e42_exact3_more.py --summary-only
  再重算有界任务（32 个；每个约 1~3 分钟，粗估共 40~90 分钟，每个任务结束打印剩余时间），跑完自动重出参照表：
    cd D:\papermeeting2; python src\e42_exact3_more.py
显存：smax 704 时约 5 GB。报显存不够就加 --smax 640（约 4 GB）。内存默认最多 6 GB（--ram-gb），超出写临时目录。
其他：--smax 704；--iters 4；--only "1068:72,1854:144"；--all（47 个全算）；--force
回传 results\60_e42_exact3_more\summary.txt。
"""
import argparse
import csv
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import exact3_core as XC
import e41_b1b_exact3 as E41

RES = E41.RES
D41 = RES / "59_b1b_exact3"
OUT = RES / "60_e42_exact3_more"
INF = float("inf")
pc = time.perf_counter
fnum, ival, q = E41.fnum, E41.ival, E41.q


# ================================================================== 省显存的转移（替换 XC.trans_axis，结果逐元素相同）
_ORIG_TRANS_AXIS = XC.trans_axis


def trans_axis_lean(xp, W, P, ax, budget=4e7):
    """沿第 ax 维：out[x] = min_{p in P[x]} W[p]；P 的补位 = W.shape[ax]，当作 inf。
    原写法先把这一维挪到最前、再拼一行 inf、再挪回去，要 4~5 份整块；这里按输出行分块直接取，只要 输入 + 输出 + 两三个分块。"""
    shp = tuple(int(s) for s in W.shape)
    nd = len(shp)
    sp = shp[ax]
    n_out, nc = int(P.shape[0]), int(P.shape[1])
    out = xp.full(shp[:ax] + (n_out,) + shp[ax + 1:], INF)
    if sp == 0 or n_out == 0 or nc == 0:
        return out
    X = max(1, int(np.prod(shp)) // sp)
    ch = max(1, int(budget // X))
    pre = (slice(None),) * ax
    if xp.name == "torch":
        Tt = xp.T
        cols = [d for d, n in enumerate((P < sp).sum(0).tolist()) if n > 0]
        for a in range(0, n_out, ch):
            b = min(n_out, a + ch)
            vs = [1] * nd
            vs[ax] = b - a
            acc = None
            for d in cols:
                idx = P[a:b, d].contiguous()
                g = W.index_select(ax, idx.clamp(max=sp - 1))
                g.masked_fill_((idx >= sp).reshape(vs), INF)
                if acc is None:
                    acc = g
                else:
                    Tt.minimum(acc, g, out=acc)
                    del g
            if acc is not None:
                out[pre + (slice(a, b),)] = acc
            del acc
    else:
        Pn = np.asarray(P)
        cols = [d for d in range(nc) if bool((Pn[:, d] < sp).any())]
        for a in range(0, n_out, ch):
            b = min(n_out, a + ch)
            vs = [1] * nd
            vs[ax] = b - a
            acc = None
            for d in cols:
                idx = Pn[a:b, d]
                g = np.take(W, np.minimum(idx, sp - 1), axis=ax).astype(np.float32, copy=True)
                np.copyto(g, np.float32(INF), where=(idx >= sp).reshape(vs))
                acc = g if acc is None else np.minimum(acc, g, out=acc)
            if acc is not None:
                out[pre + (slice(a, b),)] = acc
    return out


def tiny_inst(xp, rng, G=8, T=5, Pn=6):
    """自检用的小合成实例：G x G 点阵、T 步、每步 Pn 个路点；覆盖、连通随机，但保证有可行方案。"""
    M = G * G
    LAT = 64.0
    gi, gj = np.divmod(np.arange(M), G)
    z = 100 + 60 * rng.random(M)
    xyz = np.stack([gi * LAT, gj * LAT, z], 1)
    ex = rng.random(M) > 0.08
    Lb = rng.random(M) < 0.35
    A = rng.random((M, M)) < 0.30
    A = A | A.T
    steps = []
    for _ in range(T):
        cov = rng.random((M, Pn)) < 0.30
        Nc = (~cov).astype(np.float32)
        m0 = (rng.random(Pn) < 0.7).astype(np.float32)
        steps.append(dict(Nc=Nc, m0=m0, lim=float(rng.integers(1, 3))))
    return XC.Inst(xp, G, LAT, xyz, ex, Lb, A, steps)


def selftest_lean(xp, log):
    """⓪：随机张量逐元素比；再在小合成实例上把整条 3 架递推和两种松弛各跑一遍原写法、一遍新写法。"""
    rng = np.random.default_rng(20261203)
    bad, n = 0, 0
    for shp in [(7, 5, 6), (9, 4), (13, 11, 10), (6, 6, 6)]:
        W = (rng.random(shp) * 100).astype(np.float32)
        W[rng.random(shp) < 0.3] = np.inf
        for ax in range(len(shp)):
            sp = shp[ax]
            P = rng.integers(0, sp + 1, size=(int(rng.integers(1, sp + 4)), int(rng.integers(1, 6))))
            P.sort(axis=1)
            Wd, Pd = xp.dev(W, xp.F32), xp.dev(P, xp.LONG)
            for bud in (37, 4e7):
                a = np.asarray(xp.host(_ORIG_TRANS_AXIS(xp, Wd, Pd, ax, bud)))
                b = np.asarray(xp.host(trans_axis_lean(xp, Wd, Pd, ax, bud)))
                n += 1
                bad += int(a.shape != b.shape or not np.array_equal(a, b))
    e2e_bad, e2e_n = 0, 0
    for seed in range(4):
        r2 = np.random.default_rng(seed)
        I = tiny_inst(xp, r2)
        fp = XC.fine_preds(I, 72.0)
        sets = [np.nonzero(I.ex)[0] for _ in range(I.T)]
        res = []
        for fn in (_ORIG_TRANS_AXIS, trans_axis_lean):
            XC.trans_axis = fn
            r = XC.fine_dp(I, sets, fp, 3, chunk=8, budget=500)
            Bd = XC.Bounds(I, 72.0, bs=2, sub=16, budget=500)
            res.append((None if r is None else round(r["val"], 4),
                        tuple(round(float(v), 4) for v in (getattr(Bd, "lb_block", -1), getattr(Bd, "lb_pair", -1)))))
        XC.trans_axis = trans_axis_lean
        e2e_n += 1
        e2e_bad += int(res[0] != res[1])
    log(f"  ⓪ 省显存的转移：随机张量 {n - bad}/{n} 相同；小合成实例上整条递推和两种松弛 {e2e_n - e2e_bad}/{e2e_n} 相同（都应全部相同）")
    return bad + e2e_bad


# ================================================================== 已知方案里加上 E41 找到的；记下每轮递推
_ORIG_KNOWN_PATHS = E41.known_paths


def known_paths_plus(idx, R, ctx_nodes):
    out = _ORIG_KNOWN_PATHS(idx, R, ctx_nodes)
    f = D41 / "paths" / f"terrain_{idx:04d}_R{int(R)}_n3.npz"
    if f.exists():
        z = np.load(f)
        out.append(("E41:found", np.asarray(z["path_cells"]).astype(int).tolist(), float("nan")))
    return out


_ORIG_SOLVE3 = XC.solve3
_HIST = {}


def solve3_logged(*a, **k):
    res = _ORIG_SOLVE3(*a, **k)
    _HIST["last"] = res.get("hist", [])
    return res


# ================================================================== 读结果
def load_rows(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def key(r):
    return int(r["scene"]), float(r["R"])


# ================================================================== 汇总
METHODS = [("E39:fin_s0", "本文 种子 0"), ("E39:fin_s1", "本文 种子 1"), ("E39:fin_s2", "本文 种子 2"),
           ("BEST3", "本文 三种子取最好"), ("E39:abl_nonet", "去掉网络级"), ("E39:abl_noexp", "网络级不加倍"),
           ("E39:abl_nofull", "去掉全点阵级"), ("E39:abl_noref", "不精修"), ("E27:fin_s0", "修正前 种子 0"),
           ("E27:prfi", "PRFI 改编"), ("E40:trunc", "离线截断 E40")]


def build_table(X41, X42):
    """每个 3 架任务一行：参照上、下，和各方法的值。"""
    E41.all_known_values(reload=True)
    A = {key(r): r for r in X41 if r["kind"] == "exact3"}
    B = {key(r): r for r in X42 if r["kind"] == "exact3"}
    T = []
    for k in sorted(A, key=lambda t: (A[t]["group"] != "test", t[1], t[0])):
        a, b = A[k], B.get(k)
        kv = dict(E41.known_values(*k))
        f41 = fnum(a.get("opt"))
        f42 = fnum(b.get("opt")) if b else float("nan")
        cand = dict(kv)
        if np.isfinite(f41):
            cand["E41"] = f41
        if np.isfinite(f42):
            cand["E42"] = f42
        src_hi = min(cand, key=cand.get) if cand else ""
        hi = cand[src_hi] if cand else float("nan")
        lbs = [fnum(a.get("lb"))] + ([fnum(b.get("lb"))] if b else [])
        lo = np.nanmax(lbs) if any(np.isfinite(lbs)) else float("nan")
        ex = (b is not None and b["mode"] == "exact") or a["mode"] == "exact"
        exv = f42 if (b is not None and b["mode"] == "exact") else (f41 if a["mode"] == "exact" else float("nan"))
        conflict = 0
        if ex:
            conflict = int(hi < exv - 1e-3)
            lo = exv
        fins = [kv[m] for m in ("E39:fin_s0", "E39:fin_s1", "E39:fin_s2") if m in kv]
        kv["BEST3"] = min(fins) if fins else float("nan")
        T.append(dict(group=a["group"], scene=k[0], R=k[1], T=int(a["T"]), mode41=a["mode"], mode42=(b["mode"] if b else ""),
                      exact=int(ex), lo=lo, hi=hi, src_hi=src_hi, width=hi - lo, f41=f41, f42=f42,
                      lb41=fnum(a.get("lb")), lb42=(fnum(b.get("lb")) if b else float("nan")), conflict=conflict, vals=kv))
    return T


def summarize(X41, X42, log, out):
    T = build_table(X41, X42)
    if not T:
        log("没有 E41 的 3 架结果，先跑 e41_b1b_exact3.py")
        return
    B = [r for r in X42 if r["kind"] == "exact3"]
    log("【一、自检】")
    if B:
        nk = sum(ival(r.get("n_known")) for r in B)
        log(f"  ① 已知 3 架轨迹 {nk} 条（含 E41 找到的）：本模型下不可行 {sum(ival(r.get('n_known_bad')) for r in B)} 条，"
            f"代价与记录不符 {sum(ival(r.get('n_cost_mismatch')) for r in B)} 条，下界越界 {sum(ival(r.get('bound_viol')) for r in B)} 次（都应为 0）")
        same_lb = [r for r in T if np.isfinite(r["lb42"])]
        log(f"  ② 下界与 E41 相同 {sum(abs(r['lb42'] - r['lb41']) < 1e-3 for r in same_lb)}/{len(same_lb)}")
        rr = [r for r in T if np.isfinite(r["f42"])]
        log(f"  ③ 重算结果高于 E41 找到的 {sum(r['f42'] > r['f41'] + 1e-3 for r in rr)} 个（应为 0）；"
            f"最优轨迹经规划器校验通过 {sum(r.get('check_ok') == '1' for r in B)}/{sum(r.get('opt') not in ('', None) for r in B)}")
    log(f"  参照矛盾（某个已知方案低于精确最优）{sum(r['conflict'] for r in T)} 个（应为 0）")

    if B:
        log("【二、老师稳不稳】只看这次重算的任务；变化 = E42 - E41，m")
        rr = [r for r in T if np.isfinite(r["f42"])]
        d = np.array([r["f42"] - r["f41"] for r in rr])
        conv = sum(r["mode41"] != "exact" and r["mode42"] == "exact" for r in rr)
        log(f"  {len(rr)} 个任务：找到的方案 相同 {(np.abs(d) < 0.01).sum()}、更低 {(d < -0.01).sum()}"
            f"（其中低 0.5 m 以上 {(d < -0.5).sum()}、最多低 {-d.min() if len(d) else 0:.2f} m）；有界变精确 {conv} 个")
        sm = [fnum(r.get("surv_both_med")) for r in B]
        sx = [fnum(r.get("surv_both_max")) for r in B]
        tt = [fnum(r.get("t_total")) for r in B]
        log(f"  每步幸存（上界含 E41 找到的方案）：中位数的中位 {q(sm, 50):.0f}，最多的中位 {q(sx, 50):.0f}；"
            f"用时 中位 {q(tt, 50):.0f} s、最长 {np.nanmax(tt) if any(np.isfinite(tt)) else float('nan'):.0f} s")

    log("【三、3 架参照】47 个任务；区间 = 参照上 - 参照下，m（精确的为 0）")
    for R in (72.0, 144.0):
        S = [r for r in T if r["R"] == R]
        if not S:
            continue
        w = [r["width"] for r in S if not r["exact"]]
        log(f"  R={R:g}：{len(S)} 个，精确 {sum(r['exact'] for r in S)}；有界 {len(w)} 个，区间 中位 {q(w, 50):.2f}、"
            f"90 分位 {q(w, 90):.2f}、最大 {np.nanmax(w) if w else float('nan'):.2f}")
    src = {}
    for r in T:
        s = r["src_hi"].split(":")[0] if r["src_hi"] else "-"
        src[s] = src.get(s, 0) + 1
    log("  参照上（已知最低方案）来自：" + "，".join(f"{k} {v} 个" for k, v in sorted(src.items(), key=lambda t: -t[1])))

    log("【四、各方法离 3 架参照多远】至少差 = 方法 - 参照上，至多差 = 方法 - 参照下，m；真实差距在两者之间")
    for R in (72.0, 144.0, None):
        S = [r for r in T if R is None or r["R"] == R]
        if not S:
            continue
        log(f"  {'全部' if R is None else f'R={R:g}'}（{len(S)} 个任务，其中精确 {sum(r['exact'] for r in S)}）")
        for m, nm in METHODS:
            v = [(r["vals"].get(m, float("nan")), r) for r in S]
            v = [(x, r) for x, r in v if np.isfinite(x)]
            if not v:
                continue
            dl = np.array([x - r["hi"] for x, r in v])
            du = np.array([x - r["lo"] for x, r in v])
            log(f"    {nm:12s}：3 架排出 {len(v)}/{len(S)}；至少差 中位 {np.median(dl):.2f}、90 分位 {np.percentile(dl, 90):.2f}、"
                f"最大 {dl.max():.2f}，1 m 以上 {(dl > 1).sum()} 个、3 m 以上 {(dl > 3).sum()} 个、与参照上相同 {(dl < 0.01).sum()} 个；"
                f"至多差 中位 {np.median(du):.2f}、90 分位 {np.percentile(du, 90):.2f}")
    log("【五、本文三种子取最好，离参照最远的 10 个任务】至少差从大到小")
    W = sorted([r for r in T if np.isfinite(r["vals"].get("BEST3", float("nan")))],
               key=lambda r: -(r["vals"]["BEST3"] - r["hi"]))[:10]
    for r in W:
        log(f"  {r['group']:4s} terrain_{r['scene']:04d} R={r['R']:g}：本文 {r['vals']['BEST3']:.2f}，参照 [{r['lo']:.2f}, {r['hi']:.2f}]"
            f"（{'精确' if r['exact'] else '有界'}，上来自 {r['src_hi']}），至少差 {r['vals']['BEST3'] - r['hi']:.2f} m")

    cols = ["group", "scene", "R", "T", "mode41", "mode42", "exact", "lo", "hi", "width", "src_hi"] + [m for m, _ in METHODS]
    with open(out / "ref3.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for r in T:
            wr.writerow([r[c] if c in r else r["vals"].get(c, "") for c in cols])
    log(f"  逐任务的参照表在 {out / 'ref3.csv'}")


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=704)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--sub", type=int, default=16)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--ram-gb", type=float, default=6.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--all", action="store_true", help="47 个 3 架任务全算（默认只算 E41 里有界的）")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "paths").mkdir(exist_ok=True)
    L = [f"E42 3 架参照补强 + 参照表  {time.strftime('%Y-%m-%d %H:%M:%S')}"]

    def log(s):
        print(s, flush=True)
        L.append(s)

    X41 = load_rows(D41 / "missions.csv")
    path = OUT / "missions.csv"
    if args.force and path.exists() and not args.summary_only:
        path.unlink()
    have = load_rows(path)

    if not args.summary_only:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        xp = XC.TorchXP(torch, dev)
        log(f"设备 {dev}" + (f"（{torch.cuda.get_device_name(0)}）" if dev.type == "cuda" else "（没有显卡，会很慢）")
            + f"；smax {args.smax}，迭代最多 {args.iters} 轮")
        nbad = selftest_lean(xp, log)
        if nbad:
            log("  省显存的转移与原写法不一致，停止。把这几行贴回来。")
            (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
            return
        XC.trans_axis = trans_axis_lean
        E41.known_paths = known_paths_plus
        XC.solve3 = solve3_logged
        jobs = [r for r in X41 if r["kind"] == "exact3" and r.get("opt") not in ("", None) and (args.all or r["mode"] != "exact")]
        if args.only:
            want = {(int(a), float(b)) for a, b in (x.split(":") for x in args.only.split(",") if x.strip())}
            jobs = [r for r in jobs if key(r) in want]
        done = {key(r) for r in have if r["kind"] == "exact3"}
        jobs = [r for r in jobs if key(r) not in done]
        log(f"要算 {len(jobs)} 个 3 架任务")
        ra = argparse.Namespace(bs=args.bs, sub=args.sub, ram_gb=args.ram_gb, margin=args.margin, smax=args.smax,
                                iters=args.iters, subset_left=[0])
        t_all = pc()

        def write(row):
            new = not path.exists()
            with open(path, "a", newline="", encoding="utf-8-sig") as fh:
                wr = csv.DictWriter(fh, fieldnames=E41.FIELDS, extrasaction="ignore")
                if new:
                    wr.writeheader()
                wr.writerow(row)
            have.append({k: ("" if row.get(k) is None else str(row.get(k, ""))) for k in E41.FIELDS})

        for n, j in enumerate(jobs):
            g, idx, R = j["group"], int(j["scene"]), float(j["R"])
            t0 = pc()
            log(f"  3 架 {g} terrain_{idx:04d} R={R:g} 开始（E41：{j['mode']}，{fnum(j.get('opt')):.2f} m，下界 {fnum(j.get('lb')):.2f}）")
            _HIST.clear()
            try:
                row, _ = E41.run3(xp, g, idx, R, ra, OUT, log)
                row["t_total"] = pc() - t0
                write(row)
                for h in _HIST.get("last", []):
                    log(f"    第 {h['it'] + 1} 轮：上界 {h['U'] / (3 * row['T']):.2f}，每步幸存 中位 {h['size_med']:.0f}、最多 {h['size_max']}，"
                        f"截断 {h['n_trunc']} 步，结果 {h['val'] / (3 * row['T']) if np.isfinite(h['val']) else float('nan'):.2f}")
                d = fnum(row.get("opt")) - fnum(j.get("opt"))
                log(f"    {row['mode']}：结果 {fnum(row.get('opt')):.2f} m（比 E41 {d:+.2f}）；上界来源 {row.get('U_src', '')}；"
                    f"校验 {row.get('check_ok', '-')}；已知轨迹 {row.get('n_known_ok')}/{row.get('n_known')} 条可行，界违反 {row.get('bound_viol', '-')}；"
                    f"用时 {row['t_total']:.0f} s（建图 {row['t_build']:.0f}，枚举 {fnum(row.get('t_enum')):.0f}，"
                    f"分块 {fnum(row.get('t_block')):.0f}，两两 {fnum(row.get('t_pair')):.0f}，递推 {fnum(row.get('t_dp')):.0f}）")
            except Exception:
                log(f"  terrain_{idx:04d} R={R:g} 出错：\n{traceback.format_exc()}")
                shutil.rmtree(OUT / "tmp", ignore_errors=True)
            xp.free()
            el = (pc() - t_all) / 60
            print(f"  进度 {n + 1}/{len(jobs)}，已用 {el:.1f} 分钟，按目前速度还要约 {el / (n + 1) * (len(jobs) - n - 1):.0f} 分钟", flush=True)
        log(f"本次计算用时 {(pc() - t_all) / 60:.1f} 分钟")

    summarize(X41, have, log, OUT)
    log(f"结果在 {OUT}")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
