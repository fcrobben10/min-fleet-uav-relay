r"""E20（新方法第 4、5 步）：v3 规划器 + 统一评估。网络定义见 v3_common.py，训练见 e19_train_v3.py。
新文件。读 data\scenes、relay_ds_v2、joint_ds、ood_pools.json、data\models\v3*.pt，以及 E15 / E16 / E17 已有的结果（基线不重算）；
只往 results\38_e20_v3\ 里写（--tag v3_smoke 时写 results\38_e20_v3_smoke\）。

v3 方法只有三块：
  1. 多头网络：整条任务各步的输入拼成一批，一次推理，得到各架数的轨迹价值图、角色图（覆盖区域、中继）、架数概率（各步平均）。
  2. 一个搜索：网络引导、自适应扩候选的编队动态规划，可行性由它保证。架数从 1 往上试；每一档的候选 =
     该架数价值图的前 b 个（两架以上一半在窗口道路 300 m 内、一半在外）∪ 角色图给的区域 ∪ 停靠点（基站视域里最低的位置），并上前后各 1 步。
     排不出时先整体加候选（b = B、2B、4B、8B；3 架 B、2B），再在断链的步局部扩（同 E14），仍不行才加一架。
     架数头的用法：它很有把握（概率 >= --cnt-conf，默认 0.9）认为某一档架数不够时，那一档只试 b = B、不扩，省下的时间留给后面的档；
     所以它报错时最多多花点时间，不会白白多派一架。
  3. 局部精修（同 E9h，方案周围 ±2 格，先试少一架、再试更低），定位同 2-opt。
  没有逐架播种兜底，也没有旧的每步网络。

方法（--methods，逗号分隔）：
  ours_v3_s0 / ours_v3_s1 / ours_v3_s2   本方法，三个种子的网络
  ours_v3_c2f32                          本方法 64 m 出方案（种子 0）再到 32 m 局部精修（只在开发集，R = 72）
  消融（都用种子 0 的网络）：abl_rand（价值图、角色图换成随机数，去掉网络）、abl_nocnt（不用架数头）、
       abl_noexp（不扩候选：每档只试 B、不修补）、abl_noref（不精修）、abl_norole（不用角色图区域）
基线直接读：E15（PRFI、随机、滚动时域、标签上限、精确参照、32 m 两行）、E16（旧方法 + 兜底）、E17（只用播种）。

两段跑（同 E15），都能中断续跑（随时 Ctrl+C，再跑同一条命令），按场景、按方法补算：
  所有结果文件都先写临时文件再改名，中断时不会留下半个文件；万一读到坏文件，那个场景当没算过重算。
  A 段（主进程，GPU）：网络分数缓存到 cache\。模型文件变了（时间戳不同）会自动重算该种子。
     训练日志里还没有\"选用第 N 轮的模型\"这一行（训练没跑完）的模型拒绝使用。
  B 段（多进程，CPU）：每个场景一个任务，结果并进 rows\terrain_XXXX.json，轨迹并进 traj\terrain_XXXX.npz。

运行（PowerShell，整行粘贴；含逗号的参数要加引号）：
  冒烟（用冒烟模型 v3_smoke.pt，每组 2 个场景；结果没有意义，只看链路通不通）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e20_eval_v3.py --quick --tag v3_smoke --methods "ours_v3_s0,ours_v3_c2f32,abl_rand" --device cuda --workers 4
  正式（三个种子训完后）：
    cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e20_eval_v3.py --device cuda --workers 10
  只出汇总：python src\e20_eval_v3.py --summary-only
其他：--groups "test,hard"；--cnt-conf 0.9；--base-b 12；--chunk 16（推理每批几步）；--force
输出：summary.txt（发回这个）、per_scene.csv、rows\、traj\、cache\
"""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import e3_pruned_exact as E3
import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e9g_final_eval as G9
import e14_repair as R14
import e15_final_eval as F
import e16_fallback as G16
import relay_net as RN
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TRAIN_LOG = RES / "37_train_v3"
E15_ROWS, E16_ROWS, E17_ROWS = RES / "33_e15_final" / "rows", RES / "34_e16_fallback" / "rows", RES / "35_e17_seed_only" / "rows"
MULT = {1: (1, 2, 4, 8), 2: (1, 2, 4, 8), 3: (1, 2)}
ABL = {"abl_rand": dict(rand=True, cnt=False), "abl_nocnt": dict(cnt=False), "abl_noexp": dict(exp=False),
       "abl_noref": dict(ref=False), "abl_norole": dict(role=False)}
NAME = {"ours_v3_s0": "v3（种子0）", "ours_v3_s1": "v3（种子1）", "ours_v3_s2": "v3（种子2）",
        "ours_v3_c2f32": "v3 64m+32m精修", "abl_rand": "消融：去掉网络(随机)", "abl_nocnt": "消融：不用架数头",
        "abl_noexp": "消融：不扩候选", "abl_noref": "消融：不精修", "abl_norole": "消融：不用角色图",
        "ours_fb_s0": "旧方法+兜底(种子0)", "seed_only": "只用播种(E17)", "prfi": "PRFI 改编", "random": "随机+修补+精修(E15)",
        "rh8": "滚动时域 H=8", "joint": "轨迹感知标签(上限)", "exact": "精确参照",
        "ours_c2f32": "旧方法64m+32m精修", "c2f32": "64m精确+32m精修"}
BASE64 = ["ours_fb_s0", "seed_only", "prfi", "random", "rh8", "joint", "exact"]
pc = time.perf_counter


def save_npz(f, d):
    tmp = f.with_name(f.stem + ".tmp.npz")
    np.savez_compressed(tmp, **d)
    os.replace(tmp, f)


def save_json(f, obj):
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)


def read_npz(f):
    """读 npz 为字典；文件不在或损坏返回 None（损坏的当没算过）。"""
    if not f.exists():
        return None
    try:
        with np.load(f) as d:
            return {k: d[k] for k in d.files}
    except Exception:
        return None


def read_json(f):
    if not f.exists():
        return []
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return []


def out_dir(tag):
    return RES / ("38_e20_v3" if tag == "v3" else f"38_e20_{tag}")


def model_path(tag, s):
    return ROOT / "data" / "models" / (f"{tag}.pt" if s == 0 else f"{tag}_s{s}.pt")


def method_seed(m):
    """方法用哪个种子的网络（随机消融不用网络，返回 None）。"""
    if m.startswith("ours_v3_s"):
        return int(m[len("ours_v3_s"):])
    if m == "ours_v3_c2f32" or (m in ABL and m != "abl_rand"):
        return 0
    return None


def model_mt(tag, s):
    p = model_path(tag, s)
    return round(p.stat().st_mtime, 1) if p.exists() else None


def finished(tag, s):
    log = TRAIN_LOG / f"{model_path(tag, s).stem}_train_log.txt"
    return log.exists() and "选用第" in log.read_text(encoding="utf-8", errors="ignore")


# ================================================================== A 段：网络分数缓存（GPU）
def load_net(path, device):
    import torch
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    sd = torch.load(path, map_location=dev, weights_only=False)
    model = V.build_model(sd["inputs"], sd["maps"], len(sd["reach"]), sd["n_cls"]).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()
    nr, nc = len(sd["reach"]), sd["n_cls"]

    def run(X, chunk):
        """X [T, C, NC, NC]：整条任务各步一次推理（按 chunk 步一批）。返回 (logits [T, maps, NC, NC], 架数概率 [T, nr, nc], 秒)。"""
        with torch.no_grad():
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = pc()
            outs, probs = [], []
            for i in range(0, len(X), chunk):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk])).to(dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    lo, cl = model(xb)
                outs.append(lo.float().cpu().numpy())
                probs.append(torch.softmax(cl.float().view(-1, nr, nc), dim=-1).cpu().numpy())
            if dev.type == "cuda":
                torch.cuda.synchronize()
            return np.concatenate(outs), np.concatenate(probs), pc() - t0

    run(np.zeros((2, sd["inputs"], RN.NC, RN.NC), np.float32), 2)      # 预热，不计时
    return dict(run=run, ctx=int(sd["ctx"]), route=bool(sd["route"]), reach=[int(r) for r in sd["reach"]],
                epoch=sd.get("epoch"), dev=str(dev))


def phase_a(todo, tag, cache_dir, device, chunk, force):
    def missing(idx, seeds):
        d = None if force else read_npz(cache_dir / f"terrain_{idx:04d}.npz")
        if d is None:
            return sorted(seeds)
        return sorted(s for s in seeds if f"v64_s{s}" not in d or f"mt_s{s}" not in d
                      or float(d[f"mt_s{s}"]) != model_mt(tag, s))
    need, seen = [], set()
    for g, idx, Rs, ms in todo:
        seeds = {method_seed(m) for m in ms} - {None}
        if idx in seen or not seeds:
            continue
        seen.add(idx)
        mis = missing(idx, seeds)
        if mis:
            need.append((idx, mis))
    if not need:
        print("A 段：缓存都在，跳过", flush=True)
        return
    nets = {}
    for s in sorted({s for _, ms in need for s in ms}):
        p = model_path(tag, s)
        if not p.exists():
            raise SystemExit(f"没有找到模型 {p}")
        if not finished(tag, s):
            raise SystemExit(f"{p.name} 的训练日志里还没有\"选用第 N 轮的模型\"，训练可能没跑完；等它跑完再来")
        nets[s] = load_net(p, device)
        print(f"  模型 {p.name}：第 {nets[s]['epoch']} 轮，设备 {nets[s]['dev']}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"A 段：{len(need)} 个场景要过网络", flush=True)
    t0 = pc()
    for j, (idx, ms) in enumerate(need):
        f = cache_dir / f"terrain_{idx:04d}.npz"
        out = {} if force else (read_npz(f) or {})
        ctx = B9.Ctx(idx)
        T, nd = len(ctx.W), ctx.nodes[64]
        out["t_vis"] = np.float64(ctx.t_vis)
        for s in ms:
            m = nets[s]
            t1 = pc()
            route = V.route_mask(ctx.sc) if m["route"] else None
            X = np.stack([V.v3_input(ctx.sc, k, m["ctx"], route) for k in range(T)])
            t_in = pc() - t1
            maps, prob, t_net = m["run"](X, chunk)
            sc = B9.block_scores(list(maps.reshape(-1, RN.NC, RN.NC)), nd, 64.0)
            arr = np.stack(sc).reshape(T, maps.shape[1], len(nd)).astype(np.float32)
            out[f"v64_s{s}"] = np.ascontiguousarray(arr[:, :V.N_VAL].transpose(1, 0, 2))
            out[f"cs64_s{s}"] = arr[:, V.CH_COV]
            out[f"rs64_s{s}"] = arr[:, V.CH_REL]
            out[f"cnt_s{s}"] = prob.astype(np.float32)
            out[f"tf_s{s}"] = np.float64(t_in + t_net)
            out[f"reach_s{s}"] = np.array(m["reach"])
            out[f"mt_s{s}"] = np.float64(model_mt(tag, s))
        save_npz(f, out)
        if (j + 1) % 20 == 0 or j + 1 == len(need):
            print(f"  A 段 {j + 1}/{len(need)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)


# ================================================================== v3 规划器
def scores(cache, s, R):
    ri = [int(r) for r in cache[f"reach_s{s}"]].index(int(R))
    v = cache[f"v64_s{s}"]
    cs = cache[f"cs64_s{s}"].astype(np.float64)
    return dict(V={nf: v[V.VCH[(int(R), nf)]].astype(np.float64) for nf in V.NFS}, cs=cs,
                rs=cache[f"rs64_s{s}"].astype(np.float64), prob=1.0 / (1.0 + np.exp(-cs)),
                pc=cache[f"cnt_s{s}"][:, ri].mean(axis=0).astype(np.float64))


def rand_scores(T, n, rng):
    cs = rng.random((T, n))
    return dict(V={nf: rng.random((T, n)) for nf in V.NFS}, cs=cs, rs=rng.random((T, n)), prob=cs,
                pc=np.full(V.N_CLS, 1.0 / V.N_CLS))


def plan_v3(ctx, R, sc, regs, opt, fl):
    """一个 R：v3 规划。fl：cnt（用架数头）、exp（扩候选）、ref（精修）、role（用角色图区域）。返回 (结果字典, 轨迹或 None)。"""
    plan = B9.Plan(ctx, 64)
    B, P, w = opt["B"], opt["park"], opt["w"]
    z = plan.z
    r1, r2, near = regs
    if not fl["role"]:
        r1 = r2 = None
    t_dp, got, Cs_ok = 0.0, None, None
    info = dict(lvl="", rep=0, n_cheap=0)
    for nf in V.NFS:
        Vn = sc["V"][nf]
        cheap = bool(fl["cnt"]) and float(sc["pc"][nf:].sum()) >= opt["cnt_conf"]
        info["n_cheap"] += int(cheap)
        mults = (1,) if (cheap or not fl["exp"]) else MULT[nf]

        def top(k, b, Vn=Vn, nf=nf):
            if nf == 1:
                return np.lexsort((z, -Vn[k]))[:b]
            ci = np.nonzero(near[k])[0]
            co = np.nonzero(~near[k])[0]
            return np.union1d(ci[np.lexsort((z[ci], -Vn[k][ci]))[:b - b // 2]], co[np.lexsort((z[co], -Vn[k][co]))[:b // 2]])

        reg = r1 if nf == 1 else (r2 if nf == 2 else None)
        last = None
        for m in mults:
            Cs = G9.cand_sets(ctx, plan, top, m * B, P if nf < 3 else P // 2, w, reg)
            t0 = pc()
            val, path = B9.dp_fleet(plan, Cs, R, nf)
            t_dp += pc() - t0
            last = Cs
            if np.isfinite(val):
                got, Cs_ok = (nf, val, path), Cs
                info["lvl"] = f"{nf}x{m}"
                break
        if got:
            break
        if fl["exp"] and not cheap and last is not None:
            t0 = pc()
            val, path, Cs2, _ = R14.dp_fleet_rep(plan, last, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
            t_dp += pc() - t0
            if np.isfinite(val):
                got, Cs_ok = (nf, val, path), Cs2
                info.update(lvl=f"{nf}rep", rep=1)
                break
    nf0 = got[0] if got else 4
    if got and fl["ref"]:
        got, td = G16.refine(ctx, plan, 64, R, got, Cs_ok, w, opt["ref_r"], opt["ref_iter"], opt["cap2"])
        t_dp += td
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, nf0=nf0, **info)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
        return r, np.array(path, np.int32)
    r.update(nf=4, joint=np.nan, ok=1)
    return r, None


# ================================================================== B 段：一个场景
def clean(r):
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in r.items()}


def run_scene(task):
    g, idx, Rs, todo_m, opt = task
    t_scene = pc()
    out = Path(opt["out"])
    rows_f, traj_f = out / "rows" / f"terrain_{idx:04d}.json", out / "traj" / f"terrain_{idx:04d}.npz"
    rows = [r for r in read_json(rows_f) if r["method"] not in todo_m]
    traj = {k: v for k, v in (read_npz(traj_f) or {}).items() if k.split("|")[0] not in todo_m}
    ctx = B9.Ctx(idx)
    cache = read_npz(out / "cache" / f"terrain_{idx:04d}.npz")
    ref64 = D9.ref_e12(idx)
    T, n = len(ctx.W), len(ctx.nodes[64])
    t_vis = float(cache["t_vis"]) if cache is not None else float(ctx.t_vis)
    B, th = opt["B"], opt["theta"]
    regs_s = {}

    def add(method, lat, R, r, path, exact_nf, opt_val, mt):
        r = dict(r)
        r.update(group=g, scene=idx, method=method, lat=lat, R=R, steps=T, exact_nf=exact_nf, mt=mt)
        r["gap_same"] = (r["joint"] - opt_val) if (np.isfinite(opt_val) and r["nf"] == exact_nf) else np.nan
        rows.append(clean(r))
        if path is not None:
            traj[f"{method}|{lat}|{int(R)}"] = np.asarray(path, np.int32)

    for R in Rs:
        e = ref64[int(R)]
        enf = min(e["nf"], 3)
        eopt = e["opt"] if e["nf"] <= 2 else np.nan
        for m in todo_m:
            if m == "ours_v3_c2f32":
                continue
            fl = dict(cnt=True, exp=True, ref=True, role=True, rand=False)
            fl.update(ABL.get(m, {}))
            if fl["rand"]:
                sc = rand_scores(T, n, np.random.default_rng([idx, int(R), 11]))
                regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], B, th)
                t_fwd, s = 0.0, None
            else:
                s = method_seed(m)
                sc = scores(cache, s, R)
                if s not in regs_s:
                    regs_s[s] = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], B, th)
                regs = regs_s[s]
                t_fwd = float(cache[f"tf_s{s}"])
            r, path = plan_v3(ctx, R, sc, regs, opt, fl)
            r.update(t_fwd=t_fwd, t_vis=t_vis, cnt_p1=float(sc["pc"][0]), cnt_p2=float(sc["pc"][1]), cnt_p3=float(sc["pc"][2]),
                     cnt_pred=int(np.argmax(sc["pc"])) + 1 if fl["cnt"] else 0)
            r["t_total"] = t_vis + t_fwd + r["t_los"] + r["t_cov"] + r["t_dp"]
            add(m, 64, R, r, path, enf, eopt, opt["mt"].get(m))
    if "ours_v3_c2f32" in todo_m and 72.0 in Rs:
        ref = B9.read_exact()
        r0 = next((r for r in rows if r["method"] == "ours_v3_s0" and int(r["lat"]) == 64 and float(r["R"]) == 72.0), None)
        p0 = traj.get("ours_v3_s0|64|72")
        if (idx, 32, 72) in ref and r0 is not None and p0 is not None and int(r0["nf"]) < 4:
            e32 = ref[(idx, 32, 72)]
            enf = e32["nf"]
            eopt = e32["joint1"] if enf == 1 else e32["joint2"]
            r, path = F.refine32(ctx, 72.0, int(r0["nf"]), np.asarray(p0).tolist(), 5, 2, 1)
            r["t_total"] = F.f(r0.get("t_total")) + r["t_ref"]
            for key in ("t_los", "t_cov", "n_pairs", "n_rays"):
                r[key] += F.f(r0.get(key, 0.0))
            add("ours_v3_c2f32", 32, 72.0, r, path, enf, eopt, opt["mt"].get("ours_v3_c2f32"))
    (out / "rows").mkdir(parents=True, exist_ok=True)
    (out / "traj").mkdir(parents=True, exist_ok=True)
    traj["nodes64"] = ctx.nodes[64][:, :3].astype(np.float32)
    if "ours_v3_c2f32|32|72" in traj:
        traj["nodes32"] = ctx.nodes[32][:, :3].astype(np.float32)
    save_npz(traj_f, traj)
    save_json(rows_f, rows)
    return g, idx, len(todo_m), pc() - t_scene


# ================================================================== 汇总
def load_dir(d):
    rows = []
    for p in sorted(Path(d).glob("terrain_*.json")):
        rows += read_json(p)
    for r in rows:
        for k in ("joint", "gap_same", "t_total", "R", "t_fwd", "t_vis", "t_los", "t_cov", "t_dp"):
            if k in r:
                r[k] = F.f(r.get(k))
        r["lat"] = int(r.get("lat", 64))
    return rows


def seed_stats(X):
    two = [r for r in X if r["exact_nf"] <= 2]
    gg = [r["gap_same"] for r in two]
    return (100 * np.mean([r["nf"] == r["exact_nf"] for r in two]) if two else np.nan,
            B9.pct(gg, 50), B9.pct(gg, 90), sum(r["nf"] >= 4 for r in two),
            sum(r["nf"] == 3 for r in X if r["exact_nf"] >= 3), sum(1 for r in X if r["exact_nf"] >= 3),
            B9.pct([r["t_total"] for r in X], 50), B9.pct([F.f(r.get("n_pairs", 0)) + F.f(r.get("n_rays", 0)) for r in X], 50))


def mean_sd(a):
    a = np.asarray(a, float)
    return f"{np.nanmean(a):.1f} ± {np.nanstd(a, ddof=1):.1f}" if len(a) > 1 else f"{np.nanmean(a):.1f}"


def summarize(out, seeds, t_all):
    new = load_dir(out / "rows")
    if not new:
        print("还没有结果")
        return
    keys = []
    for r in new:
        keys += [k for k in r if k not in keys]
    with open(out / "per_scene.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, restval="")
        wr.writeheader()
        wr.writerows(new)
    keyset = {(r["group"], r["scene"], r["lat"], r["R"]) for r in new}
    base = [r for r in load_dir(E15_ROWS) + load_dir(E16_ROWS) + load_dir(E17_ROWS)
            if (r["group"], r["scene"], r["lat"], r["R"]) in keyset]
    v3m = [f"ours_v3_s{s}" for s in seeds]
    L = [f"E20 v3 规划器 + 统一评估  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；多进程并行，耗时偏大，只看相对大小（论文耗时另做干净计时）",
         "列同 E15：架数同精确 / 多用 / 排不出（精确 <= 2 架的场景）；同架数海拔差 中位/90分位/最大；<=3 m 比例；"
         "3 架 = 精确至少 3 架的场景里排出 3 架的个数；视距条数；耗时 中位/最长；复核。基线读 E15 / E16 / E17，同一批场景"]
    for g in F.GROUP:
        G = [r for r in new if r["group"] == g]
        if not G:
            continue
        L += ["", f"【{F.GROUP[g]}】（{len({r['scene'] for r in G})} 个场景）"]
        for lat, R in ((64, 72.0), (64, 144.0), (32, 72.0)):
            X0 = [r for r in G if r["lat"] == lat and r["R"] == R]
            if not X0:
                continue
            Bx = [r for r in base if r["group"] == g and r["lat"] == lat and r["R"] == R]
            L.append(f"  {lat} m 点阵，R = {R:g} m")
            if lat == 32:
                for m in ("ours_v3_c2f32",):
                    X = [r for r in X0 if r["method"] == m]
                    if X:
                        L.append(F.stat_line(NAME[m], X))
                for m in ("ours_c2f32", "c2f32"):
                    X = [r for r in Bx if r["method"] == m]
                    if X:
                        L.append(F.stat_line(NAME[m], X))
                continue
            for m in v3m + [k for k in ABL]:
                X = [r for r in X0 if r["method"] == m]
                if X:
                    L.append(F.stat_line(NAME[m], X))
            per = [seed_stats([r for r in X0 if r["method"] == m]) for m in v3m if any(r["method"] == m for r in X0)]
            if len(per) > 1:
                a = np.array(per, float)
                L.append(f"   v3 {len(per)} 个种子：架数同精确 {mean_sd(a[:, 0])} %，海拔差中位 {mean_sd(a[:, 1])} m，"
                         f"90 分位 {mean_sd(a[:, 2])} m，排不出 {'/'.join(str(int(x)) for x in a[:, 3])}"
                         + (f"，3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}" if a[0, 5] else ""))
            for m in BASE64:
                X = [r for r in Bx if r["method"] == m]
                if X:
                    L.append(F.stat_line(NAME[m], X))
            fb = [seed_stats([r for r in Bx if r["method"] == f"ours_fb_s{s}"]) for s in (0, 1, 2)
                  if any(r["method"] == f"ours_fb_s{s}" for r in Bx)]
            if len(fb) > 1:
                a = np.array(fb, float)
                L.append(f"   旧方法+兜底 {len(fb)} 个种子：架数同精确 {mean_sd(a[:, 0])} %，90 分位 {mean_sd(a[:, 2])} m")
            Xs = [r for r in X0 if r["method"] in v3m]
            if Xs:
                cnt = [r for r in Xs if r.get("cnt_pred")]
                acc = np.mean([int(r["cnt_pred"]) == min(int(r["exact_nf"]), 3) for r in cnt]) * 100 if cnt else np.nan
                hi = sum(int(r["cnt_pred"]) > min(int(r["exact_nf"]), 3) for r in cnt)
                lo = sum(int(r["cnt_pred"]) < min(int(r["exact_nf"]), 3) for r in cnt)
                lv = {}
                for r in Xs:
                    lv[r.get("lvl") or "无"] = lv.get(r.get("lvl") or "无", 0) + 1
                L.append(f"   v3 诊断（{len(seeds)} 个种子合计）：架数头整条任务预测对 {acc:.0f}%（报高 {hi}、报低 {lo}）；"
                         f"有档位只试 B 的 {sum(int(r.get('n_cheap', 0)) > 0 for r in Xs)} 次；排出的档位 "
                         + "，".join(f"{k} {v}" for k, v in sorted(lv.items())))
                L.append(f"      耗时拆分（中位，秒）：基站视域 {B9.pct([r['t_vis'] for r in Xs], 50):.2f}、网络 {B9.pct([r['t_fwd'] for r in Xs], 50):.2f}、"
                         f"视距 {B9.pct([r['t_los'] for r in Xs], 50):.2f}、覆盖 {B9.pct([r['t_cov'] for r in Xs], 50):.2f}、"
                         f"规划 {B9.pct([r['t_dp'] for r in Xs], 50):.2f}")
    L += accept(new, base, seeds)
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）；轨迹在 {out / 'traj'}"]
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {out}")


def accept(new, base, seeds):
    def sel(rows, g, R, m):
        return [r for r in rows if r["group"] == g and r["lat"] == 64 and r["R"] == R and r["method"] == m]
    L = ["", "【对照验收线（交接文档 7.4，加 E17 那一条）】"]
    st = {s: seed_stats(sel(new, "test", 72.0, f"ours_v3_s{s}")) for s in seeds if sel(new, "test", 72.0, f"ours_v3_s{s}")}
    hd72 = {s: seed_stats(sel(new, "hard", 72.0, f"ours_v3_s{s}")) for s in seeds if sel(new, "hard", 72.0, f"ours_v3_s{s}")}
    hd144 = {s: seed_stats(sel(new, "hard", 144.0, f"ours_v3_s{s}")) for s in seeds if sel(new, "hard", 144.0, f"ours_v3_s{s}")}
    so_t, so_h = seed_stats(sel(base, "test", 72.0, "seed_only")), seed_stats(sel(base, "hard", 72.0, "seed_only"))
    pr_t = seed_stats(sel(base, "test", 72.0, "prfi"))
    fb_t = [seed_stats(sel(base, "test", 72.0, f"ours_fb_s{s}")) for s in (0, 1, 2) if sel(base, "test", 72.0, f"ours_fb_s{s}")]
    ok = lambda c: "达标" if c else "未达标"
    if st:
        a = np.array(list(st.values()), float)
        L.append(f"  留出集 R=72 架数同精确 {'/'.join(f'{x:.1f}' for x in a[:, 0])} %（线 99.0）：{ok(a[:, 0].min() >= 99.0)}")
        L.append(f"  留出集 R=72 排不出 {'/'.join(str(int(x)) for x in a[:, 3])}（线 0）：{ok(a[:, 3].max() == 0)}")
        if fb_t:
            f90 = np.nanmean([x[2] for x in fb_t])
            L.append(f"  留出集 R=72 海拔差 90 分位 均值 {np.nanmean(a[:, 2]):.2f} m（旧方法+兜底 {f90:.2f} m）：{ok(np.nanmean(a[:, 2]) <= f90 + 0.3)}")
        if np.isfinite(so_t[0]):
            L.append(f"  对只用播种（留出集 R=72）：架数同精确 {np.mean(a[:, 0]):.1f} vs {so_t[0]:.1f} %；"
                     f"视距中位 {np.mean(a[:, 7]) / 1e4:.2f} vs {so_t[7] / 1e4:.2f} 万；耗时中位 {np.mean(a[:, 6]):.1f} vs {so_t[6]:.1f} s："
                     f"{ok(np.mean(a[:, 0]) > so_t[0] and np.mean(a[:, 7]) < so_t[7] and np.mean(a[:, 6]) <= so_t[6])}")
        if np.isfinite(pr_t[0]):
            L.append(f"  对 PRFI（留出集 R=72）：架数同精确 {np.mean(a[:, 0]):.1f} vs {pr_t[0]:.1f} %：{ok(np.mean(a[:, 0]) > pr_t[0])}")
    if hd72:
        a = np.array(list(hd72.values()), float)
        L.append(f"  难题组 R=72 排出 3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}（线 25/27）：{ok(a[:, 4].min() >= 25)}")
        if np.isfinite(so_h[6]):
            L.append(f"  难题组 R=72 对只用播种：3 架 {np.mean(a[:, 4]):.1f} vs {so_h[4]}；视距中位 {np.mean(a[:, 7]) / 1e4:.2f} vs {so_h[7] / 1e4:.2f} 万；"
                     f"耗时中位 {np.mean(a[:, 6]):.1f} vs {so_h[6]:.1f} s：{ok(np.mean(a[:, 6]) <= so_h[6] and np.mean(a[:, 7]) < so_h[7])}")
    if hd144:
        a = np.array(list(hd144.values()), float)
        L.append(f"  难题组 R=144 排出 3 架 {'/'.join(str(int(x)) for x in a[:, 4])} / {int(a[0, 5])}（线 全部）：{ok(a[:, 4].min() >= a[0, 5])}")
    return L


# ================================================================== 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="缓存和结果都重算")
    ap.add_argument("--tag", default="v3", help="模型名：v3（正式）或 v3_smoke（冒烟）")
    ap.add_argument("--groups", default="dev,test,hard,gentle,rugged,real_mid,real_rugged")
    ap.add_argument("--methods", default="ours_v3_s0,ours_v3_s1,ours_v3_s2,ours_v3_c2f32")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--cnt-conf", type=float, default=0.9)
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
    out = out_dir(args.tag)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in NAME or m in BASE64 or m in ("ours_c2f32", "c2f32")]
    if bad:
        raise SystemExit(f"不认识的方法 {bad}")
    seeds = sorted({method_seed(m) for m in methods if m.startswith("ours_v3_s") and m != "ours_v3_c2f32"})
    if args.summary_only:
        done = sorted({int(r["method"][len("ours_v3_s"):]) for r in load_dir(out / "rows")
                       if r["method"].startswith("ours_v3_s") and r["method"] != "ours_v3_c2f32"})
        summarize(out, done or seeds, t_all)
        return
    if "ours_v3_c2f32" in methods and "ours_v3_s0" not in methods:
        print("提示：ours_v3_c2f32 要用 ours_v3_s0 的 64 m 轨迹；这次没算 ours_v3_s0 的场景，会去读以前存的")
    mt = {m: (model_mt(args.tag, method_seed(m)) if method_seed(m) is not None else None) for m in methods}
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    todo = []
    for g, idx, Rs in F.scene_list(groups, args.quick):
        rf = out / "rows" / f"terrain_{idx:04d}.json"
        have = set()
        if not args.force:
            have = {r["method"] for r in read_json(rf) if r.get("mt") == mt.get(r["method"])}
        ms = [m for m in methods if m not in have and (m != "ours_v3_c2f32" or g == "dev")]
        if ms:
            todo.append((g, idx, Rs, ms))
    out.mkdir(parents=True, exist_ok=True)
    cnt = {g: sum(1 for x in todo if x[0] == g) for g in groups}
    print(f"模型 {args.tag}；要算的场景 {cnt}；方法 {methods}；{args.workers} 个进程", flush=True)
    phase_a(todo, args.tag, out / "cache", args.device, args.chunk, args.force)
    opt = dict(out=str(out), mt=mt, B=args.base_b, park=args.park, w=args.w, theta=args.theta, ref_r=args.ref_r,
               ref_iter=args.ref_iter, back=args.back, cap2=args.cap2, cap3=args.cap3, cnt_conf=args.cnt_conf)
    tasks = [(g, idx, Rs, ms, opt) for g, idx, Rs, ms in todo]
    print(f"B 段：{len(tasks)} 个场景要算", flush=True)
    t0 = pc()
    if tasks:
        ex = ProcessPoolExecutor(max_workers=args.workers)
        try:
            for j, (g, idx, nm, dt) in enumerate(ex.map(run_scene, tasks)):
                print(f"  {g} terrain_{idx:04d}：{nm} 个方法，{dt:.0f} s；{j + 1}/{len(tasks)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)
        except KeyboardInterrupt:
            for pr in list((getattr(ex, "_processes", None) or {}).values()):
                try:
                    pr.terminate()
                except Exception:
                    pass
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown()
    summarize(out, seeds or [0], t_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
