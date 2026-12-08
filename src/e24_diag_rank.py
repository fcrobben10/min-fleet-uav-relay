r"""E24：用 E22 同一套诊断看排序损失网络（e23，默认 v3rank）比 v3 好了多少，并和 v3 的 E22 结果并排出表。
新文件。读 data\、data\models\<tag>.pt、results\41_train_rank\（确认训完）、results\40_e22_diag\rows（v3 的 E22 结果，只读）；
只往 results\42_e24_diag_<tag>\ 里写（网络分数缓存也在这里，不碰 E20 / E21 / E22 的缓存）。不改任何旧文件。

做法和 E22 完全相同：同一个 v4 规划器（λ = 0，两级候选 + 精修），训练场景 0~99 和测试场景 300~399，
每个场景跑网络图和标签图（上限，角色图用这个网络的）两种价值图；统计第一级用基础预算 B 就排出的比例、同架数海拔差、
只算规划部分的耗时，以及每一步前 12 / 24 个候选的命中、整条任务每一步都命中的比例。
最后一张对照表把 v3（E22）、新网络、标签图三行并排；表下给出 B 计划停止线（第 3 步之后才正式用）作参照。

运行（PowerShell，整行粘贴；约 15 分钟：先用 GPU 给 200 个场景算网络分数，约 2 分钟，然后多进程规划）：
  cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e24_diag_rank.py --workers 10
  冒烟（用 e23 冒烟模型，训练、测试各 2 个场景，只看链路通不通）：加 --tag v3rank_smoke --quick
其他：--tag v3rank  --train "0-99"  --test "300-399"  --force  --summary-only；随时 Ctrl+C，再跑同一条命令接着算
输出：summary.txt（发回这个）、rows\、cache\
"""
import argparse
import time
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e9d_eval_jnet as D9
import e15_final_eval as F
import e20_eval_v3 as E20
import e21_v4 as E21
import e22_diag as E22
import e3_pruned_exact as E3
import relay_alt as RA
import relay_net as RN
import v3_common as V

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
LOGS = (RES / "41_train_rank", RES / "37_train_v3")
E22_ROWS = RES / "40_e22_diag" / "rows"
FL = dict(net=True, exp=True, full=True, guide=False, ref=True)      # 同 E22
pc = time.perf_counter


def out_dir(tag):
    return RES / f"42_e24_diag_{tag}"


def model_path(tag):
    return ROOT / "data" / "models" / f"{tag}.pt"


def model_mt(tag):
    p = model_path(tag)
    return round(p.stat().st_mtime, 1) if p.exists() else None


def finished(tag):
    for d in LOGS:
        f = d / f"{tag}_train_log.txt"
        if f.exists() and "选用第" in f.read_text(encoding="utf-8", errors="ignore"):
            return True
    return False


# ================================================================== A 段：网络分数（GPU，主进程）
def load_net(path, device):
    import torch
    from train_relay import RadioUNet
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    sd = torch.load(path, map_location=dev, weights_only=False)
    two = any(k.startswith("count.") for k in sd["model"])             # v3 带架数头；e23 的没有
    model = (V.build_model(sd["inputs"], sd["maps"], len(sd["reach"]), sd["n_cls"]) if two
             else RadioUNet(inputs=sd["inputs"], outputs=sd["maps"])).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()

    def run(X, chunk):
        with torch.no_grad():
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = pc()
            outs = []
            for i in range(0, len(X), chunk):
                xb = torch.from_numpy(np.ascontiguousarray(X[i:i + chunk])).to(dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    lo = model(xb)
                outs.append((lo[0] if two else lo).float().cpu().numpy())
            if dev.type == "cuda":
                torch.cuda.synchronize()
            return np.concatenate(outs), pc() - t0

    run(np.zeros((2, sd["inputs"], RN.NC, RN.NC), np.float32), 2)      # 预热，不计时
    return dict(run=run, ctx=int(sd["ctx"]), route=bool(sd["route"]), epoch=sd.get("epoch"), dev=str(dev),
                loss=sd.get("loss", "bce"))


def phase_a(ids, tag, cache_dir, device, chunk, force):
    mt = model_mt(tag)
    need = []
    for idx in ids:
        d = None if force else E20.read_npz(cache_dir / f"terrain_{idx:04d}.npz")
        if d is None or "v64" not in d or "mt" not in d or float(d["mt"]) != mt:
            need.append(idx)
    if not need:
        print("A 段：网络分数都在，跳过", flush=True)
        return
    net = load_net(model_path(tag), device)
    print(f"A 段：模型 {tag}.pt（第 {net['epoch']} 轮，损失 {net['loss']}，设备 {net['dev']}），{len(need)} 个场景要过网络", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = pc()
    for j, idx in enumerate(need):
        sc = RA.SceneV2(idx)                                             # 输入同训练（数据集里存的基站视域）
        T, nd = len(sc.win), sc.nodes
        t1 = pc()
        route = V.route_mask(sc) if net["route"] else None
        X = np.stack([V.v3_input(sc, k, net["ctx"], route) for k in range(T)])
        t_in = pc() - t1
        maps, t_net = net["run"](X, chunk)
        s = B9.block_scores(list(maps.reshape(-1, RN.NC, RN.NC)), nd, 64.0)
        arr = np.stack(s).reshape(T, maps.shape[1], len(nd)).astype(np.float32)
        E20.save_npz(cache_dir / f"terrain_{idx:04d}.npz",
                     dict(v64=np.ascontiguousarray(arr[:, :V.N_VAL].transpose(1, 0, 2)), cs64=arr[:, V.CH_COV],
                          rs64=arr[:, V.CH_REL], tf=np.float64(t_in + t_net), mt=np.float64(mt)))
        if (j + 1) % 20 == 0 or j + 1 == len(need):
            print(f"  A 段 {j + 1}/{len(need)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)


def scores(cache, R):
    v = cache["v64"]
    cs = cache["cs64"].astype(np.float64)
    return dict(V={nf: v[V.VCH[(int(R), nf)]].astype(np.float64) for nf in V.NFS}, cs=cs,
                rs=cache["rs64"].astype(np.float64), prob=1.0 / (1.0 + np.exp(-cs)))


# ================================================================== B 段：一个场景（同 E22.run_diag，只是缓存和输出换了地方）
def run_diag(task):
    g, idx, Rs, opt = task
    t0 = pc()
    out = Path(opt["out"])
    ctx = B9.Ctx(idx)
    cache = E20.read_npz(Path(opt["cache"]) / f"terrain_{idx:04d}.npz")
    if cache is None:
        raise RuntimeError(f"terrain_{idx:04d} 没有网络分数缓存")
    ref64 = D9.ref_e12(idx)
    T = len(ctx.W)
    labs = V.value_labels(idx, ctx.nodes[64], T, V.TAU, V.SIG3, keep_delta=True)
    rows, regs = [], None
    for R in Rs:
        enf, eopt = E21.ref_of(ref64[int(R)])
        sc = scores(cache, R)
        if regs is None:
            regs = F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], opt["B"], opt["theta"])
        lab = labs[int(R)]
        hit = {}
        if lab["src"] == "exact" and lab["delta"] is not None:
            h12, h24 = E22.step_hits(sc["V"][max(enf, 1)], lab["delta"])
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
    (out / "rows").mkdir(parents=True, exist_ok=True)
    E20.save_json(out / "rows" / f"terrain_{idx:04d}.json", rows)
    return g, idx, len(rows), pc() - t0


# ================================================================== 汇总
def summarize(out, tag, t_all):
    new = E20.load_dir(out / "rows")
    if not new:
        print("还没有结果")
        return
    old = E20.load_dir(E22_ROWS) if E22_ROWS.exists() else []
    keys = {(r["group"], r["scene"], r["R"]) for r in new}
    old = [r for r in old if (r["group"], r["scene"], r["R"]) in keys]
    for r in new + old:
        r["t_plan"] = F.f(r.get("t_plan"))
    nm_old, nm_new, nm_or = "v3 网络图", f"{tag} 网络图", "标签图"
    L = [f"E24 诊断：{tag} vs v3（E22），网络图 vs 标签图（上限）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；同一个 v4 规划器（λ = 0），种子 0；耗时只算规划部分（视距 + 覆盖 + 编队 DP + 精修），多进程下测",
         "网络逐步命中：每一步价值图前 12 / 24 个候选里有没有 delta <= 1 m 的位置；整条都命中：每一步前 24 都命中的场景比例",
         f"v3 那一行读 {E22_ROWS}（同一批场景）；标签图用的是 {tag} 的角色图" + ("" if old else "；没找到 E22 的结果，v3 那一行空着")]
    big = {}
    for g in ("train", "test"):
        G = [r for r in new if r["group"] == g]
        if not G:
            continue
        O = [r for r in old if r["group"] == g]
        L += ["", f"【{E22.GNAME[g]}】（{len({r['scene'] for r in G})} 个场景）"]
        for R in F.REACH:
            L.append(f"  R = {R:g} m")
            sets = ((nm_old, [r for r in O if r["R"] == R and r["method"] == "net"]),
                    (nm_new, [r for r in G if r["R"] == R and r["method"] == "net"]),
                    (nm_or, [r for r in G if r["R"] == R and r["method"] == "oracle"]))
            for name, X in sets:
                if X:
                    L.append(E22.line(name, E22.stats(X)))
            for name, X in sets[:2]:
                if X:
                    s = E22.stats(X)
                    L.append(f"   {name} 逐步命中：前 12 {s['h12']:.1f}%，前 24 {s['h24']:.1f}%；整条任务每一步前 24 都命中 {s['hall']:.0f}%")
        big[(g, nm_old)] = E22.stats([r for r in O if r["method"] == "net"]) if O else None
        big[(g, nm_new)] = E22.stats([r for r in G if r["method"] == "net"])
        big[(g, nm_or)] = E22.stats([r for r in G if r["method"] == "oracle"])
    L += ["", "【对照】两个 R 合并",
          "                            架数同精确   第一级B就排出  加到4~8倍  进全点阵级  海拔差90分位  规划耗时  每步前24命中  整条都命中"]
    for g in ("train", "test"):
        for name in (nm_old, nm_new, nm_or):
            s = big.get((g, name))
            if not s or not s["n"]:
                continue
            hh = f"{s['h24']:6.1f}%      {s['hall']:5.0f}%" if name != nm_or else "     —            —"
            L.append(f"  {E22.GNAME[g][:4]} {name:14s}  {s['same']:3d}/{s['n2']:<3d}     {s['base']:5.0f}%     {s['big']:5.0f}%    "
                     f"{s['full']:5.0f}%     {s['g90']:6.1f} m   {s['tp']:5.2f} s   {hh}")
    s = big.get(("test", nm_new))
    if s and s["n"]:
        ok = lambda c: "到了" if c else "没到"
        L += ["", f"【B 计划停止线，第 3 步之后才正式判；这里只作参照】测试场景 {tag}：第一级 B 就排出 {s['base']:.0f}%（线 80%）"
                  f"{ok(s['base'] >= 80)}；海拔差 90 分位 {s['g90']:.1f} m（线 1.5 m）{ok(s['g90'] <= 1.5)}"]
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）"]
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3rank")
    ap.add_argument("--train", default="0-99")
    ap.add_argument("--test", default="300-399")
    ap.add_argument("--quick", action="store_true", help="训练、测试各 2 个场景，只看链路通不通")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    t_all = pc()
    out = out_dir(args.tag)
    out.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        summarize(out, args.tag, t_all)
        return
    tr, te = E22.parse_ranges(args.train), E22.parse_ranges(args.test)
    if any(270 <= i <= 3999 for i in tr):
        raise SystemExit("--train 里混进了测试场景")
    if not model_path(args.tag).exists():
        raise SystemExit(f"没有找到模型 {model_path(args.tag)}")
    if not finished(args.tag):
        raise SystemExit(f"{args.tag}_train_log.txt 里还没有\"选用第 N 轮的模型\"，训练可能没跑完；等它跑完再来")
    mt0 = model_mt(args.tag)
    sc = E22.scene_list("train", tr) + E22.scene_list("test", te)
    if args.quick:
        sc = [x for x in sc if x[0] == "train"][:2] + [x for x in sc if x[0] == "test"][:2]
    todo = [(g, i, Rs) for g, i, Rs in sc
            if args.force or not E20.read_json(out / "rows" / f"terrain_{i:04d}.json")
            or any(r.get("mt") != mt0 for r in E20.read_json(out / "rows" / f"terrain_{i:04d}.json"))]
    print(f"模型 {args.tag}；场景：训练 {sum(1 for x in sc if x[0] == 'train')}、测试 {sum(1 for x in sc if x[0] == 'test')}；"
          f"要算 {len(todo)}；{args.workers} 个进程", flush=True)
    phase_a(sorted({i for _, i, _ in todo}), args.tag, out / "cache", args.device, args.chunk, args.force)
    opt = dict(mt0=mt0, B=12, park=12, w=1, theta=0.45, fb_r=2, ref_r=2, ref_iter=3, back=3, cap2=1200, cap3=200,
               out=str(out), cache=str(out / "cache"))
    E21.run_pool(run_diag, [(g, i, Rs, opt) for g, i, Rs in todo], args.workers, "诊断")
    summarize(out, args.tag, t_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
