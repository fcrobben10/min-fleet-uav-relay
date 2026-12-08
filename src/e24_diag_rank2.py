r"""E24 第 2 版：同一套诊断（同 E22 / E24），能评带覆盖输入通道的网络（e23_train_rank3，默认 v3rank3），并和几个参照网络并排出表。
新文件。e24 第 1 版不动；每个场景的诊断（run_diag）、取分（scores）直接用第 1 版的，只改了两处：
  ① A 段：模型带覆盖通道时，按 e26_cov_channels.cov_channels 把 data\cov_ds 的两张图铺成输入（和训练完全同一个函数）；
  ② 汇总：--ref 里的每个网络各占一行（v3 读 results\40_e22_diag，其余读 results\42_e24_diag_<tag>），同一批场景对照。
读 data\、data\cov_ds、data\models\<tag>.pt、results\41_train_rank\；只往 results\42_e24_diag_<tag>\ 里写。

运行（PowerShell，整行粘贴；约 5 分钟）：
  cd D:\papermeeting2; $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1; python src\e24_diag_rank2.py --workers 10
  冒烟（用 e23 第 3 版的冒烟模型，训练、测试各 2 个场景）：加 --tag v3rank3_smoke --quick --workers 4
其他：--tag v3rank3  --ref "v3,v3rank2"  --train "0-99"  --test "300-399"  --force  --summary-only
输出：summary.txt（发回这个）、rows\、cache\
"""
import argparse
import time
from pathlib import Path

import numpy as np

import e9b_learned_joint as B9
import e15_final_eval as F
import e20_eval_v3 as E20
import e21_v4 as E21
import e22_diag as E22
import e24_diag_rank as E24
import e26_cov_channels as CC
import e3_pruned_exact as E3
import relay_alt as RA
import relay_net as RN
import v3_common as V

RES = E24.RES
pc = time.perf_counter


def load_net(path, device):
    import torch
    from train_relay import RadioUNet
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    sd = torch.load(path, map_location=dev, weights_only=False)
    two = any(k.startswith("count.") for k in sd["model"])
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

    run(np.zeros((2, sd["inputs"], RN.NC, RN.NC), np.float32), 2)
    cov = sd.get("cov", "none")
    if cov != "none" and int(sd.get("cov_ver", -1)) != CC.VERSION:
        raise SystemExit(f"{Path(path).name} 训练时用的覆盖通道版本 {sd.get('cov_ver')}，现在是 {CC.VERSION}；要用同一版")
    return dict(run=run, ctx=int(sd["ctx"]), route=bool(sd["route"]), epoch=sd.get("epoch"), dev=str(dev),
                loss=sd.get("loss", "bce"), cov=cov, inputs=int(sd["inputs"]))


def phase_a(ids, tag, cache_dir, device, chunk, force):
    mt = E24.model_mt(tag)
    need = []
    for idx in ids:
        d = None if force else E20.read_npz(cache_dir / f"terrain_{idx:04d}.npz")
        if d is None or "v64" not in d or "mt" not in d or float(d["mt"]) != mt:
            need.append(idx)
    if not need:
        print("A 段：网络分数都在，跳过", flush=True)
        return
    net = load_net(E24.model_path(tag), device)
    print(f"A 段：模型 {tag}.pt（第 {net['epoch']} 轮，损失 {net['loss']}，输入 {net['inputs']} 通道，覆盖通道 {net['cov']}，"
          f"设备 {net['dev']}），{len(need)} 个场景要过网络", flush=True)
    miss = [i for i in need if net["cov"] != "none" and CC.load_cov(i) is None]
    if miss:
        raise SystemExit(f"{len(miss)} 个场景没有覆盖通道文件（例如 {miss[:5]}）；先跑 python src\\e26_cov_channels.py")
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = pc()
    for j, idx in enumerate(need):
        sc = RA.SceneV2(idx)
        T, nd = len(sc.win), sc.nodes
        cv = CC.load_cov(idx) if net["cov"] != "none" else None
        t1 = pc()
        route = V.route_mask(sc) if net["route"] else None
        X = []
        for k in range(T):
            x = V.v3_input(sc, k, net["ctx"], route)
            if cv is not None:
                x = np.concatenate([x, CC.cov_channels(sc, k, net["ctx"], net["cov"], cv)])
            X.append(x)
        X = np.stack(X)
        if X.shape[1] != net["inputs"]:
            raise SystemExit(f"输入拼出来 {X.shape[1]} 个通道，模型要 {net['inputs']} 个")
        t_in = pc() - t1
        maps, t_net = net["run"](X, chunk)
        s = B9.block_scores(list(maps.reshape(-1, RN.NC, RN.NC)), nd, 64.0)
        arr = np.stack(s).reshape(T, maps.shape[1], len(nd)).astype(np.float32)
        E20.save_npz(cache_dir / f"terrain_{idx:04d}.npz",
                     dict(v64=np.ascontiguousarray(arr[:, :V.N_VAL].transpose(1, 0, 2)), cs64=arr[:, V.CH_COV],
                          rs64=arr[:, V.CH_REL], tf=np.float64(t_in + t_net), mt=np.float64(mt)))
        if (j + 1) % 20 == 0 or j + 1 == len(need):
            print(f"  A 段 {j + 1}/{len(need)}，已用 {(pc() - t0) / 60:.1f} 分钟", flush=True)


def ref_rows(tag):
    d = E24.E22_ROWS if tag == "v3" else E24.out_dir(tag) / "rows"
    return [r for r in E20.load_dir(d) if r["method"] == "net"] if d.exists() else []


def summarize(out, tag, refs, t_all):
    new = E20.load_dir(out / "rows")
    if not new:
        print("还没有结果")
        return
    keys = {(r["group"], r["scene"], r["R"]) for r in new}
    sets = []
    for rt in refs:
        rr = [r for r in ref_rows(rt) if (r["group"], r["scene"], r["R"]) in keys]
        sets.append((f"{rt} 网络图", rr))
    sets += [(f"{tag} 网络图", [r for r in new if r["method"] == "net"]),
             ("标签图", [r for r in new if r["method"] == "oracle"])]
    for _, X in sets:
        for r in X:
            r["t_plan"] = F.f(r.get("t_plan"))
    L = [f"E24 第 2 版诊断：{tag} 和 {'、'.join(refs)} 对照，网络图 vs 标签图（上限）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"CPU {E3.cpu_name()}；同一个 v4 规划器（λ = 0），种子 0；耗时只算规划部分（视距 + 覆盖 + 编队 DP + 精修），多进程下测",
         "网络逐步命中：每一步价值图前 12 / 24 个候选里有没有 delta <= 1 m 的位置；整条都命中：每一步前 24 都命中的场景比例",
         f"参照网络只取和 {tag} 同一批场景；标签图用的是 {tag} 的角色图"]
    big = {}
    for g in ("train", "test"):
        if not any(r["group"] == g for r in new):
            continue
        L += ["", f"【{E22.GNAME[g]}】（{len({r['scene'] for r in new if r['group'] == g})} 个场景）"]
        for R in F.REACH:
            L.append(f"  R = {R:g} m")
            for name, X in sets:
                Y = [r for r in X if r["group"] == g and r["R"] == R]
                if Y:
                    L.append(E22.line(name, E22.stats(Y)))
            for name, X in sets[:-1]:
                Y = [r for r in X if r["group"] == g and r["R"] == R]
                if Y:
                    s = E22.stats(Y)
                    L.append(f"   {name} 逐步命中：前 12 {s['h12']:.1f}%，前 24 {s['h24']:.1f}%；整条任务每一步前 24 都命中 {s['hall']:.0f}%")
        for name, X in sets:
            Y = [r for r in X if r["group"] == g]
            big[(g, name)] = E22.stats(Y) if Y else None
    L += ["", "【对照】两个 R 合并",
          "                              架数同精确   第一级B就排出  加到4~8倍  进全点阵级  海拔差90分位  规划耗时  每步前24命中  整条都命中"]
    for g in ("train", "test"):
        for name, _ in sets:
            s = big.get((g, name))
            if not s or not s["n"]:
                continue
            hh = f"{s['h24']:6.1f}%      {s['hall']:5.0f}%" if name != "标签图" else "     —            —"
            L.append(f"  {E22.GNAME[g][:4]} {name:16s}  {s['same']:3d}/{s['n2']:<3d}     {s['base']:5.0f}%     {s['big']:5.0f}%    "
                     f"{s['full']:5.0f}%     {s['g90']:6.1f} m   {s['tp']:5.2f} s   {hh}")
    s = big.get(("test", f"{tag} 网络图"))
    if s and s["n"]:
        ok = lambda c: "到了" if c else "没到"
        both = s["base"] >= 80 and s["g90"] <= 1.5
        L += ["", f"【B 计划停止线，第 3 步之后正式判】测试场景 {tag}：第一级 B 就排出 {s['base']:.0f}%（线 80%）{ok(s['base'] >= 80)}；"
                  f"海拔差 90 分位 {s['g90']:.1f} m（线 1.5 m）{ok(s['g90'] <= 1.5)}。"
                  + ("两条都到了，B 继续：挑配方训三个种子，规划器接上 GPU 引擎。" if both else
                     "没有都到。按约定 B 停在这里，论文按 A 定位（学习引导的搜索）写；这个判断等我们看完再定。")]
    L += ["", f"总用时 {(pc() - t_all) / 60:.1f} 分钟（本次运行）"]
    (out / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n结果在 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3rank3")
    ap.add_argument("--ref", default="v3,v3rank2", help="并排对照的网络，逗号分隔（v3 读 E22 的结果）")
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
    out = E24.out_dir(args.tag)
    out.mkdir(parents=True, exist_ok=True)
    refs = [x.strip() for x in args.ref.split(",") if x.strip() and x.strip() != args.tag]
    if args.summary_only:
        summarize(out, args.tag, refs, t_all)
        return
    tr, te = E22.parse_ranges(args.train), E22.parse_ranges(args.test)
    if any(270 <= i <= 3999 for i in tr):
        raise SystemExit("--train 里混进了测试场景")
    if not E24.model_path(args.tag).exists():
        raise SystemExit(f"没有找到模型 {E24.model_path(args.tag)}")
    if not E24.finished(args.tag):
        raise SystemExit(f"{args.tag}_train_log.txt 里还没有\"选用第 N 轮的模型\"，训练可能没跑完；等它跑完再来")
    mt0 = E24.model_mt(args.tag)
    sc = E22.scene_list("train", tr) + E22.scene_list("test", te)
    if args.quick:
        sc = [x for x in sc if x[0] == "train"][:2] + [x for x in sc if x[0] == "test"][:2]
    todo = [(g, i, Rs) for g, i, Rs in sc
            if args.force or not E20.read_json(out / "rows" / f"terrain_{i:04d}.json")
            or any(r.get("mt") != mt0 for r in E20.read_json(out / "rows" / f"terrain_{i:04d}.json"))]
    print(f"模型 {args.tag}；对照 {refs}；场景：训练 {sum(1 for x in sc if x[0] == 'train')}、测试 {sum(1 for x in sc if x[0] == 'test')}；"
          f"要算 {len(todo)}；{args.workers} 个进程", flush=True)
    phase_a(sorted({i for _, i, _ in todo}), args.tag, out / "cache", args.device, args.chunk, args.force)
    opt = dict(mt0=mt0, B=12, park=12, w=1, theta=0.45, fb_r=2, ref_r=2, ref_iter=3, back=3, cap2=1200, cap3=200,
               out=str(out), cache=str(out / "cache"))
    E21.run_pool(E24.run_diag, [(g, i, Rs, opt) for g, i, Rs in todo], args.workers, "诊断")
    summarize(out, args.tag, refs, t_all)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断。算完的场景都已存好，再跑同一条命令就接着算", flush=True)
        raise SystemExit(130)
