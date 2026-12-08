"""造第二版训练数据：先架数最少，再平均海拔最低（问题定义见 relay_alt.py）。

由 relay_dataset.py 改来，旧文件和旧数据集 data\\relay_ds 都不动。改了什么：
  1. 标签改为字典序：架数最少；架数相同时平均海拔最低。中继链取"最少跳数里海拔之和最小"的那条。
  2. 覆盖位软标签：架数最优的节点在 0.5~1 之间，按平均海拔比最优高多少递减（20 m 约 0.68）；
     多一架的节点在 0.2~0.4 之间；以此类推。另存每个节点的架数和平均海拔，评估时可按任意容差判定。
  3. 存最优方案和沿路伴随方案的具体节点（评估时做高度调整、算海拔要用）。
  4. 存指挥所视域图（网络可选的第 4 个输入通道）。
场景用现有的 data\\scenes（不重新生成地形和道路）。

运行（在 D:\\papermeeting2 下）：
    python src\\relay_dataset_v2.py --scenes 0-299        # 可中断，已完成的场景自动跳过
输出 data\\relay_ds_v2\\terrain_XXXX.npz，汇总写到 results\\09_relay_dataset_v2\\summary.txt
"""
import argparse
import time
from pathlib import Path

import numpy as np

import relay as RY
import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "09_relay_dataset_v2"
W_SEL = 8                       # 每个方案最多存 8 个节点（实际最多 3~4 个）


def pad(lst):
    a = np.full(W_SEL, -1, np.int32)
    a[:len(lst)] = lst[:W_SEL]
    return a


def do_scene(idx):
    S = RY.build(idx)
    cost, pred = RA.chain_alt(S)
    C = RA.C
    nw = int(round(C["window"] / C["sample"]))
    steps = list(range(0, max(1, len(S["rpts"]) - nw + 1), int(round(C["step"] / C["sample"]))))
    rec = {k: [] for k in ("win", "n_opt", "m_opt", "n_esc", "cover_lab", "relay_lab", "cover_n", "cover_m",
                           "opt_sel", "opt_ncov", "esc_sel", "esc_ncov")}
    st = dict(n_tie=[], n_near=[], spread=[], esc_dm=[])
    alt = S["nodes"][:, 2]
    for k0 in steps:
        cols = np.arange(k0, min(k0 + nw, len(S["rpts"])))
        L = RA.step_labels_alt(S, cols, cost, pred)
        ne, ec, er = RA.escort_alt(S, cols, cost, pred)
        rec["win"].append((cols[0], cols[-1] + 1))
        rec["n_opt"].append(L["n_opt"]); rec["m_opt"].append(L["m_opt"]); rec["n_esc"].append(ne)
        rec["cover_lab"].append(L["cover_lab"].astype(np.float16)); rec["relay_lab"].append(L["relay_lab"])
        rec["cover_n"].append(L["cover_n"]); rec["cover_m"].append(L["cover_m"].astype(np.float16))
        rec["opt_sel"].append(pad(L["opt_cov"] + L["opt_rel"])); rec["opt_ncov"].append(len(L["opt_cov"]))
        rec["esc_sel"].append(pad(ec + er)); rec["esc_ncov"].append(len(ec))
        if L["n_opt"] >= 1:
            st["n_tie"].append(L["n_tie"]); st["n_near"].append(L["n_near"]); st["spread"].append(L["spread"])
            if ne == L["n_opt"]:
                st["esc_dm"].append(float(np.mean(alt[ec + er])) - L["m_opt"])
    z = S["z"][SG.NB:SG.NB + SG.NC + 1, SG.NB:SG.NB + SG.NC + 1].astype(np.float32)
    np.savez_compressed(
        RA.DS2 / f"terrain_{idx:04d}.npz", dem_core=z, nodes=S["nodes"].astype(np.float32),
        base=S["base"].astype(np.float32), rpts=S["rpts"].astype(np.float32),
        win=np.array(rec["win"], np.int32), n_opt=np.array(rec["n_opt"], np.int16),
        m_opt=np.array(rec["m_opt"], np.float32), n_esc=np.array(rec["n_esc"], np.int16),
        cover_lab=np.stack(rec["cover_lab"]), relay_lab=np.stack(rec["relay_lab"]),
        cover_n=np.stack(rec["cover_n"]), cover_m=np.stack(rec["cover_m"]),
        opt_sel=np.stack(rec["opt_sel"]), opt_ncov=np.array(rec["opt_ncov"], np.int8),
        esc_sel=np.stack(rec["esc_sel"]), esc_ncov=np.array(rec["esc_ncov"], np.int8),
        base_vis=RA.base_vis_map(S["z"], S["base"]).astype(np.uint8), route_kind=S["rkind"])
    return dict(steps=len(steps), kind=S["rkind"], n_opt=rec["n_opt"], **st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="0-299")
    args = ap.parse_args()
    a, b = (args.scenes.split("-") + [None])[:2]
    ids = range(int(a), int(b) + 1) if b else [int(a)]
    RA.DS2.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    t_all, done = time.time(), 0
    for i in ids:
        if not (ROOT / "data" / "scenes" / f"terrain_{i:04d}" / "meta.json").exists():
            print(f"terrain_{i:04d} 场景不存在，跳过"); continue
        if (RA.DS2 / f"terrain_{i:04d}.npz").exists():
            continue
        t0 = time.time()
        st = do_scene(i); done += 1
        print(f"terrain_{i:04d}: {st['kind']:6s} 步数 {st['steps']:3d}  N_opt {dict(zip(*np.unique(st['n_opt'], return_counts=True)))}  "
              f"架数最优的位置平均 {np.mean(st['n_tie']) if st['n_tie'] else 0:.0f} 个，其中海拔 10 m 内的 "
              f"{np.mean(st['n_near']) if st['n_near'] else 0:.1f} 个  用时 {time.time()-t0:.1f} s", flush=True)
    # 汇总（读全部已有文件）
    no, ne, mo, tie, near, spread, esc_dm, kinds = [], [], [], [], [], [], [], []
    files = sorted(RA.DS2.glob("terrain_*.npz"))
    for f in files:
        d = np.load(f)
        n_opt, n_esc = d["n_opt"], d["n_esc"]
        no += n_opt.tolist(); ne += n_esc.tolist(); kinds.append(str(d["route_kind"]))
        for k in range(len(n_opt)):
            if n_opt[k] < 1:
                continue
            cn, cm = d["cover_n"][k], d["cover_m"][k].astype(np.float64)
            t = cn == n_opt[k]
            tie.append(int(t.sum())); near.append(int((t & (cm - d["m_opt"][k] <= RA.NEAR_OPT)).sum()))
            spread.append(float(cm[t].max() - d["m_opt"][k]))
            mo.append(float(d["m_opt"][k]))
            if n_esc[k] == n_opt[k]:
                sel = [int(i) for i in d["esc_sel"][k] if i >= 0]
                esc_dm.append(float(d["nodes"][sel, 2].mean()) - float(d["m_opt"][k]))
    no, ne = np.array(no), np.array(ne)
    m = (no >= 0) & (ne >= 0)
    lines = [f"relay 数据集 v2（先架数最少、再平均海拔最低）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
             f"场景 {len(files)} 个，样本 {len(no)} 个，本次新增 {done} 个场景，用时 {time.time()-t_all:.0f} s",
             f"路线：主路 {kinds.count('main')}，走支路 {kinds.count('branch')}",
             f"N_opt 分布 {dict(zip(*[x.tolist() for x in np.unique(no, return_counts=True)]))}（应与 v1 数据集完全相同）",
             f"沿路伴随 N 分布 {dict(zip(*[x.tolist() for x in np.unique(ne, return_counts=True)]))}；比最优多用平均 {np.mean(ne[m]-no[m]):.2f} 架，"
             f"多用 ≥1 架的样本 {np.mean(ne[m]-no[m] >= 1)*100:.0f}%",
             f"架数最优的位置每步平均 {np.mean(tie):.1f} 个；其中平均海拔比最优高不超过 {RA.NEAR_OPT:.0f} m 的 {np.mean(near):.1f} 个"
             f"（标签从\"一大片并列\"收缩到这么多）",
             f"架数最优的位置之间，平均海拔最多相差 {np.mean(spread):.0f} m（每步取最高减最低，再平均）",
             f"最优方案平均海拔 {np.mean(mo):.0f} m；沿路伴随架数与最优相同时，平均海拔比最优高 {np.mean(esc_dm):.1f} m",
             "划分沿用：场景 0~239 训练，240~269 验证，270~299 测试"]
    (OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
