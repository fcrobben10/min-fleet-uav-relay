r"""E11a：换地形统计的零样本测试集 —— "零门槛迁移"的分布外证据之一（另一条是真实 DEM，E11b）。纯 CPU。
新文件。只新建 data\scenes\terrain_2000...、data\relay_ds_v2\terrain_2000...、data\joint_ds\terrain_2000...（精确参照，同 E12），
结果写 results\31_e11a_ood_pool\；不动任何已有文件，已经存在的自动跳过，可中断续跑。

训练用的地形（config.yaml）：起伏 100~180 m、谱指数 beta 3.8、最短波长 180 m。这里改生成器参数造两组训练从没见过的地形：
  gentle   更平缓：起伏 50~100 m，其余不变                         编号 2000~2059
  rugged   更崎岖：起伏 180~250 m、beta 3.6、最短波长 120 m（小起伏更多）  编号 2100~2159
  （起伏再大，15% 纵坡内常常找不到路，见 P1；生成不出路的场景自动跳过。）
网络输入里的地形通道按 200 m 归一化，训练时最大约 0.9；rugged 会到 1.25，正好考输入分布外推。
每个场景：生成地形和道路 → 建数据集（同 make_pool）→ 精确联合规划出最少架数和轨迹感知标签（同 E12，作参照，不用于训练）。

运行（PowerShell，整行粘贴）：
    cd D:\papermeeting2; python src\make_ood_pool.py --kind gentle; python src\make_ood_pool.py --kind rugged
两组各 60 个场景，6 个进程，合计约 15~30 分钟。回传 results\31_e11a_ood_pool\summary_gentle.txt 和 summary_rugged.txt。
其他：--n 60；--workers 6
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "31_e11a_ood_pool"
KINDS = {
    "gentle": dict(relief=[50.0, 100.0], beta=3.8, wl_min=180.0, wl_max=1600.0, start=2000, name="更平缓"),
    "rugged": dict(relief=[180.0, 250.0], beta=3.6, wl_min=120.0, wl_max=1600.0, start=2100, name="更崎岖"),
}
REACH = (72.0, 144.0)


def one(task):
    idx, kind = task
    p = KINDS[kind]
    for key in ("relief", "beta", "wl_min", "wl_max"):
        SG.T[key] = p[key]
    t0 = time.time()
    d = ROOT / "data" / "scenes" / f"terrain_{idx:04d}"
    if not (d / "meta.json").exists():
        try:
            res = SG.make_scene(idx, 0, with_cov=False)
        except RuntimeError as e:
            return dict(scene=idx, ok=False, msg=f"跳过（{e}）", t=time.time() - t0)
        res["info"]["ood_kind"] = kind
        SG.save_scene(res, d)
    if not (RA.DS2 / f"terrain_{idx:04d}.npz").exists():
        import relay_dataset_v2 as DS
        RA.DS2.mkdir(parents=True, exist_ok=True)
        DS.do_scene(idx)
    import e12_joint_labels as L12
    r = L12.run_scene((idx, list(REACH)))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return dict(scene=idx, ok=True, msg="", t=time.time() - t0, relief=float(meta.get("relief", np.nan)),
                road_kind=meta.get("road_kind", ""), steps=int(r["T"]), nf={float(k): int(v) for k, v in r["nf"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=sorted(KINDS))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    p = KINDS[args.kind]
    ids = list(range(p["start"], p["start"] + args.n))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{p['name']}（{args.kind}）：场景 {ids[0]}~{ids[-1]}，共 {len(ids)} 个；起伏 {p['relief']} m、beta {p['beta']}、最短波长 {p['wl_min']} m；"
          f"{args.workers} 个进程", flush=True)
    t_all = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, r in enumerate(ex.map(one, [(i, args.kind) for i in ids])):
            rows.append(r)
            if r["ok"]:
                print(f"  terrain_{r['scene']:04d}：起伏 {r['relief']:.0f} m，{r['steps']} 步，"
                      + "，".join(f"R={R:g} 最少 {r['nf'][R]} 架" for R in REACH)
                      + f"；{r['t']:.0f} s；{j + 1}/{len(ids)}，已用 {(time.time() - t_all) / 60:.1f} 分钟", flush=True)
            else:
                print(f"  terrain_{r['scene']:04d}：{r['msg']}；{j + 1}/{len(ids)}", flush=True)
    ok = [r for r in rows if r["ok"]]
    man = ROOT / "data" / "ood_pools.json"
    allm = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
    allm[args.kind] = dict(params={k: p[k] for k in ("relief", "beta", "wl_min", "wl_max")}, scenes=[r["scene"] for r in ok])
    man.write_text(json.dumps(allm, ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"E11a 换地形统计的零样本测试集：{p['name']}（{args.kind}）  {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"生成参数：起伏 {p['relief']} m、beta {p['beta']}、最短波长 {p['wl_min']} m、最长波长 {p['wl_max']} m（训练：起伏 100~180 m、beta 3.8、最短波长 180 m）",
         f"场景 {len(ids)} 个，生成成功 {len(ok)} 个（道路生成不出而跳过 {len(rows) - len(ok)} 个）；"
         f"起伏 中位 {np.median([r['relief'] for r in ok]):.0f} m；步数 中位 {np.median([r['steps'] for r in ok]):.0f}；"
         f"Y 字路 {sum(r['road_kind'] == 'Y' for r in ok)} 个" if ok else "没有生成成功的场景"]
    for R in REACH:
        nf = [r["nf"][R] for r in ok]
        L.append(f"R = {R:g} m：精确最少架数 1 架 {nf.count(1)} 个、2 架 {nf.count(2)} 个、>= 3 架 {nf.count(3)} 个")
    L += [f"清单写在 {man}（评估脚本按它找场景）", f"总用时 {(time.time() - t_all) / 60:.1f} 分钟"]
    (OUT / f"summary_{args.kind}.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
