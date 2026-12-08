r"""造一批全新的场景（默认 300~499），给 E10（要 3 架以上的场景）和"训练没见过的额外测试集"用。
新文件。只新建 data\scenes\terrain_0300...、data\relay_ds_v2\terrain_0300...，不画预览图、不动任何已有文件；
已经存在的场景或数据集文件自动跳过，可中断续跑。生成规则与原来的 300 个场景完全相同（scene_gen.make_scene，种子 0）。

运行（PowerShell，整行粘贴）：
    cd D:\papermeeting2; python src\make_pool.py --scenes 300-499
接着给这批场景算轨迹感知标签（同时得到每个场景的最少架数）：
    cd D:\papermeeting2; python src\e12_joint_labels.py --scenes 300-499
两条合计约 25~40 分钟（6 个进程，纯 CPU）。
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import relay_alt as RA
import scene_gen as SG

ROOT = Path(__file__).resolve().parent.parent


def one(idx):
    t0 = time.time()
    d = ROOT / "data" / "scenes" / f"terrain_{idx:04d}"
    if not (d / "meta.json").exists():
        try:
            res = SG.make_scene(idx, 0, with_cov=False)
        except RuntimeError as e:
            return idx, f"跳过（{e}）", time.time() - t0
        SG.save_scene(res, d)
    if not (RA.DS2 / f"terrain_{idx:04d}.npz").exists():
        import relay_dataset_v2 as DS
        RA.DS2.mkdir(parents=True, exist_ok=True)
        st = DS.do_scene(idx)
        return idx, f"{st['kind']}，{st['steps']} 步", time.time() - t0
    return idx, "已存在", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="300-499")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    a, b = (args.scenes.split("-") + [None])[:2]
    ids = list(range(int(a), int(b) + 1)) if b else [int(a)]
    t0 = time.time()
    print(f"场景 {ids[0]}~{ids[-1]}，共 {len(ids)} 个；{args.workers} 个进程", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for j, (idx, msg, t) in enumerate(ex.map(one, ids)):
            print(f"  terrain_{idx:04d}：{msg}，{t:.0f} s；{j + 1}/{len(ids)}，已用 {(time.time() - t0) / 60:.1f} 分钟", flush=True)
    print(f"完成，总用时 {(time.time() - t0) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
