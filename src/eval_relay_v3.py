"""评估第二版：先比架数，再比平均海拔；最后做高度调整（问题定义见 relay_alt.py）。

新文件。用 train_relay_v2.py 训出的 data\\models\\relay_alt_base.pt、relay_alt_vis.pt（缺哪个就跳过哪个）。
比较的方法（解码器全部相同：先架数最少、再海拔之和最小；候选数从 6 起找不到就翻倍到 48）：
  最优        全图穷举（数据集里存的标签方案）
  网络-base   网络（3 个输入通道）给分数
  网络-vis    网络（加指挥所视域，4 个输入通道）给分数
  制高点      分数 = 节点海拔，高的优先（代表"只追覆盖"）
  低处        分数 = 负海拔，低的优先（代表"只追隐蔽"）
  随机        随机分数
  沿路伴随    窗口道路正上方布设 + 海拔最低的最短中继链（不经过解码器）
另外对网络和三种简单分数报一次"固定候选数 24"的结果，看简单分数配大候选数能不能追上网络。

运行（在 D:\\papermeeting2 下）：
    python src\\eval_relay_v3.py --quick     # 只评 2 个测试场景，约 1 分钟
    python src\\eval_relay_v3.py             # 正式，30 个测试场景，约 5~10 分钟
输出 results\\11_relay_eval_v3\\：summary.txt、samples_v3.csv、eval_v3.png
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

import relay_alt as RA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "11_relay_eval_v3"
TC = RA.CFG["relay_train"]
LABEL = {"opt": "最优", "net_base": "网络-base", "net_vis": "网络-vis", "high": "制高点", "low": "低处",
         "random": "随机", "esc": "沿路伴随"}


def make_predictor(variant, dev_name=None):
    """返回 predict(x) -> (logits[2,NC,NC], 前向秒)、模型轮次；模型不存在返回 None。"""
    path = ROOT / "data" / "models" / f"relay_alt_{variant}.pt"
    if not path.exists():
        return None
    import torch
    from train_relay import RadioUNet
    dev = torch.device(dev_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    sd = torch.load(path, map_location=dev, weights_only=False)
    model = RadioUNet(inputs=sd["inputs"]).to(dev)
    model.load_state_dict(sd["model"]); model.eval()

    @torch.no_grad()
    def predict(x):
        xt = torch.from_numpy(x[None]).to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lo = model(xt).float()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return lo[0].cpu().numpy(), time.time() - t0

    return dict(predict=predict, epoch=sd["epoch"], vis=sd["inputs"] == 4, dev=str(dev))


def record(r, name, sc, k, z, n, sel, nc, t=None, ku=None):
    """记一个方法的结果：架数、选位置后的平均海拔、高度调整后的平均离地高度和平均海拔。"""
    r[f"{name}_n"] = n
    if n >= 1 and sel:
        agl, absz = RA.adjust_altitude(sc, k, z, sel, nc)
        r[f"{name}_alt"] = float(sc.nodes[sel, 2].mean())
        r[f"{name}_agl_adj"] = float(agl.mean())
        r[f"{name}_alt_adj"] = float(absz.mean())
    if t is not None:
        r[f"{name}_t_ms"] = t * 1000
    if ku is not None:
        r[f"{name}_k"] = ku


def run(scenes, preds):
    rows = []
    for sc in scenes:
        z = np.load(ROOT / "data" / "scenes" / f"terrain_{sc.idx:04d}" / "dem.npy").astype(np.float64)
        h = sc.nodes[:, 2].astype(np.float64)
        for k in range(len(sc)):
            no = int(sc.n_opt[k])
            if no < 0:
                continue
            r = dict(scene=sc.idx, step=k, n_opt=no, m_opt=float(sc.m_opt[k]))
            sel, nc = sc.sel(k, "opt"); record(r, "opt", sc, k, z, no, sel, nc)
            sel, nc = sc.sel(k, "esc"); record(r, "esc", sc, k, z, int(sc.n_esc[k]), sel, nc)
            rng = np.random.default_rng([sc.idx, k, 11])
            scores = {"high": (h, h), "low": (-h, -h), "random": (rng.random(len(h)), rng.random(len(h)))}
            for v, P in preds.items():
                x, _, _ = sc.sample(k, P["vis"])
                lo, t_net = P["predict"](x)
                pr = 1.0 / (1.0 + np.exp(-lo))
                scores[f"net_{v}"] = (sc.node_scores(pr[0]), sc.node_scores(pr[1]))
                r[f"net_{v}_fwd_ms"] = t_net * 1000
            for name, (cs, rs) in scores.items():
                n, sel, nc, t, ku = RA.decode_alt_adaptive(sc, k, cs, rs, z)
                record(r, name, sc, k, z, n, sel, nc, t, ku)
                n, sel, nc, t = RA.decode_alt(sc, k, cs, rs, z, kc=24, kr=24)
                r[f"{name}_k24_n"] = n
                if n >= 1:
                    r[f"{name}_k24_alt"] = float(sc.nodes[sel, 2].mean())
            rows.append(r)
        print(f"  terrain_{sc.idx:04d} 完成，累计样本 {len(rows)}", flush=True)
    return rows


def col(rows, key):
    return np.array([r.get(key, np.nan) for r in rows], dtype=np.float64)


def summarize(rows, preds, quick):
    L = []
    P = L.append
    no = col(rows, "n_opt"); mo = col(rows, "m_opt")
    P(f"评估 v3（先架数最少、再平均海拔最低）  {time.strftime('%Y-%m-%d %H:%M:%S')}" + ("  【quick 模式，数字不作数】" if quick else ""))
    P(f"测试场景 {len({r['scene'] for r in rows})} 个，样本 {len(rows)} 个；最优架数分布 "
      f"{dict(zip(*[x.astype(int).tolist() for x in np.unique(no, return_counts=True)]))}")
    for v, p in preds.items():
        P(f"网络-{v}：模型来自第 {p['epoch']} 轮，设备 {p['dev']}，前向中位 {np.nanmedian(col(rows, f'net_{v}_fwd_ms')):.1f} ms")
    P("")
    P("1. 主结果（解码候选数从 6 起，找不到可行方案就翻倍到 48）")
    P("   完全最优 = 架数与最优相同，且选位置后的平均海拔比最优高不超过 10 m。海拔差只在\"架数与最优相同\"的样本上算。")
    P(f"   {'方法':8s}{'架数相同':>8s}{'平均多用':>8s}{'无解':>7s}{'海拔比最优高':>11s}{'完全最优':>9s}{'调整后离地':>10s}{'解码中位':>9s}")
    names = ["opt"] + [f"net_{v}" for v in preds] + ["high", "low", "random", "esc"]
    stats = {}
    for nm in names:
        n = col(rows, f"{nm}_n"); a = col(rows, f"{nm}_alt"); g = col(rows, f"{nm}_agl_adj")
        ok = n >= 0
        same = n == no
        dalt = a - mo
        full = same & (dalt <= RA.NEAR_OPT + 1e-6)
        if nm == "opt":
            full = same
        t = col(rows, f"{nm}_t_ms")
        st = dict(same=np.mean(same) * 100, extra=np.nanmean((n - no)[ok]) if ok.any() else np.nan,
                  infeas=np.mean(~ok) * 100, dalt=np.nanmean(dalt[same]) if same.any() else np.nan,
                  full=np.mean(full) * 100, agl=np.nanmean(g), t=np.nanmedian(t) if np.isfinite(t).any() else np.nan)
        stats[nm] = st
        ts = f"{st['t']:7.1f}ms" if np.isfinite(st["t"]) else "      —  "
        P(f"   {LABEL[nm]:8s}{st['same']:7.1f}%{st['extra']:7.2f} 架{st['infeas']:6.1f}%{st['dalt']:9.1f} m"
          f"{st['full']:8.1f}%{st['agl']:8.1f} m{ts}")
    for nm in [f"net_{v}" for v in preds] + ["high", "low", "random"]:
        ku = col(rows, f"{nm}_k")
        u, c = np.unique(ku[np.isfinite(ku)], return_counts=True)
        P(f"   {LABEL[nm]} 用到的候选数分布 {dict(zip(u.astype(int).tolist(), c.tolist()))}，"
          f"解码 95 分位 {np.nanpercentile(col(rows, f'{nm}_t_ms'), 95):.1f} ms，最长 {np.nanmax(col(rows, f'{nm}_t_ms')):.1f} ms")
    P("")
    P("2. 固定候选数 24（同一个解码器）：简单分数配大候选数，能不能追上网络")
    P(f"   {'方法':8s}{'架数相同':>8s}{'无解':>7s}{'海拔比最优高':>11s}{'完全最优':>9s}")
    for nm in [f"net_{v}" for v in preds] + ["high", "low", "random"]:
        n = col(rows, f"{nm}_k24_n"); a = col(rows, f"{nm}_k24_alt")
        same = n == no; dalt = a - mo
        P(f"   {LABEL[nm]:8s}{np.mean(same)*100:7.1f}%{np.mean(n < 0)*100:6.1f}%"
          f"{(np.nanmean(dalt[same]) if same.any() else np.nan):9.1f} m{np.mean(same & (dalt <= RA.NEAR_OPT + 1e-6))*100:8.1f}%")
    P("")
    P("3. 按最优架数分层（主结果的解码方式）：完全最优的比例")
    for g in sorted(set(no.astype(int).tolist())):
        m = no == g
        parts = []
        for nm in [f"net_{v}" for v in preds] + ["high", "low", "random", "esc"]:
            n = col(rows, f"{nm}_n")[m]; a = col(rows, f"{nm}_alt")[m]
            full = (n == g) & ((a - mo[m] <= RA.NEAR_OPT + 1e-6) | (g == 0))
            parts.append(f"{LABEL[nm]} {np.mean(full)*100:.0f}%")
        P(f"   最优 {g} 架（{m.sum()} 步）：" + "，".join(parts))
    P("")
    P("4. 高度调整（位置不动，离地高度以 5 m 一步往 30 m 降）")
    for nm in names:
        g = col(rows, f"{nm}_agl_adj"); a0 = col(rows, f"{nm}_alt"); a1 = col(rows, f"{nm}_alt_adj")
        if np.isfinite(g).any():
            same = col(rows, f"{nm}_n") == no
            gap = a1 - col(rows, "opt_alt_adj")
            gs = f"{np.nanmean(gap[same]):.1f} m" if same.any() and np.isfinite(gap[same]).any() else "—"
            P(f"   {LABEL[nm]:8s}平均离地高度 50 → {np.nanmean(g):.1f} m，平均海拔降低 {np.nanmean(a0 - a1):.1f} m；"
              f"调整后海拔仍比最优（调整后）高 {gs}（只算架数相同的样本）")
    return L, stats


def plot(stats, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    en = {"opt": "optimal", "net_base": "network (3 ch)", "net_vis": "network (+CP viewshed)", "high": "highest ground",
          "low": "lowest ground", "random": "random", "esc": "road escort"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (nm, st) in enumerate(stats.items()):
        ax[0].scatter(st["extra"], st["dalt"], s=60, color=f"C{i}", label=en[nm], zorder=3)
    ax[0].set_xlabel("extra UAVs vs optimal (mean)"); ax[0].set_ylabel("mean altitude above optimal (m), same fleet size")
    ax[0].grid(alpha=.3); ax[0].legend(fontsize=8); ax[0].set_title("(a) fleet size vs altitude")
    ks = list(stats)
    ax[1].bar(range(len(ks)), [stats[k]["full"] for k in ks], color=[f"C{i}" for i in range(len(ks))])
    ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels([en[k] for k in ks], rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("fully optimal (%)"); ax[1].grid(alpha=.3, axis="y"); ax[1].set_title("(b) same fleet size and altitude within 10 m")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    import argparse as _a
    ap = _a.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = []
    for i in range(TC["test"][0], TC["test"][1] + 1):
        if (RA.DS2 / f"terrain_{i:04d}.npz").exists():
            scenes.append(RA.SceneV2(i))
        if args.quick and len(scenes) >= 2:
            break
    if not scenes:
        print("没有找到测试场景的数据，先运行 relay_dataset_v2.py"); raise SystemExit(1)
    preds = {}
    for v in ("base", "vis"):
        p = make_predictor(v, args.device)
        if p is None:
            print(f"没有找到模型 relay_alt_{v}.pt，跳过网络-{v}")
        else:
            preds[v] = p
    t0 = time.time()
    rows = run(scenes, preds)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "samples_v3.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)
    L, stats = summarize(rows, preds, args.quick)
    L.append(f"\n总用时 {(time.time() - t0) / 60:.1f} 分钟")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    try:
        plot(stats, OUT / "eval_v3.png")
    except Exception as e:
        print(f"画图失败：{e}")
    print(f"\n结果在 {OUT}")


if __name__ == "__main__":
    main()
