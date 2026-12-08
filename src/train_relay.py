"""训练并评估布设网络（RadioUNet 第一级 U，3 进 2 出）。

运行（在 D:\\papermeeting2 下，先跑完 relay_dataset.py）：
    python src\\train_relay.py --smoke     # 冒烟：1 轮、30 个批次、评估 2 个测试场景，约 2 分钟
    python src\\train_relay.py             # 正式：训练 60 轮，然后在测试场景上评估

输出：
    data\\models\\relay_unet.pt                     验证损失最低的模型
    results\\06_relay_train\\train_log.txt, curve.png
    results\\07_relay_eval\\summary.txt, samples.csv, examples.png
评估方式：网络给出两张图后，解码器只对前 6 个覆盖位和前 6 个中继位做视距和覆盖检查（不建全图），
找出最少架数的可行方案；与最优方案（全图穷举）和沿路伴随比较架数，并记录每步耗时。
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

import relay_net as RN

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
TC = CFG["relay_train"]
MODEL = ROOT / "data" / "models" / "relay_unet.pt"
OUT_T = ROOT / "results" / "06_relay_train"
OUT_E = ROOT / "results" / "07_relay_eval"


# ------------------------------------------------------------------ 网络（城市篇的 RadioUNet 第一级 U，输出改为 2 通道）
def _conv(cin, cout, k, p, pool):
    layers = [nn.Conv2d(cin, cout, k, padding=p), nn.ReLU(inplace=True)]
    if pool > 1:
        layers.append(nn.MaxPool2d(pool, stride=pool))
    return nn.Sequential(*layers)


def _convT(cin, cout, k, p):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, k, stride=2, padding=p), nn.ReLU(inplace=True))


class RadioUNet(nn.Module):
    def __init__(self, inputs=3, outputs=2):
        super().__init__()
        c0 = 6 if inputs <= 3 else 10
        self.layer00 = _conv(inputs, c0, 3, 1, 1)
        self.layer0 = _conv(c0, 40, 5, 2, 2)
        self.layer1 = _conv(40, 50, 5, 2, 2)
        self.layer10 = _conv(50, 60, 5, 2, 1)
        self.layer2 = _conv(60, 100, 5, 2, 2)
        self.layer20 = _conv(100, 100, 3, 1, 1)
        self.layer3 = _conv(100, 150, 5, 2, 2)
        self.layer4 = _conv(150, 300, 5, 2, 2)
        self.layer5 = _conv(300, 500, 5, 2, 2)
        self.conv_up5 = _convT(500, 300, 4, 1)
        self.conv_up4 = _convT(300 + 300, 150, 4, 1)
        self.conv_up3 = _convT(150 + 150, 100, 4, 1)
        self.conv_up20 = _conv(100 + 100, 100, 3, 1, 1)
        self.conv_up2 = _convT(100 + 100, 60, 6, 2)
        self.conv_up10 = _conv(60 + 60, 50, 5, 2, 1)
        self.conv_up1 = _convT(50 + 50, 40, 6, 2)
        self.conv_up0 = _convT(40 + 40, 20, 6, 2)
        self.conv_up00 = _conv(20 + c0 + inputs, 20, 5, 2, 1)
        self.conv_up000 = nn.Conv2d(20 + inputs, outputs, 5, padding=2)

    def forward(self, x):
        l00 = self.layer00(x); l0 = self.layer0(l00); l1 = self.layer1(l0); l10 = self.layer10(l1)
        l2 = self.layer2(l10); l20 = self.layer20(l2); l3 = self.layer3(l20); l4 = self.layer4(l3); l5 = self.layer5(l4)
        u = torch.cat([self.conv_up5(l5), l4], 1)
        u = torch.cat([self.conv_up4(u), l3], 1)
        u = torch.cat([self.conv_up3(u), l20], 1)
        u = torch.cat([self.conv_up20(u), l2], 1)
        u = torch.cat([self.conv_up2(u), l10], 1)
        u = torch.cat([self.conv_up10(u), l1], 1)
        u = torch.cat([self.conv_up1(u), l0], 1)
        u = torch.cat([self.conv_up0(u), l00, x], 1)
        u = torch.cat([self.conv_up00(u), x], 1)
        return self.conv_up000(u)


def dihedral(t, k):
    if k >= 4:
        t = torch.flip(t, dims=[3])
    r = k % 4
    return torch.rot90(t, r, dims=[2, 3]) if r else t


# ------------------------------------------------------------------ 数据
def load_scenes(lo, hi, limit=None):
    out = []
    for i in range(lo, hi + 1):
        if (RN.DS / f"terrain_{i:04d}.npz").exists():
            out.append(RN.Scene(i))
        if limit and len(out) >= limit:
            break
    return out


def index(scenes):
    return [(si, k) for si, sc in enumerate(scenes) for k in range(len(sc)) if sc.n_opt[k] >= 0]


def batch(scenes, items):
    xs, ys = zip(*[scenes[si].sample(k) for si, k in items])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def loss_fn(logits, y, pw):
    l_c = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y[:, 0])
    l_r = nn.functional.binary_cross_entropy_with_logits(logits[:, 1], y[:, 1], pos_weight=pw)
    return l_c + l_r, l_c.item(), l_r.item()


@torch.no_grad()
def validate(model, scenes, items, dev, pw, bs):
    model.eval()
    tot, n, top1 = 0.0, 0, []
    for b0 in range(0, len(items), bs):
        it = items[b0:b0 + bs]
        x, y = batch(scenes, it)
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lo = model(x)
        l, _, _ = loss_fn(lo.float(), y, pw)
        tot += l.item() * len(it); n += len(it)
        pc = lo[:, 0].float().cpu().numpy()
        for j, (si, k) in enumerate(it):
            sc = scenes[si]
            s = sc.node_scores(pc[j])
            w0, w1 = sc.win[k]
            wp = sc.rpts[w0:w1]
            dmin = np.min(np.hypot(sc.nodes[:, 0:1] - wp[None, :, 0], sc.nodes[:, 1:2] - wp[None, :, 1]), axis=1)
            s = np.where(dmin <= CFG["relay"]["cover_dist"], s, -np.inf)
            top1.append(sc.cover_lab[k][int(np.argmax(s))] >= 0.99)
    model.train()
    return tot / max(n, 1), float(np.mean(top1)) if top1 else float("nan")


def train(args, dev):
    OUT_T.mkdir(parents=True, exist_ok=True); MODEL.parent.mkdir(parents=True, exist_ok=True)
    tr = load_scenes(*TC["train"], limit=8 if args.smoke else None)
    va = load_scenes(*TC["val"], limit=3 if args.smoke else None)
    itr, iva = index(tr), index(va)
    log = open(OUT_T / "train_log.txt", "w", encoding="utf-8")
    def P(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    P(f"训练场景 {len(tr)}（样本 {len(itr)}），验证场景 {len(va)}（样本 {len(iva)}），设备 {dev}")
    model = RadioUNet().to(dev)
    P(f"参数量 {sum(p.numel() for p in model.parameters())/1e6:.2f} M")
    epochs = 1 if args.smoke else TC["epochs"]
    bs = TC["batch"]
    steps_per = math.ceil(len(itr) / bs)
    total = epochs * steps_per
    opt = torch.optim.Adam(model.parameters(), lr=TC["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    pw = torch.tensor(TC["pos_weight_relay"], device=dev)
    rng = np.random.default_rng(0)
    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(epochs):
        order = rng.permutation(len(itr))
        run_c = run_r = 0.0
        nb = 30 if args.smoke else steps_per
        for b in range(nb):
            it = [itr[i] for i in order[b * bs:(b + 1) * bs]]
            if not it:
                break
            x, y = batch(tr, it)
            k = int(rng.integers(8))
            x, y = dihedral(x, k).to(dev), dihedral(y, k).to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lo = model(x)
            l, lc, lr_ = loss_fn(lo.float(), y, pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sched.step()
            run_c += lc; run_r += lr_
        vl, vt = validate(model, va, iva, dev, pw, bs)
        hist.append((ep + 1, run_c / nb, run_r / nb, vl, vt))
        flag = ""
        if vl < best:
            best = vl; flag = " *"
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "val_loss": vl}, MODEL)
        P(f"第 {ep+1:2d} 轮  训练 覆盖 {run_c/nb:.4f} 中继 {run_r/nb:.4f}  验证损失 {vl:.4f}  "
          f"验证首选覆盖位是最优的比例 {vt*100:.1f}%  已用 {(time.time()-t0)/60:.1f} 分钟{flag}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = np.array(hist)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(h[:, 0], h[:, 1] + h[:, 2], label="train"); ax[0].plot(h[:, 0], h[:, 3], label="val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(h[:, 0], h[:, 4] * 100); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val top-1 cover node optimal (%)"); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(OUT_T / "curve.png", dpi=100); plt.close(fig)
    except Exception as e:
        P(f"画曲线失败：{e}")
    log.close()


@torch.no_grad()
def evaluate(args, dev):
    import relay as RY
    OUT_E.mkdir(parents=True, exist_ok=True)
    sd = torch.load(MODEL, map_location=dev, weights_only=False)
    model = RadioUNet().to(dev); model.load_state_dict(sd["model"]); model.eval()
    te = load_scenes(*TC["test"], limit=2 if args.smoke else None)
    rows, examples = [], []
    t_opt = []
    for sc in te:
        z = np.load(ROOT / "data" / "scenes" / f"terrain_{sc.idx:04d}" / "dem.npy").astype(np.float64)
        if len(t_opt) < (2 if args.smoke else 5):             # 全图最优方法的耗时（建视距图 + 每步求解）
            t0 = time.time(); S = RY.build(sc.idx); tb = time.time() - t0
            t_opt.append(tb)
        for k in range(len(sc)):
            if sc.n_opt[k] < 0:
                continue
            x, _ = sc.sample(k)
            xt = torch.from_numpy(x[None]).to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lo = model(xt).float()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_net = time.time() - t0
            pr = torch.sigmoid(lo)[0].cpu().numpy()
            cs, rs = sc.node_scores(pr[0]), sc.node_scores(pr[1])
            n, sel, t_dec = RN.decode(sc, k, cs, rs, z, CFG)
            rows.append(dict(scene=sc.idx, step=k, n_opt=int(sc.n_opt[k]), n_esc=int(sc.n_esc[k]), n_net=n,
                             t_net_ms=t_net * 1000, t_dec_ms=t_dec * 1000))
            if len(examples) < 6 and k % 7 == 3:
                examples.append((sc, k, pr, sel))
    with open(OUT_E / "samples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    no = np.array([r["n_opt"] for r in rows]); nn_ = np.array([r["n_net"] for r in rows]); ne = np.array([r["n_esc"] for r in rows])
    ok = nn_ >= 0
    lines = [f"测试场景 {len(te)} 个，样本 {len(rows)} 个（模型来自第 {sd['epoch']} 轮）",
             f"网络 + 解码：与最优架数相同 {np.mean(nn_ == no)*100:.1f}%，多 1 架 {np.mean(nn_ == no + 1)*100:.1f}%，"
             f"多 2 架及以上 {np.mean(ok & (nn_ >= no + 2))*100:.1f}%，3 架内找不到可行方案 {np.mean(~ok)*100:.1f}%",
             f"沿路伴随：与最优相同 {np.mean(ne == no)*100:.1f}%，平均多 {np.mean((ne - no)[ne >= 0]):.2f} 架",
             f"网络（可行样本）平均多 {np.mean((nn_ - no)[ok]):.2f} 架；网络比沿路伴随少用架数的样本 {np.mean(ok & (ne >= 0) & (nn_ < ne))*100:.1f}%，"
             f"多用的样本 {np.mean(ok & (ne >= 0) & (nn_ > ne))*100:.1f}%",
             f"每步耗时（中位）：网络前向 {np.median([r['t_net_ms'] for r in rows]):.1f} ms + 解码检查 {np.median([r['t_dec_ms'] for r in rows]):.1f} ms；"
             f"最优方法每个新场景先建视距图 {np.mean(t_opt):.1f} s（之后每步约 1 ms）"]
    (OUT_E / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(examples), 3, figsize=(11, 3.6 * len(examples)))
        axes = np.atleast_2d(axes)
        ext = [-RN.H, RN.H, -RN.H, RN.H]
        for row, (sc, k, pr, sel) in zip(axes, examples):
            x, y = sc.sample(k)
            row[0].imshow(x[0], origin="lower", extent=ext, cmap="gist_earth")
            row[0].imshow(np.ma.masked_less(x[1], 0.5), origin="lower", extent=ext, cmap="autumn")
            row[0].plot(sc.base[0], sc.base[1], "w*", ms=12, mec="k")
            row[0].set_title(f"terrain {sc.idx} step {k}: N_opt={sc.n_opt[k]} N_esc={sc.n_esc[k]}", fontsize=8)
            row[1].imshow(pr[0], origin="lower", extent=ext, vmin=0, vmax=1); row[1].set_title("predicted cover map", fontsize=8)
            if sel:
                p = sc.nodes[sel]; row[1].scatter(p[:, 0], p[:, 1], marker="^", c="r", s=40)
            row[2].imshow(y[0], origin="lower", extent=ext, vmin=0, vmax=1); row[2].set_title("label (cover)", fontsize=8)
            for a in row:
                a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(OUT_E / "examples.png", dpi=80); plt.close(fig)
    except Exception as e:
        print(f"画示例失败：{e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.eval_only:
        train(args, dev)
    evaluate(args, dev)


if __name__ == "__main__":
    main()
