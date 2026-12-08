r"""E23 第 2 版（B 计划第 1 步重训）：和 e23_train_rank.py 完全相同的网络、损失、数据和超参数，只改选模型的办法，并且留住最后一轮。
新文件。只读 data\relay_ds_v2、data\joint_ds、data\pseudo_ds；只写 data\models\v3rank2*.pt 和 results\41_train_rank\v3rank2_*。
e23 第 1 版的模型 v3rank.pt 和日志都不动。

为什么重训：第 1 版按验证集逐步前 24 命中率选模型，选中了第 3 轮；可那之后整条任务都命中（验证集 62.7% 到 72.9%）、
训练抽查（83% 到 95%）、验证损失都还在变好。逐步命中率在 92%~96% 之间来回跳，拿它选模型等于挑噪声。
第 1 版训完把检查点删了，后几轮的权重没留下，只能重训。
这一版：
  ① 选模型看验证损失（损失本身就是排序目标在没见过的场景上的值，690 个样本平均，比命中率稳）；
  ② 每轮结束另存 data\models\v3rank2_last.pt（最后一轮的权重），以后不管按什么选，都还有得比。
其余（损失、K、温度、阈值、8 轮、过采样、训练 / 验证场景、断点续跑、日志格式）一律同第 1 版。

运行（PowerShell，整行粘贴；要 GPU；约 70 分钟）：
    cd D:\papermeeting2; python src\e23_train_rank2.py --seed 0
断点续跑同 e19：每 500 批和每轮结束存检查点，Ctrl+C 后再跑同一条命令接着训；训完的种子直接跳过，--restart 从头训。
输出：data\models\v3rank2.pt（验证损失最低的一轮）、v3rank2_last.pt（最后一轮）；results\41_train_rank\ 下的日志和曲线。
"""
import argparse
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

import relay_alt as RA
import v3_common as V
from train_relay import RadioUNet, dihedral

ROOT = Path(__file__).resolve().parent.parent
TC = RA.CFG["relay_train"]
OUT = ROOT / "results" / "41_train_rank"
MODELS = ROOT / "data" / "models"
FORBID = [(270, 499), (1000, 3999)]
NAME_CH = {V.VCH[(R, nf)]: f"R{R}-{nf}架" for R in V.REACH for nf in V.NFS}
ONE = [V.VCH[(R, 1)] for R in V.REACH]          # 1 架通道在全部节点上排，2、3 架通道分窗口道路内、外两组排
NEG_LAB = 0.3                                     # 3 架：高斯团值低于它（离伪轨迹位置两格及以上）的节点算明显差
HIT_D = 1.0                                       # 命中判据同 e19 / E22：delta <= 1 m
RESUME_KEYS = ("tag", "seed", "train", "val", "epochs", "samples_per_epoch", "over3", "w_role", "w_top", "tau_r",
               "pos_thr", "neg_thr", "k1", "k2", "margin", "sig3", "ctx", "wd", "route")


def save_atomic(obj, path):
    """先写临时文件再改名：中途被打断时旧文件还在，不会留下半个文件。"""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def log_done(log_path):
    return log_path.exists() and "选用第" in log_path.read_text(encoding="utf-8", errors="ignore")


def parse_ranges(s):
    ids = []
    for part in s.split(","):
        part = part.strip()
        if part:
            a, b = (part.split("-") + [part])[:2]
            ids += list(range(int(a), int(b) + 1))
    return ids


def build_model(inputs=7, maps=V.N_MAPS):
    """RadioUNet 第一级 U，inputs 进 maps 出（6 张价值图 + 2 张角色图），没有架数头。"""
    return RadioUNet(inputs=inputs, outputs=maps)


# ------------------------------------------------------------------ 一个场景（只留训练要用的，省内存）
class TScene:
    def __init__(self, idx, args, is_val):
        sc = RA.SceneV2(idx)
        T, n = len(sc.win), len(sc.nodes)
        self.idx, self.T, self.n = idx, T, n
        self.hp = (float(args.tau_r), float(args.pos_thr), float(args.neg_thr))
        self.valid = np.asarray(sc.n_opt) >= 0
        self.allowed = np.stack([sc.allowed(k) for k in range(T)])      # 窗口道路 300 m 内，就是规划器的 near
        self.near = np.stack([sc.near_opt(k) & (sc.n_opt[k] >= 1) for k in range(T)]) if is_val else None
        self.cover = sc.cover_lab.astype(np.float16)
        self.relay = sc.relay_lab.astype(np.float16)
        self.route = V.route_mask(sc).astype(np.uint8) if args.route else None
        lab = V.value_labels(idx, sc.nodes, T, V.TAU, args.sig3, keep_delta=True)
        self.vch = {R: lab[R]["ch"] for R in V.REACH}
        self.src = {R: lab[R]["src"] for R in V.REACH}
        self.delta = {R: (lab[R]["delta"].astype(np.float16) if lab[R]["src"] == "exact" and lab[R]["delta"] is not None
                          else None) for R in V.REACH}
        self.plab = {R: (lab[R]["lab"].astype(np.float16) if lab[R]["src"] == "pseudo" else None) for R in V.REACH}
        self.pos = {R: lab[R]["pos"] for R in V.REACH}
        self.cls = np.array([lab[R]["cls"] if lab[R]["cls"] is not None else -1 for R in V.REACH], np.int64)
        self.has3 = any(s == "pseudo" for s in self.src.values())
        for a in ("cover_lab", "relay_lab", "cover_n", "cover_m", "opt_sel", "opt_ncov", "esc_sel", "esc_ncov",
                  "n_esc", "m_opt"):
            setattr(sc, a, None)
        sc.terrain = sc.terrain.astype(np.float16)
        sc.base_map = sc.base_map.astype(np.float16)
        sc.base_vis = sc.base_vis.astype(np.uint8)
        self.sc = sc
        self.node_g = self.grid(np.ones(n, np.float32))
        self.ok = all(c >= 0 for c in self.cls)

    def grid(self, v):
        g = np.zeros((V.G32, V.G32), np.float32)
        g[self.sc.ky, self.sc.kx] = v
        return g

    def sample(self, k, ctx):
        tau_r, pos_thr, neg_thr = self.hp
        x = V.v3_input(self.sc, k, ctx, self.route).astype(np.float16)
        tg = np.zeros((V.N_VAL, V.G32, V.G32), np.float32)
        ps = np.zeros((V.N_VAL, V.G32, V.G32), np.uint8)
        ng = np.zeros((V.N_VAL, V.G32, V.G32), np.uint8)
        mv = np.zeros(V.N_VAL, np.float32)
        for R in V.REACH:
            c = self.vch[R]
            if c is None:
                continue
            if self.delta[R] is not None:
                d = self.delta[R][k].astype(np.float32)
                fin = np.isfinite(d)
                if not fin.any():
                    continue
                dd = np.where(fin, np.maximum(d, 0.0), 0.0)
                t = np.where(fin, np.exp(-dd / tau_r), 0.0)
                p = fin & (dd <= pos_thr)
                q = ~fin | (dd > neg_thr)
            elif self.plab[R] is not None:
                t = self.plab[R][k].astype(np.float32)
                p = t >= 0.99
                q = t < NEG_LAB
            else:
                continue
            tg[c], ps[c], ng[c], mv[c] = self.grid(t), self.grid(p), self.grid(q), 1.0
        ok = float(self.valid[k])
        yr = np.stack([self.grid(self.cover[k].astype(np.float32)), self.grid(self.relay[k].astype(np.float32))])
        mc = self.grid((self.allowed[k] & bool(ok)).astype(np.float32))[None]
        msk = np.stack([self.node_g, self.grid(self.allowed[k])]).astype(np.uint8)
        return x, tg, ps, ng, mv, msk, yr, mc, np.float32(ok)


def load_scenes(ids, args, is_val, tag):
    out, t0, skip = [], time.time(), 0
    for j, i in enumerate(ids):
        if (RA.DS2 / f"terrain_{i:04d}.npz").exists() and (V.DSJ / f"terrain_{i:04d}.npz").exists():
            s = TScene(i, args, is_val)
            if s.ok:
                out.append(s)
            else:
                skip += 1
        if (j + 1) % 300 == 0:
            print(f"  读{tag}场景 {j + 1}/{len(ids)}，已用 {(time.time() - t0) / 60:.1f} 分钟", flush=True)
    return out, skip


def collate(scenes, items, ctx, pin):
    cols = list(zip(*[scenes[si].sample(k, ctx) for si, k in items]))
    out = [torch.from_numpy(np.stack(c)) for c in cols]
    return [t.pin_memory() for t in out] if pin else out


def up8(t):
    return t.repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)


def to_dev(b, dev):
    x, tg, ps, ng, mv, msk, yr, mc, mr = [t.to(dev, non_blocking=True) for t in b]
    return x.float(), tg, ps, ng, mv, msk, up8(yr), up8(mc), mr


# ------------------------------------------------------------------ 损失
def node_scores(lo):
    """价值图的节点分数：64 m 块内平均的 logit [B, 6, 32, 32]，和规划器（block_scores）取分一样。"""
    return Fn.avg_pool2d(lo[:, :V.N_VAL], 8)


def rank_loss(s, tg, ps, ng, mv, msk, a):
    """s [B, 6, 32, 32] 节点分数；tg 目标权重、ps 近似最优、ng 明显差（同形）；mv [B, 6] 哪个通道有标签；
    msk [B, 2, 32, 32]：0 = 有节点的格子，1 = 窗口道路 300 m 内。返回 (价值损失, 列表项, 前 K 项)。"""
    Bn, C = s.shape[:2]
    s = s.reshape(Bn, C, -1)
    tg = tg.reshape(Bn, C, -1)
    ps = ps.reshape(Bn, C, -1).bool()
    ng = ng.reshape(Bn, C, -1).bool()
    node = msk[:, 0].reshape(Bn, 1, -1).bool()
    near = msk[:, 1].reshape(Bn, 1, -1).bool()
    one = torch.zeros(C, dtype=torch.bool, device=s.device)
    one[ONE] = True
    act = mv > 0
    ls, nl, lh, nh = s.new_zeros(()), s.new_zeros(()), s.new_zeros(()), s.new_zeros(())
    for gm, K, chm in ((node, a.k1, one), (node & near, a.k2, ~one), (node & ~near, a.k2, ~one)):
        use = act & chm[None, :]
        m = gm.expand(Bn, C, -1)
        q = tg * m
        qs = q.sum(-1)
        okl = use & (qs > 0)
        logp = torch.log_softmax(s.masked_fill(~m, -1e4), dim=-1)      # 用 -1e4 不用 -inf：空组也不会出 NaN
        l1 = -(q * logp).sum(-1) / qs.clamp(min=1e-12)
        ls = ls + (l1 * okl).sum()
        nl = nl + okl.sum()
        neg, pos = ng & m, ps & m
        n_neg, n_pos = neg.sum(-1), pos.sum(-1)
        okh = use & (n_neg > 0) & (n_pos > 0)
        kk = min(int(K), s.shape[-1])
        top = s.masked_fill(~neg, -1e4).topk(kk, dim=-1).values
        kth = top.gather(-1, (n_neg.clamp(min=1, max=kk) - 1).unsqueeze(-1))   # 第 K 个明显差的位置（不足 K 个取最后一个）
        l2 = (Fn.softplus(kth + a.margin - s) * pos).sum(-1) / n_pos.clamp(min=1)
        lh = lh + (l2 * okh).sum()
        nh = nh + okh.sum()
    Ll, Lh = ls / nl.clamp(min=1), lh / nh.clamp(min=1)
    return Ll + a.w_top * Lh, Ll, Lh


def role_losses(lo, yr, mc, mr, pw_r):
    """角色图的损失，和 v3 完全一样。"""
    bce = Fn.binary_cross_entropy_with_logits
    lc = bce(lo[:, V.CH_COV:V.CH_COV + 1], yr[:, 0:1], reduction="none")
    Lc = (lc * mc).sum() / mc.sum().clamp(min=1.0)
    lr = bce(lo[:, V.CH_REL], yr[:, 1], pos_weight=pw_r, reduction="none").mean(dim=(1, 2))
    Lr = (lr * mr).sum() / mr.sum().clamp(min=1.0)
    return Lc, Lr


def all_losses(lo, b, pw_r, a):
    x, tg, ps, ng, mv, msk, yr, mc, mr = b
    Lv, Ll, Lh = rank_loss(node_scores(lo), tg, ps, ng, mv, msk, a)
    Lc, Lr = role_losses(lo, yr, mc, mr, pw_r)
    return Lv + a.w_role * (Lc + Lr), Lv, Ll, Lh, Lc, Lr


# ------------------------------------------------------------------ 验证
@torch.no_grad()
def validate(model, scenes, ctx, dev, pw_r, bs, a, roles=True):
    model.eval()
    items = [(si, k) for si, s in enumerate(scenes) for k in range(s.T)]
    tot = np.zeros(6)
    h = {"v12": [], "v24": [], "e24": [], "p24": [], "p24all": [], "cov1": [], "rel12": []}
    per_ch = {c: [] for c in range(V.N_VAL)}
    mis = {}
    for b0 in range(0, len(items), bs):
        it = items[b0:b0 + bs]
        b = to_dev(collate(scenes, it, ctx, False), dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            lo = model(b[0])
        lo = lo.float()
        tot += np.array([v.item() for v in all_losses(lo, b, pw_r, a)]) * len(it)
        nodes = node_scores(lo).cpu().numpy()
        rmap = Fn.avg_pool2d(lo[:, V.CH_COV:], 8).cpu().numpy() if roles else None
        for j, (si, k) in enumerate(it):
            s = scenes[si]
            ky, kx = s.sc.ky, s.sc.kx
            for R in V.REACH:
                c = s.vch[R]
                if c is None:
                    continue
                order = np.argsort(-nodes[j, c][ky, kx], kind="stable")
                if s.delta[R] is not None:
                    de = s.delta[R][k].astype(np.float32)
                    d12, d24 = de[order[:12]], de[order[:24]]
                    h["v12"].append(bool((np.isfinite(d12) & (d12 <= HIT_D)).any()))
                    hit = bool((np.isfinite(d24) & (d24 <= HIT_D)).any())
                    h["v24"].append(hit)
                    h["e24"].append(hit)
                    per_ch[c].append(hit)
                    mis.setdefault((si, R), []).append(hit)
                elif s.pos[R] is not None:
                    pos = s.pos[R][k]
                    top = order[:24]
                    hit = bool(np.isin(pos, top).any())
                    P2 = s.sc.nodes[:, :2]
                    dd = np.linalg.norm(P2[pos][:, None, :] - P2[top][None, :, :], axis=2).min(axis=1)
                    h["p24"].append(hit)
                    h["p24all"].append(bool((dd <= 64.0 * 1.5).all()))
                    h["e24"].append(hit)
                    per_ch[c].append(hit)
            if roles and s.valid[k]:
                cs = np.where(s.allowed[k], rmap[j, 0][ky, kx], -np.inf)
                if s.near is not None and s.near[k].any():
                    h["cov1"].append(bool(s.near[k][int(np.argmax(cs))]))
                rl = s.relay[k].astype(np.float32)
                if rl.sum() > 0:
                    top = np.argsort(-rmap[j, 1][ky, kx], kind="stable")[:12]
                    h["rel12"].append(bool(rl[top].any()))
    model.train()
    n = max(len(items), 1)
    f = lambda v: float(np.mean(v)) if len(v) else float("nan")
    out = dict(zip(("L", "Lv", "Ll", "Lh", "Lc", "Lr"), tot / n))
    out.update({k: f(v) for k, v in h.items()})
    out["per_ch"] = {c: (f(v), len(v)) for c, v in per_ch.items()}
    out["all24"] = f([all(v) for v in mis.values()])
    out["n_all"] = len(mis)
    return out


# ------------------------------------------------------------------ 训练
def train(args, dev):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    tag = (f"{args.tag}_smoke" if args.smoke else args.tag) + ("" if args.seed == 0 else f"_s{args.seed}")
    path = MODELS / f"{tag}.pt"
    ck_path = MODELS / f"{tag}_ckpt.pt"
    log_path = OUT / f"{tag}_train_log.txt"
    ck = None
    if args.smoke or args.restart:
        if ck_path.exists():
            ck_path.unlink()
    elif log_done(log_path) and path.exists():
        if ck_path.exists():
            ck_path.unlink()
        print(f"{tag} 已经训完（{log_path.name} 里有选用第 N 轮的模型），跳过；要重训加 --restart", flush=True)
        return
    elif ck_path.exists():
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        diff = [k for k in RESUME_KEYS if ck["args"].get(k) != vars(args).get(k)]
        if diff:
            raise SystemExit(f"检查点 {ck_path.name} 的参数和这次不同（{diff}）；要么改回原参数，要么加 --restart 从头训")
    log = open(log_path, "a" if ck is not None else "w", encoding="utf-8")

    def P(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    tr_ids, va_ids = parse_ranges(args.train), parse_ranges(args.val)
    bad = [i for i in tr_ids + va_ids if any(a <= i <= b for a, b in FORBID)]
    if bad:
        raise SystemExit(f"训练 / 验证里混进了测试场景（例如 {bad[:5]}），停止")
    if set(tr_ids) & set(va_ids):
        raise SystemExit("训练和验证场景有重叠，停止")
    if args.smoke:
        pick = [i for i in tr_ids if (V.PDS / f"terrain_{i:04d}.npz").exists()][:2]
        tr_ids = [i for i in tr_ids if i not in pick][:6] + pick
        pv = [i for i in va_ids if (V.PDS / f"terrain_{i:04d}.npz").exists()][:1]
        va_ids = [i for i in va_ids if i not in pv][:3] + pv
    P(f"v3 排序损失网络 {tag}：输入 {7 if args.route else 6} 通道（ctx = {args.ctx}{'，含整条路线' if args.route else ''}），"
      f"价值图 {V.N_VAL} 通道 + 角色图 2 通道，没有架数头；价值损失 = 列表项（tau_r = {args.tau_r:g} m）"
      f" + {args.w_top:g} x 前 K 项（1 架 K = {args.k1}，2、3 架窗口道路内外各 K = {args.k2}，间隔 {args.margin:g}，"
      f"近似最优 delta <= {args.pos_thr:g} m，明显差 delta > {args.neg_thr:g} m 或不可行）；3 架高斯 sigma = {args.sig3:g} m；"
      f"随机种子 {args.seed}；{args.epochs} 轮；过采样 {args.over3} 倍；角色图权重 {args.w_role:g}；"
      f"选模型看验证损失（带 * 的一轮），最后一轮另存 {tag}_last.pt")
    t0 = time.time()
    tr, sk_tr = load_scenes(tr_ids, args, False, "训练")
    va, sk_va = load_scenes(va_ids, args, True, "验证")
    P(f"读场景用了 {(time.time() - t0) / 60:.1f} 分钟；训练场景 {len(tr)}（跳过 {sk_tr}），验证场景 {len(va)}（跳过 {sk_va}）；设备 {dev}")
    for name, S in (("训练", tr), ("验证", va)):
        for R in V.REACH:
            ri = V.REACH.index(R)
            c = [int((np.array([s.cls[ri] for s in S]) == j).sum()) for j in range(V.N_CLS)]
            ps = sum(1 for s in S if s.src[R] == "pseudo")
            nol = sum(1 for s in S if s.cls[ri] == 2 and s.src[R] != "pseudo")
            P(f"  {name} R = {R}：1 架 {c[0]}、2 架 {c[1]}、>= 3 架 {c[2]}（其中有伪标签 {ps}，没有价值标签只训角色图 {nol}）")
    if not tr or not va:
        P("没有找到数据：先跑 relay_dataset_v2 / make_pool、e12_joint_labels、e18_pseudo_labels")
        log.close()
        raise SystemExit(1)
    probe = tr if args.smoke else tr[::max(1, len(tr) // max(args.probe, 1))][:args.probe]
    base_items = [(si, k) for si, s in enumerate(tr) for k in range(s.T)]
    extra = [(si, k) for si, s in enumerate(tr) if s.has3 for k in range(s.T)] * max(0, args.over3 - 1)
    itr = base_items + extra
    P(f"每轮样本 {len(itr)}（原样 {len(base_items)}，3 架场景过采样多出 {len(extra)}）；验证样本 {sum(s.T for s in va)}；"
      f"训练抽查 {len(probe)} 个场景")
    model = build_model(7 if args.route else 6).to(dev)
    P(f"参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    epochs = 1 if args.smoke else args.epochs
    bs = TC["batch"]
    nb_full = math.ceil(len(itr) / bs)
    if args.samples_per_epoch:
        nb_full = min(nb_full, math.ceil(args.samples_per_epoch / bs))
    nb = 20 if args.smoke else nb_full
    total = epochs * nb
    opt = torch.optim.AdamW(model.parameters(), lr=TC["lr"], weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    pw_r = torch.tensor(float(TC["pos_weight_relay"]), device=dev)
    pin = dev.type == "cuda"
    rng = np.random.default_rng(args.seed)
    best, hist, t_start = None, [], time.time()
    ep0, skip0, order0, run0 = 0, 0, None, None
    if ck is not None:
        if ck["nb"] != nb or ck["n_items"] != len(itr):
            raise SystemExit(f"检查点里每轮 {ck['nb']} 批、{ck['n_items']} 个样本，这次是 {nb} 批、{len(itr)} 个；"
                             f"数据变了，加 --restart 从头训")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if ck.get("cuda_rng") is not None and dev.type == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        best, hist = ck["best"], list(ck["hist"])
        ep0, skip0, order0, run0 = ck["ep"], ck["nb_done"], ck["order"], ck["run"]
        t_start = time.time() - ck["elapsed"]
        where = f"第 {ep0 + 1} 轮第 {skip0} 批" if ep0 < epochs else "最后收尾"
        P(f"从检查点接着训：{where}（前面已用 {ck['elapsed'] / 60:.1f} 分钟）")

    def save_ck(ep_, nb_done_, order_, run_):
        if args.smoke:
            return
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
                     "best": best, "hist": hist, "ep": ep_, "nb_done": nb_done_, "order": order_, "run": run_,
                     "nb": nb, "n_items": len(itr), "elapsed": time.time() - t_start, "args": vars(args)}, ck_path)

    pc_ = lambda v: f"{v * 100:.1f}%" if np.isfinite(v) else "—"
    for ep in range(ep0, epochs):
        if ep == ep0 and order0 is not None:
            order, skip, run = order0, skip0, np.array(run0, float)
        else:
            order, skip, run = rng.permutation(len(itr))[:nb * bs], 0, np.zeros(6)
        batches = [[itr[i] for i in order[b * bs:(b + 1) * bs]] for b in range(nb)]
        batches = [b for b in batches if b]
        q = queue.Queue(maxsize=4)

        def work(bl=batches[skip:], q=q):
            try:
                for it in bl:
                    q.put(collate(tr, it, args.ctx, pin))
            except Exception as e:                       # 数据准备出错时交给主线程报出来，不让它卡住
                q.put(e)
                return
            q.put(None)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        t_ep, nb_done, t_first = time.time(), skip, None
        while True:
            try:
                b = q.get(timeout=0.5)                   # 带超时，Windows 下 Ctrl+C 才能立刻生效
            except queue.Empty:
                continue
            if b is None:
                break
            if isinstance(b, Exception):
                raise b
            x, tg, ps, ng, mv, msk, yr, mc, mr = to_dev(b, dev)
            kk = int(rng.integers(8))
            x, yr, mc = dihedral(x, kk), dihedral(yr, kk), dihedral(mc, kk)
            tg, ps, ng, msk = dihedral(tg, kk), dihedral(ps, kk), dihedral(ng, kk), dihedral(msk, kk)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                lo = model(x)
            L, Lv, Ll, Lh, Lc, Lr = all_losses(lo.float(), (x, tg, ps, ng, mv, msk, yr, mc, mr), pw_r, args)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += np.array([L.item(), Lv.item(), Ll.item(), Lh.item(), Lc.item(), Lr.item()])
            nb_done += 1
            if args.ckpt_every > 0 and nb_done % args.ckpt_every == 0 and nb_done < len(batches):
                save_ck(ep, nb_done, order, run.copy())
            if nb_done == 5:
                t_first = time.time()
            if not args.smoke and nb_done % 500 == 0:
                print(f"    第 {ep + 1} 轮 {nb_done}/{len(batches)} 批，本轮已用 {(time.time() - t_ep) / 60:.1f} 分钟", flush=True)
        th.join()
        run = run / max(nb_done, 1)
        t_train = time.time() - t_ep
        tv = time.time()
        m = validate(model, va, args.ctx, dev, pw_r, bs, args)
        t_val = time.time() - tv
        mp = validate(model, probe, args.ctx, dev, pw_r, bs, args, roles=False)
        hist.append((ep + 1, run[0], m["L"], m["v24"], m["e24"], m["all24"], mp["v24"], mp["all24"]))
        key = (-m["L"],)                                   # 选模型只看验证损失
        flag = ""
        if best is None or key > best:
            best = key
            flag = " *"
            save_atomic({"model": model.state_dict(), "epoch": ep + 1,
                         "metrics": {k: v for k, v in m.items() if k != "per_ch"},
                         "probe": {k: v for k, v in mp.items() if k != "per_ch"},
                         "inputs": 7 if args.route else 6, "maps": V.N_MAPS, "n_cls": 0, "count_head": False,
                         "loss": "rank", "reach": list(V.REACH), "nfs": list(V.NFS),
                         "vch": {f"{R}_{nf}": c for (R, nf), c in V.VCH.items()},
                         "ctx": args.ctx, "tau_r": args.tau_r, "sig3": args.sig3, "route": bool(args.route),
                         "seed": args.seed, "args": vars(args)}, path)
        P(f"第 {ep + 1:2d} 轮  训练损失 {run[0]:.4f}（价值 {run[1]:.4f} = 列表 {run[2]:.4f} + 前K {run[3]:.4f}；"
          f"覆盖 {run[4]:.4f} 中继 {run[5]:.4f}）  验证损失 {m['L']:.4f}  已用 {(time.time() - t_start) / 60:.1f} 分钟{flag}")
        P(f"        验证：前 12 / 24 含近似最优（1~2 架）{pc_(m['v12'])} / {pc_(m['v24'])}；"
          f"整条任务每步前 24 都命中 {pc_(m['all24'])}（{m['n_all']} 条）；3 架前 24 含伪轨迹位置 {pc_(m['p24'])}，"
          f"三架都在前 24 的一格内 {pc_(m['p24all'])}；合计 {pc_(m['e24'])}")
        P(f"        训练抽查（{len(probe)} 个场景）：前 12 / 24 {pc_(mp['v12'])} / {pc_(mp['v24'])}；"
          f"整条任务都命中 {pc_(mp['all24'])}（{mp['n_all']} 条）；3 架前 24 {pc_(mp['p24'])}")
        P(f"        角色图：首选覆盖位是最优 {pc_(m['cov1'])}、中继前 12 命中 {pc_(m['rel12'])}")
        P("        分通道（前 24 命中 / 样本数）：" + "，".join(
            f"{NAME_CH[c]} {pc_(v)}/{n_}" for c, (v, n_) in m["per_ch"].items() if n_))
        if not args.smoke:
            save_atomic({"model": model.state_dict(), "epoch": ep + 1,
                         "metrics": {k: v for k, v in m.items() if k != "per_ch"},
                         "probe": {k: v for k, v in mp.items() if k != "per_ch"},
                         "inputs": 7 if args.route else 6, "maps": V.N_MAPS, "n_cls": 0, "count_head": False,
                         "loss": "rank", "reach": list(V.REACH), "nfs": list(V.NFS),
                         "vch": {f"{R}_{nf}": c for (R, nf), c in V.VCH.items()},
                         "ctx": args.ctx, "tau_r": args.tau_r, "sig3": args.sig3, "route": bool(args.route),
                         "seed": args.seed, "args": vars(args)}, MODELS / f"{tag}_last.pt")
        save_ck(ep + 1, 0, None, None)
        if args.smoke and t_first is not None and nb_done > 5:
            per = (t_train - (t_first - t_ep)) / max(nb_done - 5, 1)
            n_full = sum(1 for i in parse_ranges(args.train) if (RA.DS2 / f"terrain_{i:04d}.npz").exists())
            P(f"冒烟实测每批 {per * 1000:.0f} ms（批大小 {bs}）。全量约 {n_full} 个训练场景；"
              f"按每场景 22 步、3 架场景过采样后多出约 22% 估算，一轮约 {n_full * 22 * 1.22 / bs * per / 60:.0f} 分钟，"
              f"验证一次约 {t_val / max(len(va), 1) * 30 / 60:.1f} 分钟")
    P(f"选用第 {torch.load(path, map_location='cpu', weights_only=False)['epoch']} 轮的模型（验证损失最低）：{path}；"
      f"最后一轮在 {MODELS / (tag + '_last.pt')}")
    if ck_path.exists():
        ck_path.unlink()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        hh = np.array(hist, float)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(hh[:, 0], hh[:, 1], label="train"); ax[0].plot(hh[:, 0], hh[:, 2], label="val")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=.3)
        for col, lab in ((3, "val top-24 (1-2 UAV)"), (4, "val top-24 all"), (5, "val every step hit"),
                         (6, "train probe top-24"), (7, "train probe every step hit")):
            ax[1].plot(hh[:, 0], hh[:, col] * 100, label=lab)
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("%"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(OUT / f"{tag}_curve.png", dpi=100); plt.close(fig)
    except Exception as e:
        P(f"画曲线失败：{e}")
    log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v3rank2")
    ap.add_argument("--train", default="0-239,500-999,4000-5999")
    ap.add_argument("--val", default="240-269")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--samples-per-epoch", type=int, default=0, help="每轮最多用多少个样本（0 = 全部）")
    ap.add_argument("--over3", type=int, default=5)
    ap.add_argument("--w-role", type=float, default=1.0)
    ap.add_argument("--w-top", type=float, default=1.0, help="前 K 项的权重")
    ap.add_argument("--tau-r", type=float, default=1.0, help="列表项目标分布的温度（m）")
    ap.add_argument("--pos-thr", type=float, default=1.0, help="近似最优：delta <= 它（m）")
    ap.add_argument("--neg-thr", type=float, default=2.0, help="明显差：delta > 它（m）或不可行")
    ap.add_argument("--k1", type=int, default=12, help="1 架：全部节点里的 K")
    ap.add_argument("--k2", type=int, default=6, help="2、3 架：窗口道路内、外各自的 K")
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--sig3", type=float, default=V.SIG3)
    ap.add_argument("--ctx", type=int, default=V.CTX)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--probe", type=int, default=30, help="每轮抽查多少个训练场景")
    ap.add_argument("--no-route", dest="route", action="store_false")
    ap.add_argument("--ckpt-every", type=int, default=500, help="每多少批存一次检查点（0 = 只在每轮结束存）")
    ap.add_argument("--restart", action="store_true", help="不管检查点和已训完的模型，从头训")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        train(args, dev)
    except KeyboardInterrupt:
        print("\n已中断。检查点在 data\\models\\ 下，再跑同一条命令就接着训", flush=True)
        raise SystemExit(130)
    if args.smoke:
        print("冒烟测试通过")


if __name__ == "__main__":
    main()
