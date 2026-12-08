r"""E55：一晚上把 3 架部分剩下要的数一口气跑完，到点自动收尾、打包。新文件，不改任何旧文件。
要和 e53_timing3.py、gpu_fleet.py、e48_planner3.py、e45_eval3.py、e41_b1b_exact3.py、e42_exact3_more.py 放在同一个 src 里。

一条命令跑全部；每一段都在单独的子进程里跑（一段出错不影响别的段）；断了重跑同一条命令接着做；运行期间不让 Windows 睡眠。
所有规划都是单进程、视距查 GPU 整表、3 架 DP 在显卡上（E53 的 gpu3，结果与 CPU 逐位相同），整晚只跑这一件事，计时作数。
主网络 v3rank2；v3rank3u、v3rank3t 作为老师标签的消融。规划器 tm = E50（v5 + E39 修正 + 3 架加 4、8 倍档 + 退回时并入，上限 200）。

  S0 开跑检查：显卡 3 架 DP 在随机小实例上与原函数对拍；网络缓存、GPU 整表、磁盘空间。S0 自检不过，后面都不跑。
  S1 主结果：三个网络 × 三个种子 × 47 个任务。自检：每次规划与 E50 同网络同种子逐个相同（架数、海拔、档位）。
  S2 消融（v3rank2）：现规划器、只加档、只并入（各三个种子），低处优先、去掉网络级。自检：低处优先与 E50 逐个相同。
  S3 不改结果的提速（v3rank2 三个种子）：2 架 DP 也放显卡；再加 2 架静态判定（某一步没有任何一对能覆盖并连回基站，
     就跳过先试 2 架；1 架同理）。自检：两种都与 S1 逐个相同（含方案）。
  S4 验证集选改进：35 个带老师标签的验证任务上比 tm、上限 300（加 16 倍档）、并入低处优先、三种子平均图、后两者合用；
     按事先定死的规则选一个（见 pick 函数），只在 47 个测试任务上跑一次。另在验证集上扫一条质量-时间权衡曲线。
  S5 分架数计时（最终实现 = 2、3 架 DP 都在显卡 + 静态判定）：测试组、难题组全部场景，两个 R；再按剩余时间做其他地形组。
     自检：最终实现与 gpu3 逐个相同。
  S7 完美排序上限：用老师的逐格下界代替网络的 3 架图出候选，看排序完美时能在哪一档排出、多快、多好。
  S8 高质量模式（三个种子各排一次取最好）+ 统计检验（配对差的自助法置信区间、符号秩检验）。
  S6 其他地形组的 3 架任务：先规划，再用老师（E42 的设置）算参照；占剩余时间的一半。
  S9 收紧 47 个参照：有界的任务按差距从大到小，用更大的老师（smax 768、6 轮）重算，今晚所有规划方案都当已知上界；
     一直做到截止时间。写出 ref3_tight.csv（不动原来的 ref3.csv），并按新参照重算主结果。
每段的汇总首行、末行都是一句：自检通过 / 自检不通过：哪一项 / 无自检项。早上的总报告第一行汇总全部。

运行（PowerShell，整行粘贴）
  冒烟（每段只用 1~3 个任务，约 20~30 分钟，最后一行应是“自检通过”）：
    cd D:\papermeeting2; python src\e55_overnight.py --quick
  正式（默认到明天 11:30 收尾）：
    cd D:\papermeeting2; python src\e55_overnight.py
其他：--until 11:30；--only "S1,S2"；--skip "S6"；--force（全部重跑）。回传 results\pack_e55.zip（冒烟是 pack_e55_quick.zip）。
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
RES = ROOT / "results"
TDS = ROOT / "data" / "teacher3_ds"
REF = RES / "60_e42_exact3_more" / "ref3.csv"
GDIR = RES / "45_e27_final" / "gpu"
C27 = RES / "45_e27_final" / "cache"
NAN = float("nan")
pc = time.perf_counter
TM = dict(mult3=(1, 2, 4, 8), role3=False, cap3=200, merge3=True)
CUR = dict(mult3=(1, 2), role3=False, cap3=0, merge3=False)
TIER = dict(mult3=(1, 2, 4, 8), role3=False, cap3=200, merge3=False)
MERGE = dict(mult3=(1, 2), role3=False, cap3=0, merge3=True)
C300 = dict(mult3=(1, 2, 4, 8, 16), role3=False, cap3=300, merge3=True)
NETS = ("v3rank2", "v3rank3u", "v3rank3t")
CACHE = {"v3rank2": C27, "v3rank3u": RES / "61_eval3_v3rank3u" / "cache", "v3rank3t": RES / "61_eval3_v3rank3t" / "cache"}
E50SRC = {"v3rank2": (RES / "67_e50_ctrl", "old"), "v3rank3t": (RES / "67_e50_ctrl", "new"),
          "v3rank3u": (RES / "67_e50_ctrl_v3rank3u", "new"), "low": (RES / "67_e50_ctrl", "low")}
OOD = ("gentle", "rugged", "real_mid", "real_rugged")
VAL_IDS = "240-269,6000-6799"
STAGES = [("S0", "开跑检查"), ("S1", "主结果：三个网络 × 三个种子"), ("S2", "消融"), ("S3", "不改结果的提速"),
          ("S4", "验证集选改进 + 权衡曲线"), ("S5", "分架数计时（最终实现）"), ("S7", "完美排序上限"),
          ("S8", "高质量模式 + 统计检验"), ("S6", "其他地形组的 3 架：规划 + 老师参照"), ("S9", "收紧 47 个参照")]
ST_KEYS = ("mk", "nf1", "nf2", "c3", "d3", "r3", "nf3", "ref", "chk")
FIELDS = (["cfg", "seed", "variant", "scene", "R", "nf", "joint", "lvl", "ok", "t", "online", "t_reg", "tf", "t_vis", "t_pre",
           "t_cert", "nfs", "n3max", "path"] + [f"st_{k}" for k in ST_KEYS])
LOWU = [0.0]


def out_dir(quick):
    return RES / ("71_e55_night_quick" if quick else "71_e55_night")


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else NAN
    except (TypeError, ValueError):
        return NAN


def read_csv(f):
    if not Path(f).exists():
        return []
    with open(f, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def append(f, fields, row):
    new = not Path(f).exists()
    with open(f, "a", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow(row)


def q(a, p):
    a = [x for x in a if math.isfinite(x)]
    return float(np.percentile(a, p)) if a else NAN


def key(r):
    return (int(r["scene"]), float(r["R"]))


def parse_ranges(s):
    ids = []
    for part in s.split(","):
        part = part.strip()
        if part:
            a, b = (part.split("-") + [part])[:2]
            ids += list(range(int(a), int(b) + 1))
    return ids


# ================================================================== 段的记录
class Stage:
    def __init__(self, name, quick, until):
        self.name, self.quick, self.until = name, quick, until
        self.dir = out_dir(quick) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.L, self.checks, self.notes, self.errors = [], [], [], 0
        self.state = "done"

    def log(self, s):
        print(s, flush=True)
        self.L.append(s)

    def check(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        self.log(f"  [自检] {name}：{'通过' if ok else '不通过'}" + (f"（{detail}）" if detail else ""))

    def partial(self, note):
        self.state = "partial"
        self.notes.append(note)
        self.log(f"  [到点] {note}")

    def left(self):
        return self.until - time.time()

    def verdict(self):
        if not self.checks:
            return "无自检项"
        bad = [f"{n}（{d}）" if d else n for n, ok, d in self.checks if not ok]
        return "自检通过" if not bad else "自检不通过：" + "；".join(bad)

    def finish(self, state=None):
        self._fin = True
        if state:
            self.state = state
        v = self.verdict()
        if self.errors:
            self.notes.append(f"出错 {self.errors} 次（详见 log.txt）")
        txt = [v, f"E55 {self.name}  {time.strftime('%Y-%m-%d %H:%M:%S')}"] + self.L + [v]
        (self.dir / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
        st = dict(state=self.state, check=("none" if not self.checks else ("pass" if all(ok for _, ok, _ in self.checks) else "fail")),
                  verdict=v, note="；".join(self.notes), time=time.strftime("%Y-%m-%d %H:%M:%S"))
        (self.dir / "status.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")


def load_status(quick, name):
    f = out_dir(quick) / name / "status.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None


# ================================================================== 模块（子进程里才导入）
def mods():
    import e9b_learned_joint as B9
    import e14_repair as R14
    import e15_final_eval as F
    import e20_eval_v3 as E20
    import e27_final_eval as E27
    import e45_eval3 as E45
    import e48_planner3 as P48
    import e53_timing3 as E53
    import gpu_fleet as GF
    import v3_common as V
    M = SimpleNamespace(B9=B9, R14=R14, F=F, E20=E20, E27=E27, E45=E45, P48=P48, E53=E53, GF=GF, V=V)
    if not getattr(P48, "_e55_mt", None):                       # 并入低处优先候选：LOWU[0] > 0 时生效，否则与原函数相同
        orig = P48.make_top

        def make_top(Vn, near, z, role, bsm):
            t0 = orig(Vn, near, z, role, bsm)
            f = LOWU[0]
            if f <= 0:
                return t0
            tl = orig(np.tile(-z, (len(Vn), 1)), near, z, False, None)
            return lambda k, b: np.union1d(t0(k, b), tl(k, max(2, int(round(b * f)))))

        P48._e55_mt = orig
        P48.make_top = make_top
    return M


def avg_scores(ds):
    d0 = ds[0]
    if isinstance(d0, dict):
        return {k: avg_scores([d[k] for d in ds]) for k in d0}
    if isinstance(d0, np.ndarray) and d0.dtype.kind == "f":
        return np.mean(np.stack(ds), axis=0).astype(d0.dtype)
    return d0


def cert_feasible(lb, bits, bb, need, A, xp="numpy", torch=None, dev=None):
    """一步的静态判定（同 B9.feas_cost 的口径，在全部节点上）：返回 (有没有可行的 1 架, 有没有可行的 2 架)。"""
    lb = np.asarray(lb) > 0
    x = np.asarray(bits, np.uint64) & ~np.uint64(bb)
    c = np.bitwise_count(x).astype(np.float32)
    cb = float(np.bitwise_count(np.uint64(bb)))
    need = float(need)
    one = bool(np.any(lb & (cb + c >= need)))
    X = ((x[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(np.float32)
    if xp == "torch":
        Xt, ct, lt = torch.as_tensor(X, device=dev), torch.as_tensor(c, device=dev), torch.as_tensor(lb, device=dev)
        cov = ((cb + ct[:, None] + ct[None, :] - Xt @ Xt.T) >= need - 0.5) & ~torch.eye(len(c), dtype=torch.bool, device=dev)
        conn = (lt[:, None] & lt[None, :]) | ((lt[:, None] | lt[None, :]) & A)
        two = bool((cov & conn).any().item())
    else:
        cov = (cb + c[:, None] + c[None, :] - X @ X.T) >= need - 0.5
        np.fill_diagonal(cov, False)
        conn = (lb[:, None] & lb[None, :]) | ((lb[:, None] | lb[None, :]) & A)
        two = bool(np.any(cov & conn))
    return one, two


# ================================================================== 一次规划
class Runner:
    def __init__(self, M, xp, chunk=1 << 24):
        self.M, self.xp, self.chunk = M, xp, chunk
        self._pre, self._cache = {}, {}
        import torch
        self.torch, self.dev = torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def pre(self, idx):
        if idx not in self._pre:
            if len(self._pre) > 64:
                self._pre.clear()
            self._pre[idx] = self.M.E27.load_pre(GDIR, idx)
        return self._pre[idx]

    def cache(self, d, idx):
        k = (str(d), idx)
        if k not in self._cache:
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[k] = self.M.E20.read_npz(Path(d) / f"terrain_{idx:04d}.npz")
        return self._cache[k]

    def scores(self, ctx, idx, R, src):
        M = self.M
        if src["kind"] == "low":
            p0 = M.B9.Plan(ctx, 64)
            Lz = np.tile(-p0.z, (len(ctx.W), 1))
            return {"V": {nf: Lz for nf in M.V.NFS}}, (None, None, p0.near), 0.0, 0.0
        c = self.cache(src["cache"], idx)
        seeds = src["seeds"]
        if c is None or any(f"v64_s{s}" not in c for s in seeds):
            raise RuntimeError(f"terrain_{idx:04d} 缺网络分数 {src['cache']} 种子 {seeds}")
        scs = [M.E27.scores(c, s, R) for s in seeds]
        sc = scs[0] if len(scs) == 1 else avg_scores(scs)
        if src["kind"] == "oracle":
            sc = dict(sc)
            Vd = dict(sc["V"])
            Vd[3] = src["v3fn"](ctx)
            sc["V"] = Vd
        t0 = pc()
        regs = M.F.regions(ctx, 64, sc["cs"], sc["rs"], sc["prob"], M.P48.OPT["B"], M.P48.OPT["theta"])
        t_reg = pc() - t0
        tfs = [fnum(c[f"tf_s{s}"]) for s in seeds if f"tf_s{s}" in c]
        return sc, regs, t_reg, (float(np.sum(tfs)) if tfs else NAN)

    def cert(self, ctx, pre):
        M = self.M
        plan = M.E27.GPlan(ctx, 64, pre)
        n = len(plan.z)
        A = np.asarray(plan.AF)
        if A.shape != (n, n):
            try:
                A = np.unpackbits(A, axis=1)[:, :n]
            except Exception:
                return tuple(M.V.NFS)
            if A.shape != (n, n):
                return tuple(M.V.NFS)
        allv = np.arange(n)
        gpu = self.dev.type == "cuda"
        At = self.torch.as_tensor(A > 0, device=self.dev) if gpu else (A > 0)
        bad1 = bad2 = False
        for k in range(len(ctx.W)):
            lb, bits, bb, need = plan.step_data(allv, k)
            one, two = cert_feasible(lb, bits, bb, need, At, "torch" if gpu else "numpy", self.torch, self.dev)
            bad1, bad2 = bad1 or not one, bad2 or not two
            if bad1 and bad2:
                break
        return tuple(nf for nf in M.V.NFS if not ((nf == 1 and bad1) or (nf == 2 and bad2)))

    def run(self, idx, R, src, variant="gpu3", var=TM, fl=None, opt=None, lowu=0.0):
        M = self.M
        ctx = M.B9.Ctx(idx)
        pre = self.pre(idx)
        sc, regs, t_reg, tf = self.scores(ctx, idx, R, src)
        nfg = (3,) if variant == "gpu3" else (2, 3)
        M.GF.install(M.B9, M.R14, "gpu", nfg, self.xp, self.chunk)
        M.P48.CAP_MERGE[0] = var["cap3"] or 200
        LOWU[0] = lowu
        ST = {k: 0.0 for k in M.E53.STAGES}
        nfs0, used, tcert = M.V.NFS, None, 0.0
        t0 = pc()
        try:
            if variant == "cert":
                tc = pc()
                used = self.cert(ctx, pre)
                tcert = pc() - tc
                M.V.NFS = used
            r, path = M.E53.plan3_timed(ctx, R, sc, regs, opt or M.P48.OPT, fl or dict(M.E27.FL0),
                                        lambda c: M.E27.GPlan(c, 64, pre), dict(var), ST)
        finally:
            M.V.NFS = nfs0
            LOWU[0] = 0.0
            M.GF.install(M.B9, M.R14, "cpu", (), self.xp, self.chunk)
        t = pc() - t0
        row = dict(scene=idx, R=float(R), nf=int(r.get("nf", 4)), joint=fnum(r.get("joint")), lvl=r.get("lvl", ""),
                   ok=r.get("ok", ""), t=t, t_reg=t_reg, tf=tf, t_vis=fnum(pre.get("t_vis")), t_pre=fnum(pre.get("t_pre")),
                   t_cert=tcert, nfs="".join(map(str, used)) if used else "", n3max=r.get("n3max", 0),
                   path=hashlib.md5(np.ascontiguousarray(path, np.int32).tobytes()).hexdigest()[:12] if path is not None else "")
        extra = sum(x for x in (tf, row["t_vis"], row["t_pre"]) if math.isfinite(x))
        row["online"] = t + t_reg + 0.5 * extra
        for s_ in ST_KEYS:
            row[f"st_{s_}"] = ST.get(s_, 0.0)
        return row, path


def gpu_setup(S, M, n_self=120):
    xp, why = M.GF.make_torch("cuda")
    if xp is None:
        S.check("显卡后端", False, why)
        return None
    M.GF.uninstall(M.B9, M.R14)
    good, msg = M.GF.selftest(xp, M.B9.dp_fleet, M.B9.feas_cost, M.R14.advance, n_self, 0, log=lambda s: None)
    S.log(f"  显卡 3 架 DP 随机小实例对拍：{msg}")
    if not good:
        S.check("显卡 3 架 DP 随机小实例对拍", False, msg)
        return None
    return xp


def run_jobs(S, RN, jobs, fname="runs.csv", save_traj=True):
    path = S.dir / fname
    X = read_csv(path)
    done = {(r["cfg"], r["seed"], r["variant"], r["scene"], r["R"]) for r in X}
    todo = [j for j in jobs if (j["cfg"], str(j["seed"]), j["variant"], str(j["idx"]), str(float(j["R"]))) not in done]
    S.log(f"  要跑 {len(todo)} 次规划（已有 {len(jobs) - len(todo)} 次）")
    t0 = pc()
    for n, j in enumerate(todo):
        if S.left() <= 0:
            S.partial(f"{fname} 还有 {len(todo) - n} 次没跑")
            break
        try:
            row, pth = RN.run(j["idx"], j["R"], j["src"], j["variant"], j.get("var", TM), j.get("fl"), j.get("opt"), j.get("lowu", 0.0))
            row.update(cfg=j["cfg"], seed=j["seed"], variant=j["variant"])
            append(path, FIELDS, row)
            X.append({k: str(row.get(k, "")) for k in FIELDS})
            if save_traj and pth is not None and row["nf"] == 3:
                d = out_dir(S.quick) / "traj" / f"{S.name}_{j['cfg'].replace(':', '_')}_s{j['seed']}_{j['variant']}"
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"{j['idx']:04d}_{int(j['R'])}.npy", np.asarray(pth, np.int32))
        except Exception:
            S.errors += 1
            print(f"    出错 {j['cfg']} s{j['seed']} {j['variant']} terrain_{j['idx']:04d} R={float(j['R']):g}：\n{traceback.format_exc()[-800:]}", flush=True)
        if (n + 1) % 25 == 0 or n + 1 == len(todo):
            el = (pc() - t0) / 60
            print(f"    {n + 1}/{len(todo)}，已用 {el:.1f} 分钟，还要约 {el / (n + 1) * (len(todo) - n - 1):.0f} 分钟", flush=True)
    return X


def pick(X, cfg, seed=None, variant=None):
    return {key(r): r for r in X if r["cfg"] == cfg and (seed is None or r["seed"] == str(seed)) and (variant is None or r["variant"] == variant)}


def vals_of(rows):
    return {k: (fnum(r["joint"]) if r["nf"] == "3" else NAN) for k, r in rows.items()}


def qline(M, name, rows, ref):
    rr = {k: v for k, v in ref.items() if k in rows}
    if not rr:
        return f"  {name}：没有结果"
    tt = [fnum(r["online"]) for r in rows.values()]
    st = M.E45.stats(vals_of(rows), rr, {k: r["lvl"] for k, r in rows.items()}, tt)
    return M.E45.fmt(name, st) + f"（在线）；在线 90 分位 {q(tt, 90):.2f} s、最长 {q(tt, 100):.2f} s"


def bestof(dd, ref):
    out = {}
    for k in ref:
        v = [d[k] for d in dd if k in d and math.isfinite(d[k])]
        out[k] = min(v) if v else NAN
    return out


def same_rows(A, B, with_path=False):
    """A、B：{任务: 行}。返回 (相同个数, 可比个数, 不同的任务)。"""
    n, ok, bad = 0, 0, []
    for k, a in A.items():
        b = B.get(k)
        if b is None:
            continue
        n += 1
        ja, jb = fnum(a["joint"]), fnum(b["joint"])
        same = (int(a["nf"]) == int(b["nf"]) and a.get("lvl", "") == b.get("lvl", "")
                and ((not math.isfinite(ja) and not math.isfinite(jb)) or abs(ja - jb) < 1e-3))
        if with_path:
            same = same and a.get("path", "") == b.get("path", "")
        ok += same
        if not same:
            bad.append(f"{k[0]}:{k[1]:g}" if isinstance(k[1], float) else f"{k[0][0]}:{k[0][1]:g}")
    return ok, n, bad


def lvl_line(rows):
    cnt = {}
    for r in rows.values():
        if r["nf"] == "3":
            cnt[r["lvl"]] = cnt.get(r["lvl"], 0) + 1
    return "，".join(f"{lv} {cnt[lv]}" for lv in sorted(cnt))


def ref47(quick, n_quick=2):
    ref = {}
    for r in read_csv(REF):
        ref[(int(r["scene"]), float(r["R"]))] = (fnum(r["lo"]), fnum(r["hi"]), r.get("exact", ""))
    if quick:
        ref = dict(list(ref.items())[:n_quick])
    return ref


def net_src(net, s):
    return dict(kind="net", cache=CACHE[net], seeds=[s])


def seeds_ok(RN, net, ids, seeds):
    return [s for s in seeds if all((lambda d: d is not None and f"v64_s{s}" in d)(RN.cache(CACHE[net], i)) for i in ids)]


# ================================================================== S0
def s0(S):
    M = mods()
    import torch
    S.log(f"  torch {torch.__version__}，显卡 {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '无'}；"
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '未设')}")
    xp = gpu_setup(S, M, 30 if S.quick else 120)
    if xp is not None:
        S.check("显卡 3 架 DP 随机小实例对拍", True)
    free = shutil.disk_usage(ROOT).free / 1e9
    S.check("磁盘剩余 ≥ 5 GB", free >= 5, f"剩 {free:.1f} GB")
    ref = ref47(S.quick)
    ids = sorted({k[0] for k in ref})
    miss = [i for i in ids if not M.E27.gpu_ok(GDIR / f"terrain_{i:04d}.npz")]
    if miss:
        S.log(f"  GPU 整表缺 {len(miss)} 个场景，现算")
        M.E27.phase_g(miss, GDIR, "cuda", False)
    for net in NETS:
        have = []
        for s in (0, 1, 2):
            ok = all((lambda d: d is not None and f"v64_s{s}" in d)(M.E20.read_npz(CACHE[net] / f"terrain_{i:04d}.npz")) for i in ids)
            if ok:
                have.append(s)
        S.log(f"  {net}：有网络分数的种子 {have}")
    S.log(f"  47 个任务的参照表 {REF}：{len(ref)} 行")


# ================================================================== S1
def s1(S):
    M = mods()
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = Runner(M, xp)
    ref = ref47(S.quick)
    ids = sorted({k[0] for k in ref})
    nets = ["v3rank2"] if S.quick else list(NETS)
    jobs = []
    for net in nets:
        for s in seeds_ok(RN, net, ids, [0] if S.quick else [0, 1, 2]):
            jobs += [dict(cfg=f"{net}:tm", seed=s, variant="gpu3", idx=k[0], R=k[1], src=net_src(net, s)) for k in ref]
    X = run_jobs(S, RN, jobs)
    S.log("【主结果】规划器 tm，显卡 3 架 DP，单进程、整表口径；至少差 = 方案 − 参照上；在线 = 规划 + 角色区域 + （网络 + 基站视域 + 整表）÷ 2")
    for net in nets:
        per = []
        for s in (0, 1, 2):
            rows = pick(X, f"{net}:tm", s)
            if rows:
                S.log(qline(M, f"{net} 种子{s}", rows, ref))
                per.append(vals_of(rows))
        if len(per) > 1:
            S.log(M.E45.fmt(f"{net} 三种子最好", M.E45.stats(bestof(per, ref), ref)))
    S.log("【在哪一档排出】")
    for net in nets:
        for s in (0, 1, 2):
            rows = pick(X, f"{net}:tm", s)
            if rows:
                S.log(f"  {net} 种子{s}：{lvl_line(rows)}")
    for net in nets:
        d, rk = E50SRC[net]
        e50 = {key(r): r for r in read_csv(d / "runs.csv") if r.get("rank") == rk}
        for s in (0, 1, 2):
            rows = pick(X, f"{net}:tm", s)
            if not rows:
                continue
            B = {k: r for k, r in {key(r): r for r in read_csv(d / "runs.csv") if r.get("rank") == rk and r.get("seed") == str(s)}.items()}
            ok, n, bad = same_rows(rows, B)
            S.check(f"{net} 种子{s} 与 E50 逐个相同", n > 0 and ok == n, f"{ok}/{n}" + (f"，不同：{'，'.join(bad[:6])}" if bad else ""))


# ================================================================== S2
def s2(S):
    M = mods()
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = Runner(M, xp)
    ref = ref47(S.quick)
    ids = sorted({k[0] for k in ref})
    seeds = seeds_ok(RN, "v3rank2", ids, [0] if S.quick else [0, 1, 2])
    jobs = []
    for nm, var in (("cur", CUR), ("tier", TIER), ("merge", MERGE)):
        for s in seeds:
            jobs += [dict(cfg=f"v3rank2:{nm}", seed=s, variant="gpu3", var=var, idx=k[0], R=k[1], src=net_src("v3rank2", s)) for k in ref]
    jobs += [dict(cfg="low:tm", seed=0, variant="gpu3", idx=k[0], R=k[1], src=dict(kind="low")) for k in ref]
    jobs += [dict(cfg="nonet:tm", seed=0, variant="gpu3", idx=k[0], R=k[1], src=net_src("v3rank2", seeds[0] if seeds else 0),
                  fl=dict(M.E27.FL0, net=False)) for k in ref]
    X = run_jobs(S, RN, jobs)
    X1 = read_csv(out_dir(S.quick) / "S1" / "runs.csv")
    S.log("【消融】网络 v3rank2；同一口径（单进程、整表、显卡 3 架 DP）")
    for s in seeds:
        rows = pick(X1, "v3rank2:tm", s)
        if rows:
            S.log(qline(M, f"tm（S1）种子{s}", rows, ref))
    for nm, title in (("cur", "现规划器"), ("tier", "只加档"), ("merge", "只并入")):
        for s in seeds:
            rows = pick(X, f"v3rank2:{nm}", s)
            if rows:
                base = pick(X1, "v3rank2:tm", s)
                d = np.array([fnum(rows[k]["joint"]) - fnum(base[k]["joint"]) for k in rows if k in base
                              and rows[k]["nf"] == "3" and base[k]["nf"] == "3"])
                S.log(qline(M, f"{title} 种子{s}", rows, ref) + (f"；比 tm 平均 {d.mean():+.2f} m" if len(d) else ""))
    for cfg, title in (("low:tm", "低处优先（不用学习）"), ("nonet:tm", "去掉网络级")):
        rows = pick(X, cfg, 0)
        if rows:
            S.log(qline(M, title, rows, ref) + f"；档位 {lvl_line(rows)}")
    d, rk = E50SRC["low"]
    B = {key(r): r for r in read_csv(d / "runs.csv") if r.get("rank") == rk and r.get("seed") == "0"}
    rows = pick(X, "low:tm", 0)
    if rows:
        ok, n, bad = same_rows(rows, B)
        S.check("低处优先与 E50 逐个相同", n > 0 and ok == n, f"{ok}/{n}" + (f"，不同：{'，'.join(bad[:6])}" if bad else ""))
    e39 = read_csv(RES / "57_e39_three_fix" / "runs.csv")
    for s in seeds:
        rows = pick(X, "v3rank2:cur", s)
        B = {key(r): r for r in e39 if r.get("method") == f"fin_s{s}"}
        if rows and B:
            ok, n, _ = same_rows(rows, B)
            S.log(f"  参考：现规划器种子{s} 与 E39 fin_s{s} 相同 {ok}/{n}（E39 若用的是旧版规划器会有差，不算自检）")


# ================================================================== S3
def s3(S):
    M = mods()
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = Runner(M, xp)
    ref = ref47(S.quick)
    ids = sorted({k[0] for k in ref})
    seeds = seeds_ok(RN, "v3rank2", ids, [0] if S.quick else [0, 1, 2])
    jobs = []
    for v in ("gpu23", "cert"):
        for s in seeds:
            jobs += [dict(cfg="v3rank2:tm", seed=s, variant=v, idx=k[0], R=k[1], src=net_src("v3rank2", s)) for k in ref]
    X = run_jobs(S, RN, jobs, save_traj=False)
    X1 = read_csv(out_dir(S.quick) / "S1" / "runs.csv")
    S.log("【提速】网络 v3rank2；gpu3 = S1；gpu23 = 2 架 DP 也放显卡；cert = gpu23 + 2 架静态判定")
    for s in seeds:
        base = pick(X1, "v3rank2:tm", s, "gpu3")
        for v, title in (("gpu23", "2、3 架 DP 都在显卡"), ("cert", "再加静态判定")):
            rows = pick(X, "v3rank2:tm", s, v)
            if not rows:
                continue
            ok, n, bad = same_rows(rows, base, with_path=True)
            S.check(f"种子{s} {title}与 S1 逐个相同（含方案）", n > 0 and ok == n, f"{ok}/{n}" + (f"，不同：{'，'.join(bad[:6])}" if bad else ""))
            tb = [fnum(r["online"]) for r in base.values()]
            tt = [fnum(r["online"]) for r in rows.values()]
            line = (f"  种子{s} {title}：在线 中位 {q(tt, 50):.2f} s、90 分位 {q(tt, 90):.2f} s（gpu3 是 {q(tb, 50):.2f}、{q(tb, 90):.2f}）；"
                    f"先试 1、2 架 平均 {np.mean([fnum(r['st_nf1']) + fnum(r['st_nf2']) for r in rows.values()]):.2f} s")
            if v == "cert":
                trig = sum(1 for r in rows.values() if r["nfs"] and "2" not in r["nfs"])
                tc = [fnum(r["t_cert"]) for r in rows.values()]
                line += f"；静态判定跳过 2 架 {trig}/{len(rows)} 次，判定本身 中位 {q(tc, 50):.3f} s"
            S.log(line)


# ================================================================== S4
def val_tasks(M, quick):
    out = []
    for i in parse_ranges(VAL_IDS):
        f = TDS / f"terrain_{i:04d}.npz"
        if not f.exists():
            continue
        nf = M.V.scene_nf(i)
        with np.load(f) as z:
            for R in M.V.REACH:
                if nf.get(R, 0) >= 3 and f"opt3_R{R}" in z.files:
                    out.append((i, float(R), float(z[f"opt3_R{R}"])))
    return out[:3] if quick else out


VAL_CFGS = [("tm", TM, 0.0, "seeds"), ("c300", C300, 0.0, "seeds"), ("lowu", TM, 0.5, "seeds"), ("ens", TM, 0.0, "ens"),
            ("lowu_ens", TM, 0.5, "ens")]
VNAME = {"tm": "tm（现在）", "c300": "上限 300 + 16 倍档", "lowu": "并入低处优先", "ens": "三种子平均图", "lowu_ens": "并入低处优先 + 平均图"}
PARETO = [("p_cur", CUR, None), ("p_t124", dict(TM, mult3=(1, 2, 4)), None), ("p_c100", dict(TM, cap3=100), None),
          ("p_c150", dict(TM, cap3=150), None), ("p_c250", dict(TM, cap3=250), None), ("p_ref0", TM, "noref"),
          ("p_ref1", TM, 1)]


def pick_rule(stats):
    """事先定死的选法：验证集在线中位 ≤ 2.5 s 的里面，90 分位（排不出记 20 m）比 tm 低 0.05 m 以上才换；
    90 分位相差不到 0.05 m 时，中位低 0.05 m 以上才换。tm 排第一，平局不换。"""
    best = "tm"
    for c in [c for c in stats if c != "tm"]:
        a, b = stats[c], stats[best]
        if a["tmed"] > 2.5:
            continue
        if a["p90"] < b["p90"] - 0.05 or (abs(a["p90"] - b["p90"]) <= 0.05 and a["med"] < b["med"] - 0.05):
            best = c
    return best


def s4(S):
    M = mods()
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    import torch
    VT = val_tasks(M, S.quick)
    S.log(f"  验证任务 {len(VT)} 个（{VAL_IDS} 里要 3 架、有老师标签的；参照 = 老师的最好值）")
    if not VT:
        S.log("  没有验证任务，跳过")
        return
    vids = sorted({t[0] for t in VT})
    miss = [i for i in vids if not M.E27.gpu_ok(GDIR / f"terrain_{i:04d}.npz")]
    if miss:
        M.E27.phase_g(miss, GDIR, "cuda", False)
    vc = out_dir(False) / "cache_val_v3rank2"
    vc.mkdir(parents=True, exist_ok=True)
    M.E27.TAG = "v3rank2"
    M.E27.phase_a({i: {0, 1, 2} for i in vids}, vc, torch.device("cuda"), 16, False)
    torch.cuda.empty_cache()
    RN = Runner(M, xp)
    vref = {(i, R): (NAN, opt, "") for i, R, opt in VT}
    seeds = [0] if S.quick else [0, 1, 2]
    jobs = []
    for nm, var, lowu, mode in (VAL_CFGS[:2] + VAL_CFGS[3:4] if S.quick else VAL_CFGS):
        if mode == "ens":
            jobs += [dict(cfg=f"val:{nm}", seed=9, variant="gpu3", var=var, lowu=lowu, idx=i, R=R,
                          src=dict(kind="ens", cache=vc, seeds=[0, 1, 2])) for i, R, _ in VT]
        else:
            for s in seeds:
                jobs += [dict(cfg=f"val:{nm}", seed=s, variant="gpu3", var=var, lowu=lowu, idx=i, R=R,
                              src=dict(kind="net", cache=vc, seeds=[s])) for i, R, _ in VT]
    X = run_jobs(S, RN, jobs, "runs_val.csv", save_traj=False)
    stats = {}
    S.log("【验证集】至少差 = 方案 − 老师最好值；排不出的选配置时记 20 m")
    for nm, _, _, _ in VAL_CFGS:
        rows = [r for r in X if r["cfg"] == f"val:{nm}"]
        if not rows:
            continue
        g = np.array([fnum(r["joint"]) - vref[key(r)][1] if r["nf"] == "3" else 20.0 for r in rows])
        tt = [fnum(r["online"]) for r in rows]
        stats[nm] = dict(p90=float(np.percentile(g, 90)), med=float(np.median(g)), tmed=q(tt, 50), n=len(rows))
        S.log(f"  {VNAME[nm]}：{len(rows)} 次，至少差 中位 {stats[nm]['med']:.2f}、90 分位 {stats[nm]['p90']:.2f} m，"
              f"排不出 {sum(r['nf'] != '3' for r in rows)}；在线 中位 {stats[nm]['tmed']:.2f} s、90 分位 {q(tt, 90):.2f} s")
    if "tm" not in stats:
        S.log("  tm 没有结果，不选")
        return
    ch = pick_rule(stats)
    S.log(f"【选定】{VNAME[ch]}（规则见脚本 pick_rule：在线中位 ≤ 2.5 s，90 分位比 tm 低 0.05 m 以上才换）")
    (S.dir / "chosen.json").write_text(json.dumps(dict(chosen=ch, stats=stats), ensure_ascii=False), encoding="utf-8")
    if not S.quick and S.left() > 0:
        pj = []
        for nm, var, how in PARETO:
            fl = dict(M.E27.FL0, ref=False) if how == "noref" else None
            opt = dict(M.P48.OPT, ref_iter=how) if isinstance(how, int) else None
            pj += [dict(cfg=f"val:{nm}", seed=0, variant="gpu3", var=var, fl=fl, opt=opt, idx=i, R=R,
                        src=dict(kind="net", cache=vc, seeds=[0])) for i, R, _ in VT]
        X = run_jobs(S, RN, pj, "runs_val.csv", save_traj=False)
        S.log("【质量-时间权衡曲线】验证集，种子 0；每行：至少差 中位 / 90 分位，在线 中位 / 90 分位")
        for nm, title in (("p_cur", "现规划器（1、2 倍档，不并入）"), ("p_t124", "1、2、4 倍档"), ("p_c100", "1~8 倍档，上限 100"),
                          ("p_c150", "上限 150"), ("tm", "上限 200（tm）"), ("p_c250", "上限 250"), ("c300", "上限 300 + 16 倍档"),
                          ("p_ref0", "tm 不精修"), ("p_ref1", "tm 精修 1 轮")):
            rows = [r for r in X if r["cfg"] == f"val:{nm}" and r["seed"] == "0"]
            if rows:
                g = np.array([fnum(r["joint"]) - vref[key(r)][1] if r["nf"] == "3" else 20.0 for r in rows])
                tt = [fnum(r["online"]) for r in rows]
                S.log(f"  {title}：{np.median(g):.2f} / {np.percentile(g, 90):.2f} m；{q(tt, 50):.2f} / {q(tt, 90):.2f} s；排不出 {sum(r['nf'] != '3' for r in rows)}")
    if ch != "tm":
        ref = ref47(S.quick)
        nm, var, lowu, mode = [c for c in VAL_CFGS if c[0] == ch][0]
        tj = []
        if mode == "ens":
            tj += [dict(cfg=f"test:{ch}", seed=9, variant="gpu3", var=var, lowu=lowu, idx=k[0], R=k[1],
                        src=dict(kind="ens", cache=C27, seeds=[0, 1, 2])) for k in ref]
        else:
            for s in seeds:
                tj += [dict(cfg=f"test:{ch}", seed=s, variant="gpu3", var=var, lowu=lowu, idx=k[0], R=k[1], src=net_src("v3rank2", s)) for k in ref]
        X = run_jobs(S, RN, tj)
        X1 = read_csv(out_dir(S.quick) / "S1" / "runs.csv")
        S.log(f"【测试集，只跑这一次】{VNAME[ch]} 对 tm（v3rank2）")
        for s in (seeds if mode != "ens" else [9]):
            rows = pick(X, f"test:{ch}", s)
            if rows:
                S.log(qline(M, f"{ch} 种子{s}", rows, ref))
        for s in seeds:
            rows = pick(X1, "v3rank2:tm", s)
            if rows:
                S.log(qline(M, f"tm 种子{s}", rows, ref))


# ================================================================== S5
def s5(S):
    M = mods()
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = Runner(M, xp)
    groups = [("test", "hard")] + ([] if S.quick else [OOD])
    allrows = []
    for gi, gs in enumerate(groups):
        sl = M.F.scene_list(list(gs), S.quick)
        if S.quick:
            sl = sl[:2]
        ids = [i for _, i, _ in sl]
        miss = [i for i in ids if not M.E27.gpu_ok(GDIR / f"terrain_{i:04d}.npz")]
        if miss:
            M.E27.phase_g(miss, GDIR, "cuda", False)
        jobs = []
        for g, i, Rs in sl:
            d = RN.cache(C27, i)
            if d is None or "v64_s0" not in d:
                continue
            for R in Rs:
                for v in ("gpu3", "cert"):
                    jobs.append(dict(cfg=f"time:{g}", seed=0, variant=v, idx=i, R=float(R), src=net_src("v3rank2", 0)))
        if gi > 0:
            S.until = min(S.until, time.time() + 3600)          # 其他地形组最多 1 小时
        S.log(f"  {'、'.join(gs)}：{len(sl)} 个场景，{len(jobs)} 次规划")
        X = run_jobs(S, RN, jobs, save_traj=False)
    X = read_csv(S.dir / "runs.csv")
    S.log("【分架数计时】网络 v3rank2 种子 0；最终实现 = 2、3 架 DP 都在显卡 + 静态判定；对照 gpu3 = 只有 3 架在显卡；单位 s")
    for g in sorted({r["cfg"] for r in X}):
        for nf in ("1", "2", "3", "4"):
            a = [r for r in X if r["cfg"] == g and r["variant"] == "cert" and r["nf"] == nf]
            b = [r for r in X if r["cfg"] == g and r["variant"] == "gpu3" and r["nf"] == nf]
            if a:
                ta, tb = [fnum(r["online"]) for r in a], [fnum(r["online"]) for r in b]
                S.log(f"  {g[5:]} {nf if nf != '4' else '排不出'} 架：{len(a)} 个；最终实现 在线 中位 {q(ta, 50):.2f}、90 分位 {q(ta, 90):.2f}、"
                      f"最长 {q(ta, 100):.2f}；gpu3 中位 {q(tb, 50):.2f}、90 分位 {q(tb, 90):.2f}")
    A = {(key(r), r["cfg"]): r for r in X if r["variant"] == "cert"}
    B = {(key(r), r["cfg"]): r for r in X if r["variant"] == "gpu3"}
    ok, n, bad = same_rows(A, B, with_path=True)
    S.check("最终实现与 gpu3 逐个相同（含方案）", n > 0 and ok == n, f"{ok}/{n}" + (f"，不同：{'，'.join(map(str, bad[:6]))}" if bad else ""))


# ================================================================== S7
def lbcell_of(idx, R):
    for d in (RES / "60_e42_exact3_more", RES / "59_b1b_exact3"):
        f = d / "paths" / f"terrain_{idx:04d}_R{int(R)}_n3.npz"
        if f.exists():
            with np.load(f) as z:
                if "LBcell" in z.files:
                    return np.asarray(z["LBcell"], np.float64)
    return None


def s7(S):
    M = mods()
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    import e41_b1b_exact3 as E41
    RN = Runner(M, xp)
    ref = ref47(S.quick)
    jobs = []
    for k in ref:
        LB = lbcell_of(*k)
        if LB is None:
            continue

        def v3fn(ctx, LB=LB):
            n = len(ctx.nodes[64])
            cells = np.asarray(E41.cells_of(np.arange(n), ctx.nodes[64][:, :2]), int)
            Vk = -LB[:, cells]
            return np.where(np.isfinite(Vk), Vk, -1e12)

        jobs.append(dict(cfg="oracle:tm", seed=0, variant="gpu3", idx=k[0], R=k[1], src=dict(kind="oracle", cache=C27, seeds=[0], v3fn=v3fn)))
    S.log(f"  有老师逐格下界的任务 {len(jobs)}/{len(ref)} 个")
    X = run_jobs(S, RN, jobs)
    X1 = read_csv(out_dir(S.quick) / "S1" / "runs.csv")
    rows, base = pick(X, "oracle:tm", 0), pick(X1, "v3rank2:tm", 0)
    S.log("【完美排序上限】3 架候选改按老师的逐格下界排（下界越低越先取），其余同 tm；对照 v3rank2 种子 0")
    if rows:
        S.log(qline(M, "老师下界排序", rows, ref) + f"；档位 {lvl_line(rows)}")
    if base:
        S.log(qline(M, "v3rank2 种子0", base, ref) + f"；档位 {lvl_line(base)}")


# ================================================================== S8
def rankdata(a):
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    sa = a[o]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def wilcoxon_p(d):
    d = np.asarray(d, float)
    d = d[np.abs(d) > 0.01]
    n = len(d)
    if n < 6:
        return NAN
    a = np.round(np.abs(d), 6)
    r = rankdata(a)
    W = r[d > 0].sum()
    mu = n * (n + 1) / 4
    _, cnt = np.unique(a, return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - np.sum(cnt ** 3 - cnt) / 48
    if var <= 0:
        return NAN
    z = (abs(W - mu) - 0.5) / math.sqrt(var)
    return math.erfc(max(z, 0) / math.sqrt(2))


def boot_ci(d, f=np.mean, B=4000, seed=0):
    d = np.asarray(d, float)
    if len(d) < 3:
        return NAN, NAN
    rng = np.random.default_rng(seed)
    s = np.array([f(d[rng.integers(0, len(d), len(d))]) for _ in range(B)])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def s8(S):
    M = mods()
    ref = ref47(S.quick)
    od = out_dir(S.quick)
    X = read_csv(od / "S1" / "runs.csv") + read_csv(od / "S2" / "runs.csv") + read_csv(od / "S4" / "runs.csv") + read_csv(od / "S7" / "runs.csv")
    if not X:
        S.log("  没有结果可统计")
        return
    gap = lambda r: fnum(r["joint"]) - ref[key(r)][1] if r["nf"] == "3" and key(r) in ref else NAN
    S.log("【高质量模式】三个种子各排一次取最好；在线 = 三次规划 + 三次角色区域 + 三次网络 ÷ 2 + 整表 ÷ 2")
    for net in NETS:
        per = [pick(X, f"{net}:tm", s) for s in (0, 1, 2)]
        if not all(per):
            continue
        ks = set.intersection(*[set(p) for p in per]) & set(ref)
        best = {k: min([fnum(p[k]["joint"]) for p in per if p[k]["nf"] == "3"] or [NAN]) for k in ks}
        tt = [sum(fnum(p[k]["t"]) + fnum(p[k]["t_reg"]) + 0.5 * (fnum(p[k]["tf"]) if math.isfinite(fnum(p[k]["tf"])) else 0) for p in per)
              + 0.5 * (fnum(per[0][k]["t_vis"]) + fnum(per[0][k]["t_pre"])) for k in ks]
        S.log(M.E45.fmt(f"{net} 三取一", M.E45.stats(best, {k: ref[k] for k in ks})) + f"；在线 中位 {q(tt, 50):.2f}、90 分位 {q(tt, 90):.2f} s")
    S.log("【统计检验】配对差 = 前者 − 后者（海拔 m，负 = 前者更好）；只比两边都排出 3 架的；p = 符号秩检验（双侧，正态近似）")
    comps = []
    for s in (0, 1, 2):
        comps.append((f"v3rank2:tm", s, "low:tm", 0, "网络 对 低处优先"))
        comps.append((f"v3rank2:tm", s, "nonet:tm", 0, "网络 对 去掉网络级"))
        comps.append((f"v3rank2:tm", s, "v3rank2:cur", s, "tm 对 现规划器"))
        comps.append((f"v3rank3u:tm", s, "v3rank2:tm", s, "v3rank3u 对 v3rank2"))
        comps.append((f"v3rank3t:tm", s, "v3rank2:tm", s, "v3rank3t 对 v3rank2"))
    comps.append(("oracle:tm", 0, "v3rank2:tm", 0, "完美排序 对 网络"))
    ch = None
    try:
        ch = json.loads((od / "S4" / "chosen.json").read_text(encoding="utf-8"))["chosen"]
    except Exception:
        pass
    if ch and ch != "tm":
        for s in (0, 1, 2, 9):
            comps.append((f"test:{ch}", s, "v3rank2:tm", s if s != 9 else 0, f"S4 选定 {ch} 对 tm"))
    pooled = {}
    for a, sa, b, sb, title in comps:
        A, B = pick(X, a, sa), pick(X, b, sb)
        for k in A:
            if k in B and A[k]["nf"] == "3" and B[k]["nf"] == "3" and k in ref:
                pooled.setdefault(title, []).append((fnum(A[k]["joint"]) - fnum(B[k]["joint"]), fnum(A[k]["online"]) - fnum(B[k]["online"])))
    for title, pr in pooled.items():
        d = np.array([x[0] for x in pr])
        dt = np.array([x[1] for x in pr])
        lo, hi = boot_ci(d)
        tlo, thi = boot_ci(dt)
        S.log(f"  {title}：{len(d)} 对；海拔差 平均 {d.mean():+.2f} m（95% 区间 {lo:+.2f}~{hi:+.2f}），更低 {(d < -0.01).sum()}、"
              f"相同 {(np.abs(d) <= 0.01).sum()}、更高 {(d > 0.01).sum()}，p = {wilcoxon_p(d):.3g}；"
              f"在线时间差 平均 {dt.mean():+.2f} s（{tlo:+.2f}~{thi:+.2f}）")
    S.log("【主结果的置信区间】v3rank2 tm 三个种子合起来，按任务自助抽样")
    g = np.array([gap(r) for r in X if r["cfg"] == "v3rank2:tm"])
    g = g[np.isfinite(g)]
    if len(g) > 5:
        m_lo, m_hi = boot_ci(g, np.median)
        p_lo, p_hi = boot_ci(g, lambda a: np.percentile(a, 90))
        S.log(f"  至少差 中位 {np.median(g):.2f} m（{m_lo:.2f}~{m_hi:.2f}），90 分位 {np.percentile(g, 90):.2f} m（{p_lo:.2f}~{p_hi:.2f}）")


# ================================================================== 老师（S6、S9 共用）
def teacher_setup(S, smax, iters):
    import torch
    import exact3_core as XC
    import e41_b1b_exact3 as E41
    import e42_exact3_more as E42
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xp = XC.TorchXP(torch, dev)
    nbad = E42.selftest_lean(xp, S.log)
    S.check("老师的省显存转移与原写法一致", nbad == 0, f"不一致 {nbad} 处" if nbad else "")
    if nbad:
        return None
    XC.trans_axis = E42.trans_axis_lean
    od = out_dir(S.quick)

    def kp(idx, R, ctx_nodes):
        out = E42.known_paths_plus(idx, R, ctx_nodes)
        f = RES / "60_e42_exact3_more" / "paths" / f"terrain_{idx:04d}_R{int(R)}_n3.npz"
        if f.exists():
            with np.load(f) as z:
                if "path_cells" in z.files:
                    out.append(("E42", np.asarray(z["path_cells"]).tolist(), NAN))
        for p in sorted((od / "traj").glob(f"*/{idx:04d}_{int(R)}.npy")):
            a = np.load(p)
            if a.ndim == 2 and a.shape[1] == 3:
                out.append((f"E55:{p.parent.name}", E41.cells_of(a, np.asarray(ctx_nodes)[:, :2]), NAN))
        return out

    E41.known_paths = kp
    ra = argparse.Namespace(bs=2, sub=16, ram_gb=6.0, margin=0.01, smax=smax, iters=iters, subset_left=[0])
    return SimpleNamespace(xp=xp, E41=E41, ra=ra)


def teacher_loop(S, TS, tasks, csvf, until):
    have = {(r["scene"], r["R"]) for r in read_csv(csvf)}
    todo = [t for t in tasks if (str(t[1]), str(float(t[2]))) not in have]
    S.log(f"  老师要算 {len(todo)} 个任务（已有 {len(tasks) - len(todo)} 个）；smax {TS.ra.smax}，最多 {TS.ra.iters} 轮")
    durs = []
    (csvf.parent / "paths").mkdir(parents=True, exist_ok=True)
    for n, (g, idx, R) in enumerate(todo):
        need = max(20 * 60, 1.3 * max(durs)) if durs else 20 * 60
        if until - time.time() < (60 if S.quick else need):
            S.partial(f"老师还有 {len(todo) - n} 个任务没算（剩余时间不够一个任务）")
            break
        t0 = pc()
        try:
            row, _ = TS.E41.run3(TS.xp, g, idx, R, TS.ra, csvf.parent, S.log)
            row["t_total"] = pc() - t0
            append(csvf, TS.E41.FIELDS if "t_total" in TS.E41.FIELDS else TS.E41.FIELDS + ["t_total"], row)
            S.log(f"    {g} terrain_{idx:04d} R={R:g}：{row.get('mode')}，{fnum(row.get('opt')):.2f} m（下界 {fnum(row.get('lb')):.2f}），"
                  f"上界来源 {row.get('U_src', '')}，{row['t_total'] / 60:.1f} 分钟")
        except Exception:
            S.errors += 1
            print(f"    terrain_{idx:04d} R={R:g} 出错：\n{traceback.format_exc()[-800:]}", flush=True)
            shutil.rmtree(csvf.parent / "tmp", ignore_errors=True)
        TS.xp.free()
        durs.append(pc() - t0)
    return read_csv(csvf)


# ================================================================== S6
def s6(S):
    M = mods()
    import e41_b1b_exact3 as E41
    sl = M.F.scene_list(list(OOD), False)
    grp = {i: g for g, i, _ in sl}
    tasks = sorted({(grp[int(r["scene"])], int(r["scene"]), float(r["R"])) for r in E41.rows27()
                    if int(float(r.get("exact_nf", 0) or 0)) >= 3 and int(r["scene"]) in grp})
    if S.quick:
        tasks = tasks[:1]
    S.log(f"  其他地形组里要 3 架的任务 {len(tasks)} 个：" + "，".join(f"{g} {sum(t[0] == g for t in tasks)}" for g in OOD))
    if not tasks:
        return
    xp = gpu_setup(S, M, 30)
    if xp is None:
        return S.finish("failed")
    RN = Runner(M, xp)
    ids = sorted({t[1] for t in tasks})
    miss = [i for i in ids if not M.E27.gpu_ok(GDIR / f"terrain_{i:04d}.npz")]
    if miss:
        M.E27.phase_g(miss, GDIR, "cuda", False)
    seeds = [s for s in ([0] if S.quick else [0, 1, 2]) if all((lambda d: d is not None and f"v64_s{s}" in d)(RN.cache(C27, i)) for i in ids)]
    jobs = []
    for s in seeds:
        jobs += [dict(cfg="ood:tm", seed=s, variant="gpu3", idx=i, R=R, src=net_src("v3rank2", s)) for _, i, R in tasks]
    X = run_jobs(S, RN, jobs)
    del RN
    import torch
    torch.cuda.empty_cache()
    until6 = time.time() + max(3600.0, 0.5 * S.left()) if not S.quick else S.until
    until6 = min(until6, S.until)
    TS = teacher_setup(S, 192 if S.quick else 704, 1 if S.quick else 4)
    if TS is None:
        return
    T6 = teacher_loop(S, TS, tasks, S.dir / "missions.csv", until6)
    ref = {(int(r["scene"]), float(r["R"])): (fnum(r.get("lb")), fnum(r.get("opt")), r.get("mode", "")) for r in T6 if fnum(r.get("opt")) == fnum(r.get("opt"))}
    S.log("【其他地形组的 3 架】参照 = 老师（E42 设置）；至少差 = 方案 − 参照上")
    for g in OOD:
        rr = {k: v for k, v in ref.items() if grp.get(k[0]) == g}
        if not rr:
            continue
        nx = sum(1 for v in rr.values() if v[2] == "exact")
        S.log(f"  {g}：{len(rr)} 个任务有参照（证得最优 {nx} 个）")
        for s in seeds:
            rows = {k: r for k, r in pick(X, "ood:tm", s).items() if k in rr}
            if rows:
                S.log(qline(M, f"  {g} 种子{s}", rows, rr))


# ================================================================== S9
def s9(S):
    M = mods()
    ref0 = ref47(False)
    od = out_dir(S.quick)
    old = {(int(r["scene"]), float(r["R"])): r for r in read_csv(REF)}
    tasks = sorted([k for k, v in ref0.items() if v[1] - v[0] > 0.01], key=lambda k: -(ref0[k][1] - ref0[k][0]))
    if S.quick:
        tasks = tasks[:1]
    grp = {i: g for g, i, _ in M.F.scene_list(["test", "hard"], False)}
    tasks = [(grp.get(k[0], "hard"), k[0], k[1]) for k in tasks]
    S.log(f"  有界的参照任务 {len(tasks)} 个，按上下界差从大到小算")
    TS = teacher_setup(S, 192 if S.quick else 768, 1 if S.quick else 6)
    if TS is None:
        return
    T9 = teacher_loop(S, TS, tasks, S.dir / "missions.csv", S.until)
    new = {(int(r["scene"]), float(r["R"])): r for r in T9}
    tonight = {}
    for f in ("S1", "S2", "S4", "S7"):
        for r in read_csv(od / f / "runs.csv"):
            if r["nf"] == "3" and key(r) in ref0:
                tonight[key(r)] = min(tonight.get(key(r), 1e9), fnum(r["joint"]))
    rows, ref2 = [], {}
    for k, (lo, hi, ex) in ref0.items():
        n = new.get(k)
        lo2 = max(lo, fnum(n.get("lb")) if n and math.isfinite(fnum(n.get("lb"))) else lo)
        hi2 = min(hi, fnum(n.get("opt")) if n and math.isfinite(fnum(n.get("opt"))) else hi, tonight.get(k, 1e9))
        ref2[k] = (lo2, hi2, "1" if hi2 - lo2 <= 0.01 else "")
        rows.append(dict(scene=k[0], R=k[1], lo=lo2, hi=hi2, exact=ref2[k][2], lo_old=lo, hi_old=hi,
                         src_hi=("E55 老师" if n and abs(hi2 - fnum(n.get("opt"))) < 1e-6 else ("E55 规划器" if abs(hi2 - tonight.get(k, 1e9)) < 1e-6 and hi2 < hi - 1e-6 else old.get(k, {}).get("src_hi", "原参照")))))
    with open(S.dir / "ref3_tight.csv", "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    g0 = np.array([v[1] - v[0] for v in ref0.values()])
    g2 = np.array([v[1] - v[0] for v in ref2.values()])
    S.log("【参照收紧】")
    S.log(f"  证得最优：{int((g0 <= 0.01).sum())} → {int((g2 <= 0.01).sum())} 个；上下界差 中位 {np.median(g0):.2f} → {np.median(g2):.2f} m，"
          f"最大 {g0.max():.2f} → {g2.max():.2f} m；上界变低 {sum(1 for k in ref0 if ref2[k][1] < ref0[k][1] - 0.01)} 个，"
          f"其中今晚规划器自己找到更好方案的 {sum(1 for r in rows if r['src_hi'] == 'E55 规划器')} 个")
    X1 = read_csv(od / "S1" / "runs.csv")
    S.log("【按新参照重算主结果】v3rank2 tm")
    for s in (0, 1, 2):
        rows1 = pick(X1, "v3rank2:tm", s)
        if rows1:
            S.log(qline(M, f"新参照 种子{s}", rows1, ref2))
            S.log(qline(M, f"原参照 种子{s}", rows1, ref0))


# ================================================================== 编排
FUN = {"S0": s0, "S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5, "S6": s6, "S7": s7, "S8": s8, "S9": s9}


def run_stage(args):
    S = Stage(args.stage, args.quick, float(args.until_ts))
    try:
        FUN[args.stage](S)
        if not getattr(S, "_fin", False):
            S.finish()
    except Exception:
        S.errors += 1
        S.log("这一段出错：\n" + traceback.format_exc()[-1500:])
        S.finish("failed")


def keep_awake(on):
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
    except Exception:
        pass


def parse_until(s, quick):
    now = datetime.datetime.now()
    if quick:
        return (now + datetime.timedelta(minutes=90)).timestamp()
    hh, mm = (int(x) for x in s.split(":"))
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if t <= now:
        t += datetime.timedelta(days=1)
    return t.timestamp()


def report(quick, plog):
    od = out_dir(quick)
    sts = [(n, t, load_status(quick, n)) for n, t in STAGES]
    fails = [f"{n} {t}" + ("（出错）" if s.get("state") == "failed" else "") for n, t, s in sts
             if s and (s.get("check") == "fail" or s.get("state") == "failed")]
    cnt = {k: sum(1 for _, _, s in sts if (s or {}).get("state", "skipped") == k) for k in ("done", "partial", "failed", "skipped")}
    cnt["skipped"] += sum(1 for _, _, s in sts if s is None)
    head = ("自检通过" if not fails else "自检不通过：" + "；".join(fails)) + \
        f"（做完 {cnt['done']} 段，到点没做完 {cnt['partial']} 段，出错 {cnt['failed']} 段，没开始 {cnt['skipped']} 段）"
    cn = {"done": "做完", "partial": "到点没做完", "failed": "出错", "skipped": "没开始"}
    L = [head, f"E55 一晚上的结果  {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    for n, t, s in sts:
        s = s or {}
        L.append(f"{n} {t}：{cn.get(s.get('state', 'skipped'), s.get('state', ''))}；{s.get('verdict', '-')}" + (f"；{s['note']}" if s.get("note") else ""))
    for n, t, s in sts:
        f = od / n / "summary.txt"
        if f.exists():
            L += ["", f"======== {n} {t} ========"] + f.read_text(encoding="utf-8").splitlines()
    L += ["", head]
    (od / "morning_report.txt").write_text("\n".join(L), encoding="utf-8")
    zf = RES / ("pack_e55_quick.zip" if quick else "pack_e55.zip")
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(od / "morning_report.txt", "morning_report.txt")
        if plog.exists():
            z.write(plog, "pipeline_log.txt")
        for n, _ in STAGES:
            for fn in ("summary.txt", "status.json", "runs.csv", "runs_val.csv", "missions.csv", "ref3_tight.csv", "chosen.json", "log.txt"):
                f = od / n / fn
                if f.exists():
                    z.write(f, f"{n}/{fn}")
    return head, zf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="")
    ap.add_argument("--until-ts", default="0")
    ap.add_argument("--until", default="11:30")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    args = ap.parse_args()
    if args.stage:
        return run_stage(args)
    od = out_dir(args.quick)
    if args.force and od.exists():
        shutil.rmtree(od, ignore_errors=True)
    od.mkdir(parents=True, exist_ok=True)
    plog = od / "pipeline_log.txt"
    until = parse_until(args.until, args.quick)

    def P(s):
        s = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(s, flush=True)
        with open(plog, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    skip = {x.strip() for x in args.skip.split(",") if x.strip()}
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    keep_awake(True)
    P(f"E55 开始（{'冒烟' if args.quick else '正式'}），截止 {datetime.datetime.fromtimestamp(until):%m-%d %H:%M}；结果在 {od}")
    try:
        for name, title in STAGES:
            if (only and name not in only) or name in skip:
                continue
            st = load_status(args.quick, name)
            if st and st.get("state") == "done":
                P(f"{name} {title}：已做完，跳过（{st.get('verdict')}）")
                continue
            s0st = load_status(args.quick, "S0")
            if name != "S0" and s0st and s0st.get("check") == "fail":
                P(f"{name} {title}：S0 自检不通过，不跑")
                continue
            if time.time() > until and name != "S8":
                P(f"{name} {title}：已过截止时间，不跑")
                continue
            P(f"{name} {title}：开始")
            t0 = time.time()
            cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", name, "--until-ts", str(until)] + (["--quick"] if args.quick else [])
            (od / name).mkdir(parents=True, exist_ok=True)
            with open(od / name / "log.txt", "a", encoding="utf-8") as lf:
                pr = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace")
                grace = max(60.0, until + 900 - time.time()) if name != "S8" else 1800.0
                wd = threading.Timer(grace, pr.kill)
                wd.start()
                for line in pr.stdout:
                    print(line, end="", flush=True)
                    lf.write(line)
                pr.wait()
                wd.cancel()
            st = load_status(args.quick, name) or {}
            P(f"{name} {title}：{st.get('state', '没写状态')}，{st.get('verdict', '-')}，用时 {(time.time() - t0) / 60:.1f} 分钟"
              + (f"；{st['note']}" if st.get("note") else ""))
    finally:
        head, zf = report(args.quick, plog)
        keep_awake(False)
        P(f"打包 {zf}")
        P("E55 全部结束：" + head)


if __name__ == "__main__":
    main()
