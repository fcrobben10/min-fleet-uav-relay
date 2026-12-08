r"""固定编队 DP 的显卡版（E53 用）。和 e9b_learned_joint.dp_fleet / feas_cost、e14_repair.advance 给出逐位相同的结果：
同一批候选、同样的可行性、float64、同样的并列取法（numpy argmin 取第一个），只是把 n³ 的可行性和逐轴转移放到显卡上。
后端无关：numpy（本地对拍）或 torch（显卡上正式跑），算法代码只有一份。新文件，不改旧文件。

  · 3 架可行性：基站视距、覆盖、节点对视距仍由 plan.step_data / plan.pairs 在 CPU 上补齐（同样的调用、同样的记账），
    n³ 的连通、互异、覆盖计数和代价在显卡上算；覆盖计数用 16 位查表做 64 位 popcount。
  · 2 架可行性（只在 gpu23 时用）：直接调用原来的 feas_cost（n² 很小），只把递推放到显卡上。
  · 逐轴转移：前驱按 numpy 的升序补齐成矩阵，空位指向一行 inf；每个位置取"第一个等于最小值的前驱"，同 numpy argmin。
用法：GF.install(B9, R14, mode, nf_gpu, xp)，mode = "cpu"（原函数，只计时）、"gpu"（nf_gpu 里的架数走显卡）、
      "check"（两边都算、逐次比、返回 CPU 的结果，用来在真数据上对拍）。
"""
import time

import numpy as np

INF = float("inf")
pc = time.perf_counter
LUT16 = np.array([bin(i).count("1") for i in range(1 << 16)], np.int16)


# ====================================================================== 后端
class NumpyXP:
    name = "numpy"
    F64, I64, I32, BOOL, U8, I16 = np.float64, np.int64, np.int32, np.bool_, np.uint8, np.int16

    def __init__(self):
        self.lut = LUT16

    def dev(self, a, dt):
        return np.ascontiguousarray(np.asarray(a, dtype=dt))

    def host(self, t):
        return np.asarray(t)

    def full(self, shape, v, dt):
        return np.full(tuple(shape), v, dtype=dt)

    def empty(self, shape, dt):
        return np.empty(tuple(shape), dtype=dt)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)

    def cat0(self, ts):
        return np.concatenate(ts, 0)

    def amin(self, t, d):
        return t.min(axis=d)

    def unsq(self, t, d):
        return np.expand_dims(t, d)

    def where(self, c, a, b):
        return np.where(c, a, b)

    def movedim(self, t, s, d):
        return np.moveaxis(t, s, d)

    def astype(self, t, dt):
        return t.astype(dt)

    def minall(self, t):
        return float(t.min())

    def first_eq(self, t, v):
        return int(np.flatnonzero(t.reshape(-1) == v)[0])

    def item(self, t):
        return np.asarray(t).item()

    def sync(self):
        pass


class TorchXP:
    name = "torch"

    def __init__(self, torch, device):
        self.T, self.d = torch, torch.device(device)
        self.F64, self.I64, self.I32, self.BOOL, self.U8, self.I16 = (torch.float64, torch.int64, torch.int32, torch.bool,
                                                                      torch.uint8, torch.int16)
        self._np = {torch.float64: np.float64, torch.int64: np.int64, torch.int32: np.int32, torch.bool: np.bool_,
                    torch.uint8: np.uint8, torch.int16: np.int16}
        self.lut = self.dev(LUT16, self.I16)

    def dev(self, a, dt):
        return self.T.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=self._np[dt]))).to(self.d)

    def host(self, t):
        return t.cpu().numpy()

    def full(self, shape, v, dt):
        return self.T.full(tuple(shape), v, dtype=dt, device=self.d)

    def empty(self, shape, dt):
        return self.T.empty(tuple(shape), dtype=dt, device=self.d)

    def arange(self, n):
        return self.T.arange(n, device=self.d, dtype=self.T.int64)

    def cat0(self, ts):
        return self.T.cat(ts, 0)

    def amin(self, t, d):
        return self.T.amin(t, dim=d)

    def unsq(self, t, d):
        return t.unsqueeze(d)

    def where(self, c, a, b):
        if not self.T.is_tensor(a):
            a = self.T.tensor(a, dtype=b.dtype, device=self.d)
        if not self.T.is_tensor(b):
            b = self.T.tensor(b, dtype=a.dtype, device=self.d)
        return self.T.where(c, a, b)

    def movedim(self, t, s, d):
        return self.T.movedim(t, s, d)

    def astype(self, t, dt):
        return t.to(dt)

    def minall(self, t):
        return float(t.min().item())

    def first_eq(self, t, v):
        return int(self.T.nonzero(t.reshape(-1) == v)[0, 0].item())

    def item(self, t):
        return t.item()

    def sync(self):
        if self.d.type == "cuda":
            self.T.cuda.synchronize()


def make_torch(device="cuda"):
    """返回 TorchXP；没有 torch 或没有显卡返回 (None, 原因)。"""
    try:
        import torch
    except Exception as e:
        return None, f"没有 torch（{e}）"
    if device == "cuda" and not torch.cuda.is_available():
        return None, "torch 看不到显卡"
    xp = TorchXP(torch, device)
    return xp, f"torch {torch.__version__}，{torch.cuda.get_device_name(0) if device == 'cuda' else device}"


# ====================================================================== 可行性
def popcount64(xp, x):
    """x 是 int64（uint64 的位模式）。四段 16 位查表；右移是算术右移，但每段都 & 0xFFFF，结果与无符号相同。"""
    L = xp.lut
    return L[x & 0xFFFF] + L[(x >> 16) & 0xFFFF] + L[(x >> 32) & 0xFFFF] + L[(x >> 48) & 0xFFFF]


def feas3(xp, plan, Ck, k):
    """同 e9b_learned_joint.feas_cost(nf=3)：先在 CPU 上补齐数据（同样的调用），再在后端上算 n³。返回后端数组 (F, cost)。"""
    lb, bits, bb, need = plan.step_data(Ck, k)
    n = len(Ck)
    ii, jj = np.triu_indices(n, 1)
    plan.pairs(Ck[ii], Ck[jj])
    A = plan.A[np.ix_(Ck, Ck)] > 0
    L = xp.dev(np.asarray(lb, bool), xp.BOOL)
    Ad = xp.dev(A, xp.BOOL)
    la, lb_, lc = L[:, None, None], L[None, :, None], L[None, None, :]
    Aab, Aac, Abc = Ad[:, :, None], Ad[:, None, :], Ad[None, :, :]
    ca = la | (Aab & lb_) | (Aac & lc) | (Aab & Abc & lc) | (Aac & Abc & lb_)
    cb = lb_ | (Aab & la) | (Abc & lc) | (Aab & Aac & lc) | (Abc & Aac & la)
    cc = lc | (Aac & la) | (Abc & lb_) | (Aac & Aab & lb_) | (Abc & Aab & la)
    F = ca & cb & cc
    del ca, cb, cc
    i = xp.arange(n)
    F = F & (i[:, None, None] != i[None, :, None]) & (i[:, None, None] != i[None, None, :]) & (i[None, :, None] != i[None, None, :])
    Bt = xp.dev(np.asarray(bits, np.uint64).view(np.int64), xp.I64)
    bbv = int(np.asarray(bb, np.uint64).reshape(()).view(np.int64))
    x = Bt[:, None, None] | Bt[None, :, None] | Bt[None, None, :] | bbv
    F = F & (popcount64(xp, x) >= int(need))
    del x
    Z = xp.dev(plan.z[Ck], xp.F64)
    cost = Z[:, None, None] + Z[None, :, None] + Z[None, None, :]
    return F, cost


def feas_any(xp, plan, Ck, k, nf, orig_feas):
    if nf == 3:
        return feas3(xp, plan, Ck, k)
    F, cost = orig_feas(plan, Ck, k, nf)
    return xp.dev(F, xp.BOOL), xp.dev(cost, xp.F64)


# ====================================================================== 递推
def preds_idx(plan, Cp, Cc, R):
    """同 dp_fleet / advance 的 D 和 preds（升序），补齐成 [n_cur, mp]，空位填 n_prev。"""
    D = np.linalg.norm(plan.P[Cp][:, None, :] - plan.P[Cc][None, :, :], axis=2) <= R + 1e-6
    cnt = D.sum(axis=0)
    mp = max(1, int(cnt.max()) if len(cnt) else 1)
    order = np.argsort(~D, axis=0, kind="stable")[:mp].T                     # 每列 True 的行号按升序排在前面
    P = np.where(np.arange(mp)[None, :] < cnt[:, None], order, len(Cp)).astype(np.int64)
    return P, mp


def transition(xp, V, Pidx, n_cur, nf, chunk_elems):
    """逐轴取前驱最小值。返回 (新 V, 每轴的 (前驱槽号 原始布局, 移回后的视图))，布局与 CPU 的 Bm 相同。"""
    mp = Pidx.shape[1]
    Pd = xp.dev(Pidx, xp.I64)
    sdt = xp.U8 if mp < 255 else xp.I16
    out = []
    for ax in range(nf):
        Vm = xp.movedim(V, ax, 0)
        rest = tuple(Vm.shape[1:])
        Vp = xp.cat0([Vm, xp.full((1,) + rest, INF, xp.F64)])
        W = xp.empty((n_cur,) + rest, xp.F64)
        S = xp.empty((n_cur,) + rest, sdt)
        ar = xp.dev(np.arange(mp, dtype=np.int32).reshape((1, mp) + (1,) * len(rest)), xp.I32)
        per = mp * int(np.prod(rest)) if rest else mp
        cj = max(1, int(chunk_elems) // max(per, 1))
        for j0 in range(0, n_cur, cj):
            G = Vp[Pd[j0:j0 + cj]]
            m = xp.amin(G, 1)
            first = xp.amin(xp.where(G == xp.unsq(m, 1), ar, mp), 1)
            W[j0:j0 + cj] = m
            S[j0:j0 + cj] = xp.astype(first, sdt)
            del G, first
        V = xp.movedim(W, 0, ax)
        out.append((S, xp.movedim(S, 0, ax)))
    return V, out


def dp_fleet(xp, plan, Cs, R, nf, orig_feas, chunk_elems=1 << 24):
    """同 e9b_learned_joint.dp_fleet。返回 (全程平均海拔或 nan, 轨迹或 None)。"""
    T = len(Cs)
    F, cost = feas_any(xp, plan, Cs[0], 0, nf, orig_feas)
    V = xp.where(F, cost, INF)
    keep = []
    for k in range(1, T):
        Pidx, _ = preds_idx(plan, Cs[k - 1], Cs[k], R)
        V, sl = transition(xp, V, Pidx, len(Cs[k]), nf, chunk_elems)
        F, cost = feas_any(xp, plan, Cs[k], k, nf, orig_feas)
        V = xp.where(F, cost + V, INF)
        keep.append((Pidx, [v for _, v in sl]))
    best = xp.minall(V)
    if not np.isfinite(best):
        return np.nan, None
    st = list(np.unravel_index(xp.first_eq(V, best), tuple(V.shape)))
    path = [[int(Cs[T - 1][s]) for s in st]]
    for k in range(T - 1, 0, -1):
        Pidx, sl = keep[k - 1]
        for ax in range(nf - 1, -1, -1):
            s = int(xp.item(sl[ax][tuple(int(v) for v in st)]))
            st[ax] = int(Pidx[st[ax], s])
        path.append([int(Cs[k - 1][s]) for s in st])
    return best / (nf * T), path[::-1]


def advance(xp, plan, Vp, Cp, Cc, k, R, nf, orig_feas, chunk_elems=1 << 24):
    """同 e14_repair.advance：输入输出都是 numpy（V float64、前驱下标 int32，没有前驱的记 0，同 CPU）。"""
    Pidx, mp = preds_idx(plan, Cp, Cc, R)
    V, sl = transition(xp, xp.dev(Vp, xp.F64), Pidx, len(Cc), nf, chunk_elems)
    F, cost = feas_any(xp, plan, Cc, k, nf, orig_feas)
    V = xp.where(F, cost + V, INF)
    Pm = np.where(Pidx >= len(Cp), 0, Pidx).astype(np.int64)
    Pd = xp.dev(Pm.reshape(-1), xp.I64)
    bk = []
    for ax, (S, _) in enumerate(sl):
        J = xp.dev(np.arange(len(Cc), dtype=np.int64).reshape((len(Cc),) + (1,) * (S.ndim - 1)) * mp, xp.I64)
        Braw = Pd[J + xp.astype(S, xp.I64)]
        bk.append(np.moveaxis(xp.host(Braw).astype(np.int32), 0, ax))
    return xp.host(V), bk


# ====================================================================== 装到规划器上
CALLS = []                # 每次 DP 调用：(种类, 架数, 每步候选最多, 步数, 耗时)
CHECK = []                # check 模式：(种类, 架数, 每步候选最多, 步数, CPU 耗时, 显卡耗时, 值相同, 方案/数组相同, 最大差)
_ST = {}


def _same_dp(a, b):
    va, pa = a
    vb, pb = b
    if not np.isfinite(va) and not np.isfinite(vb):
        return True, True, 0.0
    if not (np.isfinite(va) and np.isfinite(vb)):
        return False, False, INF
    d = abs(va - vb)
    return d <= 1e-12 * max(1.0, abs(va)), pa == pb, d


def _same_adv(a, b):
    Va, Ba = a
    Vb, Bb = b
    fa, fb = np.isfinite(Va), np.isfinite(Vb)
    if fa.shape != fb.shape or not np.array_equal(fa, fb):
        return False, False, INF
    d = float(np.max(np.abs(Va[fa] - Vb[fa]))) if fa.any() else 0.0
    return d == 0.0, all(np.array_equal(x, y) for x, y in zip(Ba, Bb)), d


def install(B9, R14, mode, nf_gpu=(3,), xp=None, chunk_elems=1 << 24):
    """把 B9.dp_fleet、R14.advance、B9.feas_cost 换成分派函数。第一次调用时记下原函数；mode="cpu" 也装（只计时）。"""
    if "dp" not in _ST:
        _ST.update(dp=B9.dp_fleet, adv=R14.advance, feas=B9.feas_cost)
    o_dp, o_adv, o_feas = _ST["dp"], _ST["adv"], _ST["feas"]
    nfg = set(nf_gpu) if mode in ("gpu", "check") else set()
    if nfg and xp is None:
        raise RuntimeError("gpu / check 模式要给 xp")

    def nmax(Cs):
        return max(len(c) for c in Cs) if len(Cs) else 0

    def dp(plan, Cs, R, nf):
        t0 = pc()
        if nf not in nfg:
            r = o_dp(plan, Cs, R, nf)
            CALLS.append(("dp", nf, nmax(Cs), len(Cs), pc() - t0))
            return r
        if mode == "gpu":
            r = dp_fleet(xp, plan, Cs, R, nf, o_feas, chunk_elems)
            CALLS.append(("dp", nf, nmax(Cs), len(Cs), pc() - t0))
            return r
        B9.feas_cost = o_feas
        rc = o_dp(plan, Cs, R, nf)
        tc = pc() - t0
        t1 = pc()
        rg = dp_fleet(xp, plan, Cs, R, nf, o_feas, chunk_elems)
        tg = pc() - t1
        CHECK.append(("dp", nf, nmax(Cs), len(Cs), tc, tg) + _same_dp(rc, rg))
        CALLS.append(("dp", nf, nmax(Cs), len(Cs), tc))
        return rc

    def adv(plan, Vp, Cp, Cc, k, R, nf):
        t0 = pc()
        if nf not in nfg:
            r = o_adv(plan, Vp, Cp, Cc, k, R, nf)
            CALLS.append(("adv", nf, max(len(Cp), len(Cc)), 1, pc() - t0))
            return r
        if mode == "gpu":
            r = advance(xp, plan, Vp, Cp, Cc, k, R, nf, o_feas, chunk_elems)
            CALLS.append(("adv", nf, max(len(Cp), len(Cc)), 1, pc() - t0))
            return r
        B9.feas_cost = o_feas
        rc = o_adv(plan, Vp, Cp, Cc, k, R, nf)
        tc = pc() - t0
        t1 = pc()
        rg = advance(xp, plan, Vp, Cp, Cc, k, R, nf, o_feas, chunk_elems)
        tg = pc() - t1
        CHECK.append(("adv", nf, max(len(Cp), len(Cc)), 1, tc, tg) + _same_adv(rc, rg))
        CALLS.append(("adv", nf, max(len(Cp), len(Cc)), 1, tc))
        return rc

    def feas(plan, Ck, k, nf):
        if mode == "gpu" and nf == 3 and 3 in nfg:
            F, cost = feas3(xp, plan, Ck, k)
            return xp.host(F), xp.host(cost)
        return o_feas(plan, Ck, k, nf)

    B9.dp_fleet, R14.advance, B9.feas_cost = dp, adv, (feas if mode == "gpu" else o_feas)


def uninstall(B9, R14):
    if "dp" in _ST:
        B9.dp_fleet, R14.advance, B9.feas_cost = _ST["dp"], _ST["adv"], _ST["feas"]


# ====================================================================== 随机小实例自检
class FakePlan:
    """只有 dp_fleet / feas_cost / advance 用到的几样：P、z、A、pairs、step_data。海拔取整数，故意制造并列。"""

    def __init__(self, rng, nn, T, W):
        g = int(np.ceil(np.sqrt(nn)))
        xy = np.stack(np.meshgrid(np.arange(g), np.arange(g), indexing="ij"), -1).reshape(-1, 2)[:nn] * 64.0
        self.P = np.c_[xy, rng.integers(0, 5, nn) * 10.0].astype(np.float64)
        self.z = self.P[:, 2].astype(np.float64)
        self._lb = rng.random(nn) < 0.45
        Ah = rng.random((nn, nn)) < 0.55
        self._A = (Ah | Ah.T).astype(np.int8)
        self.A = np.full((nn, nn), -1, np.int8)
        lo = rng.integers(0, 2 ** 32, size=(T, nn), dtype=np.uint64)
        hi = rng.integers(0, 2 ** 32, size=(T, nn), dtype=np.uint64)
        mask = np.uint64((1 << W) - 1) if W < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
        self._bits = ((hi << np.uint64(32)) | lo) & mask
        self._bits[rng.random((T, nn)) < 0.4] = np.uint64(0)
        self._bb = (rng.integers(0, 2 ** 32, size=T, dtype=np.uint64) & mask) & np.uint64(0x0F0F0F0F0F0F0F0F)
        self._need = [int(np.ceil(0.55 * W)) for _ in range(T)]

    def pairs(self, a, b):
        self.A[a, b] = self._A[a, b]
        self.A[b, a] = self._A[b, a]

    def step_data(self, Ck, k):
        return self._lb[Ck], self._bits[k][Ck], self._bb[k], self._need[k]


def selftest(xp, ref_dp, ref_feas, ref_adv, n_inst=60, seed=0, log=print):
    """在随机小实例上把本文件的 dp_fleet / feas3 / advance 和原函数逐个比。返回 (全对, 说明)。"""
    rng = np.random.default_rng(seed)
    ok = dict(feas=[0, 0], dp=[0, 0], path=[0, 0], adv=[0, 0])
    nfin = 0
    for it in range(n_inst):
        nf = 3 if it % 3 else 2
        T = int(rng.integers(3, 7))
        W = int(rng.choice([6, 23, 64]))
        nn = int(rng.integers(30, 90))
        plan = FakePlan(rng, nn, T, W)
        hi = 18 if nf == 3 else 40
        Cs = [np.sort(rng.choice(nn, size=min(nn, int(rng.integers(4, hi))), replace=False)) for _ in range(T)]
        R = float(rng.choice([72.0, 95.0, 140.0]))
        if nf == 3:
            Fr, cr = ref_feas(plan, Cs[0], 0, 3)
            Fg, cg = feas3(xp, plan, Cs[0], 0)
            ok["feas"][0] += bool(np.array_equal(Fr, xp.host(Fg)) and np.array_equal(cr, xp.host(cg)))
            ok["feas"][1] += 1
        plan.A[:] = -1
        r1 = ref_dp(plan, Cs, R, nf)
        plan.A[:] = -1
        r2 = dp_fleet(xp, plan, Cs, R, nf, ref_feas, chunk_elems=1 << 12)
        sv, sp, _ = _same_dp(r1, r2)
        nfin += int(np.isfinite(r1[0]))
        ok["dp"][0] += sv
        ok["dp"][1] += 1
        ok["path"][0] += sv and sp
        ok["path"][1] += 1
        Fr, cr = ref_feas(plan, Cs[0], 0, nf)
        V0 = np.where(Fr, cr, np.inf)
        a1 = ref_adv(plan, V0, Cs[0], Cs[1], 1, R, nf)
        a2 = advance(xp, plan, V0, Cs[0], Cs[1], 1, R, nf, ref_feas, chunk_elems=1 << 12)
        s1, s2, _ = _same_adv(a1, a2)
        ok["adv"][0] += s1 and s2
        ok["adv"][1] += 1
    good = all(a == b for a, b in ok.values())
    msg = (f"{xp.name} 后端，{n_inst} 个随机小实例（其中可行 {nfin} 个，整数海拔故意造并列）：3 架可行性相同 {ok['feas'][0]}/{ok['feas'][1]}，"
           f"最优值相同 {ok['dp'][0]}/{ok['dp'][1]}，方案也相同 {ok['path'][0]}/{ok['path'][1]}，单步转移（值和前驱）相同 {ok['adv'][0]}/{ok['adv'][1]}")
    log(msg)
    return good, msg
