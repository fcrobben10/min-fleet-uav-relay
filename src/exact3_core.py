r"""3 架精确递推的核心（E41 / B1b 用）。后端无关：numpy（本地对拍用）或 torch（显卡上正式跑），算法代码只有一份。

问题（同 E12 / E40）：G x G 点阵（不存在的格子不可用），每步静态可行 = 覆盖 + 每架连回基站 + 互不相同；
相邻两步每架三维位移 <= R；目标是各步各架海拔之和最小。所有数组按格子编号 i*G+j 存（同 E12）。

做法：上界剪枝的精确递推。
  U = 某个已知可行方案的总代价（由调用方给，必须是本模型下可行的方案）。
  两个松弛给每个状态一个\"到终点至少还要多少\"的下界，凡是 \"已走代价 + 下界 > U\" 的状态都不可能在最优轨迹上，直接丢掉：
    ① 分块松弛：把 bs x bs 个格子并成一块，三架都按块记位置；块内移动不受限，块三元组的代价取块内最便宜的可行布设。
       块状态数 (G/bs)^6，bs=2 时 1678 万，显卡上能做完整的前向和后向。
    ② 两两松弛：只跟踪两架的真实位置和位移，第三架每步自由挑最便宜的补位。状态数 (G^2)^2 = 105 万。
  两个松弛的最优值都是全局最优的下界；每步每个格子的\"经过它的最好整条代价\"也都是下界，用来先筛掉格子；
  在筛剩的格子上做 3 架的完整递推，递推中再按状态逐个剪枝。若每步筛剩的格子都不超过 smax，结果就是精确最优，
  否则只保留下界最低的 smax 个（并保留已知方案的位置），结果是\"有界\"的：最优值被夹在 [下界, 找到的方案] 之间。
正确性：最优轨迹上的每个状态都满足 已走 + 下界 <= 最优 <= U，所以永远不会被剪掉（另留 margin 防浮点误差）。
"""
import time

import numpy as np

INF = float("inf")
pc = time.perf_counter


# ====================================================================== 后端
class NumpyXP:
    name = "numpy"
    F32, BOOL, LONG = np.float32, np.bool_, np.int64

    def dev(self, a, dt):
        return np.ascontiguousarray(np.asarray(a, dtype=dt))

    def host(self, t):
        return np.asarray(t)

    def full(self, shape, v, dt=None):
        return np.full(tuple(shape), v, dtype=dt or np.float32)

    def zeros(self, shape, dt=None):
        return np.zeros(tuple(shape), dtype=dt or np.float32)

    def arange(self, a, b=None):
        return np.arange(a, b, dtype=np.int64) if b is not None else np.arange(a, dtype=np.int64)

    def where(self, c, a, b):
        return np.where(c, a, b).astype(np.float32, copy=False)

    def amin(self, t, dims):
        return t.min(axis=dims)

    def minimum(self, a, b):
        return np.minimum(a, b)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def anyd(self, t, dims):
        return t.any(axis=dims)

    def cat(self, ts, axis=0):
        return np.concatenate(ts, axis=axis)

    def movedim(self, t, s, d):
        return np.ascontiguousarray(np.moveaxis(t, s, d))

    def minall(self, t):
        return float(t.min()) if t.size else INF

    def argmin_flat(self, t):
        return int(np.argmin(t))

    def sparse(self, t):
        f = t.reshape(-1)
        idx = np.flatnonzero(np.isfinite(f))
        return idx.astype(np.int64), f[idx].astype(np.float32)

    def f32(self, t):
        return t.astype(np.float32)

    def sync(self):
        pass

    def free(self):
        pass


class TorchXP:
    name = "torch"

    def __init__(self, torch, device):
        self.T, self.d = torch, device
        self.F32, self.BOOL, self.LONG = torch.float32, torch.bool, torch.long

    def _t(self, x):
        if isinstance(x, self.T.Tensor):
            return x
        return self.T.tensor(float(x), dtype=self.T.float32, device=self.d)

    def dev(self, a, dt):
        return self.T.as_tensor(np.ascontiguousarray(np.asarray(a)), device=self.d).to(dt)

    def host(self, t):
        return t.detach().cpu().numpy()

    def full(self, shape, v, dt=None):
        return self.T.full(tuple(int(s) for s in shape), float(v) if dt in (None, self.T.float32) else v,
                           dtype=dt or self.T.float32, device=self.d)

    def zeros(self, shape, dt=None):
        return self.T.zeros(tuple(int(s) for s in shape), dtype=dt or self.T.float32, device=self.d)

    def arange(self, a, b=None):
        return self.T.arange(a, b, dtype=self.T.long, device=self.d) if b is not None else \
            self.T.arange(a, dtype=self.T.long, device=self.d)

    def where(self, c, a, b):
        return self.T.where(c, self._t(a), self._t(b))

    def amin(self, t, dims):
        return t.amin(dim=dims)

    def minimum(self, a, b):
        return self.T.minimum(self._t(a), self._t(b))

    def maximum(self, a, b):
        return self.T.maximum(self._t(a), self._t(b))

    def anyd(self, t, dims):
        return t.sum(dim=dims) > 0

    def cat(self, ts, axis=0):
        return self.T.cat(ts, dim=axis)

    def movedim(self, t, s, d):
        return t.movedim(s, d).contiguous()

    def minall(self, t):
        return float(t.min().item()) if t.numel() else INF

    def argmin_flat(self, t):
        return int(self.T.argmin(t.reshape(-1)).item())

    def sparse(self, t):
        f = t.reshape(-1)
        idx = self.T.nonzero(self.T.isfinite(f)).reshape(-1)
        return idx.cpu().numpy().astype(np.int64), f[idx].cpu().numpy().astype(np.float32)

    def f32(self, t):
        return t.float()

    def sync(self):
        if self.d.type == "cuda":
            self.T.cuda.synchronize()

    def free(self):
        if self.d.type == "cuda":
            self.T.cuda.empty_cache()


# ====================================================================== 实例（全部按格子编号）
class Inst:
    """G、LAT；xyz (M,3) 格子中心三维坐标（不存在的为 nan）；ex 是否存在；z 海拔（不存在的为 inf）；
    Lb (M,) 与基站成链；A (M,M) 无人机两两成链；steps：每步 dict(Nc (M,P) 1=该格不能覆盖该路点, m0 (P,) 1=基站不覆盖, lim=P-need)。
    host_* 是 numpy 原件，dev_* 是后端张量。"""

    def __init__(self, xp, G, LAT, xyz, ex, Lb, A, steps):
        self.xp, self.G, self.LAT, self.M = xp, int(G), float(LAT), int(G) * int(G)
        self.xyz = np.asarray(xyz, float)
        self.ex = np.asarray(ex, bool)
        zh = np.where(self.ex, self.xyz[:, 2], np.inf).astype(np.float32)
        self.zh = zh
        self.z = xp.dev(zh, xp.F32)
        self.Lb = xp.dev(np.asarray(Lb, bool) & self.ex, xp.BOOL)
        Ah = np.asarray(A, bool) & self.ex[:, None] & self.ex[None, :]
        np.fill_diagonal(Ah, False)
        self.A = xp.dev(Ah, xp.BOOL)
        self.steps_h = steps
        self.T = len(steps)
        self._dev_step = {}

    def step(self, k):
        if k not in self._dev_step:
            if len(self._dev_step) > 2:
                self._dev_step.clear()
            s = self.steps_h[k]
            xp = self.xp
            Nc = np.asarray(s["Nc"], np.float32).copy()
            Nc[~self.ex] = 1.0
            self._dev_step[k] = dict(Nc=xp.dev(Nc, xp.F32), m0=xp.dev(np.asarray(s["m0"], np.float32), xp.F32),
                                     lim=float(s["lim"]))
        return self._dev_step[k]


# ====================================================================== 静态可行性
def feas2(I, D, ii, J):
    Nc, m0, lim, Lb, A = D["Nc"], D["m0"], D["lim"], I.Lb, I.A
    unc = (Nc[ii] * m0) @ Nc[J].T
    la, lb = Lb[ii][:, None], Lb[J][None, :]
    Aab = A[ii][:, J]
    conn = (la & lb) | ((la | lb) & Aab)
    return (unc <= lim) & conn & (ii[:, None] != J[None, :])


def feas3(I, D, ii, J, K):
    Nc, m0, lim, Lb, A = D["Nc"], D["m0"], D["lim"], I.Lb, I.A
    X = (Nc[ii] * m0)[:, None, :] * Nc[J][None, :, :]
    unc = X @ Nc[K].T
    la, lb, lc = Lb[ii][:, None, None], Lb[J][None, :, None], Lb[K][None, None, :]
    Aab = A[ii][:, J][:, :, None]
    Aac = A[ii][:, K][:, None, :]
    Abc = A[J][:, K][None, :, :]
    ca = la | (Aab & lb) | (Aac & lc) | (Aab & Abc & lc) | (Aac & Abc & lb)
    cb = lb | (Aab & la) | (Abc & lc) | (Aab & Aac & lc) | (Abc & Aac & la)
    cc = lc | (Aac & la) | (Abc & lb) | (Aac & Aab & lb) | (Abc & Aab & la)
    dist = (ii[:, None, None] != J[None, :, None]) & (ii[:, None, None] != K[None, None, :]) & (J[None, :, None] != K[None, None, :])
    return (unc <= lim) & ca & cb & cc & dist


def feas_one(I, k, cells):
    """单个布设（格子编号列表）在第 k 步是否静态可行。"""
    xp = I.xp
    D = I.step(k)
    c = [xp.dev([int(u)], xp.LONG) for u in cells]
    F = feas2(I, D, c[0], c[1]) if len(cells) == 2 else feas3(I, D, c[0], c[1], c[2])
    return bool(np.asarray(xp.host(F)).reshape(-1)[0])


# ====================================================================== 位移
def fine_preds(I, R):
    """每个格子一步之内能从哪些格子到达（含原地），(M, D)，补位 = M。位移对称，所以前驱即后继。"""
    G, LAT, M = I.G, I.LAT, I.M
    r = int(np.floor(R / LAT + 1e-9))
    offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if LAT * np.hypot(dx, dy) <= R + 1e-6]
    out = np.full((M, len(offs)), M, np.int64)
    gi, gj = np.divmod(np.arange(M), G)
    for o, (dx, dy) in enumerate(offs):
        si, sj = gi - dx, gj - dy
        ok = (si >= 0) & (si < G) & (sj >= 0) & (sj < G)
        src = np.where(ok, si * G + sj, 0)
        ok &= I.ex & I.ex[src]
        d = np.linalg.norm(np.nan_to_num(I.xyz) - np.nan_to_num(I.xyz[src]), axis=1)
        ok &= d <= R + 1e-6
        out[ok, o] = src[ok]
    out.sort(axis=1)
    w = max(1, int((out < M).sum(1).max()))
    return out[:, :w]


def block_ids(G, bs):
    gi, gj = np.divmod(np.arange(G * G), G)
    h = G // bs
    return (gi // bs) * h + (gj // bs), h * h


def block_preds(fp, blk, NB, M):
    adj = np.zeros((NB, NB), bool)
    v = np.repeat(np.arange(M), fp.shape[1])
    u = fp.reshape(-1)
    ok = u < M
    adj[blk[u[ok]], blk[v[ok]]] = True
    adj |= adj.T
    D = max(1, int(adj.sum(0).max()))
    out = np.full((NB, D), NB, np.int64)
    for b in range(NB):
        p = np.nonzero(adj[:, b])[0]
        out[b, :len(p)] = p
    return out


def preds_between(fp, prev, cur, M):
    """cur 里每个格子在上一步集合 prev 里的前驱（prev 内下标），补位 = len(prev)。"""
    pos = np.full(M + 1, -1, np.int64)
    pos[np.asarray(prev, np.int64)] = np.arange(len(prev))
    L = pos[fp[np.asarray(cur, np.int64)]]
    L[L < 0] = len(prev)
    L.sort(axis=1)
    w = max(1, int((L < len(prev)).sum(1).max()))
    return L[:, :w]


# ====================================================================== 可分离的最小值转移
def trans(xp, V, P, budget=4e7):
    """沿每一维：out[x] = min_{p in P[x]} V[p]（P 的补位指向一行 inf）。各维的集合相同（松弛用）或由 P 给出。"""
    W = V
    for ax in range(V.ndim if hasattr(V, "ndim") else V.dim()):
        W = trans_axis(xp, W, P, ax, budget)
    return W


def trans_axis(xp, W, P, ax, budget=4e7):
    Wm = xp.movedim(W, ax, 0)
    sp = Wm.shape[0]
    rest = tuple(Wm.shape[1:])
    X = int(np.prod(rest)) if rest else 1
    Wf = xp.cat([Wm.reshape(sp, X), xp.full((1, X), INF)], 0)
    out = xp.full((P.shape[0], X), INF)
    ch = max(1, int(budget // max(1, P.shape[1] * X)))
    for a in range(0, P.shape[0], ch):
        out[a:a + ch] = xp.amin(Wf[P[a:a + ch]], (1,))
    return xp.movedim(out.reshape((P.shape[0],) + rest), 0, ax)


# ====================================================================== 逐步枚举全部三元组：两两补位代价、块三元组代价
def enumerate_step(I, k, bs, sub=16):
    """返回 P2 (M,M)：含 a、b 的最便宜可行三架布设的代价；Cb (NB,NB,NB)：块三元组里最便宜可行布设的代价。"""
    xp, G, M = I.xp, I.G, I.M
    h = G // bs
    NB = h * h
    D = I.step(k)
    z = I.z
    ALL = xp.arange(M)
    P2 = xp.full((M, M), INF)
    Cb = xp.full((NB, NB, NB), INF)
    assert sub % bs == 0 and G % sub == 0 or sub % G == 0
    for a in range(0, M, sub):
        ii = ALL[a:a + sub]
        s = int(ii.shape[0])
        Fm = feas3(I, D, ii, ALL, ALL)
        zc = xp.where(Fm, z[None, None, :], INF)
        del Fm
        P2[a:a + s] = xp.amin(zc, (2,)) + z[ii][:, None] + z[None, :]
        cost = zc + (z[ii][:, None, None] + z[None, :, None])
        del zc
        c1 = xp.amin(cost.reshape(s, M, h, bs, h, bs), (3, 5)).reshape(s, M, NB)
        del cost
        c2 = xp.amin(c1.reshape(s, h, bs, h, bs, NB), (2, 4)).reshape(s, NB, NB)
        del c1
        # 行：同一行格子 i 固定，j 连续；按 bs 个一组并成块
        gi0, gj0 = divmod(a, G)
        if s <= G:
            part = xp.amin(c2.reshape(s // bs, bs, NB, NB), (1,))
            bids = (gi0 // bs) * h + (gj0 + np.arange(0, s, bs)) // bs
            bids_d = xp.dev(bids, xp.LONG)
            Cb[bids_d] = xp.minimum(Cb[bids_d], part)
        else:                                     # sub 覆盖若干整行
            rows = s // G
            part = xp.amin(c2.reshape(rows, G // bs, bs, NB, NB), (2,))
            for r in range(rows):
                bids = ((gi0 + r) // bs) * h + np.arange(G // bs)
                bids_d = xp.dev(bids, xp.LONG)
                Cb[bids_d] = xp.minimum(Cb[bids_d], part[r])
    return P2, Cb


# ====================================================================== 松弛递推：前向、后向、每格下界
def relax_dp(xp, T, cost_get, P, ndim, budget=4e7, gstore=None):
    """cost_get(k) 给第 k 步代价张量（设备上）。P 是每维的前驱表（设备上）。
    返回 Gs（每步\"之后各步至少还要多少\"，存在主机内存）、LBc（每步每个位置的\"经过它的最好整条代价\"，numpy (T, n)）、全局下界。"""
    Gs = gstore if gstore is not None else ArrStore()
    Gk = None
    for k in range(T - 1, -1, -1):
        if k == T - 1:
            c = cost_get(k)
            Gk = xp.zeros(c.shape)
            del c
        else:
            Gk = trans(xp, cost_get(k + 1) + Gk, P, budget)
        Gs.put(k, xp.host(Gk))
    del Gk
    LBc = []
    F = None
    for k in range(T):
        F = cost_get(0) if k == 0 else cost_get(k) + trans(xp, F, P, budget)
        tot = F + xp.dev(np.asarray(Gs.get(k)), xp.F32)
        if ndim == 3:
            m = xp.minimum(xp.minimum(xp.amin(tot, (1, 2)), xp.amin(tot, (0, 2))), xp.amin(tot, (0, 1)))
        else:
            m = xp.minimum(xp.amin(tot, (1,)), xp.amin(tot, (0,)))
        LBc.append(xp.host(m))
        del tot
    lbg = xp.minall(F)
    return Gs, np.stack(LBc).astype(np.float64), lbg


# ====================================================================== 递推值的存放（稀疏，主机内存）
class Store:
    def __init__(self, ram_bytes=6e9, tmpdir=None):
        self.items, self.ram, self.cap, self.tmp = {}, 0, ram_bytes, tmpdir
        self.nnz = []

    def put(self, k, idx, val, shape):
        self.nnz.append(len(idx))
        nbytes = idx.nbytes + val.nbytes
        if self.ram + nbytes > self.cap and self.tmp is not None:
            self.tmp.mkdir(parents=True, exist_ok=True)
            fi, fv = self.tmp / f"idx_{k}.npy", self.tmp / f"val_{k}.npy"
            np.save(fi, idx)
            np.save(fv, val)
            self.items[k] = ("disk", fi, fv, shape)
        else:
            self.ram += nbytes
            self.items[k] = ("mem", idx, val, shape)

    def get(self, k):
        it = self.items[k]
        if it[0] == "mem":
            return it[1], it[2], it[3]
        return np.load(it[1], mmap_mode="r"), np.load(it[2], mmap_mode="r"), it[3]

    def lookup(self, k, flat):
        idx, val, _ = self.get(k)
        flat = np.asarray(flat, np.int64)
        if len(idx) == 0:
            return np.full(len(flat), INF)
        pos = np.searchsorted(idx, flat)
        pos_c = np.minimum(pos, len(idx) - 1)
        hit = (pos < len(idx)) & (np.asarray(idx)[pos_c] == flat)
        out = np.full(len(flat), INF)
        out[hit] = np.asarray(val)[pos_c[hit]]
        return out


class ArrStore:
    """每步一个稠密数组；先放内存，超过预算就写到临时目录（np.save），取的时候用 mmap 读。"""

    def __init__(self, ram_bytes=INF, tmpdir=None, tag="a"):
        self.items, self.ram, self.cap, self.tmp, self.tag = {}, 0, ram_bytes, tmpdir, tag

    def put(self, k, arr):
        arr = np.ascontiguousarray(arr)
        if self.ram + arr.nbytes > self.cap and self.tmp is not None:
            self.tmp.mkdir(parents=True, exist_ok=True)
            f = self.tmp / f"{self.tag}_{k}.npy"
            np.save(f, arr)
            self.items[k] = ("disk", f)
        else:
            self.ram += arr.nbytes
            self.items[k] = ("mem", arr)

    def get(self, k):
        it = self.items[k]
        return it[1] if it[0] == "mem" else np.load(it[1], mmap_mode="r")

    def drop(self):
        for it in self.items.values():
            if it[0] == "disk":
                try:
                    it[1].unlink()
                except OSError:
                    pass
        self.items, self.ram = {}, 0


# ====================================================================== 精确递推（在给定的逐步格子集合上；可带剪枝）
def fine_dp(I, sets, fp, nf, U_eff=INF, prune=None, chunk=8, budget=4e7, store=None):
    """sets：每步的格子编号（升序 numpy）。prune(k, I_dev, a, b, Vc, U_eff) 返回剪枝后的 Vc（第一维 a:b）。
    返回 dict(val 总代价, path [T][nf] 格子编号, nnz 每步存下的状态数) 或 None（集合内无可行方案）。"""
    xp, M, T = I.xp, I.M, len(sets)
    store = store or Store()
    Ps = [None]
    V = None
    for k in range(T):
        Ik = np.asarray(sets[k], np.int64)
        Id = xp.dev(Ik, xp.LONG)
        s = len(Ik)
        D = I.step(k)
        zk = I.z[Id]
        W = None
        if k > 0:
            Pk = preds_between(fp, sets[k - 1], Ik, M)
            Ps.append(Pk)
            W = trans(xp, V, xp.dev(Pk, xp.LONG), budget)
        del V
        Vn = xp.full((s,) * nf, INF)
        for a in range(0, s, chunk):
            ii = Id[a:a + chunk]
            if nf == 2:
                Fm = feas2(I, D, ii, Id)
                cost = zk[a:a + chunk][:, None] + zk[None, :]
            else:
                Fm = feas3(I, D, ii, Id, Id)
                cost = zk[a:a + chunk][:, None, None] + zk[None, :, None] + zk[None, None, :]
            if W is not None:
                cost = cost + W[a:a + chunk]
            Vc = xp.where(Fm, cost, INF)
            del Fm, cost
            if prune is not None and U_eff < INF:
                Vc = prune(k, Id, a, a + int(ii.shape[0]), Vc, U_eff)
            Vn[a:a + chunk] = Vc
            del Vc
        del W
        V = Vn
        idx, val = xp.sparse(V)
        store.put(k, idx, val, (s,) * nf)
    best = xp.minall(V)
    del V
    xp.free()
    if not np.isfinite(best):
        return None
    idx, val, shp = store.get(T - 1)
    st = np.unravel_index(int(np.asarray(idx)[int(np.argmin(val))]), shp)
    path = [[int(sets[T - 1][int(x)]) for x in st]]
    for k in range(T - 1, 0, -1):
        P, sp = Ps[k], len(sets[k - 1])
        lists = [P[int(st[a])][P[int(st[a])] < sp] for a in range(nf)]
        grids = np.meshgrid(*lists, indexing="ij")
        flat = np.ravel_multi_index(tuple(g.reshape(-1) for g in grids), (sp,) * nf)
        vals = store.lookup(k - 1, flat)
        j = int(np.argmin(vals))
        if not np.isfinite(vals[j]):
            raise RuntimeError(f"回溯第 {k} 步找不到前驱（不应发生）")
        st = np.unravel_index(int(flat[j]), (sp,) * nf)
        path.append([int(sets[k - 1][int(x)]) for x in st])
    return dict(val=float(best), path=path[::-1], nnz=list(store.nnz))


# ====================================================================== 方案自检（本模型下）
def path_cost(I, path):
    return float(sum(float(I.zh[u]) for q in path for u in q))


def path_feasible(I, path, fp):
    """本模型下：每步静态可行，相邻两步每架位移合法。返回 (静态不可行的步数, 位移不合法的次数)。"""
    nf = len(path[0])
    bad_s, bad_m = 0, 0
    for k, q in enumerate(path):
        if len(set(q)) < nf or any(not I.ex[u] for u in q) or not feas_one(I, k, q):
            bad_s += 1
        if k:
            for a in range(nf):
                if int(path[k - 1][a]) not in set(fp[int(q[a])].tolist()):
                    bad_m += 1
    return bad_s, bad_m


# ====================================================================== 一条任务：界、筛格子、递推
class Bounds:
    """两个松弛的结果。LBcell (T, M)：每步每格的下界（两种取大）。"""

    def __init__(self, I, R, bs=2, sub=16, budget=4e7, log=None, ram_bytes=INF, tmpdir=None):
        xp = I.xp
        log = log or (lambda s: None)
        self.I, self.R, self.bs = I, R, bs
        t0 = pc()
        self.fp = fine_preds(I, R)
        self.blk, self.NB = block_ids(I.G, bs)
        self.bp = block_preds(self.fp, self.blk, self.NB, I.M)
        T = I.T
        P2h, smin = [], []
        Cbh = ArrStore(ram_bytes / 2, tmpdir, "cb")
        for k in range(T):
            P2, Cb = enumerate_step(I, k, bs, sub)
            P2h.append(xp.host(P2))
            Cbh.put(k, xp.host(Cb))
            smin.append(xp.minall(Cb))
            del P2, Cb
        xp.sync()
        self.t_enum = pc() - t0
        self.static_min = smin
        self.lb_static = float(np.sum(smin))
        self.feasible = bool(np.all(np.isfinite(smin)))
        if not self.feasible:
            return
        t0 = pc()
        Pb = xp.dev(self.bp, xp.LONG)
        self.Gb, LBb, self.lb_block = relax_dp(xp, T, lambda k: xp.dev(np.asarray(Cbh.get(k)), xp.F32), Pb, 3, budget,
                                               ArrStore(ram_bytes / 2, tmpdir, "gb"))
        Cbh.drop()
        del Cbh
        xp.free()
        xp.sync()
        self.t_block = pc() - t0
        t0 = pc()
        Pf = xp.dev(self.fp, xp.LONG)
        self.G2, LBp, self.lb_pair = relax_dp(xp, T, lambda k: xp.dev(P2h[k], xp.F32), Pf, 2, budget)
        del P2h
        xp.sync()
        self.t_pair = pc() - t0
        self.LBblk = LBb[:, self.blk]            # (T, M)
        self.LBpair = LBp                         # (T, M)
        self.LBcell = np.maximum(self.LBblk, self.LBpair)
        self.LBcell[:, ~I.ex] = INF
        self.lb = max(self.lb_static, self.lb_block, self.lb_pair)

    def close(self):
        for st in (getattr(self, "Gb", None), getattr(self, "G2", None)):
            if st is not None:
                st.drop()

    def survivors(self, U_eff, which="both"):
        L = {"both": self.LBcell, "blk": self.LBblk, "pair": self.LBpair}[which]
        return [np.nonzero((L[k] <= U_eff) & self.I.ex)[0] for k in range(self.I.T)]

    def lbgo_state(self, k, cells):
        """一个三元组状态（格子编号）在第 k 步之后至少还要多少。"""
        a, b, c = [int(u) for u in cells]
        Gb = self.Gb.get(k)
        g = float(Gb[self.blk[a], self.blk[b], self.blk[c]])
        G2 = self.G2.get(k)
        return max(g, float(G2[a, b]), float(G2[a, c]), float(G2[b, c]))

    def make_prune(self):
        I, xp = self.I, self.I.xp
        cache = {}

        def prune(k, Id, a, b, Vc, U_eff):
            if cache.get("k") != k:
                cache.clear()
                cache["k"] = k
                cache["Gb"] = xp.dev(np.asarray(self.Gb.get(k)), xp.F32)
                bi = xp.dev(self.blk[xp.host(Id) if xp.name == "torch" else Id], xp.LONG)
                cache["bi"] = bi
                cache["G2"] = xp.dev(np.asarray(self.G2.get(k)), xp.F32)[Id][:, Id]
            Gb, bi, G2 = cache["Gb"], cache["bi"], cache["G2"]
            gb = Gb[bi[a:b][:, None, None], bi[None, :, None], bi[None, None, :]]
            Vc = xp.where(Vc + gb > U_eff, INF, Vc)
            del gb
            g2 = G2[a:b]
            m = xp.maximum(xp.maximum(g2[:, :, None], g2[:, None, :]), G2[None, :, :])
            Vc = xp.where(Vc + m > U_eff, INF, Vc)
            return Vc

        return prune

    def check_path_bounds(self, path, margin):
        """已知可行方案应满足：全局下界 <= 它的代价；每步每架所在格子的下界 <= 它的代价；
        每步 已走 + 状态下界 <= 它的代价。返回违反的次数（应为 0）。"""
        I = self.I
        C = path_cost(I, path)
        bad = 0
        for lbv in (self.lb_static, self.lb_block, self.lb_pair):
            bad += int(lbv > C + margin)
        pre = 0.0
        for k, q in enumerate(path):
            pre += float(sum(float(I.zh[u]) for u in q))
            bad += int(any(self.LBcell[k, int(u)] > C + margin for u in q))
            bad += int(pre + self.lbgo_state(k, q) > C + margin)
        return bad


def truncate(Bd, S, smax, keep):
    out, n_tr = [], 0
    for k, s in enumerate(S):
        kk = set(int(u) for u in (keep[k] if keep else []))
        if len(s) <= smax:
            out.append(np.array(sorted(set(s.tolist()) | kk), np.int64))
            continue
        n_tr += 1
        order = s[np.argsort(Bd.LBcell[k, s], kind="stable")]
        pick = list(order[:smax])
        miss = [u for u in kk if u not in set(pick)]
        if miss:
            pick = pick[:smax - len(miss)] + miss
        out.append(np.array(sorted(set(int(u) for u in pick)), np.int64))
    return out, n_tr


def solve3(Bd, U_in, keep, smax, margin, iters=3, chunk=8, budget=4e7, store_factory=None, log=None):
    """U_in：已核实可行方案的最低总代价（inf 表示没有）。keep：每步要保留的格子（已知方案的位置）。
    返回 dict(mode=exact/bounded/none/error, val, path, lb, sizes, n_trunc, iters, nnz_max, t)。"""
    I = Bd.I
    log = log or (lambda s: None)
    U = U_in
    best, mode, hist = None, "none", []
    prune = Bd.make_prune()
    t0 = pc()
    for it in range(iters):
        U_eff = U + margin if np.isfinite(U) else INF
        S = Bd.survivors(U_eff)
        sizes = [len(s) for s in S]
        sets, n_tr = truncate(Bd, S, smax, keep)
        exact = n_tr == 0
        store = store_factory() if store_factory else Store()
        res = fine_dp(I, sets, Bd.fp, 3, U_eff, prune if np.isfinite(U_eff) else None, chunk, budget, store)
        hist.append(dict(it=it, U=U, size_med=float(np.median(sizes)), size_max=int(max(sizes)), n_trunc=n_tr,
                         val=(res["val"] if res else INF), nnz_max=(max(res["nnz"]) if res else 0)))
        if res is None:
            if exact and np.isfinite(U):
                mode = "error"            # 已核实的方案应当在剪枝后仍然存在
            break
        if best is None or res["val"] < best["val"]:
            best = res
        if exact:
            mode = "exact"
            break
        mode = "bounded"
        if res["val"] < U - 1e-6:
            U = res["val"]
            continue
        break
    out = dict(mode=mode, hist=hist, t=pc() - t0, lb=Bd.lb)
    if best is not None:
        out.update(val=best["val"], path=best["path"], nnz_max=max(best["nnz"]))
    return out
