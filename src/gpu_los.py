r"""GPU 视距引擎（B 计划第 2 步）：用 PyTorch 在显卡上算规划和网络输入要用的全部视距与覆盖。
新文件，核心模块。公式和 CPU 版逐项相同，运算顺序也照抄，默认 float64，目标是和 CPU 逐条一致：
  dem(x, y)                         = scene_gen.sample_dem（双线性插值）
  air_los(P, Q, K)                  = relay.air_los（连线上 K 个点，地形都低于连线 0.5 m 以上）
  base_vis_map(base)                = relay_alt.base_vis_map（网络第 4 个输入通道：每个 8 m 格子上方 50 m 能否直视基站）
  base_links(P, base)               = e3_pruned_exact.base_links（基站到节点）
  pair_los(P)                       = e9b Plan.pairs 对全部节点对一次算完（i < j，从 P[i] 看 P[j]，方向同 CPU）
  min_visible_height(uxy, rpts, zr) = scene_gen.min_visible_height（结果先存成 float32，同 CPU）
  coverage(cands, rpts)             = scene_gen.coverage_library（视距 + 自由空间路径损耗不超过门限）
用法：
  G = GpuLos(z)                         # z 是全幅 DEM（ctx.z），float64 默认；dtype=torch.float32 更快但可能和 CPU 有零星差别
  A, n_pairs = G.pair_los(nodes)        # 全部节点两两视距，int8 [n, n]
  cov = G.coverage(nodes, rpts)         # 全部节点 x 整条路线的覆盖，bool [n, 路点数]
只在主进程里用（多进程规划时子进程不碰显卡）；import 本模块不会占用显卡。结果都是 torch 张量（在显卡上），.cpu().numpy() 取回。
"""
import numpy as np
import torch

import relay as RY
import relay_alt as RA
import scene_gen as SG

K_LOS = int(RA.RL["los_samples"])
K_COV = 192
R_LINK = float(RY.R_LINK)
CHUNK = 1 << 21                                   # 每批采样点数上限（float64 时一个张量 16 MB）


class GpuLos:
    def __init__(self, z, device="cuda", dtype=torch.float64):
        self.dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.dt = dtype
        z = np.asarray(z)
        self.W = int(z.shape[1])
        self.zf = torch.as_tensor(np.ascontiguousarray(z, dtype=np.float64).reshape(-1), device=self.dev).to(dtype)
        self.hf = SG.L_FULL / 2
        self.hi = SG.NN - 1.000001

    # ------------------------------------------------------------------ 基础
    def t(self, a):
        return torch.as_tensor(np.asarray(a, np.float64), device=self.dev).to(self.dt)

    def sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()

    def tvec(self, K):
        return (torch.arange(1, K + 1, device=self.dev, dtype=torch.float64) / (K + 1)).to(self.dt)

    @staticmethod
    def norm3(v):
        """同 np.linalg.norm(v, axis=1)：三项按顺序相加再开方。"""
        return torch.sqrt((v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1]) + v[:, 2] * v[:, 2])

    def dem(self, x, y):
        fx = ((x + self.hf) / SG.CELL).clamp(0.0, self.hi)
        fy = ((y + self.hf) / SG.CELL).clamp(0.0, self.hi)
        x0, y0 = torch.floor(fx), torch.floor(fy)
        tx, ty = fx - x0, fy - y0
        i = y0.long() * self.W + x0.long()
        zf, W = self.zf, self.W
        z00, z10, z01, z11 = zf[i], zf[i + 1], zf[i + W], zf[i + W + 1]
        return (z00 * (1 - tx) + z10 * tx) * (1 - ty) + (z01 * (1 - tx) + z11 * tx) * ty

    # ------------------------------------------------------------------ 视距
    def air_los(self, P, Q, K=K_LOS):
        """P、Q 为 [N, 3] 张量（或数组）；返回 bool [N]。"""
        P = P if torch.is_tensor(P) else self.t(P)
        Q = Q if torch.is_tensor(Q) else self.t(Q)
        out = torch.zeros(len(P), dtype=torch.bool, device=self.dev)
        t = self.tvec(K)[None, :]
        step = max(1, CHUNK // K)
        for a in range(0, len(P), step):
            p, q = P[a:a + step], Q[a:a + step]
            x = p[:, 0:1] + (q[:, 0:1] - p[:, 0:1]) * t
            y = p[:, 1:2] + (q[:, 1:2] - p[:, 1:2]) * t
            zs = p[:, 2:3] + (q[:, 2:3] - p[:, 2:3]) * t
            out[a:a + step] = (self.dem(x, y) < zs - 0.5).all(dim=1)
        return out

    def _from_base(self, Q, base):
        """基站到 Q 各点：链路距离内的算视距，之外的为 False。返回 (bool [N], 距离内个数)。"""
        b = self.t(np.asarray(base, np.float64)[:3])
        d = self.norm3(Q - b[None])
        idx = torch.nonzero(d <= R_LINK).squeeze(1)
        v = torch.zeros(len(Q), dtype=torch.bool, device=self.dev)
        if len(idx):
            v[idx] = self.air_los(b[None].expand(len(idx), 3), Q[idx])
        return v, int(len(idx))

    def base_vis_map(self, base):
        c = -SG.HALF_CORE + SG.CELL * (np.arange(SG.NC) + 0.5)
        X, Y = np.meshgrid(c, c)                                        # [iy, ix]，同 CPU
        x, y = self.t(X.ravel()), self.t(Y.ravel())
        Q = torch.stack([x, y, self.dem(x, y) + RA.AGL_MAX], 1)
        v, _ = self._from_base(Q, base)
        return v.reshape(SG.NC, SG.NC)

    def base_links(self, P, base):
        return self._from_base(self.t(np.asarray(P, np.float64)[:, :3]), base)

    def pair_los(self, P):
        """全部节点对的视距：int8 [n, n]（链路距离外为 0，对角为 0）；第二个返回值是距离内的点对数。"""
        P = self.t(np.asarray(P, np.float64)[:, :3])
        n = len(P)
        A = torch.zeros((n, n), dtype=torch.int8, device=self.dev)
        if n < 2:
            return A, 0
        ii, jj = torch.triu_indices(n, n, 1, device=self.dev)
        m = self.norm3(P[ii] - P[jj]) <= R_LINK
        ii, jj = ii[m], jj[m]
        if len(ii):
            v = self.air_los(P[ii], P[jj]).to(torch.int8)
            A[ii, jj] = v
            A[jj, ii] = v
        return A, int(len(ii))

    # ------------------------------------------------------------------ 覆盖
    def min_visible_height(self, uxy, rpts, zr, K=K_COV):
        """返回 float32 [Npos, Nroad]：u 处要多高才看得见路点 r（离地 rx_h），跳过接收点脚下 3 m。"""
        U_ = uxy if torch.is_tensor(uxy) else self.t(np.asarray(uxy, np.float64)[:, :2])
        Rp = self.t(np.asarray(rpts, np.float64)[:, :2])
        t = self.tvec(K)[None, None, :]
        out = torch.empty((len(U_), len(Rp)), dtype=torch.float32, device=self.dev)
        step = max(1, CHUNK // (K * max(len(Rp), 1)))
        for a in range(0, len(U_), step):
            u = U_[a:a + step]
            dx = u[:, None, 0:1] - Rp[None, :, 0:1]
            dy = u[:, None, 1:2] - Rp[None, :, 1:2]
            zt = self.dem(Rp[None, :, 0:1] + dx * t, Rp[None, :, 1:2] + dy * t)
            skip = t * torch.hypot(dx, dy) < 3.0
            need = zr[None, :, None] + (zt - zr[None, :, None]) / t
            need = torch.where(skip, torch.full_like(need, -1e9), need)
            out[a:a + step] = need.amax(dim=2).to(torch.float32)
        return out

    def coverage(self, cands, rpts):
        """bool [Ncand, Nroad]：同 scene_gen.coverage_library。cands 至少 3 列（x、y、绝对高度）。"""
        cands = np.asarray(cands, np.float64)
        rpts = np.asarray(rpts, np.float64)
        Rp = self.t(rpts[:, :2])
        zr = self.dem(Rp[:, 0], Rp[:, 1]) + SG.U["rx_h"]
        C = self.t(cands[:, :3])
        need = self.min_visible_height(C[:, :2], rpts, zr)
        vis = C[:, 2][:, None] >= need.to(self.dt)
        dx, dy, dz = C[:, 0:1] - Rp[None, :, 0], C[:, 1:2] - Rp[None, :, 1], C[:, 2:3] - zr[None, :]
        d = torch.sqrt((dx * dx + dy * dy) + dz * dz)                  # 同 CPU 的 a**2 + b**2 + c**2（numpy 平方就是自乘）
        lam = 3e8 / SG.U["freq"]
        fs = -20 * torch.log10(4 * np.pi * d / lam)
        return vis & (fs >= SG.U["th_db"])
