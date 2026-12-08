r"""v5 规划器（定稿）：按架数逐档，每个架数先走网络级、再走全点阵级，第一个排得出的架数就采用。
和 E27 的 plan_final（v4）比，只改了两级的先后次序，部件一个没加；E32 已在七个组、三个种子上逐个对照过。
1 架时全点阵级是精确的（时间展开图上的最短路覆盖全部节点），最短路有一步不可行就证明 1 架排不出，跳过 1 架的编队 DP。
用法：不直接运行。由 v5run.py 在导入时把 e27_final_eval.plan_final 换成这里的 plan_v5，
E27、E28、E30 里凡是调 E27.plan_final 的地方就都用 v5（多进程的子进程里也一样）。
opt 里要有 cert（默认 True）。
"""
import time

import numpy as np

import e9b_learned_joint as B9
import e9g_final_eval as G9
import e9h_refine as H9
import e14_repair as R14
import e15_final_eval as F
import e16_fallback as G16
import e20_eval_v3 as E20
import e21_v4 as E21
import v3_common as V

MULT = E20.MULT
NAME = "v5（按架数逐档：网络级 → 全点阵级）"
pc = time.perf_counter


def plan_v5(ctx, R, sc, regs, opt, fl, mk):
    plan = mk(ctx)
    gi, gj, grid = H9.grid_of(ctx, 64)
    T = len(ctx.W)
    B, P, w = opt["B"], opt["park"], opt["w"]
    z = plan.z
    r1, r2, near = regs
    t_dp, got, Cs_ok, lvl, rep, cert = 0.0, None, None, "", 0, 0
    for nf in V.NFS:
        last = None
        # ---- 网络级（同 E27）
        if fl["net"]:
            Vn = sc["V"][nf]

            def top(k, b, Vn=Vn, nf=nf):
                if nf == 1:
                    return np.lexsort((z, -Vn[k]))[:b]
                ci = np.nonzero(near[k])[0]
                co = np.nonzero(~near[k])[0]
                return np.union1d(ci[np.lexsort((z[ci], -Vn[k][ci]))[:b - b // 2]],
                                  co[np.lexsort((z[co], -Vn[k][co]))[:b // 2]])

            reg = r1 if nf == 1 else (r2 if nf == 2 else None)
            for m in (MULT[nf] if fl["exp"] else (1,)):
                Cs = G9.cand_sets(ctx, plan, top, m * B, P if nf < 3 else P // 2, w, reg)
                t0 = pc()
                val, path = B9.dp_fleet(plan, Cs, R, nf)
                t_dp += pc() - t0
                last = Cs
                if np.isfinite(val):
                    got, Cs_ok, lvl = (nf, val, path), Cs, f"{nf}x{m}"
                    break
            if got is None and fl["exp"] and last is not None:
                t0 = pc()
                val, path, Cs2, _ = R14.dp_fleet_rep(plan, last, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
                t_dp += pc() - t0
                if np.isfinite(val):
                    got, Cs_ok, lvl, rep = (nf, val, path), Cs2, f"{nf}rep", 1
        if got:
            break
        # ---- 全点阵级（同 E27，只是按架数逐档进）
        if fl["full"]:
            t0, c0 = pc(), plan.t_los + plan.t_cov
            Qt = E21.seq_guided(ctx, plan, R, nf, None, 0.0)
            skip = False
            if nf == 1 and opt.get("cert", True):
                ok = [bool(F.feas_configs(plan, k, np.asarray(Qt[k], int)[None, :])[0][0]) for k in range(T)]
                skip = not all(ok)
                cert = int(skip)
            t_dp += (pc() - t0) - (plan.t_los + plan.t_cov - c0)
            if skip:
                continue
            r = opt["fb_r"] if nf < 3 else max(1, opt["fb_r"] - 1)
            seed = [H9.neigh(Qt[k], gi, gj, grid, r) for k in range(T)]
            Cs = []
            for k in range(T):
                c = np.unique(np.concatenate(seed[max(0, k - 1):min(T, k + 2)]))
                if nf <= 2 and last is not None:
                    c = np.union1d(c, last[k])
                Cs.append(c)
            t0 = pc()
            val, path = B9.dp_fleet(plan, Cs, R, nf)
            t_dp += pc() - t0
            if np.isfinite(val):
                got, Cs_ok, lvl = (nf, val, path), Cs, f"F{nf}"
                break
            t0 = pc()
            val, path, Cs2, _ = R14.dp_fleet_rep(plan, Cs, R, nf, opt["back"], opt["cap3"] if nf >= 3 else opt["cap2"])
            t_dp += pc() - t0
            if np.isfinite(val):
                got, Cs_ok, lvl, rep = (nf, val, path), Cs2, f"F{nf}rep", 1
                break
    nf0 = got[0] if got else 4
    if got and fl["ref"]:
        got, td = G16.refine(ctx, plan, 64, R, got, Cs_ok, w, opt["ref_r"], opt["ref_iter"], opt["cap2"])
        t_dp += td
    r = dict(t_los=plan.t_los, t_cov=plan.t_cov, t_dp=t_dp, n_pairs=plan.n_pairs, n_rays=plan.n_rays, nf0=nf0,
             lvl=lvl, rep=rep, full=int(lvl.startswith("F")), cert1=cert)
    if got:
        nf, val, path = got
        r.update(nf=nf, joint=val, ok=int(B9.check_path(plan, path, R, nf)))
        return r, np.array(path, np.int32)
    r.update(nf=4, joint=np.nan, ok=1)
    return r, None
