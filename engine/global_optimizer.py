"""Phase 9 Global Curve Optimizer: orthogonal parameter re-projection, closed/open G2 curvature
continuity + clothoid jerk fairing, sliding-window long-chain solving, and reference-grounded
global best-first knot reduction.

Kept strictly independent of `curve_solver` (SoC) so both 1x monochrome and 4x planar chains
share one canonical, orientation-symmetric curve optimization engine without circular imports.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import least_squares

from . import bezier_fit as BF
from . import _jit_kernels as JK


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)


def _end_curvatures(c: np.ndarray) -> tuple[float, float]:
    """Exact signed curvature (kappa_0, kappa_1) at t=0 and t=1 of cubic Bezier `c`."""
    v0 = c[1] - c[0]
    v1 = c[2] - c[1]
    v2 = c[3] - c[2]
    n0 = float(np.hypot(v0[0], v0[1]))
    n2 = float(np.hypot(v2[0], v2[1]))
    if n0 < 1e-9 or n2 < 1e-9:
        return 0.0, 0.0
    k0 = (2.0 / 3.0) * (v0[0] * v1[1] - v0[1] * v1[0]) / (n0 ** 3)
    k1 = (2.0 / 3.0) * (v1[0] * v2[1] - v1[1] * v2[0]) / (n2 ** 3)
    return float(k0), float(k1)


def _cubic_curv_roughness(c: np.ndarray, S: float = 1.0) -> float:
    """Scale-invariant curvature variation energy along cubic Bezier `c`."""
    ts = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    d1 = BF._bez_d1(c, ts)
    d2 = BF._bez_d2(c, ts)
    sp2 = (d1 * d1).sum(axis=1)
    sp = np.sqrt(np.maximum(sp2, 1e-12))
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    kappa = cross / np.maximum(sp * sp2, 1e-12)
    chL = float(np.hypot(*(c[3] - c[0])))
    kn = kappa * max(chL, S)
    dk = np.diff(kn)
    return float((dk * dk).sum())


def _fit_arc_endpoints(sub: np.ndarray):
    """Exact closed-form circular arc passing strictly through `sub[0]` and `sub[-1]`."""
    p0, p3 = sub[0], sub[-1]
    ch = p3 - p0
    L = float(np.hypot(ch[0], ch[1]))
    if L < 1e-6 or len(sub) < 3:
        return None
    M = 0.5 * (p0 + p3)
    N = np.array([-ch[1], ch[0]], dtype=np.float64) / L
    Q = sub[1:-1] - M
    qN = Q @ N
    denom = float(2.0 * (qN * qN).sum())
    if denom < 1e-9:
        return None
    q2 = (Q * Q).sum(axis=1)
    s = float(((q2 - 0.25 * L * L) * qN).sum() / denom)
    cen = M + s * N
    r = float(np.hypot(0.5 * L, s))
    if not np.isfinite(r) or r < 1e-3:
        return None
    rad_vecs = sub - cen
    dists = np.hypot(rad_vecs[:, 0], rad_vecs[:, 1])
    errs = np.abs(dists - r)
    max_err = float(errs.max())
    sse = float((errs * errs).sum())

    angs = np.arctan2(rad_vecs[:, 1], rad_vecs[:, 0])
    da = np.diff(angs)
    da = (da + np.pi) % (2.0 * np.pi) - np.pi
    tot_ang = float(da.sum())
    if abs(tot_ang) < 0.04 or abs(tot_ang) > 1.75 * np.pi:
        return None
    sgn = 1.0 if tot_ang > 0 else -1.0
    if (da * sgn < -0.15).any():
        return None

    r0 = (p0 - cen) / r
    r1 = (p3 - cen) / r
    t0 = np.array([-sgn * r0[1], sgn * r0[0]], dtype=np.float64)
    t1 = np.array([-sgn * r1[1], sgn * r1[0]], dtype=np.float64)
    return cen, r, max_err, sse, t0, t1, sgn, abs(tot_ang)


def _arc_to_cubic(p0: np.ndarray, p3: np.ndarray, cen: np.ndarray, r: float, sgn: float, span: float) -> np.ndarray:
    """Convert circular arc to tangent-matched cubic Bezier."""
    r0 = (p0 - cen) / r
    r1 = (p3 - cen) / r
    t0 = np.array([-sgn * r0[1], sgn * r0[0]], dtype=np.float64)
    t1 = np.array([-sgn * r1[1], sgn * r1[0]], dtype=np.float64)
    k = (4.0 / 3.0) * math.tan(span / 4.0) * r
    return np.array([p0, p0 + k * t0, p3 - k * t1, p3], dtype=np.float64)


def _fit_cubic_span(sub: np.ndarray, t_start: np.ndarray, t_end_in: np.ndarray, err: float):
    """Fit a single Schneider cubic with Newton reparam; returns `(ctrl, max_err, sse)`."""
    n = len(sub)
    if n == 2:
        d = float(np.hypot(*(sub[1] - sub[0]))) / 3.0
        c = np.array([sub[0], sub[0] + t_start * d, sub[1] + t_end_in * d, sub[1]], dtype=np.float64)
        return c, 0.0, 0.0
    u = BF._chord_param(sub)
    c = BF._gen_bezier(sub, u, t_start, t_end_in)
    e2, _ = BF._max_err(sub, c, u)
    if (0.85 * err) ** 2 < e2 < (3.8 * err) ** 2:
        for _ in range(4):
            u = BF._reparam(sub, c, u)
            c2 = BF._gen_bezier(sub, u, t_start, t_end_in)
            e2_new, _ = BF._max_err(sub, c2, u)
            if e2_new <= e2:
                c, e2 = c2, e2_new
                if e2 <= (0.85 * err) ** 2:
                    break
            else:
                break
    d2 = np.sum((BF._bez(c, u) - sub) ** 2, axis=1)
    return c, float(np.sqrt(d2.max())), float(d2.sum())


@JK.njit(nogil=True, cache=True)
def _jit_reproject_segment(
    ctrl: np.ndarray,
    pts: np.ndarray,
    u: np.ndarray,
    iters: int,
) -> None:
    """In-place safeguarded Newton closest-point parameter projection on one cubic Bezier."""
    n = pts.shape[0]
    if n <= 0:
        return
    u[0] = 0.0
    if n == 1:
        return
    u[n - 1] = 1.0
    if n == 2 or iters <= 0:
        return

    p0x, p0y = ctrl[0, 0], ctrl[0, 1]
    p1x, p1y = ctrl[1, 0], ctrl[1, 1]
    p2x, p2y = ctrl[2, 0], ctrl[2, 1]
    p3x, p3y = ctrl[3, 0], ctrl[3, 1]
    v01x, v01y = p1x - p0x, p1y - p0y
    v12x, v12y = p2x - p1x, p2y - p1y
    v23x, v23y = p3x - p2x, p3y - p2y
    a2x, a2y = p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y
    b2x, b2y = p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y

    for k in range(1, n - 1):
        px = pts[k, 0]
        py = pts[k, 1]
        t = u[k]
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        bx = mt2 * mt * p0x + 3.0 * mt2 * t * p1x + 3.0 * mt * t2 * p2x + t2 * t * p3x
        by = mt2 * mt * p0y + 3.0 * mt2 * t * p1y + 3.0 * mt * t2 * p2y + t2 * t * p3y
        qx = bx - px
        qy = by - py
        d2_cur = qx * qx + qy * qy

        for _ in range(iters):
            mt = 1.0 - t
            mt2 = mt * mt
            t2 = t * t
            d1x = 3.0 * mt2 * v01x + 6.0 * mt * t * v12x + 3.0 * t2 * v23x
            d1y = 3.0 * mt2 * v01y + 6.0 * mt * t * v12y + 3.0 * t2 * v23y
            d2x = 6.0 * mt * a2x + 6.0 * t * b2x
            d2y = 6.0 * mt * a2y + 6.0 * t * b2y

            num = qx * d1x + qy * d1y
            d1_2 = d1x * d1x + d1y * d1y
            den = d1_2 + (qx * d2x + qy * d2y)
            if den <= 1e-9:
                den = d1_2
            if den <= 1e-12:
                break
            dt = num / den
            if dt > 0.15:
                dt = 0.15
            elif dt < -0.15:
                dt = -0.15
            t_new = t - dt
            if t_new < 0.0:
                t_new = 0.0
            elif t_new > 1.0:
                t_new = 1.0
            if abs(t_new - t) < 1e-9:
                break

            mtn = 1.0 - t_new
            mtn2 = mtn * mtn
            tn2 = t_new * t_new
            bxn = mtn2 * mtn * p0x + 3.0 * mtn2 * t_new * p1x + 3.0 * mtn * tn2 * p2x + tn2 * t_new * p3x
            byn = mtn2 * mtn * p0y + 3.0 * mtn2 * t_new * p1y + 3.0 * mtn * tn2 * p2y + tn2 * t_new * p3y
            qxn = bxn - px
            qyn = byn - py
            d2_new = qxn * qxn + qyn * qyn
            if d2_new < d2_cur:
                t = t_new
                qx = qxn
                qy = qyn
                d2_cur = d2_new
            else:
                break
        u[k] = t

    for k in range(1, n - 1):
        if u[k] < u[k - 1]:
            u[k] = u[k - 1]
    u[n - 1] = 1.0


@JK.njit(nogil=True, cache=True)
def _jit_reproject_all(
    ctrls_arr: np.ndarray,
    flat_subs: np.ndarray,
    flat_us: np.ndarray,
    sub_offsets: np.ndarray,
    iters: int,
) -> float:
    """Reproject dense parameters orthogonally across all segments and return max error."""
    M = ctrls_arr.shape[0]
    max_d2 = 0.0
    for k in range(M):
        s0 = sub_offsets[k]
        s1 = sub_offsets[k + 1]
        if s1 - s0 >= 2:
            _jit_reproject_segment(ctrls_arr[k], flat_subs[s0:s1], flat_us[s0:s1], iters)
        p0x, p0y = ctrls_arr[k, 0, 0], ctrls_arr[k, 0, 1]
        p1x, p1y = ctrls_arr[k, 1, 0], ctrls_arr[k, 1, 1]
        p2x, p2y = ctrls_arr[k, 2, 0], ctrls_arr[k, 2, 1]
        p3x, p3y = ctrls_arr[k, 3, 0], ctrls_arr[k, 3, 1]
        for j in range(s0, s1):
            t = flat_us[j]
            mt = 1.0 - t
            mt2 = mt * mt
            t2 = t * t
            bx = mt2 * mt * p0x + 3.0 * mt2 * t * p1x + 3.0 * mt * t2 * p2x + t2 * t * p3x
            by = mt2 * mt * p0y + 3.0 * mt2 * t * p1y + 3.0 * mt * t2 * p2y + t2 * t * p3y
            dx = bx - flat_subs[j, 0]
            dy = by - flat_subs[j, 1]
            d2 = dx * dx + dy * dy
            if d2 > max_d2:
                max_d2 = d2
    return math.sqrt(max_d2)


def reproject_params_newton(ctrl: np.ndarray, pts: np.ndarray, u: np.ndarray, iters: int = 2) -> np.ndarray:
    """Return orthogonally reprojected parameters `u` for sample points `pts` onto cubic `ctrl`."""
    ctrl_c = np.ascontiguousarray(ctrl, dtype=np.float64)
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)
    u_out = np.ascontiguousarray(u, dtype=np.float64).copy()
    _jit_reproject_segment(ctrl_c, pts_c, u_out, int(iters))
    return u_out


@JK.njit(nogil=True, cache=True)
def _jit_global_g2_residuals(
    x: np.ndarray,
    M: int,
    closed: bool,
    lock_start_tan: bool,
    lock_end_tan: bool,
    node0: np.ndarray,
    node_last: np.ndarray,
    t_start: np.ndarray,
    t_end: np.ndarray,
    th_start: float,
    th_end: float,
    base_pts: np.ndarray,
    base_th: np.ndarray,
    base_n: np.ndarray,
    flat_subs: np.ndarray,
    flat_us: np.ndarray,
    sub_offsets: np.ndarray,
    S: float,
    w_g2: float,
    w_jerk: float,
    w_bend: float,
) -> np.ndarray:
    """Scale-invariant residual evaluator for open and closed-loop G2 + jerk + bending optimization."""
    n_g2 = M if closed else (M - 1)
    res_out = np.empty(2 * flat_subs.shape[0] + 9 * M + n_g2, dtype=np.float64)
    inv_S = 1.0 / S
    Px = np.empty(M + 1, dtype=np.float64)
    Py = np.empty(M + 1, dtype=np.float64)
    Tx = np.empty(M + 1, dtype=np.float64)
    Ty = np.empty(M + 1, dtype=np.float64)

    if closed:
        for k in range(M):
            dn = x[k]
            Px[k] = base_pts[k, 0] + dn * base_n[k, 0]
            Py[k] = base_pts[k, 1] + dn * base_n[k, 1]
            th = base_th[k] + x[M + k]
            Tx[k] = math.cos(th)
            Ty[k] = math.sin(th)
        Px[M] = Px[0]
        Py[M] = Py[0]
        Tx[M] = Tx[0]
        Ty[M] = Ty[0]
        aa_off = 2 * M
    else:
        Px[0] = node0[0]
        Py[0] = node0[1]
        Px[M] = node_last[0]
        Py[M] = node_last[1]
        for k in range(M - 1):
            dn = x[k]
            Px[k + 1] = base_pts[k, 0] + dn * base_n[k, 0]
            Py[k + 1] = base_pts[k, 1] + dn * base_n[k, 1]
            th = base_th[k] + x[(M - 1) + k]
            Tx[k + 1] = math.cos(th)
            Ty[k + 1] = math.sin(th)
        pos_x = 2 * (M - 1)
        if lock_start_tan:
            Tx[0] = t_start[0]
            Ty[0] = t_start[1]
        else:
            th0 = th_start + x[pos_x]
            Tx[0] = math.cos(th0)
            Ty[0] = math.sin(th0)
            pos_x += 1
        if lock_end_tan:
            Tx[M] = t_end[0]
            Ty[M] = t_end[1]
        else:
            thM = th_end + x[pos_x]
            Tx[M] = math.cos(thM)
            Ty[M] = math.sin(thM)
            pos_x += 1
        aa_off = pos_x

    k0_arr = np.empty(M, dtype=np.float64)
    k1_arr = np.empty(M, dtype=np.float64)
    pos = 0

    for k in range(M):
        p0x, p0y = Px[k], Py[k]
        p3x, p3y = Px[k + 1], Py[k + 1]
        a_l = x[aa_off + 2 * k]
        a_r = x[aa_off + 2 * k + 1]
        p1x = p0x + a_l * Tx[k]
        p1y = p0y + a_l * Ty[k]
        p2x = p3x - a_r * Tx[k + 1]
        p2y = p3y - a_r * Ty[k + 1]

        s0 = sub_offsets[k]
        s1 = sub_offsets[k + 1]
        for j in range(s0, s1):
            t = flat_us[j]
            mt = 1.0 - t
            mt2 = mt * mt
            t2 = t * t
            b0 = mt2 * mt
            b1 = 3.0 * mt2 * t
            b2 = 3.0 * mt * t2
            b3 = t2 * t
            res_out[pos] = (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x - flat_subs[j, 0]) * inv_S
            res_out[pos + 1] = (b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y - flat_subs[j, 1]) * inv_S
            pos += 2

        v0x, v0y = p1x - p0x, p1y - p0y
        v1x, v1y = p2x - p1x, p2y - p1y
        v2x, v2y = p3x - p2x, p3y - p2y
        n0 = math.hypot(v0x, v0y)
        n2 = math.hypot(v2x, v2y)
        if n0 < 1e-9 or n2 < 1e-9:
            k0_arr[k] = 0.0
            k1_arr[k] = 0.0
        else:
            k0_arr[k] = (2.0 / 3.0) * (v0x * v1y - v0y * v1x) / (n0 * n0 * n0)
            k1_arr[k] = (2.0 / 3.0) * (v1x * v2y - v1y * v2x) / (n2 * n2 * n2)

        a2x, a2y = p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y
        b2x, b2y = p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y
        prev_kap = 0.0
        for idx in range(5):
            t = 0.1 + 0.2 * idx
            mt = 1.0 - t
            mt2 = mt * mt
            t2 = t * t
            d1x = 3.0 * mt2 * v0x + 6.0 * mt * t * v1x + 3.0 * t2 * v2x
            d1y = 3.0 * mt2 * v0y + 6.0 * mt * t * v1y + 3.0 * t2 * v2y
            d2x = 6.0 * mt * a2x + 6.0 * t * b2x
            d2y = 6.0 * mt * a2y + 6.0 * t * b2y
            sp2 = d1x * d1x + d1y * d1y
            sp = math.sqrt(sp2 if sp2 > 1e-9 else 1e-9)
            den = sp * sp2
            if den < 1e-9:
                den = 1e-9
            kap = (d1x * d2y - d1y * d2x) / den
            res_out[pos] = w_bend * kap * math.sqrt(0.2 * sp * S)
            pos += 1
            if idx > 0:
                res_out[pos] = w_jerk * (kap - prev_kap) * S
                pos += 1
            prev_kap = kap

    for k in range(1, M):
        res_out[pos] = w_g2 * (k1_arr[k - 1] - k0_arr[k]) * S
        pos += 1
    if closed:
        res_out[pos] = w_g2 * (k1_arr[M - 1] - k0_arr[0]) * S
        pos += 1

    return res_out


def _map_open_node_indices(segs: list[np.ndarray], Q: np.ndarray) -> list[int] | None:
    """Monotonically map segment endpoints `[0..M]` onto open polyline `Q`."""
    M = len(segs)
    nQ = len(Q)
    if nQ < M + 1:
        return None
    idx = [0]
    for k in range(1, M):
        lo = idx[-1] + 1
        hi = nQ - (M - k)
        if lo > hi:
            return None
        d2 = np.sum((Q[lo:hi + 1] - segs[k][0]) ** 2, axis=1)
        idx.append(lo + int(np.argmin(d2)))
    idx.append(nQ - 1)
    return idx


def _build_closed_unwrapped_q(segs: list[np.ndarray], Q: np.ndarray) -> np.ndarray | None:
    """Roll closed polyline `Q` cleanly so index 0 aligns with `segs[0][0]`."""
    if len(Q) < 4:
        return None
    closed_dup = float(np.hypot(*(Q[-1] - Q[0]))) < 1e-6
    Q_base = Q[:-1] if closed_dup else Q
    nQ = len(Q_base)
    if nQ < len(segs) + 1:
        return None
    i0 = int(np.argmin(np.sum((Q_base - segs[0][0]) ** 2, axis=1)))
    Q_rot = np.roll(Q_base, -i0, axis=0)
    return np.vstack([Q_rot, Q_rot[:1]])


def optimize_global_g2(
    segs: list[np.ndarray],
    Q: np.ndarray,
    S: float = 4.0,
    closed: bool = False,
    max_node_shift: float = 0.30,
    lam_g2: float = 0.42,
    lam_jerk: float = 0.10,
    lam_bend: float = 0.006,
    lock_start_tan: bool = True,
    lock_end_tan: bool = True,
    outer_iters: int = 2,
    max_nfev: int = 14,
) -> list[np.ndarray]:
    """Optimize G1/G2 continuity, clothoid jerk, bending energy, and orthogonal data error globally."""
    M = len(segs)
    if M < 2:
        return segs

    Q = np.asarray(Q, dtype=np.float64)
    Q_use = _build_closed_unwrapped_q(segs, Q) if closed else Q
    if Q_use is None:
        return segs

    if M > 16:
        node_idx = _map_open_node_indices(segs, Q_use)
        if node_idx is None:
            return segs
        cur = [c.copy() for c in segs]
        win = 12
        stride = 8
        starts = list(range(0, M - win, stride))
        if not starts or starts[-1] + win < M:
            starts.append(M - win)
        for i0 in starts:
            i1 = i0 + win
            Q_win = Q_use[node_idx[i0]:node_idx[i1] + 1]
            ws_lock = lock_start_tan if (not closed and i0 == 0) else True
            we_lock = lock_end_tan if (not closed and i1 == M) else True
            cur[i0:i1] = optimize_global_g2(
                cur[i0:i1], Q_win, S=S, closed=False,
                max_node_shift=max_node_shift, lam_g2=lam_g2, lam_jerk=lam_jerk, lam_bend=lam_bend,
                lock_start_tan=ws_lock, lock_end_tan=we_lock,
                outer_iters=outer_iters, max_nfev=max_nfev,
            )
        if closed:
            half = win // 2
            Q_base = Q_use[:-1]
            nB = len(Q_base)
            s_start = node_idx[M - half] % nB
            Q_seam_rot = np.roll(Q_base, -s_start, axis=0)
            seam_segs = [c.copy() for c in (cur[M - half:] + cur[:half])]
            # Locate end index on Q_seam_rot cleanly
            end_i = int(np.argmin(np.sum((Q_seam_rot - seam_segs[-1][3]) ** 2, axis=1)))
            if end_i > len(seam_segs):
                Q_seam_slice = Q_seam_rot[:end_i + 1]
                seam_opt = optimize_global_g2(
                    seam_segs, Q_seam_slice, S=S, closed=False,
                    max_node_shift=max_node_shift, lam_g2=lam_g2, lam_jerk=lam_jerk, lam_bend=lam_bend,
                    lock_start_tan=True, lock_end_tan=True,
                    outer_iters=1, max_nfev=max_nfev,
                )
                cur[M - half:] = seam_opt[:half]
                cur[:half] = seam_opt[half:]
                cur[-1][3] = cur[0][0].copy()
        return cur

    node_idx = _map_open_node_indices(segs, Q_use)
    if node_idx is None:
        return segs

    sub_list = []
    u_list = []
    for k in range(M):
        sub = Q_use[node_idx[k]:node_idx[k + 1] + 1]
        if len(sub) < 2:
            return segs
        if len(sub) > 16:
            idx_s = np.linspace(0, len(sub) - 1, 16).round().astype(int)
            sub = sub[idx_s]
        u_list.append(BF._chord_param(sub))
        sub_list.append(sub)

    flat_subs = np.ascontiguousarray(np.vstack(sub_list), dtype=np.float64)
    flat_us = np.ascontiguousarray(np.concatenate(u_list), dtype=np.float64)
    sub_offsets = np.zeros(M + 1, dtype=np.int32)
    for k in range(M):
        sub_offsets[k + 1] = sub_offsets[k] + len(sub_list[k])

    segs_arr = np.ascontiguousarray(np.asarray(segs, dtype=np.float64))
    err_before = float(_jit_reproject_all(segs_arr, flat_subs, flat_us, sub_offsets, 2))

    # Build node frames and check smooth tangent joins
    base_pts_list = []
    base_th_list = []
    base_n_list = []
    a_init = []
    a_lo = []
    a_hi = []

    if closed:
        join_indices = range(M)
    else:
        ch0 = float(np.hypot(*(segs[0][3] - segs[0][0])))
        a_init.append(max(0.04 * S, float(np.hypot(*(segs[0][1] - segs[0][0])))))
        a_lo.append(min(0.04 * S, 0.25 * ch0))
        a_hi.append(max(0.06 * S, 1.05 * ch0))
        join_indices = range(1, M)

    for k in join_indices:
        prev_seg = segs[(k - 1) % M]
        next_seg = segs[k]
        v_l = prev_seg[3] - prev_seg[2]
        v_r = next_seg[1] - next_seg[0]
        tl = _unit(v_l)
        tr = _unit(v_r)
        if float(tl @ tr) < 0.90:
            return segs
        tm = _unit(tl + tr)
        base_pts_list.append(next_seg[0].copy())
        base_th_list.append(float(math.atan2(tm[1], tm[0])))
        base_n_list.append(np.array([-tm[1], tm[0]], dtype=np.float64))
        ch_prev = float(np.hypot(*(prev_seg[3] - prev_seg[0])))
        ch_next = float(np.hypot(*(next_seg[3] - next_seg[0])))
        if not closed:
            a_init.append(max(0.04 * S, float(np.hypot(*v_l))))
            a_lo.append(min(0.04 * S, 0.25 * ch_prev))
            a_hi.append(max(0.06 * S, 1.05 * ch_prev))
            a_init.append(max(0.04 * S, float(np.hypot(*v_r))))
            a_lo.append(min(0.04 * S, 0.25 * ch_next))
            a_hi.append(max(0.06 * S, 1.05 * ch_next))

    if closed:
        a_init = []
        a_lo = []
        a_hi = []
        for k in range(M):
            ch_k = float(np.hypot(*(segs[k][3] - segs[k][0])))
            lo_k = min(0.04 * S, 0.25 * ch_k)
            hi_k = max(0.06 * S, 1.05 * ch_k)
            a_init.append(max(lo_k, float(np.hypot(*(segs[k][1] - segs[k][0])))))
            a_init.append(max(lo_k, float(np.hypot(*(segs[k][3] - segs[k][2])))))
            a_lo.extend([lo_k, lo_k])
            a_hi.extend([hi_k, hi_k])
    else:
        chn = float(np.hypot(*(segs[-1][3] - segs[-1][0])))
        a_init.append(max(0.04 * S, float(np.hypot(*(segs[-1][3] - segs[-1][2])))))
        a_lo.append(min(0.04 * S, 0.25 * chn))
        a_hi.append(max(0.06 * S, 1.05 * chn))

    t_start = _unit(segs[0][1] - segs[0][0])
    t_end = _unit(segs[-1][3] - segs[-1][2])
    th_start = float(math.atan2(t_start[1], t_start[0]))
    th_end = float(math.atan2(t_end[1], t_end[0]))
    node0 = np.ascontiguousarray(segs[0][0], dtype=np.float64)
    node_last = np.ascontiguousarray(segs[-1][3], dtype=np.float64)
    base_pts_arr = np.ascontiguousarray(base_pts_list, dtype=np.float64)
    base_th_arr = np.ascontiguousarray(base_th_list, dtype=np.float64)
    base_n_arr = np.ascontiguousarray(base_n_list, dtype=np.float64)

    n_nodes_var = M if closed else (M - 1)
    n_end_th = 0 if closed else ((0 if lock_start_tan else 1) + (0 if lock_end_tan else 1))
    shift_lim = max_node_shift * S

    x0 = np.concatenate([
        np.zeros(n_nodes_var, dtype=np.float64),
        np.zeros(n_nodes_var, dtype=np.float64),
        np.zeros(n_end_th, dtype=np.float64),
        np.asarray(a_init, dtype=np.float64),
    ])
    lb = np.concatenate([
        np.full(n_nodes_var, -shift_lim, dtype=np.float64),
        np.full(n_nodes_var, -0.36, dtype=np.float64),
        np.full(n_end_th, -0.10, dtype=np.float64),
        np.asarray(a_lo, dtype=np.float64),
    ])
    ub = np.concatenate([
        np.full(n_nodes_var, shift_lim, dtype=np.float64),
        np.full(n_nodes_var, 0.36, dtype=np.float64),
        np.full(n_end_th, 0.10, dtype=np.float64),
        np.asarray(a_hi, dtype=np.float64),
    ])
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    def _unpack_arr(x: np.ndarray) -> np.ndarray:
        Px = np.empty(M + 1, dtype=np.float64)
        Py = np.empty(M + 1, dtype=np.float64)
        Tx = np.empty(M + 1, dtype=np.float64)
        Ty = np.empty(M + 1, dtype=np.float64)
        if closed:
            for k in range(M):
                dn = x[k]
                Px[k] = base_pts_arr[k, 0] + dn * base_n_arr[k, 0]
                Py[k] = base_pts_arr[k, 1] + dn * base_n_arr[k, 1]
                th = base_th_arr[k] + x[M + k]
                Tx[k] = math.cos(th)
                Ty[k] = math.sin(th)
            Px[M], Py[M] = Px[0], Py[0]
            Tx[M], Ty[M] = Tx[0], Ty[0]
            aa_off = 2 * M
        else:
            Px[0], Py[0] = node0[0], node0[1]
            Px[M], Py[M] = node_last[0], node_last[1]
            for k in range(M - 1):
                dn = x[k]
                Px[k + 1] = base_pts_arr[k, 0] + dn * base_n_arr[k, 0]
                Py[k + 1] = base_pts_arr[k, 1] + dn * base_n_arr[k, 1]
                th = base_th_arr[k] + x[(M - 1) + k]
                Tx[k + 1] = math.cos(th)
                Ty[k + 1] = math.sin(th)
            pos_x = 2 * (M - 1)
            if lock_start_tan:
                Tx[0], Ty[0] = t_start[0], t_start[1]
            else:
                th0 = th_start + x[pos_x]
                Tx[0], Ty[0] = math.cos(th0), math.sin(th0)
                pos_x += 1
            if lock_end_tan:
                Tx[M], Ty[M] = t_end[0], t_end[1]
            else:
                thM = th_end + x[pos_x]
                Tx[M], Ty[M] = math.cos(thM), math.sin(thM)
                pos_x += 1
            aa_off = pos_x

        out = np.empty((M, 4, 2), dtype=np.float64)
        for k in range(M):
            a_l = x[aa_off + 2 * k]
            a_r = x[aa_off + 2 * k + 1]
            out[k, 0, 0], out[k, 0, 1] = Px[k], Py[k]
            out[k, 3, 0], out[k, 3, 1] = Px[k + 1], Py[k + 1]
            out[k, 1, 0], out[k, 1, 1] = Px[k] + a_l * Tx[k], Py[k] + a_l * Ty[k]
            out[k, 2, 0], out[k, 2, 1] = Px[k + 1] - a_r * Tx[k + 1], Py[k + 1] - a_r * Ty[k + 1]
        return out

    w_g2 = math.sqrt(max(lam_g2, 0.0)) * 3.1
    w_jerk = math.sqrt(max(lam_jerk, 0.0)) * 1.6
    w_bend = math.sqrt(max(lam_bend, 0.0))

    def _residuals(x: np.ndarray) -> np.ndarray:
        return _jit_global_g2_residuals(
            x, M, bool(closed), bool(lock_start_tan), bool(lock_end_tan),
            node0, node_last, t_start, t_end, th_start, th_end,
            base_pts_arr, base_th_arr, base_n_arr,
            flat_subs, flat_us, sub_offsets,
            float(S), float(w_g2), float(w_jerk), float(w_bend),
        )

    try:
        sol = least_squares(_residuals, x0, bounds=(lb, ub), method='trf', max_nfev=max_nfev, ftol=1e-4, xtol=1e-4)
        cand_arr = _unpack_arr(sol.x)
        err_after = float(_jit_reproject_all(cand_arr, flat_subs, flat_us, sub_offsets, 2))
        if outer_iters >= 2 and float(np.max(np.abs(sol.x - x0))) > 1e-3:
            sol2 = least_squares(
                _residuals, sol.x, bounds=(lb, ub), method='trf',
                max_nfev=max(8, max_nfev - 4), ftol=1e-4, xtol=1e-4,
            )
            cand2 = _unpack_arr(sol2.x)
            err2 = float(_jit_reproject_all(cand2, flat_subs, flat_us, sub_offsets, 2))
            if err2 <= max(err_before * 1.15, (0.44 if S >= 2.0 else 0.36) * S):
                cand_arr, err_after = cand2, err2

        if not np.all(np.isfinite(cand_arr)):
            return segs
        err_cap = max(err_before * 1.15, (0.44 if S >= 2.0 else 0.36) * S)
        if err_after > err_cap:
            return segs
        for k in range(M):
            c = cand_arr[k]
            chL = float(np.hypot(*(c[3] - c[0])))
            h1 = float(np.hypot(*(c[1] - c[0])))
            h2 = float(np.hypot(*(c[3] - c[2])))
            if chL > 1e-6 and (h1 > 1.70 * chL + 1e-6 or h2 > 1.70 * chL + 1e-6):
                return segs
        if closed:
            cand_arr[-1, 3] = cand_arr[0, 0]
        else:
            cand_arr[0, 0] = node0
            cand_arr[-1, 3] = node_last
        return [cand_arr[k].copy() for k in range(M)]
    except Exception:
        return segs


def reduce_smooth_knots(
    segs: list[np.ndarray],
    Q: np.ndarray,
    S: float = 4.0,
    err: float = 0.95,
    closed: bool = False,
    line_tol: float = 0.14,
    arc_tol: float = 0.18,
) -> tuple[list[np.ndarray], int]:
    """Progressive global best-first knot removal grounded directly on dense reference `Q`."""
    M = len(segs)
    if M < 2 or (closed and M <= 3):
        return segs, 0

    Q = np.asarray(Q, dtype=np.float64)
    Q_use = _build_closed_unwrapped_q(segs, Q) if closed else Q
    if Q_use is None:
        return segs, 0
    node_idx = _map_open_node_indices(segs, Q_use)
    if node_idx is None:
        return segs, 0

    cur_segs = [c.copy() for c in segs]
    spans = [(node_idx[k], node_idx[k + 1] - node_idx[k]) for k in range(M)]
    nQ_base = len(Q_use) - 1

    lt = max(line_tol, 0.14 if S >= 2.0 else 0.11) * S
    at = (arc_tol if S >= 2.0 else min(arc_tol, 0.16)) * S
    err_lim = (0.64 if S >= 2.0 else 0.50) * err

    def _slice_span(start_i: int, length: int, p_start: np.ndarray, p_end: np.ndarray) -> np.ndarray:
        if not closed:
            sub = Q_use[start_i:start_i + length + 1].copy()
        else:
            idxs = [(start_i + t) % nQ_base for t in range(length + 1)]
            sub = Q_use[:-1][idxs].copy()
        if len(sub) >= 2:
            sub[0] = p_start
            sub[-1] = p_end
        if len(sub) > 33:
            sub = sub[np.linspace(0, len(sub) - 1, 33).round().astype(int)]
        return sub

    def _eval_merge(k: int):
        n = len(cur_segs)
        if n < 2 or (closed and n <= 3):
            return None
        if not closed and k >= n - 1:
            return None
        nxt = (k + 1) % n
        c1, c2 = cur_segs[k], cur_segs[nxt]
        t1_e = _unit(c1[3] - c1[2])
        t2_s = _unit(c2[1] - c2[0])
        if float(t1_e @ t2_s) < 0.985:
            return None

        t_s = _unit(c1[1] - c1[0])
        t_e = _unit(c2[3] - c2[2])
        if float(t_s @ t_e) <= -0.45:
            return None

        ch = c2[3] - c1[0]
        chL = float(np.hypot(ch[0], ch[1]))
        if chL < 1e-6:
            return None

        pts_ref = _slice_span(spans[k][0], spans[k][1] + spans[nxt][1], c1[0], c2[3])
        if len(pts_ref) < 3:
            return None
        arc_l = float(np.hypot(*np.diff(pts_ref, axis=0).T).sum())
        if arc_l > 1.95 * chL:
            return None

        u_ch = ch / chL
        n_ch = np.array([-u_ch[1], u_ch[0]], dtype=np.float64)
        max_perp = float(np.abs((pts_ref - c1[0]) @ n_ch).max())

        if max_perp <= lt and float(t_s @ u_ch) >= 0.996 and float(t_e @ u_ch) >= 0.996:
            cand = np.array([c1[0], c1[0] + ch / 3.0, c1[0] + 2.0 * ch / 3.0, c2[3]], dtype=np.float64)
            score = max_perp / max(err_lim, 1e-6)
            return (score, cand)

        arc = _fit_arc_endpoints(pts_ref)
        if arc is not None:
            cen, r, max_eA, _, t0_a, t1_a, sgn, span = arc
            if 0.45 * S < r < 350.0 * S and max_eA <= at and span <= 0.85 * math.pi:
                if float(t0_a @ t_s) > 0.996 and float(t1_a @ t_e) > 0.996:
                    cand = _arc_to_cubic(c1[0], c2[3], cen, r, sgn, span)
                    score = 0.04 + max_eA / max(err_lim, 1e-6)
                    return (score, cand)

        c_m, max_eC, _ = _fit_cubic_span(pts_ref, t_s, -t_e, err_lim)
        if max_eC <= err_lim:
            h1 = float(np.hypot(*(c_m[1] - c_m[0])))
            h2 = float(np.hypot(*(c_m[3] - c_m[2])))
            bwd_short = (chL < 3.0 * S) and (float(t_s @ u_ch) < -0.15 or float(t_e @ u_ch) < -0.15)
            if h1 <= 1.05 * chL + 1e-6 and h2 <= 1.05 * chL + 1e-6 and not bwd_short:
                r1 = _cubic_curv_roughness(c1, S=S)
                r2 = _cubic_curv_roughness(c2, S=S)
                rm = _cubic_curv_roughness(c_m, S=S)
                if rm <= 1.15 * (r1 + r2 + 0.25):
                    score = 0.08 + max_eC / max(err_lim, 1e-6) + 0.05 * rm
                    return (score, c_m)
        return None

    dropped = 0
    cand_cache: dict[int, tuple[float, np.ndarray] | None] = {}
    n_knots = len(cur_segs) if closed else (len(cur_segs) - 1)
    for k in range(n_knots):
        cand_cache[k] = _eval_merge(k)

    while True:
        best_k = -1
        best_score = math.inf
        best_cand = None
        n_cur = len(cur_segs)
        if n_cur < 2 or (closed and n_cur <= 3):
            break
        n_knots = n_cur if closed else (n_cur - 1)
        for k in range(n_knots):
            res = cand_cache.get(k)
            if res is not None and res[0] < best_score:
                best_score = res[0]
                best_k = k
                best_cand = res[1]
        if best_k < 0 or best_cand is None:
            break

        nxt = (best_k + 1) % n_cur
        cur_segs[best_k] = best_cand
        spans[best_k] = (spans[best_k][0], spans[best_k][1] + spans[nxt][1])
        cur_segs.pop(nxt)
        spans.pop(nxt)
        dropped += 1

        n_new = len(cur_segs)
        if n_new < 2 or (closed and n_new <= 3):
            break
        new_knots = n_new if closed else (n_new - 1)
        # Re-index cached candidates cleanly around modified position
        pivot = (best_k - 1) % n_new if (closed and best_k >= n_new) else best_k
        new_cache: dict[int, tuple[float, np.ndarray] | None] = {}
        dirty = {pivot, (pivot - 1) % n_new} if closed else {max(0, pivot - 1), min(new_knots - 1, pivot)}
        for k in range(new_knots):
            if k in dirty:
                new_cache[k] = _eval_merge(k)
            else:
                old_idx = k if nxt > k else k + 1
                new_cache[k] = cand_cache.get(old_idx)
        cand_cache = new_cache

    return cur_segs, dropped


def _is_straight_cubic(c: np.ndarray, S: float = 4.0, tol: float = 0.08) -> bool:
    """Return True if cubic `c` represents a straight segment within `tol * S` and collinear handles."""
    d = c[3] - c[0]
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return True
    u = d / L
    nn = np.array([-u[1], u[0]], dtype=np.float64)
    if max(abs(float((c[1] - c[0]) @ nn)), abs(float((c[2] - c[0]) @ nn))) > tol * S:
        return False
    v0 = c[1] - c[0]
    v1 = c[3] - c[2]
    n0 = float(np.hypot(v0[0], v0[1]))
    n1 = float(np.hypot(v1[0], v1[1]))
    if n0 > 1e-6 and float((v0 / n0) @ u) < 0.9985:
        return False
    if n1 > 1e-6 and float((v1 / n1) @ u) < 0.9985:
        return False
    return True


def _align_mild_g1(segs: list[np.ndarray], kinds: list[str] | None, closed: bool, S: float = 1.0) -> None:
    """Repair residual tangent kinks across adjacent smooth (and smooth L-C / C-L) joins."""
    n = len(segs)
    if n < 2:
        return
    pairs = range(n) if closed else range(n - 1)
    if S < 2.0:
        for k in pairs:
            nxt = (k + 1) % n
            if kinds is not None and (kinds[k] == 'L' or kinds[nxt] == 'L'):
                continue
            c1, c2 = segs[k], segs[nxt]
            v1 = c1[3] - c1[2]
            v2 = c2[1] - c2[0]
            n1 = float(np.hypot(v1[0], v1[1]))
            n2 = float(np.hypot(v2[0], v2[1]))
            if n1 > 1e-6 and n2 > 1e-6:
                t1, t2 = v1 / n1, v2 / n2
                dot = float(t1 @ t2)
                if 0.927 < dot < 0.9975:
                    tm = _unit(t1 + t2)
                    c1[2] = c1[3] - n1 * tm
                    c2[1] = c2[0] + n2 * tm
        return

    for k in pairs:
        nxt = (k + 1) % n
        c1, c2 = segs[k], segs[nxt]
        s1 = (kinds[k] == 'L') if kinds is not None else _is_straight_cubic(c1, S=S)
        s2 = (kinds[nxt] == 'L') if kinds is not None else _is_straight_cubic(c2, S=S)
        if s1 and s2:
            continue
        v1 = c1[3] - c1[2]
        v2 = c2[1] - c2[0]
        n1 = float(np.hypot(v1[0], v1[1]))
        n2 = float(np.hypot(v2[0], v2[1]))
        if n1 <= 1e-6 or n2 <= 1e-6:
            continue
        t1, t2 = v1 / n1, v2 / n2
        if not s1 and not s2:
            dot = float(t1 @ t2)
            if 0.940 < dot < 0.999985:
                tm = _unit(n1 * t1 + n2 * t2)
                new1 = c1[3] - n1 * tm
                new2 = c2[0] + n2 * tm
                sh1 = 0.375 * float(np.hypot(*(new1 - c1[2])))
                sh2 = 0.375 * float(np.hypot(*(new2 - c2[1])))
                chL1 = float(np.hypot(*(c1[3] - c1[0])))
                chL2 = float(np.hypot(*(c2[3] - c2[0])))
                cap1 = min(0.20 * S, max(0.125 * S, 0.016 * chL1))
                cap2 = min(0.20 * S, max(0.125 * S, 0.016 * chL2))
                if sh1 <= cap1 and sh2 <= cap2 and n1 <= 0.95 * max(chL1, 1e-6) and n2 <= 0.95 * max(chL2, 1e-6):
                    c1[2] = new1
                    c2[1] = new2
        elif s1 and not s2:
            u_l = _unit(c1[3] - c1[0])
            dot = float(u_l @ t2)
            if 0.927 <= dot < 0.999985 and float((c2[3] - c2[0]) @ u_l) > 0.0:
                n2_proj = n2 * dot
                new2 = c2[0] + n2_proj * u_l
                chL2 = float(np.hypot(*(c2[3] - c2[0])))
                sh_lim = 0.24 * S if n2 <= 3.5 * S else min(0.19 * S, max(0.125 * S, 0.015 * chL2))
                if 0.375 * float(np.hypot(*(new2 - c2[1]))) <= sh_lim:
                    c2[1] = new2
                else:
                    d_l = c1[3] - c1[0]
                    L_l = float(np.hypot(d_l[0], d_l[1]))
                    is_hv = L_l >= 8.0 * S and min(abs(float(d_l[0])), abs(float(d_l[1]))) <= 0.03 * L_l
                    if L_l >= 1.5 * S and not is_hv:
                        n_l = min(0.33 * L_l, 2.5 * S)
                        tm = _unit(n_l * u_l + n2 * t2)
                        new1_l = c1[3] - n_l * tm
                        new2_c = c2[0] + n2 * tm
                        sh1_l = 0.375 * float(np.hypot(*(new1_l - c1[2])))
                        sh2_c = 0.375 * float(np.hypot(*(new2_c - c2[1])))
                        if sh1_l <= 0.14 * S and sh2_c <= 0.16 * S:
                            c1[2] = new1_l
                            c2[1] = new2_c
        elif s2 and not s1:
            u_l = _unit(c2[3] - c2[0])
            dot = float(t1 @ u_l)
            if 0.927 <= dot < 0.999985 and float((c1[3] - c1[0]) @ u_l) > 0.0:
                n1_proj = n1 * dot
                new1 = c1[3] - n1_proj * u_l
                chL1 = float(np.hypot(*(c1[3] - c1[0])))
                sh_lim = 0.24 * S if n1 <= 3.5 * S else min(0.19 * S, max(0.125 * S, 0.015 * chL1))
                if 0.375 * float(np.hypot(*(new1 - c1[2]))) <= sh_lim:
                    c1[2] = new1
                else:
                    d_l = c2[3] - c2[0]
                    L_l = float(np.hypot(d_l[0], d_l[1]))
                    is_hv = L_l >= 8.0 * S and min(abs(float(d_l[0])), abs(float(d_l[1]))) <= 0.03 * L_l
                    if L_l >= 1.5 * S and not is_hv:
                        n_l = min(0.33 * L_l, 2.5 * S)
                        tm = _unit(n1 * t1 + n_l * u_l)
                        new2_l = c2[0] + n_l * tm
                        new1_c = c1[3] - n1 * tm
                        sh2_l = 0.375 * float(np.hypot(*(new2_l - c2[1])))
                        sh1_c = 0.375 * float(np.hypot(*(new1_c - c1[2])))
                        if sh2_l <= 0.14 * S and sh1_c <= 0.16 * S:
                            c2[1] = new2_l
                            c1[2] = new1_c


def polish_chain_g1_and_coalesce(
    segs: list[np.ndarray],
    S: float = 4.0,
    closed: bool = False,
    err: float = 0.95,
) -> list[np.ndarray]:
    """Coalesce smooth L-L facet staircases & <1.8px micro-segments, then lock exact G1 tangents.

    Orientation-canonicalized so shared boundaries stay 100% bit-identical in both directions.
    """
    if S < 2.0 or len(segs) < 2:
        return segs

    def _is_locked_hv(c: np.ndarray) -> bool:
        d = c[3] - c[0]
        dx = abs(float(d[0]))
        dy = abs(float(d[1]))
        chL = math.hypot(dx, dy)
        return _is_straight_cubic(c, S=S) and chL >= 8.0 * S and min(dx, dy) <= 0.03 * chL

    def _is_locked_hv_idx(idx_w: int, seg_list: list[np.ndarray]) -> bool:
        c = seg_list[idx_w]
        if not _is_locked_hv(c):
            return False
        d = c[3] - c[0]
        chL = math.hypot(float(d[0]), float(d[1]))
        n_lst = len(seg_list)
        u_cur = _unit(d)
        if chL <= 18.0 * S and n_lst >= 3 and (closed or 0 < idx_w < n_lst - 1):
            p_c = seg_list[(idx_w - 1) % n_lst]
            n_c = seg_list[(idx_w + 1) % n_lst]
            t_in = _unit(p_c[3] - p_c[2])
            t_out = _unit(n_c[1] - n_c[0])
            dot_l = float(t_in @ u_cur)
            dot_r = float(u_cur @ t_out)
            len_p = float(np.hypot(*(p_c[3] - p_c[0])))
            len_n = float(np.hypot(*(n_c[3] - n_c[0])))
            if (
                0.965 <= dot_l <= 0.99985
                and 0.965 <= dot_r <= 0.99985
                and ((not _is_straight_cubic(p_c, S=S)) or len_p <= 22.0 * S)
                and ((not _is_straight_cubic(n_c, S=S)) or len_n <= 22.0 * S)
            ):
                return False
        if (not closed) and chL <= 15.0 * S and n_lst >= 2 and (idx_w == 0 or idx_w == n_lst - 1):
            nb = seg_list[1] if idx_w == 0 else seg_list[-2]
            if _is_straight_cubic(nb, S=S) and float(np.hypot(*(nb[3] - nb[0]))) <= 18.0 * S:
                u_nb = _unit(nb[3] - nb[0])
                dot_e = float(u_cur @ u_nb)
                if 0.970 <= dot_e <= 0.9996:
                    return False
        return True

    def _parabolic_start_tan(pts: np.ndarray) -> np.ndarray:
        if len(pts) >= 3:
            d1v = pts[1] - pts[0]
            d2v = pts[2] - pts[1]
            d1 = float(np.hypot(d1v[0], d1v[1]))
            d2 = float(np.hypot(d2v[0], d2v[1]))
            if d1 > 1e-6 and d2 > 1e-6:
                tp = ((2.0 * d1 + d2) / (d1 + d2)) * (d1v / d1) - (d1 / (d1 + d2)) * (d2v / d2)
                tu = _unit(tp)
                if float(tu @ (d1v / d1)) >= 0.94:
                    return tu
        return _unit(pts[1] - pts[0])

    flip = False
    work = [c.copy() for c in segs]
    if not closed:
        p_s = (round(float(work[0][0, 0]), 5), round(float(work[0][0, 1]), 5))
        p_e = (round(float(work[-1][3, 0]), 5), round(float(work[-1][3, 1]), 5))
        flip = p_e < p_s
        if p_e == p_s:
            p_a = (round(float(work[0][1, 0]), 5), round(float(work[0][1, 1]), 5))
            p_b = (round(float(work[-1][2, 0]), 5), round(float(work[-1][2, 1]), 5))
            flip = p_b < p_a
        if flip:
            work = [c[::-1].copy() for c in work[::-1]]
    else:
        n_w = len(work)
        best_rot = min(
            range(n_w),
            key=lambda k: (
                round(float(work[k][0, 0]), 5),
                round(float(work[k][0, 1]), 5),
                round(float(work[k][3, 0]), 5),
                round(float(work[k][3, 1]), 5),
            ),
        )
        if best_rot > 0:
            work = work[best_rot:] + work[:best_rot]

    # Pass A: Coalesce consecutive smooth L-L facet staircases & 1..15 deg LL kinks into clean curves/quads
    is_st = [_is_straight_cubic(c, S=S, tol=0.09) and not _is_locked_hv_idx(k_w, work) for k_w, c in enumerate(work)]
    dirs = [_unit(c[3] - c[0]) for c in work]
    lens = [float(np.hypot(*(c[3] - c[0]))) for c in work]

    def _try_coalesce_ll_pair(c0: np.ndarray, c1: np.ndarray) -> np.ndarray | None:
        L0 = float(np.hypot(*(c0[3] - c0[0])))
        L1 = float(np.hypot(*(c1[3] - c1[0])))
        if max(L0, L1) > 22.0 * S or min(L0, L1) < 1e-4:
            return None
        d0 = _unit(c0[3] - c0[0])
        d1 = _unit(c1[3] - c1[0])
        dot = float(d0 @ d1)
        if not (0.965 <= dot <= 0.99985):
            return None
        p0, pm, p2 = c0[0], c0[3], c1[3]
        ch = p2 - p0
        chL = float(np.hypot(ch[0], ch[1]))
        if chL < 1e-6:
            return None
        u_ch = ch / chL
        nn_ch = np.array([-u_ch[1], u_ch[0]], dtype=np.float64)
        h_mid = abs(float((pm - p0) @ nn_ch))
        if h_mid <= 0.085 * S:
            return np.array([p0, p0 + ch / 3.0, p0 + 2.0 * ch / 3.0, p2], dtype=np.float64)
        if 0.5 * h_mid <= 0.106 * S:
            return np.array([p0, (p0 + 2.0 * pm) / 3.0, (p2 + 2.0 * pm) / 3.0, p2], dtype=np.float64)
        return None

    out_a: list[np.ndarray] = []
    n_w = len(work)
    i = 0
    while i < n_w:
        if not is_st[i] or lens[i] >= 24.0 * S:
            out_a.append(work[i])
            i += 1
            continue
        j = i
        cum_turn = 0.0
        while j + 1 < n_w and is_st[j + 1] and lens[j + 1] < 24.0 * S:
            dot = float(dirs[j] @ dirs[j + 1])
            if not (0.965 <= dot <= 0.99996):
                break
            ang_step = math.acos(max(-1.0, min(1.0, dot)))
            if cum_turn + ang_step > math.radians(110.0):
                break
            cum_turn += ang_step
            j += 1
        merged_run = False
        while j > i:
            run = work[i:j + 1]
            if len(run) == 2:
                c_pair = _try_coalesce_ll_pair(run[0], run[1])
                if c_pair is not None:
                    out_a.append(c_pair)
                    i = j + 1
                    merged_run = True
                    break
                j -= 1
                continue
            pts_list = []
            for c_r in run:
                pts_list.append(c_r[0])
                pts_list.append(0.5 * (c_r[0] + c_r[3]))
            pts_list.append(run[-1][3])
            pts = np.asarray(pts_list, dtype=np.float64)
            verts = np.asarray([c_r[0] for c_r in run] + [run[-1][3]], dtype=np.float64)
            ch = pts[-1] - pts[0]
            chL = float(np.hypot(ch[0], ch[1]))
            if chL > 1e-6:
                arc_l = float(np.hypot(*np.diff(pts, axis=0).T).sum())
                if arc_l <= 1.9 * chL:
                    ta = _parabolic_start_tan(verts)
                    if i > 0 or closed:
                        prev_c = work[(i - 1) % n_w]
                        t_prev = _unit(prev_c[3] - prev_c[2])
                        if float(t_prev @ dirs[i]) >= 0.965:
                            ta = t_prev
                    tb_in = _parabolic_start_tan(verts[::-1])
                    if j + 1 < n_w or closed:
                        nxt_c = work[(j + 1) % n_w]
                        t_nxt = _unit(nxt_c[1] - nxt_c[0])
                        if float(dirs[j] @ t_nxt) >= 0.965:
                            tb_in = -t_nxt
                    sags = []
                    for k_v in range(1, len(verts) - 1):
                        m_p = 0.5 * (verts[k_v - 1] + verts[k_v])
                        m_n = 0.5 * (verts[k_v] + verts[k_v + 1])
                        dv_m = m_n - m_p
                        Lm = float(np.hypot(dv_m[0], dv_m[1]))
                        if Lm > 1e-6:
                            sags.append(abs(float((verts[k_v] - m_p) @ np.array([-dv_m[1] / Lm, dv_m[0] / Lm]))))
                    err_lim = 0.095 * S
                    c_fit = None
                    # Try exact circular arc if turn signs along run are uniform
                    crs = [float(dirs[k_u][0] * dirs[k_u + 1][1] - dirs[k_u][1] * dirs[k_u + 1][0]) for k_u in range(i, j)]
                    if crs and (all(v > 0.0 for v in crs) or all(v < 0.0 for v in crs)):
                        arc = _fit_arc_endpoints(pts)
                        if arc is not None:
                            cen_a, r_a, max_eA, _, t0_a, t1_a, sgn_a, span_a = arc
                            if 0.45 * S < r_a < 350.0 * S and max_eA <= err_lim and span_a <= 0.85 * math.pi:
                                if float(t0_a @ ta) >= 0.985 and float(t1_a @ (-tb_in)) >= 0.985:
                                    c_fit = _arc_to_cubic(pts[0], pts[-1], cen_a, r_a, sgn_a, span_a)
                    if c_fit is None:
                        cand_c, max_e, _ = _fit_cubic_span(pts, ta, tb_in, err_lim)
                        h1 = float(np.hypot(*(cand_c[1] - cand_c[0])))
                        h2 = float(np.hypot(*(cand_c[3] - cand_c[2])))
                        if max_e <= err_lim and 0.05 * chL <= h1 <= 1.15 * chL and 0.05 * chL <= h2 <= 1.15 * chL:
                            c_fit = cand_c
                    if c_fit is not None:
                        out_a.append(c_fit)
                        i = j + 1
                        merged_run = True
                        break
            j -= 1
        if not merged_run:
            out_a.append(work[i])
            i += 1
    if closed and len(out_a) >= 4:
        if _is_straight_cubic(out_a[-1], S=S, tol=0.09) and _is_straight_cubic(out_a[0], S=S, tol=0.09):
            if (not _is_locked_hv_idx(len(out_a) - 1, out_a)) and (not _is_locked_hv_idx(0, out_a)):
                c_wrap_a = _try_coalesce_ll_pair(out_a[-1], out_a[0])
                if c_wrap_a is not None:
                    out_a[-1] = c_wrap_a
                    out_a.pop(0)

    # Pass B2 helper: Micro-cubic de-looping & handle normalization on <2.0*S segments
    def _deloop_short_cubics(segs: list[np.ndarray], clamp_bulge: bool = True) -> None:
        for k_b2, seg_b2 in enumerate(segs):
            if _is_straight_cubic(seg_b2, S=S, tol=0.09):
                continue
            dc_b = seg_b2[3] - seg_b2[0]
            Lc_b = float(np.hypot(dc_b[0], dc_b[1]))
            if not (1e-6 < Lc_b < 2.0 * S):
                continue
            uc_b = dc_b / Lc_b
            nc_b = np.array([-uc_b[1], uc_b[0]], dtype=np.float64)
            max_n_b = max(abs(float((seg_b2[1] - seg_b2[0]) @ nc_b)), abs(float((seg_b2[2] - seg_b2[0]) @ nc_b)))
            if max_n_b <= 0.08 * S:
                segs[k_b2] = np.array([seg_b2[0], seg_b2[0] + dc_b / 3.0, seg_b2[0] + 2.0 * dc_b / 3.0, seg_b2[3]], dtype=np.float64)
                continue
            p1_pr = float((seg_b2[1] - seg_b2[0]) @ uc_b)
            p2_pr = float((seg_b2[3] - seg_b2[2]) @ uc_b)
            h1_b = float(np.hypot(*(seg_b2[1] - seg_b2[0])))
            h2_b = float(np.hypot(*(seg_b2[3] - seg_b2[2])))
            if p1_pr < -0.05 * Lc_b or p2_pr < -0.05 * Lc_b:
                segs[k_b2] = np.array([seg_b2[0], seg_b2[0] + dc_b / 3.0, seg_b2[0] + 2.0 * dc_b / 3.0, seg_b2[3]], dtype=np.float64)
            elif max(h1_b, h2_b) > 0.95 * Lc_b or (clamp_bulge and Lc_b < 1.6 * S and max(h1_b, h2_b) > 0.65 * Lc_b and max_n_b > 0.22 * Lc_b):
                t1_u = _unit(seg_b2[1] - seg_b2[0])
                t2_u = _unit(seg_b2[3] - seg_b2[2])
                nh1 = min(max(h1_b, 0.15 * Lc_b), 0.55 * Lc_b)
                nh2 = min(max(h2_b, 0.15 * Lc_b), 0.55 * Lc_b)
                segs[k_b2] = np.array([seg_b2[0], seg_b2[0] + nh1 * t1_u, seg_b2[3] - nh2 * t2_u, seg_b2[3]], dtype=np.float64)

    # Pass B: De-bulge/de-loop <2.0*S segments first, then absorb smooth <2.1*S micro-segments
    ts9 = np.linspace(0.0, 1.0, 9)[:, None]
    mt9 = 1.0 - ts9
    def _eval9(c: np.ndarray) -> np.ndarray:
        return (mt9 ** 3) * c[0] + 3.0 * (mt9 ** 2) * ts9 * c[1] + 3.0 * mt9 * (ts9 ** 2) * c[2] + (ts9 ** 3) * c[3]

    def _try_absorb_pair(
        c1: np.ndarray, c2: np.ndarray,
        prev_seg: np.ndarray | None, next_seg: np.ndarray | None,
        is_first_open: bool, is_last_open: bool,
    ) -> np.ndarray | None:
        L1 = float(np.hypot(*(c1[3] - c1[0])))
        L2 = float(np.hypot(*(c2[3] - c2[0])))
        if min(L1, L2) >= 2.1 * S or _is_locked_hv(c1) or _is_locked_hv(c2):
            return None
        both_short = (L1 < 2.0 * S and L2 < 2.0 * S)
        t1_e = _unit(c1[3] - c1[2])
        t2_s = _unit(c2[1] - c2[0])
        min_dot = 0.84 if both_short else (0.883 if min(L1, L2) < 1.55 * S else 0.940)
        if float(t1_e @ t2_s) < min_dot:
            return None
        t_s = _unit(c1[1] - c1[0])
        t_e = _unit(c2[3] - c2[2])
        if float(t_s @ t_e) <= -0.45:
            return None
        ch = c2[3] - c1[0]
        chL = float(np.hypot(ch[0], ch[1]))
        if chL < 1e-6:
            return None
        pts17 = np.vstack([_eval9(c1), _eval9(c2)[1:]])
        arc_l = float(np.hypot(*np.diff(pts17, axis=0).T).sum())
        if arc_l > (2.05 if both_short else 1.9) * chL:
            return None
        err_b_pair = (0.16 * S) if both_short else ((0.14 * S) if min(L1, L2) < 1.65 * S else (0.115 * S))
        r1 = _cubic_curv_roughness(c1, S=S)
        r2 = _cubic_curv_roughness(c2, S=S)

        def _accept_merge(cm: np.ndarray, me: float) -> bool:
            if me > err_b_pair:
                return False
            h1 = float(np.hypot(*(cm[1] - cm[0])))
            h2 = float(np.hypot(*(cm[3] - cm[2])))
            h_cap = 1.25 * chL if min(L1, L2) < 1.5 * S else 1.15 * chL
            r_slack = 1.15 if min(L1, L2) < 1.5 * S else 0.30
            return (
                h1 <= h_cap
                and h2 <= h_cap
                and _cubic_curv_roughness(cm, S=S) <= 1.35 * (r1 + r2 + r_slack)
            )

        c_m, max_e, _ = _fit_cubic_span(pts17, t_s, -t_e, err_b_pair)
        if _accept_merge(c_m, max_e):
            return c_m
        if min(L1, L2) < 1.6 * S:
            free_l = is_first_open or (prev_seg is not None and float(_unit(prev_seg[3] - prev_seg[2]) @ t_s) < 0.966)
            free_r = is_last_open or (next_seg is not None and float(t_e @ _unit(next_seg[1] - next_seg[0])) < 0.966)
            if L1 < 1.6 * S <= L2 and free_l:
                c_m, max_e, _ = _fit_cubic_span(pts17, _parabolic_start_tan(pts17), -t_e, err_b_pair)
                if _accept_merge(c_m, max_e):
                    return c_m
            elif L2 < 1.6 * S <= L1 and free_r:
                c_m, max_e, _ = _fit_cubic_span(pts17, t_s, _parabolic_start_tan(pts17[::-1]), err_b_pair)
                if _accept_merge(c_m, max_e):
                    return c_m
            elif L1 < 1.8 * S and L2 < 1.8 * S:
                u_ch_p = ch / chL
                n_ch_p = np.array([-u_ch_p[1], u_ch_p[0]], dtype=np.float64)
                if float(np.abs((pts17 - c1[0]) @ n_ch_p).max()) <= 0.10 * S:
                    no_kink_l = (prev_seg is None) or (not _is_straight_cubic(prev_seg, S=S)) or (float(_unit(prev_seg[3] - prev_seg[0]) @ u_ch_p) < 0.966) or (float(_unit(prev_seg[3] - prev_seg[0]) @ u_ch_p) >= 0.9998)
                    no_kink_r = (next_seg is None) or (not _is_straight_cubic(next_seg, S=S)) or (float(u_ch_p @ _unit(next_seg[3] - next_seg[0])) < 0.966) or (float(u_ch_p @ _unit(next_seg[3] - next_seg[0])) >= 0.9998)
                    if no_kink_l and no_kink_r:
                        return np.array([c1[0], c1[0] + ch / 3.0, c1[0] + 2.0 * ch / 3.0, c2[3]], dtype=np.float64)
                ta_b = _parabolic_start_tan(pts17) if free_l else t_s
                tb_b = _parabolic_start_tan(pts17[::-1]) if free_r else -t_e
                c_m, max_e, _ = _fit_cubic_span(pts17, ta_b, tb_b, err_b_pair)
                if _accept_merge(c_m, max_e):
                    return c_m
        return None

    cur = out_a
    for _ in range(3):
        if len(cur) < 2 or (closed and len(cur) <= 3):
            break
        nxt_list: list[np.ndarray] = []
        changed = False
        k = 0
        nc = len(cur)
        while k < nc:
            if k == nc - 1 or (closed and nc - int(changed) <= 3):
                nxt_list.append(cur[k])
                k += 1
                continue
            prev_s = cur[(k - 1) % nc] if (closed or k > 0) else None
            next_s = cur[(k + 2) % nc] if (closed or k + 2 < nc) else None
            c_m = _try_absorb_pair(
                cur[k], cur[k + 1], prev_s, next_s,
                is_first_open=(not closed and k == 0),
                is_last_open=(not closed and k + 1 == nc - 1),
            )
            if c_m is not None:
                nxt_list.append(c_m)
                k += 2
                changed = True
                continue
            nxt_list.append(cur[k])
            k += 1
        if closed and len(nxt_list) >= 4:
            c_wrap = _try_absorb_pair(
                nxt_list[-1], nxt_list[0], nxt_list[-2], nxt_list[1],
                is_first_open=False, is_last_open=False,
            )
            if c_wrap is not None:
                nxt_list[-1] = c_wrap
                nxt_list.pop(0)
                changed = True
        cur = nxt_list
        if not changed:
            break

    _deloop_short_cubics(cur, clamp_bulge=False)

    # Pass B3a: Collapse short-leg (<2.0*S) 1..25 deg L-L kinks (and <=1.6*S, <=18 deg stubs next to locked HV walls)
    def _try_coalesce_short_ll(ia: int, ib: int, seg_list: list[np.ndarray]) -> np.ndarray | None:
        locked_hv_pair = _is_locked_hv_idx(ia, seg_list) or _is_locked_hv_idx(ib, seg_list)
        ca, cb = seg_list[ia], seg_list[ib]
        if not (_is_straight_cubic(ca, S=S, tol=0.09) and _is_straight_cubic(cb, S=S, tol=0.09)):
            return None
        La = float(np.hypot(*(ca[3] - ca[0])))
        Lb = float(np.hypot(*(cb[3] - cb[0])))
        min_l, max_l = min(La, Lb), max(La, Lb)
        if min_l >= 2.0 * S or min_l < 1e-4:
            return None
        dot_ab = float(_unit(ca[3] - ca[0]) @ _unit(cb[3] - cb[0]))
        if not (0.906 <= dot_ab <= 0.99985):
            return None
        is_micro_stub = (min_l <= 1.6 * S and dot_ab >= 0.951)
        if locked_hv_pair and not is_micro_stub:
            return None
        if max_l > (30.0 * S if is_micro_stub else 22.0 * S):
            return None
        p0, pm, p2 = ca[0], ca[3], cb[3]
        ch = p2 - p0
        chL = float(np.hypot(ch[0], ch[1]))
        if chL < 1e-6:
            return None
        u_ch = ch / chL
        nn_ch = np.array([-u_ch[1], u_ch[0]], dtype=np.float64)
        h_mid = abs(float((pm - p0) @ nn_ch))
        h_line_lim = 0.085 * S if locked_hv_pair else 0.10 * S
        h_quad_lim = 0.115 * S if locked_hv_pair else 0.14 * S
        if h_mid <= h_line_lim:
            return np.array([p0, p0 + ch / 3.0, p0 + 2.0 * ch / 3.0, p2], dtype=np.float64)
        if 0.5 * h_mid <= h_quad_lim:
            return np.array([p0, (p0 + 2.0 * pm) / 3.0, (p2 + 2.0 * pm) / 3.0, p2], dtype=np.float64)
        return None

    for _ in range(2):
        if len(cur) < 2 or (closed and len(cur) <= 3):
            break
        nxt_b3a: list[np.ndarray] = []
        changed_b3a = False
        k_a = 0
        nc_a = len(cur)
        while k_a < nc_a:
            if k_a == nc_a - 1 or (closed and nc_a - int(changed_b3a) <= 3):
                nxt_b3a.append(cur[k_a])
                k_a += 1
                continue
            c_ll = _try_coalesce_short_ll(k_a, k_a + 1, cur)
            if c_ll is not None:
                nxt_b3a.append(c_ll)
                k_a += 2
                changed_b3a = True
                continue
            nxt_b3a.append(cur[k_a])
            k_a += 1
        if closed and len(nxt_b3a) >= 4:
            c_wrap_ll = _try_coalesce_short_ll(len(nxt_b3a) - 1, 0, nxt_b3a)
            if c_wrap_ll is not None:
                nxt_b3a[-1] = c_wrap_ll
                nxt_b3a.pop(0)
                changed_b3a = True
        cur = nxt_b3a
        if not changed_b3a:
            break

    # Pass B3: Smooth remaining 1..24 deg L-L kinks (legs >= 1.2*S; protect long >16*S HV walls for >16 deg) via G1-bisector cubics (<=0.065px max dev, 0.0 deg G1)
    if len(cur) >= 2:
        n_b3 = len(cur)
        n_j_b3 = n_b3 if closed else (n_b3 - 1)
        for k_b3 in range(n_j_b3):
            kn_b3 = (k_b3 + 1) % n_b3
            c_a, c_b = cur[k_b3], cur[kn_b3]
            if not (_is_straight_cubic(c_a, S=S, tol=0.09) and _is_straight_cubic(c_b, S=S, tol=0.09)):
                continue
            La = float(np.hypot(*(c_a[3] - c_a[0])))
            Lb = float(np.hypot(*(c_b[3] - c_b[0])))
            if La < 1.2 * S or Lb < 1.2 * S:
                continue
            ua = _unit(c_a[3] - c_a[0])
            ub = _unit(c_b[3] - c_b[0])
            dot_ab = float(ua @ ub)
            if not (0.913 <= dot_ab <= 0.99985):
                continue
            if dot_ab < 0.961 and ((_is_locked_hv_idx(k_b3, cur) and La > 16.0 * S) or (_is_locked_hv_idx(kn_b3, cur) and Lb > 16.0 * S)):
                continue
            tm = _unit(ua + ub)
            sin_h = math.sqrt(max(0.0, 0.5 * (1.0 - dot_ab)))
            if sin_h < 1e-4:
                continue
            h_req = 0.125 * S / sin_h
            ha = min(0.35 * La, h_req)
            hb = min(0.35 * Lb, h_req)
            if ha >= 0.35 * S and hb >= 0.35 * S and ha * sin_h <= 0.13 * S and hb * sin_h <= 0.13 * S:
                cur[k_b3] = np.array([c_a[0], c_a[0] + (La / 3.0) * ua, c_a[3] - ha * tm, c_a[3]], dtype=np.float64)
                cur[kn_b3] = np.array([c_b[0], c_b[0] + hb * tm, c_b[3] - (Lb / 3.0) * ub, c_b[3]], dtype=np.float64)

    # Pass C: Lock all residual smooth joins to <0.5 deg G1
    _align_mild_g1(cur, None, closed=closed, S=S)

    # Pass D: Snap L - C/Q - L rounded corner fillets to exact tangent-continuous circular arcs
    n_d = len(cur)
    if (n_d >= 4 if closed else n_d >= 3):
        max_triples = n_d if closed else (n_d - 2)
        idx_d = 0
        while idx_d < max_triples:
            i_p = idx_d
            i_m = (idx_d + 1) % n_d
            i_n = (idx_d + 2) % n_d
            seg_p, seg_m, seg_n = cur[i_p], cur[i_m], cur[i_n]
            Lp = float(np.hypot(*(seg_p[3] - seg_p[0])))
            Lm = float(np.hypot(*(seg_m[3] - seg_m[0])))
            Ln = float(np.hypot(*(seg_n[3] - seg_n[0])))
            if (
                Lp >= 2.0 * S
                and Ln >= 2.0 * S
                and Lm >= 0.55 * S
                and _is_straight_cubic(seg_p, S=S, tol=0.09)
                and _is_straight_cubic(seg_n, S=S, tol=0.09)
                and not _is_straight_cubic(seg_m, S=S, tol=0.09)
            ):
                u1 = _unit(seg_p[3] - seg_p[0])
                u2 = _unit(seg_n[3] - seg_n[0])
                dot12 = float(u1 @ u2)
                if -0.766 <= dot12 <= 0.940:
                    theta = math.acos(max(-1.0, min(1.0, dot12)))
                    t_ms = _unit(seg_m[1] - seg_m[0])
                    t_me = _unit(seg_m[3] - seg_m[2])
                    if float(u1 @ t_ms) >= 0.927 and float(t_me @ u2) >= 0.927:
                        det = float(u1[0] * u2[1] - u1[1] * u2[0])
                        if abs(det) > 1e-5:
                            dp_v = seg_m[3] - seg_m[0]
                            s_f = float(dp_v[0] * u2[1] - dp_v[1] * u2[0]) / det
                            t_f = float(u1[0] * dp_v[1] - u1[1] * dp_v[0]) / det
                            d_f = 0.5 * (s_f + t_f)
                            if (
                                s_f > 0.3 * S
                                and t_f > 0.3 * S
                                and abs(s_f - t_f) <= 0.70 * S
                                and abs(s_f - d_f) <= 0.35 * S
                                and abs(t_f - d_f) <= 0.35 * S
                            ):
                                V_f = 0.5 * ((seg_m[0] + s_f * u1) + (seg_m[3] - t_f * u2))
                                Pa = V_f - d_f * u1
                                Pb = V_f + d_f * u2
                                rem_p = float((Pa - seg_p[0]) @ u1)
                                rem_n = float((seg_n[3] - Pb) @ u2)
                                if rem_p >= 1.0 * S and rem_n >= 1.0 * S:
                                    r_f = d_f / math.tan(0.5 * theta)
                                    if 0.45 * S <= r_f <= 80.0 * S:
                                        n1 = np.array([-u1[1], u1[0]], dtype=np.float64)
                                        if float(u2 @ n1) < 0.0:
                                            n1 = -n1
                                        cen_f = Pa + r_f * n1
                                        pts_m = _eval9(seg_m)
                                        max_rad_err = float(np.max(np.abs(np.hypot(pts_m[:, 0] - cen_f[0], pts_m[:, 1] - cen_f[1]) - r_f)))
                                        if max_rad_err <= 0.105 * S:
                                            k_h = (4.0 / 3.0) * math.tan(0.25 * theta) * r_f
                                            dp_new = Pa - seg_p[0]
                                            dn_new = seg_n[3] - Pb
                                            cur[i_p] = np.array([seg_p[0], seg_p[0] + dp_new / 3.0, seg_p[0] + 2.0 * dp_new / 3.0, Pa], dtype=np.float64)
                                            cur[i_m] = np.array([Pa, Pa + k_h * u1, Pb - k_h * u2, Pb], dtype=np.float64)
                                            cur[i_n] = np.array([Pb, Pb + dn_new / 3.0, Pb + 2.0 * dn_new / 3.0, seg_n[3]], dtype=np.float64)
                                            idx_d += 2
                                            continue
            idx_d += 1

    _align_mild_g1(cur, None, closed=closed, S=S)
    if flip:
        cur = [c[::-1].copy() for c in cur[::-1]]
    return cur


def optimize_smooth_run(
    typed_segs: list[tuple[str, np.ndarray]],
    Q: np.ndarray,
    S: float = 4.0,
    err: float = 0.95,
    closed: bool = False,
    fair_weight: float = 0.08,
    max_node_shift: float = 0.30,
    line_tol: float = 0.14,
    arc_tol: float = 0.18,
    lock_start_tan: bool = True,
    lock_end_tan: bool = True,
) -> list[np.ndarray]:
    """Canonical-orientation global curve optimizer over smooth non-line runs in `typed_segs`."""
    if not typed_segs:
        return []
    if len(typed_segs) == 1:
        return [typed_segs[0][1].copy()]

    Q = np.asarray(Q, dtype=np.float64)
    smooth_kinds = ('C', 'A', 'Q')
    lam_g2 = 0.42 if S >= 2.0 else 0.30
    lam_bend = 0.006 if S >= 2.0 else 0.002
    mns_eff = max_node_shift if S >= 2.0 else min(max_node_shift, 0.22)

    # Canonical orientation for open spans BEFORE promotion/solving -> bit-identical reversal symmetry
    flip = False
    if not closed and len(Q) >= 2:
        p_start = (round(float(Q[0, 0]), 5), round(float(Q[0, 1]), 5))
        p_end = (round(float(Q[-1, 0]), 5), round(float(Q[-1, 1]), 5))
        flip = p_end < p_start
        if p_end == p_start and len(Q) >= 3:
            p_a = (round(float(Q[1, 0]), 5), round(float(Q[1, 1]), 5))
            p_b = (round(float(Q[-2, 0]), 5), round(float(Q[-2, 1]), 5))
            flip = p_b < p_a
        if flip:
            Q = Q[::-1].copy()
            typed_segs = [(kind, c[::-1].copy()) for kind, c in reversed(typed_segs)]
            lock_start_tan, lock_end_tan = lock_end_tan, lock_start_tan

    def _is_locked_wall(k_idx: int, seg_list: list[tuple[str, np.ndarray]]) -> bool:
        c_k = seg_list[k_idx][1]
        d = c_k[3] - c_k[0]
        dx = abs(float(d[0]))
        dy = abs(float(d[1]))
        chL = math.hypot(dx, dy)
        if chL > 20.0 * S:
            return True
        if chL >= 6.0 * S and min(dx, dy) <= 0.035 * chL:
            n_lst = len(seg_list)
            if chL <= 18.0 * S and (closed or (0 < k_idx < n_lst - 1)) and n_lst >= 3:
                p_kd, p_c = seg_list[(k_idx - 1) % n_lst]
                n_kd, n_c = seg_list[(k_idx + 1) % n_lst]
                u_cur = _unit(d)
                dot_l = float(_unit(p_c[3] - p_c[2]) @ _unit(c_k[1] - c_k[0]))
                dot_r = float(_unit(c_k[3] - c_k[2]) @ _unit(n_c[1] - n_c[0]))
                ch_dot_l = float(_unit(p_c[3] - p_c[0]) @ u_cur)
                ch_dot_r = float(u_cur @ _unit(n_c[3] - n_c[0]))
                left_smooth = (p_kd in smooth_kinds or (p_kd == 'L' and dot_l <= 0.99985)) and dot_l >= 0.975
                right_smooth = (n_kd in smooth_kinds or (n_kd == 'L' and dot_r <= 0.99985)) and dot_r >= 0.975
                # Unlock flat tangent apex on wide smooth curves (gentle neighbor chords <= 20 deg)
                # while keeping corner-bounded rounded-rect walls (quarter-circle neighbor ~45 deg) locked.
                if left_smooth and right_smooth and ch_dot_l >= 0.94 and ch_dot_r >= 0.94:
                    return False
            return True
        return False

    # Promote non-locked curved 'L' micro-stubs & polygonal chord chains to 'C' so smooth curves
    # (like curved hat brims, flat curve apices, or rounded corners) coalesce into clean curves against dense Q.
    n_orig = len(typed_segs)
    if n_orig >= 2:
        promoted = list(typed_segs)
        # Case 1: smooth 'L' stub or unlocked flat apex adjacent to a smooth curve ('C' / 'A' / 'Q')
        for k, (kd, c_k) in enumerate(typed_segs):
            if kd != 'L' or _is_locked_wall(k, typed_segs):
                continue
            chL = float(np.hypot(*(c_k[3] - c_k[0])))
            if chL > 18.0 * S:
                continue
            if chL > 8.0 * S and not (
                (0 < k < n_orig - 1 or closed)
                and typed_segs[(k - 1) % n_orig][0] in smooth_kinds
                and typed_segs[(k + 1) % n_orig][0] in smooth_kinds
            ):
                continue
            has_smooth_nbr = (k > 0 and typed_segs[k - 1][0] in smooth_kinds) or (
                k + 1 < n_orig and typed_segs[k + 1][0] in smooth_kinds
            )
            if not has_smooth_nbr:
                continue
            left_ok = (k == 0 and (lock_start_tan or (k + 1 < n_orig and typed_segs[k + 1][0] in smooth_kinds and float(_unit(c_k[3] - c_k[2]) @ _unit(typed_segs[k + 1][1][1] - typed_segs[k + 1][1][0])) >= 0.980))) or (
                k > 0 and float(_unit(typed_segs[k - 1][1][3] - typed_segs[k - 1][1][2]) @ _unit(c_k[1] - c_k[0])) >= 0.965
            )
            right_ok = (k == n_orig - 1 and (lock_end_tan or (k > 0 and typed_segs[k - 1][0] in smooth_kinds and float(_unit(typed_segs[k - 1][1][3] - typed_segs[k - 1][1][2]) @ _unit(c_k[1] - c_k[0])) >= 0.980))) or (
                k + 1 < n_orig and float(_unit(c_k[3] - c_k[2]) @ _unit(typed_segs[k + 1][1][1] - typed_segs[k + 1][1][0])) >= 0.965
            )
            if left_ok and right_ok:
                promoted[k] = ('C', c_k)

        # Case 2: contiguous polygonal curved-chord runs (>= 2 non-locked 'L's turning 1..12.8 deg per join)
        k_run = 0
        while k_run < n_orig:
            kd, ck = promoted[k_run]
            if kd != 'L' or _is_locked_wall(k_run, promoted):
                k_run += 1
                continue
            k_end = k_run
            while k_end + 1 < n_orig and promoted[k_end + 1][0] == 'L' and not _is_locked_wall(k_end + 1, promoted):
                c_a = promoted[k_end][1]
                c_b = promoted[k_end + 1][1]
                dot_ab = float(_unit(c_a[3] - c_a[2]) @ _unit(c_b[1] - c_b[0]))
                if not (0.975 <= dot_ab <= 0.99985):
                    break
                k_end += 1
            if k_end > k_run:
                for idx_p in range(k_run, k_end + 1):
                    promoted[idx_p] = ('C', promoted[idx_p][1])
                k_run = k_end + 1
            else:
                k_run += 1
        typed_segs = promoted

    # Fast closed-loop path when entire loop is smoothly joined
    if closed and all(kind in smooth_kinds for kind, _ in typed_segs):
        n_all = len(typed_segs)
        all_smooth = True
        for k in range(n_all):
            c1 = typed_segs[k][1]
            c2 = typed_segs[(k + 1) % n_all][1]
            if float(_unit(c1[3] - c1[2]) @ _unit(c2[1] - c2[0])) < 0.965:
                all_smooth = False
                break
        if all_smooth:
            segs = [c.copy() for _, c in typed_segs]
            segs = optimize_global_g2(
                segs, Q, S=S, closed=True, max_node_shift=mns_eff,
                lam_g2=lam_g2, lam_jerk=fair_weight, lam_bend=lam_bend,
            )
            segs, dropped = reduce_smooth_knots(
                segs, Q, S=S, err=err, closed=True, line_tol=line_tol, arc_tol=arc_tol,
            )
            if dropped > 0 and len(segs) >= 2:
                segs = optimize_global_g2(
                    segs, Q, S=S, closed=True, max_node_shift=mns_eff,
                    lam_g2=lam_g2, lam_jerk=fair_weight, lam_bend=lam_bend,
                    outer_iters=1, max_nfev=10,
                )
            _align_mild_g1(segs, None, closed=True, S=S)
            return segs

    out: list[np.ndarray] = []
    out_kinds: list[str] = []
    n = len(typed_segs)
    i = 0
    q_cursor = 0

    def _find_idx_after(pt: np.ndarray, start_pos: int, tail_reserve: int) -> int:
        hi = max(start_pos, len(Q) - 1 - tail_reserve)
        if start_pos >= hi:
            return start_pos
        d2 = np.sum((Q[start_pos:hi + 1] - pt) ** 2, axis=1)
        return start_pos + int(np.argmin(d2))

    while i < n:
        kind, ctrl = typed_segs[i]
        if kind not in smooth_kinds:
            out.append(ctrl.copy())
            out_kinds.append(kind)
            q_cursor = _find_idx_after(ctrl[3], q_cursor, n - 1 - i)
            i += 1
            continue

        j = i + 1
        while j < n and typed_segs[j][0] in smooth_kinds:
            c_prev = typed_segs[j - 1][1]
            c_next = typed_segs[j][1]
            if float(_unit(c_prev[3] - c_prev[2]) @ _unit(c_next[1] - c_next[0])) < 0.965:
                break
            j += 1

        run = [typed_segs[k][1].copy() for k in range(i, j)]
        is_ = 0 if i == 0 else _find_idx_after(run[0][0], q_cursor, n - i)
        ie_ = (len(Q) - 1) if j == n else _find_idx_after(run[-1][3], is_ + len(run), n - j)
        q_cursor = ie_

        if len(run) >= 2 and ie_ > is_ + len(run):
            Q_run = Q[is_:ie_ + 1]
            l_s = True if (i > 0 or lock_start_tan or S < 2.0) else False
            l_e = True if (j < n or lock_end_tan or S < 2.0) else False
            run = optimize_global_g2(
                run, Q_run, S=S, closed=False, max_node_shift=mns_eff,
                lam_g2=lam_g2, lam_jerk=fair_weight, lam_bend=lam_bend,
                lock_start_tan=l_s, lock_end_tan=l_e,
            )
            run, dropped = reduce_smooth_knots(
                run, Q_run, S=S, err=err, closed=False, line_tol=line_tol, arc_tol=arc_tol,
            )
            if dropped > 0 and len(run) >= 2:
                run = optimize_global_g2(
                    run, Q_run, S=S, closed=False, max_node_shift=mns_eff,
                    lam_g2=lam_g2, lam_jerk=fair_weight, lam_bend=lam_bend,
                    lock_start_tan=l_s, lock_end_tan=l_e,
                    outer_iters=1, max_nfev=10,
                )
            for c_r in run:
                out.append(c_r)
                out_kinds.append('C')
        else:
            for k_r in range(i, j):
                out.append(typed_segs[k_r][1].copy())
                out_kinds.append(typed_segs[k_r][0])
        i = j

    _align_mild_g1(out, out_kinds, closed=False, S=S)

    if flip:
        out = [c[::-1].copy() for c in reversed(out)]
    return out
