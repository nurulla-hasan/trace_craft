"""Numba-accelerated native geometry kernels for TraceCraft curve solving.

All kernels use `@njit(nogil=True, cache=True)` with standard IEEE-754 float64
arithmetic (NO `fastmath=True`) so output matches the pure-Python reference and
keeps forward/reverse shared-edge bit-symmetry intact.
"""

from __future__ import annotations

import atexit
import math
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
import numpy as np

try:
    import tracecraft_core as _TC

    HAS_RUST = True
except ImportError:
    _TC = None
    HAS_RUST = False

try:
    from numba import njit

    _HAS_REAL_NUMBA = True
except ImportError:
    _HAS_REAL_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]

        def _decorator(fn):
            return fn

        return _decorator

HAS_NUMBA = bool(HAS_RUST or _HAS_REAL_NUMBA)


@njit(nogil=True, cache=True)
def jit_scan_straight_runs(
    Pw_ext: np.ndarray,
    lt: float,
    min_len: float,
):
    """Exact Numba TLS straight-run scanner for `sharpen_subpixel_corners`."""
    m = Pw_ext.shape[0]
    cum = np.zeros(m, dtype=np.float64)
    for k in range(1, m):
        dx = Pw_ext[k, 0] - Pw_ext[k - 1, 0]
        dy = Pw_ext[k, 1] - Pw_ext[k - 1, 1]
        cum[k] = cum[k - 1] + math.hypot(dx, dy)

    max_runs = max(1, m // 2 + 1)
    out_i0 = np.empty(max_runs, dtype=np.int32)
    out_i1 = np.empty(max_runs, dtype=np.int32)
    out_c = np.empty((max_runs, 2), dtype=np.float64)
    out_u = np.empty((max_runs, 2), dtype=np.float64)
    nr = 0

    i = 0
    while i < m - 2:
        has_best = False
        best_j = 0
        best_cx = 0.0
        best_cy = 0.0
        best_ux = 1.0
        best_uy = 0.0

        j = i + 2
        while j < m:
            cnt = j - i + 1
            sx = 0.0
            sy = 0.0
            for k in range(i, j + 1):
                sx += Pw_ext[k, 0]
                sy += Pw_ext[k, 1]
            cx = sx / cnt
            cy = sy / cnt

            sxx = 0.0
            syy = 0.0
            sxy = 0.0
            for k in range(i, j + 1):
                dx = Pw_ext[k, 0] - cx
                dy = Pw_ext[k, 1] - cy
                sxx += dx * dx
                syy += dy * dy
                sxy += dx * dy

            ang = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            ux = math.cos(ang)
            uy = math.sin(ang)
            if (Pw_ext[j, 0] - Pw_ext[i, 0]) * ux + (Pw_ext[j, 1] - Pw_ext[i, 1]) * uy < 0.0:
                ux = -ux
                uy = -uy

            nx = -uy
            ny = ux
            max_e = 0.0
            for k in range(i, j + 1):
                pe = abs((Pw_ext[k, 0] - cx) * nx + (Pw_ext[k, 1] - cy) * ny)
                if pe > max_e:
                    max_e = pe

            if max_e <= lt:
                if cum[j] - cum[i] >= min_len:
                    has_best = True
                    best_j = j
                    best_cx = cx
                    best_cy = cy
                    best_ux = ux
                    best_uy = uy
                j += 1
            else:
                break

        if has_best:
            out_i0[nr] = i
            out_i1[nr] = best_j
            out_c[nr, 0] = best_cx
            out_c[nr, 1] = best_cy
            out_u[nr, 0] = best_ux
            out_u[nr, 1] = best_uy
            nr += 1
            i = best_j
        else:
            i += 1

    return out_i0[:nr], out_i1[:nr], out_c[:nr], out_u[:nr]


@njit(nogil=True, cache=True)
def _jit_chord_param_slice(Q: np.ndarray, ia: int, ib: int, u_out: np.ndarray) -> None:
    n = ib - ia + 1
    u_out[0] = 0.0
    total = 0.0
    for k in range(1, n):
        dx = Q[ia + k, 0] - Q[ia + k - 1, 0]
        dy = Q[ia + k, 1] - Q[ia + k - 1, 1]
        total += math.hypot(dx, dy)
        u_out[k] = total
    if total > 0.0:
        inv = 1.0 / total
        for k in range(1, n):
            u_out[k] *= inv
    else:
        inv = 1.0 / (n - 1)
        for k in range(1, n):
            u_out[k] = k * inv


@njit(nogil=True, cache=True)
def _jit_gen_bezier_slice(
    Q: np.ndarray,
    ia: int,
    ib: int,
    u: np.ndarray,
    t1x: float,
    t1y: float,
    t2x: float,
    t2y: float,
    ctrl_out: np.ndarray,
) -> None:
    n = ib - ia + 1
    p0x = Q[ia, 0]
    p0y = Q[ia, 1]
    p3x = Q[ib, 0]
    p3y = Q[ib, 1]

    c00 = 0.0
    c01 = 0.0
    c11 = 0.0
    x0 = 0.0
    x1 = 0.0
    t12 = t1x * t2x + t1y * t2y
    t1_2 = t1x * t1x + t1y * t1y
    t2_2 = t2x * t2x + t2y * t2y

    for k in range(n):
        t = u[k]
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        b0 = mt2 * mt
        b1 = 3.0 * mt2 * t
        b2 = 3.0 * mt * t2
        b3 = t2 * t

        c00 += b1 * b1 * t1_2
        c01 += b1 * b2 * t12
        c11 += b2 * b2 * t2_2

        b01 = b0 + b1
        b23 = b2 + b3
        tmpx = Q[ia + k, 0] - (p0x * b01 + p3x * b23)
        tmpy = Q[ia + k, 1] - (p0y * b01 + p3y * b23)

        x0 += b1 * (t1x * tmpx + t1y * tmpy)
        x1 += b2 * (t2x * tmpx + t2y * tmpy)

    det = c00 * c11 - c01 * c01
    seg = math.hypot(p3x - p0x, p3y - p0y)
    if abs(det) > 1e-12:
        a1 = (x0 * c11 - x1 * c01) / det
        a2 = (c00 * x1 - c01 * x0) / det
    else:
        a1 = 0.0
        a2 = 0.0

    if a1 < 1e-6 * seg or a2 < 1e-6 * seg:
        a1 = seg / 3.0
        a2 = a1
    else:
        if a1 > 1.05 * seg:
            a1 = seg
        if a2 > 1.05 * seg:
            a2 = seg
        if 1e-9 < seg < 12.0:
            ux = (p3x - p0x) / seg
            uy = (p3y - p0y) / seg
            if (t1x * ux + t1y * uy) < -0.15:
                if a1 > 0.35 * seg:
                    a1 = 0.35 * seg
            if ((-t2x) * ux + (-t2y) * uy) < -0.15:
                if a2 > 0.35 * seg:
                    a2 = 0.35 * seg

    ctrl_out[0, 0] = p0x
    ctrl_out[0, 1] = p0y
    ctrl_out[1, 0] = p0x + t1x * a1
    ctrl_out[1, 1] = p0y + t1y * a1
    ctrl_out[2, 0] = p3x + t2x * a2
    ctrl_out[2, 1] = p3y + t2y * a2
    ctrl_out[3, 0] = p3x
    ctrl_out[3, 1] = p3y


@njit(nogil=True, cache=True)
def _jit_max_err_sse_slice(
    Q: np.ndarray,
    ia: int,
    ib: int,
    ctrl: np.ndarray,
    u: np.ndarray,
) -> tuple[float, int, float]:
    n = ib - ia + 1
    p0x, p0y = ctrl[0, 0], ctrl[0, 1]
    p1x, p1y = ctrl[1, 0], ctrl[1, 1]
    p2x, p2y = ctrl[2, 0], ctrl[2, 1]
    p3x, p3y = ctrl[3, 0], ctrl[3, 1]

    max_e2 = -1.0
    best_idx = 0
    sse = 0.0
    for k in range(n):
        t = u[k]
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        b0 = mt2 * mt
        b1 = 3.0 * mt2 * t
        b2 = 3.0 * mt * t2
        b3 = t2 * t
        bx = b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x
        by = b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y
        dx = bx - Q[ia + k, 0]
        dy = by - Q[ia + k, 1]
        d2 = dx * dx + dy * dy
        sse += d2
        if d2 > max_e2:
            max_e2 = d2
            best_idx = k
    return max_e2, best_idx, sse


@njit(nogil=True, cache=True)
def _jit_reparam_slice(
    Q: np.ndarray,
    ia: int,
    ib: int,
    ctrl: np.ndarray,
    u: np.ndarray,
) -> None:
    n = ib - ia + 1
    p0x, p0y = ctrl[0, 0], ctrl[0, 1]
    p1x, p1y = ctrl[1, 0], ctrl[1, 1]
    p2x, p2y = ctrl[2, 0], ctrl[2, 1]
    p3x, p3y = ctrl[3, 0], ctrl[3, 1]

    v01x, v01y = p1x - p0x, p1y - p0y
    v12x, v12y = p2x - p1x, p2y - p1y
    v23x, v23y = p3x - p2x, p3y - p2y
    a2x, a2y = p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y
    b2x, b2y = p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y

    for k in range(n):
        t = u[k]
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        b0 = mt2 * mt
        b1 = 3.0 * mt2 * t
        b2 = 3.0 * mt * t2
        b3 = t2 * t

        qx = (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x) - Q[ia + k, 0]
        qy = (b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y) - Q[ia + k, 1]

        d1x = 3.0 * mt2 * v01x + 6.0 * mt * t * v12x + 3.0 * t2 * v23x
        d1y = 3.0 * mt2 * v01y + 6.0 * mt * t * v12y + 3.0 * t2 * v23y
        d2x = 6.0 * mt * a2x + 6.0 * t * b2x
        d2y = 6.0 * mt * a2y + 6.0 * t * b2y

        num = qx * d1x + qy * d1y
        den = (d1x * d1x + d1y * d1y) + (qx * d2x + qy * d2y)
        if abs(den) < 1e-9:
            den = 1e-9
        un = t - num / den
        if un < 0.0:
            un = 0.0
        elif un > 1.0:
            un = 1.0
        u[k] = un


@njit(nogil=True, cache=True)
def _jit_fit_cubic_span_slice(
    Q: np.ndarray,
    ia: int,
    ib: int,
    t0x: float,
    t0y: float,
    t1x: float,
    t1y: float,
    err: float,
    u_buf: np.ndarray,
    ctrl_out: np.ndarray,
    ctrl_tmp: np.ndarray,
) -> tuple[float, float]:
    n = ib - ia + 1
    if n == 2:
        p0x, p0y = Q[ia, 0], Q[ia, 1]
        p1x, p1y = Q[ib, 0], Q[ib, 1]
        d = math.hypot(p1x - p0x, p1y - p0y) / 3.0
        ctrl_out[0, 0] = p0x
        ctrl_out[0, 1] = p0y
        ctrl_out[1, 0] = p0x + t0x * d
        ctrl_out[1, 1] = p0y + t0y * d
        ctrl_out[2, 0] = p1x + t1x * d
        ctrl_out[2, 1] = p1y + t1y * d
        ctrl_out[3, 0] = p1x
        ctrl_out[3, 1] = p1y
        return 0.0, 0.0

    u = u_buf[:n]
    _jit_chord_param_slice(Q, ia, ib, u)
    _jit_gen_bezier_slice(Q, ia, ib, u, t0x, t0y, t1x, t1y, ctrl_out)
    e2, _, sse = _jit_max_err_sse_slice(Q, ia, ib, ctrl_out, u)

    lo_e2 = (0.85 * err) ** 2
    hi_e2 = (3.8 * err) ** 2
    if lo_e2 < e2 < hi_e2:
        for _ in range(4):
            _jit_reparam_slice(Q, ia, ib, ctrl_out, u)
            _jit_gen_bezier_slice(Q, ia, ib, u, t0x, t0y, t1x, t1y, ctrl_tmp)
            e2_new, _, sse_new = _jit_max_err_sse_slice(Q, ia, ib, ctrl_tmp, u)
            if e2_new <= e2:
                for r in range(4):
                    ctrl_out[r, 0] = ctrl_tmp[r, 0]
                    ctrl_out[r, 1] = ctrl_tmp[r, 1]
                e2 = e2_new
                sse = sse_new
                if e2 <= lo_e2:
                    break
            else:
                e2, _, sse = _jit_max_err_sse_slice(Q, ia, ib, ctrl_out, u)
                break

    return math.sqrt(e2), sse


@njit(nogil=True, cache=True)
def _jit_count_cubic_recursive(
    Q: np.ndarray,
    ia0: int,
    ib0: int,
    t1x0: float,
    t1y0: float,
    t2x0: float,
    t2y0: float,
    err: float,
    u_buf: np.ndarray,
    ctrl_a: np.ndarray,
) -> int:
    """Iterative equivalent of `bezier_fit.fit_cubic` returning exact segment count."""
    stack_ia = np.empty(128, dtype=np.int32)
    stack_ib = np.empty(128, dtype=np.int32)
    stack_t1x = np.empty(128, dtype=np.float64)
    stack_t1y = np.empty(128, dtype=np.float64)
    stack_t2x = np.empty(128, dtype=np.float64)
    stack_t2y = np.empty(128, dtype=np.float64)
    stack_d = np.empty(128, dtype=np.int32)

    sp = 0
    stack_ia[sp] = ia0
    stack_ib[sp] = ib0
    stack_t1x[sp] = t1x0
    stack_t1y[sp] = t1y0
    stack_t2x[sp] = t2x0
    stack_t2y[sp] = t2y0
    stack_d[sp] = 0
    sp += 1

    err2 = err * err
    hi_err2 = (err * 4.0) ** 2
    total_segs = 0

    while sp > 0:
        sp -= 1
        ia = stack_ia[sp]
        ib = stack_ib[sp]
        t1x = stack_t1x[sp]
        t1y = stack_t1y[sp]
        t2x = stack_t2x[sp]
        t2y = stack_t2y[sp]
        depth = stack_d[sp]

        n = ib - ia + 1
        if n <= 2:
            total_segs += 1
            continue

        u = u_buf[:n]
        _jit_chord_param_slice(Q, ia, ib, u)
        _jit_gen_bezier_slice(Q, ia, ib, u, t1x, t1y, t2x, t2y, ctrl_a)
        e, split, _ = _jit_max_err_sse_slice(Q, ia, ib, ctrl_a, u)
        if e < err2:
            total_segs += 1
            continue

        accepted = False
        if e < hi_err2:
            for _ in range(6):
                _jit_reparam_slice(Q, ia, ib, ctrl_a, u)
                _jit_gen_bezier_slice(Q, ia, ib, u, t1x, t1y, t2x, t2y, ctrl_a)
                e, split, _ = _jit_max_err_sse_slice(Q, ia, ib, ctrl_a, u)
                if e < err2:
                    total_segs += 1
                    accepted = True
                    break
        if accepted:
            continue

        if depth > 24 or n < 4 or sp + 2 >= 128:
            total_segs += 1
            continue

        if split < 1:
            split = 1
        elif split > n - 2:
            split = n - 2

        k_s = 3
        if split < k_s:
            k_s = split
        if (n - 1 - split) < k_s:
            k_s = n - 1 - split

        vx = Q[ia + split - k_s, 0] - Q[ia + split + k_s, 0]
        vy = Q[ia + split - k_s, 1] - Q[ia + split + k_s, 1]
        vn = math.hypot(vx, vy)
        if vn > 1e-9:
            ctx = vx / vn
            cty = vy / vn
        else:
            ctx = 1.0
            cty = 0.0

        stack_ia[sp] = ia + split
        stack_ib[sp] = ib
        stack_t1x[sp] = -ctx
        stack_t1y[sp] = -cty
        stack_t2x[sp] = t2x
        stack_t2y[sp] = t2y
        stack_d[sp] = depth + 1
        sp += 1

        stack_ia[sp] = ia
        stack_ib[sp] = ia + split
        stack_t1x[sp] = t1x
        stack_t1y[sp] = t1y
        stack_t2x[sp] = ctx
        stack_t2y[sp] = cty
        stack_d[sp] = depth + 1
        sp += 1

    return total_segs


@njit(nogil=True, cache=True)
def _jit_fit_arc_endpoints_slice(
    Q: np.ndarray,
    ia: int,
    ib: int,
) -> tuple[bool, float, float, float, float, float, float, float, float, float, float, float]:
    n = ib - ia + 1
    p0x, p0y = Q[ia, 0], Q[ia, 1]
    p3x, p3y = Q[ib, 0], Q[ib, 1]
    chx = p3x - p0x
    chy = p3y - p0y
    L = math.hypot(chx, chy)
    if L < 1e-6 or n < 3:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    Mx = 0.5 * (p0x + p3x)
    My = 0.5 * (p0y + p3y)
    Nx = -chy / L
    Ny = chx / L

    denom = 0.0
    num = 0.0
    L2_q = 0.25 * L * L
    for k in range(1, n - 1):
        qx = Q[ia + k, 0] - Mx
        qy = Q[ia + k, 1] - My
        qN = qx * Nx + qy * Ny
        denom += 2.0 * qN * qN
        num += ((qx * qx + qy * qy) - L2_q) * qN

    if denom < 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    s = num / denom
    cen_x = Mx + s * Nx
    cen_y = My + s * Ny
    r = math.hypot(0.5 * L, s)
    if (not math.isfinite(r)) or r < 1e-3:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    max_err = 0.0
    sse = 0.0
    tot_ang = 0.0
    min_da = 1e9
    max_da = -1e9
    prev_ang = 0.0
    for k in range(n):
        rx = Q[ia + k, 0] - cen_x
        ry = Q[ia + k, 1] - cen_y
        dist = math.hypot(rx, ry)
        e = abs(dist - r)
        if e > max_err:
            max_err = e
        sse += e * e

        ang = math.atan2(ry, rx)
        if k > 0:
            da = (ang - prev_ang + math.pi) % (2.0 * math.pi) - math.pi
            tot_ang += da
            if da < min_da:
                min_da = da
            if da > max_da:
                max_da = da
        prev_ang = ang

    if abs(tot_ang) < 0.04 or abs(tot_ang) > 1.75 * math.pi:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    sgn = 1.0 if tot_ang > 0.0 else -1.0
    if (sgn > 0.0 and min_da < -0.15) or (sgn < 0.0 and max_da > 0.15):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    inv_r = 1.0 / r
    r0x = (p0x - cen_x) * inv_r
    r0y = (p0y - cen_y) * inv_r
    r1x = (p3x - cen_x) * inv_r
    r1y = (p3y - cen_y) * inv_r
    t0x = -sgn * r0y
    t0y = sgn * r0x
    t1x = -sgn * r1y
    t1y = sgn * r1x
    return True, cen_x, cen_y, r, max_err, sse, t0x, t0y, t1x, t1y, sgn, abs(tot_ang)


@njit(nogil=True, cache=True)
def _jit_cubic_curv_roughness(ctrl: np.ndarray, S: float) -> float:
    p0x, p0y = ctrl[0, 0], ctrl[0, 1]
    p1x, p1y = ctrl[1, 0], ctrl[1, 1]
    p2x, p2y = ctrl[2, 0], ctrl[2, 1]
    p3x, p3y = ctrl[3, 0], ctrl[3, 1]

    v01x, v01y = p1x - p0x, p1y - p0y
    v12x, v12y = p2x - p1x, p2y - p1y
    v23x, v23y = p3x - p2x, p3y - p2y
    a2x, a2y = p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y
    b2x, b2y = p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y

    chL = math.hypot(p3x - p0x, p3y - p0y)
    scale = chL if chL > S else S

    prev_kn = 0.0
    rough = 0.0
    for idx in range(5):
        t = 0.1 + 0.2 * idx
        mt = 1.0 - t
        mt2 = mt * mt
        t2 = t * t
        d1x = 3.0 * mt2 * v01x + 6.0 * mt * t * v12x + 3.0 * t2 * v23x
        d1y = 3.0 * mt2 * v01y + 6.0 * mt * t * v12y + 3.0 * t2 * v23y
        d2x = 6.0 * mt * a2x + 6.0 * t * b2x
        d2y = 6.0 * mt * a2y + 6.0 * t * b2y
        sp2 = d1x * d1x + d1y * d1y
        sp = math.sqrt(sp2 if sp2 > 1e-12 else 1e-12)
        den = sp * sp2
        if den < 1e-12:
            den = 1e-12
        kappa = (d1x * d2y - d1y * d2x) / den
        kn = kappa * scale
        if idx > 0:
            dk = kn - prev_kn
            rough += dk * dk
        prev_kn = kn
    return rough


@njit(nogil=True, cache=True)
def _jit_fit_quad_span_slice(
    Q: np.ndarray,
    ia: int,
    ib: int,
    t0x: float,
    t0y: float,
    t1x: float,
    t1y: float,
    u_buf: np.ndarray,
    ctrl_out: np.ndarray,
) -> tuple[bool, float, float]:
    n = ib - ia + 1
    if n < 3:
        return False, 1e9, 1e9
    p0x, p0y = Q[ia, 0], Q[ia, 1]
    p3x, p3y = Q[ib, 0], Q[ib, 1]
    chx = p3x - p0x
    chy = p3y - p0y
    chL = math.hypot(chx, chy)
    det = t0x * t1y - t0y * t1x
    if abs(det) < 1e-4 or chL < 1e-7:
        return False, 1e9, 1e9

    s = (chx * t1y - chy * t1x) / det
    r = (t0x * chy - t0y * chx) / det
    if not (0.06 * chL < s < 1.15 * chL and 0.06 * chL < r < 1.15 * chL):
        return False, 1e9, 1e9

    q1x = 0.5 * ((p0x + s * t0x) + (p3x - r * t1x))
    q1y = 0.5 * ((p0y + s * t0y) + (p3y - r * t1y))

    ctrl_out[0, 0] = p0x
    ctrl_out[0, 1] = p0y
    ctrl_out[1, 0] = (p0x + 2.0 * q1x) / 3.0
    ctrl_out[1, 1] = (p0y + 2.0 * q1y) / 3.0
    ctrl_out[2, 0] = (p3x + 2.0 * q1x) / 3.0
    ctrl_out[2, 1] = (p3y + 2.0 * q1y) / 3.0
    ctrl_out[3, 0] = p3x
    ctrl_out[3, 1] = p3y

    u = u_buf[:n]
    _jit_chord_param_slice(Q, ia, ib, u)
    _jit_reparam_slice(Q, ia, ib, ctrl_out, u)
    _jit_reparam_slice(Q, ia, ib, ctrl_out, u)
    e2, _, sse = _jit_max_err_sse_slice(Q, ia, ib, ctrl_out, u)
    return True, math.sqrt(e2), sse


@njit(nogil=True, cache=True)
def jit_fit_mdl_dp(
    Q: np.ndarray,
    T: np.ndarray,
    nodes: np.ndarray,
    err: float,
    S: float,
    allow_arcs: bool,
    line_tol: float,
    arc_tol: float,
):
    """Exact Numba O(K^2) Global MDL Dynamic Programming solver over L / A / Q / C."""
    m = Q.shape[0]
    K = nodes.shape[0]

    if S >= 2.0:
        sigma2 = max((0.56 * err) ** 2, 1e-6)
        BIC_L, BIC_A, BIC_Q, BIC_C = 5.8, 6.8, 7.6, 10.4
    else:
        sigma2 = max((0.41 * err) ** 2, 1e-6)
        BIC_L, BIC_A, BIC_Q, BIC_C = 2.9, 3.4, 3.8, 4.6

    lt_short = line_tol * S
    lt_long = max(line_tol * 1.45, 0.19) * S
    at = arc_tol * S

    dp = np.full(K, np.inf, dtype=np.float64)
    dp[0] = 0.0
    prev_a = np.full(K, -1, dtype=np.int32)
    prev_kind = np.zeros(K, dtype=np.int8)  # 1=L, 2=A, 3=C, 4=FB
    prev_ctrl = np.zeros((K, 4, 2), dtype=np.float64)

    cum_len = np.zeros(m, dtype=np.float64)
    for k in range(1, m):
        dx = Q[k, 0] - Q[k - 1, 0]
        dy = Q[k, 1] - Q[k - 1, 1]
        cum_len[k] = cum_len[k - 1] + math.hypot(dx, dy)

    cum_turn = np.zeros(m, dtype=np.float64)
    if m >= 3:
        acc = 0.0
        for k in range(1, m - 1):
            v1x = Q[k, 0] - Q[k - 1, 0]
            v1y = Q[k, 1] - Q[k - 1, 1]
            v2x = Q[k + 1, 0] - Q[k, 0]
            v2y = Q[k + 1, 1] - Q[k, 1]
            cr = v1x * v2y - v1y * v2x
            dt_ = v1x * v2x + v1y * v2y
            acc += abs(math.atan2(cr, dt_))
            cum_turn[k] = acc
        cum_turn[m - 1] = acc

    u_buf = np.empty(m, dtype=np.float64)
    ctrl_c = np.empty((4, 2), dtype=np.float64)
    ctrl_tmp = np.empty((4, 2), dtype=np.float64)
    best_ctrl = np.empty((4, 2), dtype=np.float64)

    for a in range(K - 1):
        if not math.isfinite(dp[a]):
            continue
        ia = int(nodes[a])
        consec_fail = 0
        for b in range(a + 1, K):
            ib = int(nodes[b])
            if cum_turn[ib] - cum_turn[ia] > 3.95:
                break

            p0x, p0y = Q[ia, 0], Q[ia, 1]
            p3x, p3y = Q[ib, 0], Q[ib, 1]
            chx = p3x - p0x
            chy = p3y - p0y
            chL = math.hypot(chx, chy)
            if chL < 1e-7:
                continue

            arc_l = cum_len[ib] - cum_len[ia]
            if arc_l > 2.6 * chL and b > a + 2:
                break

            has_best = False
            best_cost = 1e300
            best_kind = 0

            # 1) Test Straight Line 'L'
            ux = chx / chL
            uy = chy / chL
            nx = -uy
            ny = ux
            max_eL = 0.0
            sse_L = 0.0
            for k in range(ia, ib + 1):
                pe = abs((Q[k, 0] - p0x) * nx + (Q[k, 1] - p0y) * ny)
                if pe > max_eL:
                    max_eL = pe
                sse_L += pe * pe

            lt = lt_long if chL >= 5.0 * S else lt_short
            if max_eL <= lt:
                tan_ok = True
                tan_thr = (0.996 if chL >= 3.5 * S else 0.992) if S >= 2.0 else 0.988
                if ia > 0 and (ux * T[ia, 0] + uy * T[ia, 1]) < tan_thr:
                    tan_ok = False
                if ib < m - 1 and (ux * T[ib, 0] + uy * T[ib, 1]) < tan_thr:
                    tan_ok = False
                if S >= 2.0 and tan_ok and chL >= 5.0 * S and (ib - ia) >= 4:
                    mid = (ia + ib) // 2
                    if ib - ia >= 6:
                        d0 = (Q[mid - 1, 0] - p0x) * nx + (Q[mid - 1, 1] - p0y) * ny
                        d1 = (Q[mid, 0] - p0x) * nx + (Q[mid, 1] - p0y) * ny
                        d2 = (Q[mid + 1, 0] - p0x) * nx + (Q[mid + 1, 1] - p0y) * ny
                        s_mid = (d0 + d1 + d2) / 3.0
                    else:
                        s_mid = (Q[mid, 0] - p0x) * nx + (Q[mid, 1] - p0y) * ny
                    if abs(s_mid) > 0.085 * S:
                        same_sign = 0
                        for k in range(ia + 1, ib):
                            pe = (Q[k, 0] - p0x) * nx + (Q[k, 1] - p0y) * ny
                            if pe * s_mid > 0.0:
                                same_sign += 1
                        if same_sign * 4 >= 3 * (ib - ia - 1):
                            tan_ok = False
                if tan_ok:
                    ang_hv = min(abs(ux), abs(uy))
                    hv_bonus = -0.35 if (ang_hv < 0.03 and chL >= 2.5 * S) else 0.0
                    cost_L = BIC_L + sse_L / sigma2 + hv_bonus
                    has_best = True
                    best_cost = cost_L
                    best_kind = 1
                    best_ctrl[0, 0] = p0x
                    best_ctrl[0, 1] = p0y
                    best_ctrl[1, 0] = p0x + chx / 3.0
                    best_ctrl[1, 1] = p0y + chy / 3.0
                    best_ctrl[2, 0] = p0x + 2.0 * chx / 3.0
                    best_ctrl[2, 1] = p0y + 2.0 * chy / 3.0
                    best_ctrl[3, 0] = p3x
                    best_ctrl[3, 1] = p3y

            short_pen = (5.5 if chL < 1.2 * S else (2.8 if chL < 2.0 * S else 0.0)) if S >= 2.0 else 0.0

            # 2) Test Circular Arc 'A'
            n_sub = ib - ia + 1
            if allow_arcs and n_sub >= 4 and ((not has_best) or max_eL > 0.06 * S):
                ok_a, cx, cy, r, max_eA, sse_A, t0x, t0y, t1x, t1y, sgn, span = _jit_fit_arc_endpoints_slice(Q, ia, ib)
                if ok_a and 0.45 * S < r < 350.0 * S and max_eA <= at and span <= 0.92 * math.pi:
                    if (t0x * T[ia, 0] + t0y * T[ia, 1]) > 0.9965 and (t1x * T[ib, 0] + t1y * T[ib, 1]) > 0.9965:
                        cost_A = BIC_A + sse_A / sigma2
                        if (not has_best) or cost_A < best_cost:
                            k_h = (4.0 / 3.0) * math.tan(span / 4.0) * r
                            has_best = True
                            best_cost = cost_A
                            best_kind = 2
                            best_ctrl[0, 0] = p0x
                            best_ctrl[0, 1] = p0y
                            best_ctrl[1, 0] = p0x + k_h * t0x
                            best_ctrl[1, 1] = p0y + k_h * t0y
                            best_ctrl[2, 0] = p3x - k_h * t1x
                            best_ctrl[2, 1] = p3y - k_h * t1y
                            best_ctrl[3, 0] = p3x
                            best_ctrl[3, 1] = p3y

            # 2b) Test Native Quadratic Bezier 'Q'
            if n_sub >= 3 and ((not has_best) or best_kind != 1 or max_eL > 0.04 * S):
                ok_q, max_eQ, sse_Q = _jit_fit_quad_span_slice(
                    Q, ia, ib, T[ia, 0], T[ia, 1], T[ib, 0], T[ib, 1], u_buf, ctrl_c
                )
                if ok_q and max_eQ <= err:
                    cost_Q = BIC_Q + sse_Q / sigma2 + short_pen
                    if (not has_best) or cost_Q < best_cost:
                        has_best = True
                        best_cost = cost_Q
                        best_kind = 5
                        for r_i in range(4):
                            best_ctrl[r_i, 0] = ctrl_c[r_i, 0]
                            best_ctrl[r_i, 1] = ctrl_c[r_i, 1]

            # 3) Test Tangent-Locked Cubic Bezier 'C'
            if (not has_best) or best_kind != 1 or max_eL > 0.05 * S:
                max_eC, sse_C = _jit_fit_cubic_span_slice(
                    Q, ia, ib, T[ia, 0], T[ia, 1], -T[ib, 0], -T[ib, 1], err, u_buf, ctrl_c, ctrl_tmp
                )
                if max_eC <= err:
                    h1 = math.hypot(ctrl_c[1, 0] - ctrl_c[0, 0], ctrl_c[1, 1] - ctrl_c[0, 1])
                    h2 = math.hypot(ctrl_c[3, 0] - ctrl_c[2, 0], ctrl_c[3, 1] - ctrl_c[2, 1])
                    if h1 <= 1.05 * chL + 1e-6 and h2 <= 1.05 * chL + 1e-6:
                        rough = _jit_cubic_curv_roughness(ctrl_c, S)
                        cost_C = BIC_C + sse_C / sigma2 + 0.15 * rough + short_pen
                        if (not has_best) or cost_C < best_cost:
                            has_best = True
                            best_cost = cost_C
                            best_kind = 3
                            for r_i in range(4):
                                best_ctrl[r_i, 0] = ctrl_c[r_i, 0]
                                best_ctrl[r_i, 1] = ctrl_c[r_i, 1]

            if has_best:
                consec_fail = 0
                cand_cost = dp[a] + best_cost
                if cand_cost < dp[b]:
                    dp[b] = cand_cost
                    prev_a[b] = a
                    prev_kind[b] = best_kind
                    for r_i in range(4):
                        prev_ctrl[b, r_i, 0] = best_ctrl[r_i, 0]
                        prev_ctrl[b, r_i, 1] = best_ctrl[r_i, 1]
            else:
                consec_fail += 1
                if consec_fail >= 4 and b > a + 4:
                    break

        if not math.isfinite(dp[a + 1]):
            ib1 = int(nodes[a + 1])
            n_fb = _jit_count_cubic_recursive(Q, ia, ib1, T[ia, 0], T[ia, 1], -T[ib1, 0], -T[ib1, 1], err, u_buf, ctrl_c)
            dp[a + 1] = dp[a] + BIC_C * n_fb + 50.0
            prev_a[a + 1] = a
            prev_kind[a + 1] = 4

    return dp, prev_a, prev_kind, prev_ctrl


@njit(nogil=True, cache=True)
def jit_g2_residuals(
    x: np.ndarray,
    M: int,
    node0: np.ndarray,
    node_last: np.ndarray,
    t_start: np.ndarray,
    t_end: np.ndarray,
    base_pts: np.ndarray,
    base_th: np.ndarray,
    base_n: np.ndarray,
    flat_subs: np.ndarray,
    flat_us: np.ndarray,
    sub_offsets: np.ndarray,
    S: float,
    w_g2: float,
    w_fair: float,
) -> np.ndarray:
    """Native residual evaluator for `polish_g2_cubics`."""
    res_out = np.empty(2 * flat_subs.shape[0] + 5 * M - 1, dtype=np.float64)
    inv_S = 1.0 / S
    Px = np.empty(M + 1, dtype=np.float64)
    Py = np.empty(M + 1, dtype=np.float64)
    Tx = np.empty(M + 1, dtype=np.float64)
    Ty = np.empty(M + 1, dtype=np.float64)

    Px[0] = node0[0]
    Py[0] = node0[1]
    Tx[0] = t_start[0]
    Ty[0] = t_start[1]

    for k in range(M - 1):
        dn = x[k]
        Px[k + 1] = base_pts[k, 0] + dn * base_n[k, 0]
        Py[k + 1] = base_pts[k, 1] + dn * base_n[k, 1]
        th = base_th[k] + x[(M - 1) + k]
        Tx[k + 1] = math.cos(th)
        Ty[k + 1] = math.sin(th)

    Px[M] = node_last[0]
    Py[M] = node_last[1]
    Tx[M] = t_end[0]
    Ty[M] = t_end[1]

    aa_off = 2 * (M - 1)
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
            if idx > 0:
                res_out[pos] = w_fair * (kap - prev_kap)
                pos += 1
            prev_kap = kap

    for k in range(1, M):
        res_out[pos] = w_g2 * (k1_arr[k - 1] - k0_arr[k])
        pos += 1

    return res_out


@njit(nogil=True, cache=True)
def jit_arc_turning_angles(
    Ps: np.ndarray,
    cum: np.ndarray,
    seg_lens: np.ndarray,
    per: float,
    d_fine: float,
    d_macro: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Native arc-length turning-angle scanner for `monochrome.fit_subpixel_loop`."""
    n = Ps.shape[0]
    ang_fine = np.zeros(n, dtype=np.float64)
    ang_macro = np.zeros(n, dtype=np.float64)

    for i in range(n):
        si = cum[i]
        # Inline point lookup at si +/- d_fine and si +/- d_macro
        for which in range(2):
            d = d_fine if which == 0 else d_macro
            px_in = 0.0
            py_in = 0.0
            px_out = 0.0
            py_out = 0.0
            for side in range(2):
                s_mod = (si - d if side == 0 else si + d) % per
                # Binary search on cum (equivalent to searchsorted(cum, s_mod, side='right') - 1)
                lo = 0
                hi = cum.shape[0]
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if s_mod < cum[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                idx = lo - 1
                if idx < 0:
                    idx = 0
                elif idx > n - 1:
                    idx = n - 1
                L_e = seg_lens[idx]
                if L_e < 1e-9:
                    px = Ps[idx, 0]
                    py = Ps[idx, 1]
                else:
                    f = (s_mod - cum[idx]) / L_e
                    nxt = idx + 1 if idx + 1 < n else 0
                    px = Ps[idx, 0] + f * (Ps[nxt, 0] - Ps[idx, 0])
                    py = Ps[idx, 1] + f * (Ps[nxt, 1] - Ps[idx, 1])
                if side == 0:
                    px_in, py_in = px, py
                else:
                    px_out, py_out = px, py

            v1x = Ps[i, 0] - px_in
            v1y = Ps[i, 1] - py_in
            v2x = px_out - Ps[i, 0]
            v2y = py_out - Ps[i, 1]
            ang = abs(math.degrees(math.atan2(v1x * v2y - v1y * v2x, v1x * v2x + v1y * v2y)))
            if which == 0:
                ang_fine[i] = ang
            else:
                ang_macro[i] = ang

    return ang_fine, ang_macro


if HAS_RUST:
    _numba_scan_straight_runs = jit_scan_straight_runs
    _numba_fit_mdl_dp = jit_fit_mdl_dp
    _numba_g2_residuals = jit_g2_residuals
    _numba_arc_turning_angles = jit_arc_turning_angles

    def jit_scan_straight_runs(Pw_ext: np.ndarray, lt: float, min_len: float):  # type: ignore[no-redef]
        return _TC.scan_straight_runs_rs(
            np.ascontiguousarray(Pw_ext, dtype=np.float64), float(lt), float(min_len)
        )

    def jit_fit_mdl_dp(  # type: ignore[no-redef]
        Q: np.ndarray,
        T: np.ndarray,
        nodes: np.ndarray,
        err: float,
        S: float,
        allow_arcs: bool,
        line_tol: float,
        arc_tol: float,
    ):
        return _TC.fit_mdl_dp_rs(
            np.ascontiguousarray(Q, dtype=np.float64),
            np.ascontiguousarray(T, dtype=np.float64),
            np.ascontiguousarray(nodes, dtype=np.int32),
            float(err),
            float(S),
            bool(allow_arcs),
            float(line_tol),
            float(arc_tol),
        )

    def jit_g2_residuals(  # type: ignore[no-redef]
        x: np.ndarray,
        M: int,
        node0: np.ndarray,
        node_last: np.ndarray,
        t_start: np.ndarray,
        t_end: np.ndarray,
        base_pts: np.ndarray,
        base_th: np.ndarray,
        base_n: np.ndarray,
        flat_subs: np.ndarray,
        flat_us: np.ndarray,
        sub_offsets: np.ndarray,
        S: float,
        w_g2: float,
        w_fair: float,
    ) -> np.ndarray:
        return _TC.g2_residuals_rs(
            np.ascontiguousarray(x, dtype=np.float64),
            int(M),
            np.ascontiguousarray(node0, dtype=np.float64),
            np.ascontiguousarray(node_last, dtype=np.float64),
            np.ascontiguousarray(t_start, dtype=np.float64),
            np.ascontiguousarray(t_end, dtype=np.float64),
            np.ascontiguousarray(base_pts, dtype=np.float64),
            np.ascontiguousarray(base_th, dtype=np.float64),
            np.ascontiguousarray(base_n, dtype=np.float64),
            np.ascontiguousarray(flat_subs, dtype=np.float64),
            np.ascontiguousarray(flat_us, dtype=np.float64),
            np.ascontiguousarray(sub_offsets, dtype=np.int32),
            float(S),
            float(w_g2),
            float(w_fair),
        )

    def jit_arc_turning_angles(  # type: ignore[no-redef]
        Ps: np.ndarray,
        cum: np.ndarray,
        seg_lens: np.ndarray,
        per: float,
        d_fine: float,
        d_macro: float,
    ):
        return _TC.arc_turning_angles_rs(
            np.ascontiguousarray(Ps, dtype=np.float64),
            np.ascontiguousarray(cum, dtype=np.float64),
            np.ascontiguousarray(seg_lens, dtype=np.float64),
            float(per),
            float(d_fine),
            float(d_macro),
        )


def _init_cv_worker():
    import cv2

    cv2.setNumThreads(1)


_PROC_POOLS: dict[int, ProcessPoolExecutor] = {}
_PROC_POOL_LOCK = threading.Lock()
_MAX_POOLS = 2


def _shutdown_pool(pool: ProcessPoolExecutor, wait: bool = False) -> None:
    try:
        pool.shutdown(wait=wait, cancel_futures=not wait)
    except Exception:
        pass


def _shutdown_process_pools():
    with _PROC_POOL_LOCK:
        pools = list(_PROC_POOLS.values())
        _PROC_POOLS.clear()
    for pool in pools:
        _shutdown_pool(pool, wait=True)


atexit.register(_shutdown_process_pools)


def _get_mp_context():
    if os.name == "nt":
        return multiprocessing.get_context("spawn")
    try:
        return multiprocessing.get_context("forkserver")
    except ValueError:
        return multiprocessing.get_context("spawn")


def evict_process_pool(max_workers: int) -> None:
    n = max(1, int(max_workers))
    with _PROC_POOL_LOCK:
        pool = _PROC_POOLS.pop(n, None)
    if pool is not None:
        _shutdown_pool(pool, wait=False)


def get_process_pool(max_workers: int) -> ProcessPoolExecutor:
    n = max(1, int(max_workers))
    with _PROC_POOL_LOCK:
        pool = _PROC_POOLS.get(n)
        if pool is not None and not getattr(pool, "_broken", False) and not getattr(pool, "_shutdown_thread", False):
            return pool
        if pool is not None:
            _PROC_POOLS.pop(n, None)
            _shutdown_pool(pool, wait=False)
        while len(_PROC_POOLS) >= _MAX_POOLS:
            old_n = next(iter(_PROC_POOLS))
            old_p = _PROC_POOLS.pop(old_n)
            _shutdown_pool(old_p, wait=False)
        pool = ProcessPoolExecutor(max_workers=n, mp_context=_get_mp_context(), initializer=_init_cv_worker)
        _PROC_POOLS[n] = pool
        return pool
