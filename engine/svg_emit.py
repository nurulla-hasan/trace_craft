"""SVG path command emission (`l`, `a`, `q`, `c`), centi-unit quantization, and seam helpers."""
import math
import numpy as np

def _fmt(v):
    s = f'{v:.2f}'.rstrip('0').rstrip('.')
    return s if s not in ('-0', '') else '0'

def fnum(i):
    """integer centi-units -> shortest decimal string (no leading zero, no trailing zeros)."""
    s = f'{i / 100:.2f}'.rstrip('0').rstrip('.')
    if s.startswith('0.'): s = s[1:]
    elif s.startswith('-0.'): s = '-' + s[2:]
    return '0' if s in ('-0', '') else s

def _join(nums):
    out = nums[0]
    for n in nums[1:]:
        out += ('' if n.startswith('-') else ' ') + n
    return out

LINE_TOL = 0.12

ARC_TOL = 0.18

QUAD_TOL = 0.22

_ARC_BASIS = tuple(
    ((1.0 - t) ** 3, 3.0 * (1.0 - t) ** 2 * t, 3.0 * (1.0 - t) * t ** 2, t ** 3)
    for t in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)
)

def seg_rel(c, S, ox, oy, cur, line_tol=None, arc_tol=None, quad_tol=None):
    """cubic -> relative 'l' (straight), 'a' (circular), 'q' (quadratic) or 'c'. Coordinates are rounded to 1/100 px FIRST
    and deltas are taken between rounded absolutes, so forward/reverse traversals of a shared boundary stay bit-identical."""
    line_tol = LINE_TOL if line_tol is None else line_tol
    arc_tol = ARC_TOL if arc_tol is None else arc_tol
    quad_tol = QUAD_TOL if quad_tol is None else quad_tol
    p0x, p0y = float(c[0][0]), float(c[0][1])
    p1x, p1y = float(c[1][0]), float(c[1][1])
    p2x, p2y = float(c[2][0]), float(c[2][1])
    p3x, p3y = float(c[3][0]), float(c[3][1])
    inv_s = 1.0 / S
    e0 = int(round((p3x * inv_s + ox) * 100.0))
    e1 = int(round((p3y * inv_s + oy) * 100.0))
    e = (e0, e1)
    d0 = e0 - cur[0]
    d1 = e1 - cur[1]
    chx = p3x - p0x
    chy = p3y - p0y
    L = math.hypot(chx, chy)
    if L < 1e-6 or (d0 == 0 and d1 == 0 and L < 1e-3):
        return ('l' + _join([fnum(d0), fnum(d1)]) if (d0 != 0 or d1 != 0) else ''), e
    nx = -chy / L
    ny = chx / L
    dev1 = abs((p1x - p0x) * nx + (p1y - p0y) * ny)
    dev2 = abs((p2x - p0x) * nx + (p2y - p0y) * ny)
    if (dev1 if dev1 > dev2 else dev2) < line_tol * S:
        return 'l' + _join([fnum(d0), fnum(d1)]), e
    pts = [
        (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x, b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y)
        for b0, b1, b2, b3 in _ARC_BASIS
    ]
    mx, my = pts[3]
    a00 = 2.0 * chx
    a01 = 2.0 * chy
    a10 = 2.0 * (mx - p0x)
    a11 = 2.0 * (my - p0y)
    det = a00 * a11 - a01 * a10
    if abs(det) > 1e-12:
        p0_2 = p0x * p0x + p0y * p0y
        r0 = (p3x * p3x + p3y * p3y) - p0_2
        r1 = (mx * mx + my * my) - p0_2
        cx = (r0 * a11 - a01 * r1) / det
        cy = (a00 * r1 - r0 * a10) / det
        r = math.hypot(p0x - cx, p0y - cy)
        if 0.5 * S < r < 400.0 * S:
            arc_err = max(abs(math.hypot(px - cx, py - cy) - r) for px, py in pts)
            if arc_err < arc_tol * S:
                # Verify endpoint tangents match the circular arc within ~2.5 deg so arcs NEVER break G1 smoothness!
                t0x = p1x - p0x; t0y = p1y - p0y
                t1x = p3x - p2x; t1y = p3y - p2y
                n0 = math.hypot(t0x, t0y)
                n1 = math.hypot(t1x, t1y)
                if n0 > 1e-6 and n1 > 1e-6:
                    r0x = (p0x - cx) / r; r0y = (p0y - cy) / r
                    r1x = (p3x - cx) / r; r1y = (p3y - cy) / r
                    if abs((t0x * r0x + t0y * r0y) / n0) < 0.045 and abs((t1x * r1x + t1y * r1y) / n1) < 0.045:
                        two_pi = 2.0 * math.pi
                        a0 = math.atan2(p0y - cy, p0x - cx)
                        a1 = math.atan2(p3y - cy, p3x - cx)
                        am = math.atan2(my - cy, mx - cx)
                        d_m = (am - a0) % two_pi
                        d_1 = (a1 - a0) % two_pi
                        if d_m < d_1:
                            sweep, span = 1, d_1
                        else:
                            sweep, span = 0, two_pi - d_1
                        large = 1 if span > math.pi else 0
                        rr = int(round(r * inv_s * 100.0))
                        return 'a' + _join([fnum(rr), fnum(rr), '0', str(large), str(sweep), fnum(d0), fnum(d1)]), e
    # Quadratic Bezier check (canonicalized order p0<->p3, p1<->p2 -> bit-identical shared boundaries).
    # For native 1x monochrome curves (S <= 1.5), keep strict dot > 0.9985 to preserve exact mono fidelity.
    # For 4x colour curves (S > 1.5), allow dot > 0.9965 (~4.8 deg) with 7-pt geometric deviation < min(quad_tol, 0.08)*S.
    if quad_tol > 0:
        d3 = math.hypot(p3x - 3.0 * p2x + 3.0 * p1x - p0x, p3y - 3.0 * p2y + 3.0 * p1y - p0y)
        if d3 / 20.7846097 < quad_tol * S:
            if (p0x, p0y, p1x, p1y) <= (p3x, p3y, p2x, p2y):
                a0x, a0y, a1x, a1y, a2x, a2y, a3x, a3y = p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y
            else:
                a0x, a0y, a1x, a1y, a2x, a2y, a3x, a3y = p3x, p3y, p2x, p2y, p1x, p1y, p0x, p0y
            q1x = 0.75 * (a1x + a2x) - 0.25 * (a0x + a3x)
            q1y = 0.75 * (a1y + a2y) - 0.25 * (a0y + a3y)
            t0x = a1x - a0x; t0y = a1y - a0y
            t1x = a3x - a2x; t1y = a3y - a2y
            tq0x = q1x - a0x; tq0y = q1y - a0y
            tq1x = a3x - q1x; tq1y = a3y - q1y
            n0c = math.hypot(t0x, t0y); n1c = math.hypot(t1x, t1y)
            n0q = math.hypot(tq0x, tq0y); n1q = math.hypot(tq1x, tq1y)
            if n0c > 1e-6 and n1c > 1e-6 and n0q > 1e-6 and n1q > 1e-6:
                dot0 = (t0x * tq0x + t0y * tq0y) / (n0c * n0q)
                dot1 = (t1x * tq1x + t1y * tq1y) / (n1c * n1q)
                if S <= 1.5:
                    if dot0 > 0.9985 and dot1 > 0.9985:
                        qix = int(round((q1x * inv_s + ox) * 100.0))
                        qiy = int(round((q1y * inv_s + oy) * 100.0))
                        return 'q' + _join([fnum(qix - cur[0]), fnum(qiy - cur[1]), fnum(d0), fnum(d1)]), e
                elif dot0 > 0.9965 and dot1 > 0.9965:
                    q_lim = min(quad_tol, 0.08) * S
                    max_q_err = 0.0
                    for idx_t, (b0, b1, b2, b3) in enumerate(_ARC_BASIS):
                        t = 0.125 * (idx_t + 1)
                        om = 1.0 - t
                        cx_t = b0 * a0x + b1 * a1x + b2 * a2x + b3 * a3x
                        cy_t = b0 * a0y + b1 * a1y + b2 * a2y + b3 * a3y
                        qx = om * om * a0x + 2.0 * om * t * q1x + t * t * a3x
                        qy = om * om * a0y + 2.0 * om * t * q1y + t * t * a3y
                        dqx = 2.0 * (om * (q1x - a0x) + t * (a3x - q1x))
                        dqy = 2.0 * (om * (q1y - a0y) + t * (a3y - q1y))
                        s = t + ((cx_t - qx) * dqx + (cy_t - qy) * dqy) / (dqx * dqx + dqy * dqy + 1e-12)
                        if s < 0.0:
                            s = 0.0
                        elif s > 1.0:
                            s = 1.0
                        oms = 1.0 - s
                        qpx = oms * oms * a0x + 2.0 * oms * s * q1x + s * s * a3x
                        qpy = oms * oms * a0y + 2.0 * oms * s * q1y + s * s * a3y
                        er = math.hypot(cx_t - qpx, cy_t - qpy)
                        if er > max_q_err:
                            max_q_err = er
                            if max_q_err >= q_lim:
                                break
                    if max_q_err < q_lim:
                        qix = int(round((q1x * inv_s + ox) * 100.0))
                        qiy = int(round((q1y * inv_s + oy) * 100.0))
                        return 'q' + _join([fnum(qix - cur[0]), fnum(qiy - cur[1]), fnum(d0), fnum(d1)]), e
    q10 = int(round((p1x * inv_s + ox) * 100.0))
    q11 = int(round((p1y * inv_s + oy) * 100.0))
    q20 = int(round((p2x * inv_s + ox) * 100.0))
    q21 = int(round((p2y * inv_s + oy) * 100.0))
    return 'c' + _join([fnum(q10 - cur[0]), fnum(q11 - cur[1]), fnum(q20 - cur[0]), fnum(q21 - cur[1]), fnum(d0), fnum(d1)]), e

def chain_d(segs, S, ox, oy, move=True, cur=None, line_tol=None, arc_tol=None, quad_tol=None):
    """returns (path string, last absolute point in centi-units)."""
    ci = lambda p: (int(round((p[0] / S + ox) * 100)), int(round((p[1] / S + oy) * 100)))
    start = ci(segs[0][0])
    out = []
    if move:
        out.append('M' + _join([fnum(start[0]), fnum(start[1])])); cur = start
    for c in segs:
        t, cur = seg_rel(c, S, ox, oy, cur, line_tol=line_tol, arc_tol=arc_tol, quad_tol=quad_tol)
        out.append(t)
    return ''.join(out), cur

def _rev(segs):
    return [c[::-1].copy() for c in segs[::-1]]

def _rgb_hex(rgb):
    return '#%02x%02x%02x' % tuple(int(round(min(255.0, max(0.0, float(v))))) for v in rgb)
