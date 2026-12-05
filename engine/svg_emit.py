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
    dev_max = dev1 if dev1 > dev2 else dev2
    if dev_max < line_tol * S:
        if S <= 1.5 or L < 0.45 * S or dev_max < 0.025 * S or (L < 1.6 * S and dev_max < 0.068 * S) or (L < 2.0 * S and dev_max < 0.050 * S):
            return 'l' + _join([fnum(d0), fnum(d1)]), e
        u_chx = chx / L
        u_chy = chy / L
        t0lx = p1x - p0x; t0ly = p1y - p0y
        t1lx = p3x - p2x; t1ly = p3y - p2y
        n0l = math.hypot(t0lx, t0ly)
        n1l = math.hypot(t1lx, t1ly)
        if n0l > 1e-6 and n1l > 1e-6:
            if (t0lx * u_chx + t0ly * u_chy) / n0l > 0.9990 and (t1lx * u_chx + t1ly * u_chy) / n1l > 0.9990:
                return 'l' + _join([fnum(d0), fnum(d1)]), e
    pts = [
        (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x, b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y)
        for b0, b1, b2, b3 in _ARC_BASIS
    ]
    mx, my = pts[3]
    if S > 1.5 and L < 2.0 * S:
        ux = chx / L
        uy = chy / L
        max_c_err = 0.0
        for px, py in pts:
            rx = px - p0x
            ry = py - p0y
            perp = abs(rx * nx + ry * ny)
            proj = rx * ux + ry * uy
            over = -proj if proj < 0.0 else (proj - L if proj > L else 0.0)
            ce = math.hypot(perp, over)
            if ce > max_c_err:
                max_c_err = ce
                if max_c_err > 0.072 * S:
                    break
        if max_c_err <= 0.072 * S:
            s_d1 = (p1x - p0x) * nx + (p1y - p0y) * ny
            s_d2 = (p2x - p0x) * nx + (p2y - p0y) * ny
            tan_chord_ok = False
            if s_d1 * s_d2 > 0.0:
                t0lx = p1x - p0x; t0ly = p1y - p0y
                t1lx = p3x - p2x; t1ly = p3y - p2y
                n0l = math.hypot(t0lx, t0ly)
                n1l = math.hypot(t1lx, t1ly)
                if n0l > 1e-6 and n1l > 1e-6:
                    tan_chord_ok = (t0lx * ux + t0ly * uy) / n0l > 0.998 and (t1lx * ux + t1ly * uy) / n1l > 0.998
            if s_d1 * s_d2 <= 0.0 or tan_chord_ok:
                return 'l' + _join([fnum(d0), fnum(d1)]), e
    if arc_tol > 0:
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
                c_arc_lim = arc_tol * S if S <= 1.5 else min(arc_tol, 0.125) * S
                if arc_err < c_arc_lim:
                    # Verify endpoint tangents match the circular arc within ~0.9 deg (S>1.5) or ~2.5 deg (S<=1.5)
                    t0x = p1x - p0x; t0y = p1y - p0y
                    t1x = p3x - p2x; t1y = p3y - p2y
                    n0 = math.hypot(t0x, t0y)
                    n1 = math.hypot(t1x, t1y)
                    tan_lim = 0.045 if S <= 1.5 else 0.016
                    if n0 > 1e-6 and n1 > 1e-6:
                        r0x = (p0x - cx) / r; r0y = (p0y - cy) / r
                        r1x = (p3x - cx) / r; r1y = (p3y - cy) / r
                        if abs((t0x * r0x + t0y * r0y) / n0) < tan_lim and abs((t1x * r1x + t1y * r1y) / n1) < tan_lim:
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
    # Canonical orientation for orientation-symmetric 'q' and rotated elliptical 'a'
    if (p0x, p0y, p1x, p1y) <= (p3x, p3y, p2x, p2y):
        a0x, a0y, a1x, a1y, a2x, a2y, a3x, a3y = p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y
        flipped = False
    else:
        a0x, a0y, a1x, a1y, a2x, a2y, a3x, a3y = p3x, p3y, p2x, p2y, p1x, p1y, p0x, p0y
        flipped = True
    t0x = a1x - a0x; t0y = a1y - a0y
    t1x = a3x - a2x; t1y = a3y - a2y
    n0c = math.hypot(t0x, t0y); n1c = math.hypot(t1x, t1y)
    has_ray = False
    q1x = q1y = 0.0
    s_ray = r_ray = 0.0
    if S > 1.5 and n0c > 1e-6 and n1c > 1e-6:
        u0x = t0x / n0c; u0y = t0y / n0c
        u1x = t1x / n1c; u1y = t1y / n1c
        det_r = u0x * u1y - u0y * u1x
        if abs(det_r) > 1e-4:
            chx_a = a3x - a0x; chy_a = a3y - a0y
            s_ray = (chx_a * u1y - chy_a * u1x) / det_r
            r_ray = (u0x * chy_a - u0y * chx_a) / det_r
            if 0.05 * L < s_ray < 1.35 * L and 0.05 * L < r_ray < 1.35 * L:
                q1x = 0.5 * ((a0x + s_ray * u0x) + (a3x - r_ray * u1x))
                q1y = 0.5 * ((a0y + s_ray * u0y) + (a3y - r_ray * u1y))
                has_ray = True
    # Quadratic Bezier check (canonicalized order -> bit-identical shared boundaries).
    if quad_tol > 0:
        if S <= 1.5:
            d3 = math.hypot(p3x - 3.0 * p2x + 3.0 * p1x - p0x, p3y - 3.0 * p2y + 3.0 * p1y - p0y)
            if d3 / 20.7846097 < quad_tol * S:
                q1x_1 = 0.75 * (a1x + a2x) - 0.25 * (a0x + a3x)
                q1y_1 = 0.75 * (a1y + a2y) - 0.25 * (a0y + a3y)
                tq0x = q1x_1 - a0x; tq0y = q1y_1 - a0y
                tq1x = a3x - q1x_1; tq1y = a3y - q1y_1
                n0q = math.hypot(tq0x, tq0y); n1q = math.hypot(tq1x, tq1y)
                if n0c > 1e-6 and n1c > 1e-6 and n0q > 1e-6 and n1q > 1e-6:
                    dot0 = (t0x * tq0x + t0y * tq0y) / (n0c * n0q)
                    dot1 = (t1x * tq1x + t1y * tq1y) / (n1c * n1q)
                    if dot0 > 0.9985 and dot1 > 0.9985:
                        qix = int(round((q1x_1 * inv_s + ox) * 100.0))
                        qiy = int(round((q1y_1 * inv_s + oy) * 100.0))
                        return 'q' + _join([fnum(qix - cur[0]), fnum(qiy - cur[1]), fnum(d0), fnum(d1)]), e
        else:
            q_lim = min(quad_tol, 0.115 if L < 2.0 * S else 0.075) * S
            tan_thr_q = (0.995 if L < 1.5 * S else 0.998) if L < 2.0 * S else 0.9994
            q_cands: list[tuple[float, float]] = []
            if has_ray:
                q_cands.append((q1x, q1y))
                if L < 2.0 * S:
                    q_cands.append((0.75 * (a1x + a2x) - 0.25 * (a0x + a3x), 0.75 * (a1y + a2y) - 0.25 * (a0y + a3y)))
            elif L < 2.0 * S:
                q_cands.append((0.75 * (a1x + a2x) - 0.25 * (a0x + a3x), 0.75 * (a1y + a2y) - 0.25 * (a0y + a3y)))
                mx_q = 0.125 * (a0x + 3.0 * a1x + 3.0 * a2x + a3x)
                my_q = 0.125 * (a0y + 3.0 * a1y + 3.0 * a2y + a3y)
                q_cands.append((2.0 * mx_q - 0.5 * (a0x + a3x), 2.0 * my_q - 0.5 * (a0y + a3y)))
                q_lim = min(quad_tol, 0.080) * S
            best_q: tuple[float, int, int] | None = None
            ca0x = int(round((a0x * inv_s + ox) * 100.0))
            ca0y = int(round((a0y * inv_s + oy) * 100.0))
            ca3x = int(round((a3x * inv_s + ox) * 100.0))
            ca3y = int(round((a3y * inv_s + oy) * 100.0))
            for q_cand_x, q_cand_y in q_cands:
                max_q_err = 0.0
                for idx_t, (b0, b1, b2, b3) in enumerate(_ARC_BASIS):
                    t = 0.125 * (idx_t + 1)
                    om = 1.0 - t
                    cx_t = b0 * a0x + b1 * a1x + b2 * a2x + b3 * a3x
                    cy_t = b0 * a0y + b1 * a1y + b2 * a2y + b3 * a3y
                    qx = om * om * a0x + 2.0 * om * t * q_cand_x + t * t * a3x
                    qy = om * om * a0y + 2.0 * om * t * q_cand_y + t * t * a3y
                    dqx = 2.0 * (om * (q_cand_x - a0x) + t * (a3x - q_cand_x))
                    dqy = 2.0 * (om * (q_cand_y - a0y) + t * (a3y - q_cand_y))
                    s = t + ((cx_t - qx) * dqx + (cy_t - qy) * dqy) / (dqx * dqx + dqy * dqy + 1e-12)
                    if s < 0.0:
                        s = 0.0
                    elif s > 1.0:
                        s = 1.0
                    oms = 1.0 - s
                    qpx = oms * oms * a0x + 2.0 * oms * s * q_cand_x + s * s * a3x
                    qpy = oms * oms * a0y + 2.0 * oms * s * q_cand_y + s * s * a3y
                    er = math.hypot(cx_t - qpx, cy_t - qpy)
                    if er > max_q_err:
                        max_q_err = er
                        if max_q_err >= q_lim:
                            break
                if max_q_err < q_lim:
                    qix = int(round((q_cand_x * inv_s + ox) * 100.0))
                    qiy = int(round((q_cand_y * inv_s + oy) * 100.0))
                    rq0x = qix - ca0x; rq0y = qiy - ca0y
                    rq1x = ca3x - qix; rq1y = ca3y - qiy
                    nr0 = math.hypot(rq0x, rq0y); nr1 = math.hypot(rq1x, rq1y)
                    if nr0 > 1e-6 and nr1 > 1e-6 and n0c > 1e-6 and n1c > 1e-6:
                        if (t0x * rq0x + t0y * rq0y) / (n0c * nr0) > tan_thr_q and (t1x * rq1x + t1y * rq1y) / (n1c * nr1) > tan_thr_q:
                            if best_q is None or max_q_err < best_q[0]:
                                best_q = (max_q_err, qix, qiy)
            if best_q is not None:
                return 'q' + _join([fnum(best_q[1] - cur[0]), fnum(best_q[2] - cur[1]), fnum(d0), fnum(d1)]), e
    # Rotated elliptical arc check for S > 1.5 (exact G1 tangent-preserving rational quadratic -> ellipse)
    if S > 1.5 and arc_tol > 0 and has_ray and L >= 1.5 * S and 0.08 * L < s_ray < 1.35 * L and 0.08 * L < r_ray < 1.35 * L:
        hx_c = 0.5 * (a0x + a3x); hy_c = 0.5 * (a0y + a3y)
        qhx = q1x - hx_c; qhy = q1y - hy_c
        qh2 = qhx * qhx + qhy * qhy
        if qh2 > 1e-6:
            mx_c = 0.125 * (a0x + 3.0 * a1x + 3.0 * a2x + a3x)
            my_c = 0.125 * (a0y + 3.0 * a1y + 3.0 * a2y + a3y)
            rho = ((mx_c - hx_c) * qhx + (my_c - hy_c) * qhy) / qh2
            if 0.30 < rho < 0.492:
                w = rho / (1.0 - rho)
                w2 = w * w
                omw2 = 1.0 - w2
                cx_e = hx_c - (w2 / omw2) * qhx
                cy_e = hy_c - (w2 / omw2) * qhy
                s_omw2 = math.sqrt(omw2)
                e1x = 0.5 * (a3x - a0x) / s_omw2
                e1y = 0.5 * (a3y - a0y) / s_omw2
                e2x = (w / omw2) * qhx
                e2y = (w / omw2) * qhy
                m00 = e1x * e1x + e2x * e2x
                m11 = e1y * e1y + e2y * e2y
                m01 = e1x * e1y + e2x * e2y
                tr = m00 + m11
                diff = m00 - m11
                disc = math.hypot(diff, 2.0 * m01)
                rx = math.sqrt(0.5 * (tr + disc))
                ry = math.sqrt(0.5 * max(tr - disc, 0.0))
                if 0.5 * S < ry and rx < 350.0 * S and 1.03 <= rx / ry <= 6.0:
                    rot_deg = math.degrees(0.5 * math.atan2(2.0 * m01, diff))
                    if rot_deg <= -90.0:
                        rot_deg += 180.0
                    elif rot_deg > 90.0:
                        rot_deg -= 180.0
                    rot_r = round(rot_deg, 1)
                    if abs(rot_r) < 0.05:
                        rot_r = 0.0
                    rad_e = math.radians(rot_r)
                    cr_e, sr_e = math.cos(rad_e), math.sin(rad_e)
                    rx_i = int(round(rx * inv_s * 100.0))
                    ry_i = int(round(ry * inv_s * 100.0))
                    rx_q = (rx_i / 100.0) * S
                    ry_q = (ry_i / 100.0) * S
                    if rx_q > 0.5 * S and ry_q > 0.5 * S:
                        ca0x = (int(round((a0x * inv_s + ox) * 100.0)) / 100.0 - ox) * S
                        ca0y = (int(round((a0y * inv_s + oy) * 100.0)) / 100.0 - oy) * S
                        ca3x = (int(round((a3x * inv_s + ox) * 100.0)) / 100.0 - ox) * S
                        ca3y = (int(round((a3y * inv_s + oy) * 100.0)) / 100.0 - oy) * S
                        dx2 = 0.5 * (ca0x - ca3x); dy2 = 0.5 * (ca0y - ca3y)
                        x1p = cr_e * dx2 + sr_e * dy2
                        y1p = -sr_e * dx2 + cr_e * dy2
                        lam_q = (x1p * x1p) / (rx_q * rx_q) + (y1p * y1p) / (ry_q * ry_q)
                        if lam_q <= 1.0 + 1e-6:
                            if lam_q > 1.0:
                                sq_l = math.sqrt(lam_q)
                                rx_q *= sq_l; ry_q *= sq_l
                            cross_c = (q1x - a0x) * (a3y - a0y) - (q1y - a0y) * (a3x - a0x)
                            sweep_c = 1 if cross_c > 0.0 else 0
                            den_q = rx_q * rx_q * y1p * y1p + ry_q * ry_q * x1p * x1p
                            num_q = max(0.0, rx_q * rx_q * ry_q * ry_q - den_q)
                            if den_q > 1e-12:
                                coef_q = math.sqrt(num_q / den_q) * (-1.0 if sweep_c == 0 else 1.0)
                                cxp_q = coef_q * (rx_q * y1p / ry_q)
                                cyp_q = coef_q * (-ry_q * x1p / rx_q)
                                cx_q = cr_e * cxp_q - sr_e * cyp_q + 0.5 * (ca0x + ca3x)
                                cy_q = sr_e * cxp_q + cr_e * cyp_q + 0.5 * (ca0y + ca3y)
                                # Verify midpoint and endpoint tangents of the rounded SVG arc
                                th1 = math.atan2((y1p - cyp_q) / ry_q, (x1p - cxp_q) / rx_q)
                                th2 = math.atan2((-y1p - cyp_q) / ry_q, (-x1p - cxp_q) / rx_q)
                                dth = (th2 - th1) % (2.0 * math.pi)
                                if sweep_c == 0 and dth > 0.0:
                                    dth -= 2.0 * math.pi
                                elif sweep_c == 1 and dth < 0.0:
                                    dth += 2.0 * math.pi
                                th_mid = th1 + 0.5 * dth
                                xm_l = rx_q * math.cos(th_mid); ym_l = ry_q * math.sin(th_mid)
                                xm_q = cr_e * xm_l - sr_e * ym_l + cx_q
                                ym_q = sr_e * xm_l + cr_e * ym_l + cy_q
                                el_lim = min(arc_tol, 0.095) * S
                                if math.hypot(xm_q - mx_c, ym_q - my_c) < el_lim:
                                    sgn_t = 1.0 if dth >= 0.0 else -1.0
                                    def _el_tan(th):
                                        dx_l = -rx_q * math.sin(th) * sgn_t
                                        dy_l = ry_q * math.cos(th) * sgn_t
                                        tx_e = cr_e * dx_l - sr_e * dy_l
                                        ty_e = sr_e * dx_l + cr_e * dy_l
                                        nt = math.hypot(tx_e, ty_e)
                                        return (tx_e / nt, ty_e / nt) if nt > 1e-9 else (0.0, 0.0)
                                    et0 = _el_tan(th1)
                                    et1 = _el_tan(th1 + dth)
                                    if (et0[0] * t0x + et0[1] * t0y) / n0c > 0.9997 and (et1[0] * t1x + et1[1] * t1y) / n1c > 0.9997:
                                        max_el_err = 0.0
                                        for b0, b1, b2, b3 in _ARC_BASIS:
                                            px = b0 * a0x + b1 * a1x + b2 * a2x + b3 * a3x - cx_q
                                            py = b0 * a0y + b1 * a1y + b2 * a2y + b3 * a3y - cy_q
                                            xl = cr_e * px + sr_e * py
                                            yl = -sr_e * px + cr_e * py
                                            k_e = math.hypot(xl / rx_q, yl / ry_q)
                                            g_e = math.hypot(xl / (rx_q * rx_q), yl / (ry_q * ry_q))
                                            dist_e = abs(k_e * k_e - 1.0) / max(2.0 * g_e, 1e-12)
                                            if dist_e > max_el_err:
                                                max_el_err = dist_e
                                                if max_el_err >= el_lim:
                                                    break
                                        if max_el_err < el_lim:
                                            sweep_out = (1 - sweep_c) if flipped else sweep_c
                                            rot_s = _fmt(rot_r)
                                            return 'a' + _join([fnum(rx_i), fnum(ry_i), rot_s, '0', str(sweep_out), fnum(d0), fnum(d1)]), e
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
