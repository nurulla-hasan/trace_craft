"""Geometric SVG primitive detection (<circle>, <ellipse>, <rect rx>) and 1x radius de-hallucination."""
import math
import numpy as np
import cv2
from .svg_emit import _fmt

def _signed_area(P):
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))

def _try_fit_rect(P, S, tol, allow_capsule, cw):
    """Evaluate rounded rectangle / capsule / pill fit on closed contour `P`."""
    min_pts = 10 if S >= 2.0 else 16
    min_h = 1.25 * S if S >= 2.0 else 1.6 * S
    if len(P) < min_pts:
        return None
    try:
        (cx, cy), (w, h), angle = cv2.minAreaRect(P.astype(np.float32))
        if w < h:
            w, h = h, w
            angle = (angle + 90.0) % 180.0
        ratio = w / max(h, 1e-6)
        if not (h >= min_h and ratio <= (16.0 if S >= 2.0 else 14.0)):
            return None
        if angle > 90.0:
            angle -= 180.0

        def _eval_rect(ang_deg):
            rad_a = np.radians(ang_deg)
            ca_a, sa_a = np.cos(rad_a), np.sin(rad_a)
            dx0_a, dy0_a = P[:, 0] - cx, P[:, 1] - cy
            u0_a = dx0_a * ca_a + dy0_a * sa_a
            v0_a = -dx0_a * sa_a + dy0_a * ca_a

            def _fit_box(cx_b, cy_b, w_b, h_b):
                du_b = P[:, 0] - cx_b
                dv_b = P[:, 1] - cy_b
                au_a = np.abs(du_b * ca_a + dv_b * sa_a)
                av_a = np.abs(-du_b * sa_a + dv_b * ca_a)
                hw_a, hh_a = w_b / 2.0, h_b / 2.0
                best_box = None
                for frac in np.linspace(0.0, 1.0, 41):
                    r_try = frac * hh_a
                    qx = au_a - (hw_a - r_try)
                    qy = av_a - (hh_a - r_try)
                    sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_try
                    ad = np.abs(sdf)
                    err_r = float(ad.max())
                    p95_r = float(np.percentile(ad, 95))
                    p90_r = float(np.percentile(ad, 90))
                    rms_r = float(np.sqrt(np.mean(ad * ad)))
                    if err_r < tol * S:
                        score = rms_r
                    elif tol >= 0.35 and rms_r < 0.16 * S and p95_r < 0.30 * S and err_r < max(tol, 0.48) * S:
                        score = rms_r + 0.05 * S
                    elif allow_capsule and ratio >= 2.2 and frac >= 0.70:
                        score = p90_r + 1.0 * S
                    else:
                        score = err_r + 10.0 * S
                    if best_box is None or score < best_box[0]:
                        best_box = (score, err_r, p90_r, p95_r, rms_r, float(r_try), float(frac), cx_b, cy_b, w_b, h_b)
                return best_box

            if ratio >= 2.2:
                u_lo, u_hi = float(np.percentile(u0_a, 1)), float(np.percentile(u0_a, 99))
                v_lo, v_hi = float(np.percentile(v0_a, 2)), float(np.percentile(v0_a, 98))
                du = 0.5 * (u_lo + u_hi)
                dv = 0.5 * (v_lo + v_hi)
                return _fit_box(
                    float(cx + du * ca_a - dv * sa_a),
                    float(cy + du * sa_a + dv * ca_a),
                    min(float(w), max(w * 0.85, u_hi - u_lo)),
                    min(float(h), max(h * 0.80, v_hi - v_lo)),
                )
            cand_raw = _fit_box(float(cx), float(cy), float(w), float(h))
            u_lo, u_hi = float(np.percentile(u0_a, 2)), float(np.percentile(u0_a, 98))
            v_lo, v_hi = float(np.percentile(v0_a, 2)), float(np.percentile(v0_a, 98))
            du = 0.5 * (u_lo + u_hi)
            dv = 0.5 * (v_lo + v_hi)
            cand_trim = _fit_box(
                float(cx + du * ca_a - dv * sa_a),
                float(cy + du * sa_a + dv * ca_a),
                min(float(w), max(w * 0.88, u_hi - u_lo)),
                min(float(h), max(h * 0.88, v_hi - v_lo)),
            )
            return cand_trim if cand_trim[0] < cand_raw[0] else cand_raw

        best_r = _eval_rect(angle)
        if best_r is not None:
            _, err_r, p90_r, p95_r, rms_r, r_best, f_best, cx_f, cy_f, w_f, h_f = best_r
            ok_std = (err_r < tol * S) or (
                tol >= 0.35 and rms_r < 0.16 * S and p95_r < 0.30 * S and err_r < max(tol, 0.48) * S
            )
            ok_cap = allow_capsule and (ratio >= 2.2 and f_best >= 0.70 and p90_r < 0.28 * S and err_r < 1.05 * S)
            if ok_std or ok_cap:
                final_ang = float(angle)
                for target_ang in (-90.0, -45.0, 0.0, 45.0, 90.0):
                    if abs(final_ang - target_ang) <= 2.2:
                        snap_r = _eval_rect(target_ang)
                        if snap_r is not None:
                            _, s_err, s_p90, s_p95, s_rms, s_rb, s_fb, s_cx, s_cy, s_w, s_h = snap_r
                            s_ok_std = (s_err < tol * S) or (
                                tol >= 0.35 and s_rms < 0.16 * S and s_p95 < 0.30 * S and s_err < max(tol, 0.48) * S
                            )
                            s_ok_cap = allow_capsule and (ratio >= 2.2 and s_fb >= 0.70 and s_p90 < 0.28 * S and s_err < 1.05 * S)
                            if s_ok_std or s_ok_cap:
                                final_ang = float(target_ang)
                                r_best, cx_f, cy_f, w_f, h_f = s_rb, s_cx, s_cy, s_w, s_h
                                err_r, rms_r, f_best = s_err, s_rms, s_fb
                        break
                pr = dict(kind='rect', cx=cx_f, cy=cy_f, w=w_f, h=h_f, r=r_best, rot=final_ang, cw=cw)
                return pr, rms_r, err_r, f_best
    except cv2.error:
        pass
    return None


def fit_primitive(pts, S=4, tol=0.32, allow_capsule=True):
    """Test if a closed loop fits a <circle>, <ellipse>, or rounded <rect rx> within `tol` 1x-pixels.
    Returns None or dict(kind='circle'|'ellipse'|'rect', ...) in 4x pixel coordinates."""
    P = np.asarray(pts[:-1], float)
    if len(P) < 10:
        return None
    cw = _signed_area(P) > 0
    rect_cache = []

    def _get_rect():
        if not rect_cache:
            rect_cache.append(_try_fit_rect(P, S, tol, allow_capsule, cw))
        return rect_cache[0]

    # 1) Algebraic circle fit (Kasa) — allow small clean dots (eye highlights, button holes) down to r=0.55 1x-px!
    A = np.column_stack([2.0 * P[:, 0], 2.0 * P[:, 1], np.ones(len(P))])
    b = P[:, 0] ** 2 + P[:, 1] ** 2
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c0 = sol
        r2 = c0 + cx * cx + cy * cy
        if r2 > 0:
            r = float(np.sqrt(r2))
            if r >= 0.55 * S:
                tol_c = max(tol, 0.38) if r < 3.0 * S else tol
                d_c = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
                err_c = float(d_c.max())
                ang = np.arctan2(P[:, 1] - cy, P[:, 0] - cx)
                quads = len(set(int((a + np.pi) / (np.pi / 2)) % 4 for a in ang))
                if quads == 4 and err_c < tol_c * S:
                    if S >= 2.0 and r < 6.0 * S and err_c > 0.16 * S:
                        rc = _get_rect()
                        if rc is not None:
                            pr_r, rms_r, err_r, f_best = rc
                            rms_c = float(np.sqrt(np.mean(d_c * d_c)))
                            rect_rms_lim = 0.78 if (f_best <= 0.65 and err_r < min(tol, 0.30) * S) else 0.68
                            if err_r < min(tol, 0.28) * S and f_best <= 0.72 and rms_r < rect_rms_lim * rms_c:
                                return pr_r
                    return dict(kind='circle', cx=float(cx), cy=float(cy), rx=r, ry=r, rot=0.0, cw=cw)
    except np.linalg.LinAlgError:
        pass
    # 2) Ellipse fit (blushes, eyes, oval highlights)
    if len(P) >= 12:
        try:
            (cx, cy), (w, h), angle = cv2.fitEllipse(P.astype(np.float32))
            rx, ry = w / 2.0, h / 2.0
            if rx < ry:
                rx, ry = ry, rx; angle = (angle + 90.0) % 180.0
            if ry >= 0.55 * S and rx / ry <= 4.2:
                tol_e = max(tol, 0.45) if rx < 7.0 * S else tol
                rad = np.radians(angle)
                ca, sa = np.cos(rad), np.sin(rad)
                dx, dy = P[:, 0] - cx, P[:, 1] - cy
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                k = np.hypot(u / rx, v / ry)
                g = np.hypot(u / (rx * rx), v / (ry * ry))
                dist = np.abs(k * k - 1.0) / (2.0 * np.maximum(g, 1e-9))
                if float(dist.max()) < tol_e * S:
                    if S >= 2.0 and rx < 12.0 * S:
                        rc = _get_rect()
                        if rc is not None:
                            pr_r, rms_r, err_r, f_best = rc
                            rms_e = float(np.sqrt(np.mean(dist * dist)))
                            rect_rms_lim = 0.78 if (f_best <= 0.65 and err_r < min(tol, 0.30) * S) else 0.68
                            if err_r < min(tol, 0.28) * S and f_best <= 0.72 and rms_r < rect_rms_lim * rms_e:
                                return pr_r
                    if angle > 90.0: angle -= 180.0
                    # Axis & circle prior snapping on clean geometric fits
                    if abs(rx - ry) / max(rx, ry) < 0.045:
                        r_avg = 0.5 * (rx + ry)
                        if float(np.abs(np.hypot(dx, dy) - r_avg).max()) < max(tol, 0.36) * S:
                            return dict(kind='circle', cx=float(cx), cy=float(cy), rx=float(r_avg), ry=float(r_avg), rot=0.0, cw=cw)
                    for target_ang in (-90.0, -45.0, 0.0, 45.0, 90.0):
                        if abs(angle - target_ang) <= 2.2:
                            r_t = np.radians(target_ang)
                            ct, st = np.cos(r_t), np.sin(r_t)
                            ut = dx * ct + dy * st
                            vt = -dx * st + dy * ct
                            kt = np.hypot(ut / rx, vt / ry)
                            gt = np.hypot(ut / (rx * rx), vt / (ry * ry))
                            dt_snap = np.abs(kt * kt - 1.0) / (2.0 * np.maximum(gt, 1e-9))
                            if float(dt_snap.max()) < tol_e * S:
                                angle = float(target_ang)
                            break
                    return dict(kind='ellipse', cx=float(cx), cy=float(cy), rx=float(rx), ry=float(ry), rot=float(angle), cw=cw)
        except cv2.error:
            pass
    # 3) Rounded rectangle / capsule / pill fit (<rect rx="...">)
    rc = _get_rect()
    return rc[0] if rc is not None else None

def prim_loop_d(pr, S, ox, oy, rev=False):
    """Exact closed SVG path for a circle/ellipse/rounded-rect primitive (for parent hole & seam stroke)."""
    cx = pr['cx'] / S + ox; cy = pr['cy'] / S + oy
    rot = pr['rot']; rad = np.radians(rot)
    ca, sa = np.cos(rad), np.sin(rad)
    if pr['kind'] == 'rect':
        hw = pr['w'] / (2.0 * S); hh = pr['h'] / (2.0 * S); r = min(pr['r'] / S, hw, hh)
        def tr(u, v): return (cx + u * ca - v * sa, cy + u * sa + v * ca)
        # 8 tangent points around rounded rect in CW screen order (top-left -> top-right -> bot-right -> bot-left)
        cw_eff = (not pr['cw']) if rev else pr['cw']
        if r < 0.05:
            pts = [tr(-hw, -hh), tr(hw, -hh), tr(hw, hh), tr(-hw, hh)]
            if not cw_eff: pts = pts[:1] + pts[1:][::-1]
            return 'M' + 'L'.join(f'{_fmt(x)} {_fmt(y)}' for x, y in pts) + 'z'
        # Pairs of (arc_start, arc_end) in CW order
        p = [
            tr(-hw + r, -hh), tr(hw - r, -hh),
            tr(hw, -hh + r), tr(hw, hh - r),
            tr(hw - r, hh), tr(-hw + r, hh),
            tr(-hw, hh - r), tr(-hw, -hh + r),
        ]
        rs = _fmt(r)
        if cw_eff:
            return (f'M{_fmt(p[0][0])} {_fmt(p[0][1])}L{_fmt(p[1][0])} {_fmt(p[1][1])}'
                    f'A{rs} {rs} 0 0 1 {_fmt(p[2][0])} {_fmt(p[2][1])}L{_fmt(p[3][0])} {_fmt(p[3][1])}'
                    f'A{rs} {rs} 0 0 1 {_fmt(p[4][0])} {_fmt(p[4][1])}L{_fmt(p[5][0])} {_fmt(p[5][1])}'
                    f'A{rs} {rs} 0 0 1 {_fmt(p[6][0])} {_fmt(p[6][1])}L{_fmt(p[7][0])} {_fmt(p[7][1])}'
                    f'A{rs} {rs} 0 0 1 {_fmt(p[0][0])} {_fmt(p[0][1])}z')
        else:
            return (f'M{_fmt(p[0][0])} {_fmt(p[0][1])}A{rs} {rs} 0 0 0 {_fmt(p[7][0])} {_fmt(p[7][1])}'
                    f'L{_fmt(p[6][0])} {_fmt(p[6][1])}A{rs} {rs} 0 0 0 {_fmt(p[5][0])} {_fmt(p[5][1])}'
                    f'L{_fmt(p[4][0])} {_fmt(p[4][1])}A{rs} {rs} 0 0 0 {_fmt(p[3][0])} {_fmt(p[3][1])}'
                    f'L{_fmt(p[2][0])} {_fmt(p[2][1])}A{rs} {rs} 0 0 0 {_fmt(p[1][0])} {_fmt(p[1][1])}'
                    f'L{_fmt(p[0][0])} {_fmt(p[0][1])}z')
    rx = pr['rx'] / S; ry = pr['ry'] / S
    sweep = (0 if pr['cw'] else 1) if rev else (1 if pr['cw'] else 0)
    if S > 1.5:
        if pr['kind'] != 'ellipse':
            cx_q = round(float(cx), 2)
            cy_q = round(float(cy), 2)
            rx_q = round(float(rx), 2)
            if rx_q >= 0.01:
                p0x_q, p0y_q = cx_q + rx_q, cy_q
                p1x_q, p1y_q = cx_q - rx_q, cy_q
                r_str = _fmt(rx_q)
                return (f'M{_fmt(p0x_q)} {_fmt(p0y_q)}'
                        f'A{r_str} {r_str} 0 0 {sweep} {_fmt(p1x_q)} {_fmt(p1y_q)}'
                        f'A{r_str} {r_str} 0 0 {sweep} {_fmt(p0x_q)} {_fmt(p0y_q)}z')
        else:
            p0x_q = round(float(cx + rx * ca), 2)
            p0y_q = round(float(cy + rx * sa), 2)
            p1x_q = round(float(cx - rx * ca), 2)
            p1y_q = round(float(cy - rx * sa), 2)
            half_ch = 0.5 * math.hypot(p0x_q - p1x_q, p0y_q - p1y_q)
            rx_q = min(round(float(rx), 2), math.floor(half_ch * 100.0 + 1e-9) / 100.0)
            ry_q = round(float(ry), 2)
            if rx_q >= 0.01 and ry_q >= 0.01:
                rot_q = math.degrees(math.atan2(p0y_q - p1y_q, p0x_q - p1x_q))
                return (f'M{_fmt(p0x_q)} {_fmt(p0y_q)}'
                        f'A{_fmt(rx_q)} {_fmt(ry_q)} {_fmt(rot_q)} 0 {sweep} {_fmt(p1x_q)} {_fmt(p1y_q)}'
                        f'A{_fmt(rx_q)} {_fmt(ry_q)} {_fmt(rot_q)} 0 {sweep} {_fmt(p0x_q)} {_fmt(p0y_q)}z')
    dx, dy = rx * ca, rx * sa
    p0x, p0y = cx + dx, cy + dy
    p1x, p1y = cx - dx, cy - dy
    r_str = _fmt(rot) if pr['kind'] == 'ellipse' else '0'
    return (f'M{_fmt(p0x)} {_fmt(p0y)}'
            f'A{_fmt(rx)} {_fmt(ry)} {r_str} 0 {sweep} {_fmt(p1x)} {_fmt(p1y)}'
            f'A{_fmt(rx)} {_fmt(ry)} {r_str} 0 {sweep} {_fmt(p0x)} {_fmt(p0y)}z')

def prim_element(pr, hexc, S, ox, oy):
    """SVG <circle>, <ellipse>, or <rect> element matching prim_loop_d."""
    cx = pr['cx'] / S + ox; cy = pr['cy'] / S + oy
    if pr['kind'] == 'rect':
        w = pr['w'] / S; h = pr['h'] / S; r = min(pr['r'] / S, w / 2.0, h / 2.0)
        rx_attr = f' rx="{_fmt(r)}"' if r >= 0.05 else ''
        return (f'<rect fill="{hexc}" x="{_fmt(-w/2.0)}" y="{_fmt(-h/2.0)}" '
                f'transform="translate({_fmt(cx)},{_fmt(cy)}) rotate({_fmt(pr["rot"])})" '
                f'width="{_fmt(w)}" height="{_fmt(h)}"{rx_attr}/>')
    rx = pr['rx'] / S; ry = pr['ry'] / S
    if pr['kind'] == 'circle':
        return f'<circle fill="{hexc}" cx="{_fmt(cx)}" cy="{_fmt(cy)}" r="{_fmt(rx)}"/>'
    return (f'<ellipse fill="{hexc}" cx="0" cy="0" '
            f'transform="translate({_fmt(cx)},{_fmt(cy)}) rotate({_fmt(pr["rot"])})" '
            f'rx="{_fmt(rx)}" ry="{_fmt(ry)}"/>')

def dehallucinate_rect_radius_1x(pr, L, pal_rgb, raw_crop, pad=8, S=4):
    """Test crisp 1x rounded-rect corner radii against original un-upscaled 1x corner pixels."""
    if pr is None or pr['kind'] != 'rect' or raw_crop is None or L is None or not pal_rgb:
        return pr
    if min(abs(pr['rot'] - a) for a in (-90.0, 0.0, 90.0)) > 3.0:
        return pr
    min_dim = min(pr['w'], pr['h'])
    if min_dim > 30.0 * S or not (0.75 * S < pr['r'] <= 0.5 * min_dim + 0.05 * S):
        return pr

    rad = np.radians(pr['rot'])
    ca, sa = np.cos(rad), np.sin(rad)
    hw, hh = pr['w'] / 2.0, pr['h'] / 2.0
    H_l, W_l = L.shape

    def _sample_lbl(u, v):
        x4 = int(round(pr['cx'] + u * ca - v * sa))
        y4 = int(round(pr['cy'] + u * sa + v * ca))
        if 0 <= x4 < W_l and 0 <= y4 < H_l:
            return int(L[y4, x4])
        return -1

    in_off = min(2.5, 0.25 * hw)
    in_off_h = min(2.5, 0.25 * hh)
    in_pts = [(hw - in_off, 0.0), (-(hw - in_off), 0.0), (0.0, hh - in_off_h), (0.0, -(hh - in_off_h))]
    out_pts = [(hw + 2.5, 0.0), (-(hw + 2.5), 0.0), (0.0, hh + 2.5), (0.0, -(hh + 2.5))]
    in_lbls = [l for u, v in in_pts if (l := _sample_lbl(u, v)) >= 0]
    out_lbls = [l for u, v in out_pts if (l := _sample_lbl(u, v)) >= 0]
    if not in_lbls or not out_lbls:
        return pr
    lbl_in = max(set(in_lbls), key=in_lbls.count)
    lbl_out = max(set(out_lbls), key=out_lbls.count)
    if lbl_in == lbl_out or lbl_in >= len(pal_rgb) or lbl_out >= len(pal_rgb):
        return pr
    c_in = np.asarray(pal_rgb[lbl_in], dtype=np.float64)
    c_out = np.asarray(pal_rgb[lbl_out], dtype=np.float64)
    if float(np.linalg.norm(c_in - c_out)) < 12.0:
        return pr

    H_raw, W_raw = raw_crop.shape[:2]
    cx_1x = pr['cx'] / S - pad
    cy_1x = pr['cy'] / S - pad
    hw_1x = hw / S
    hh_1x = hh / S
    r_cur_1x = pr['r'] / S
    offs = np.array([0.125, 0.375, 0.625, 0.875], dtype=np.float64)
    ox_g, oy_g = np.meshgrid(offs, offs)
    sub_dx = ox_g.ravel()[None, :]
    sub_dy = oy_g.ravel()[None, :]
    grid = (0.35, 0.50, 0.70, 0.95, 1.25, 1.50, 1.85, 2.25, 2.75, 3.30, 3.90)
    cands = [r_c for r_c in grid if r_c < r_cur_1x] + [r_cur_1x]

    def _best_r_for_corners(corner_signs):
        px_set = set()
        for sx, sy in corner_signs:
            u_c = sx * hw_1x
            v_c = sy * hh_1x
            xc = cx_1x + u_c * ca - v_c * sa
            yc = cy_1x + u_c * sa + v_c * ca
            if not (0.0 <= xc < W_raw and 0.0 <= yc < H_raw):
                return None
            px0, py0 = int(round(xc)), int(round(yc))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    px, py = px0 + dx, py0 + dy
                    if 0 <= px < W_raw and 0 <= py < H_raw:
                        px_set.add((px, py))
        if not px_set:
            return None
        pts_s = sorted(px_set)
        pxs = np.array([p[0] for p in pts_s], dtype=np.int32)
        pys = np.array([p[1] for p in pts_s], dtype=np.int32)
        raw_obs = raw_crop[pys, pxs, ::-1].astype(np.float64)
        xs_sub = pxs[:, None] + sub_dx - cx_1x
        ys_sub = pys[:, None] + sub_dy - cy_1x
        au_s = np.abs(xs_sub * ca + ys_sub * sa)
        av_s = np.abs(-xs_sub * sa + ys_sub * ca)
        best_sc = None
        best_r = r_cur_1x
        for r_1x in cands:
            qx = au_s - (hw_1x - r_1x)
            qy = av_s - (hh_1x - r_1x)
            sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_1x
            cov = (sdf <= 0.0).mean(axis=1)
            pred = cov[:, None] * c_in[None, :] + (1.0 - cov[:, None]) * c_out[None, :]
            rms = float(np.sqrt(np.mean(np.sum((pred - raw_obs) ** 2, axis=1))))
            sc = rms + 0.22 * r_1x
            if best_sc is None or sc < best_sc:
                best_sc = sc
                best_r = r_1x
        return best_r

    if max(pr['w'], pr['h']) >= 2.0 * min_dim and r_cur_1x >= 0.45 * (min_dim / S):
        if pr['w'] >= pr['h']:
            end0 = ((-1.0, -1.0), (-1.0, 1.0))
            end1 = ((1.0, -1.0), (1.0, 1.0))
        else:
            end0 = ((-1.0, -1.0), (1.0, -1.0))
            end1 = ((-1.0, 1.0), (1.0, 1.0))
        r0 = _best_r_for_corners(end0)
        r1 = _best_r_for_corners(end1)
        if r0 is not None and r1 is not None:
            if abs(r0 - r1) >= 1.1 and min(r0, r1) <= 1.0 and max(r0, r1) >= 2.0:
                return None
        return pr

    all_corners = ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0))
    best_r = _best_r_for_corners(all_corners)
    if best_r is None:
        return pr
    return dict(pr, r=float(best_r * S))
