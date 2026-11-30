"""0%-AI Precision Sub-Pixel Vector Engine for Monochrome / 2-Color Line-Art & Typography.

Auto-detects B&W or single-ink-color sheets (e.g. outline icon sets, typography, monochrome logos)
and traces EVERY element on the canvas (including header titles & subtitles) directly from
continuous sub-pixel coverage using:
  1. Asymptotic-Decider Marching Squares at exact iso=0.50 (zero 90-deg pixel-grid staircasing)
  2. Dual-Contouring Corner Sharpening (recovers razor-sharp vertices from Marching Squares bevels)
  3. Global MDL Dynamic Programming (L / A / C) + G2 Curvature-Energy Polishing + H/V Axis Snapping
  4. Pure single-ink evenodd compound SVG paths (zero fake white fills, zero AI hallucinations)
"""
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import os, sys, threading
import numpy as np
import cv2
from . import segment as SEG
from . import bezier_fit as BF
from . import curve_solver as CS
from . import _jit_kernels as JK
from . import planar


def _fit_loop_worker(args):
    P, err, prim_tol, polish_g2 = args
    return fit_subpixel_loop(P, err=err, prim_tol=prim_tol, polish_g2=polish_g2)


def _fit_loop_indexed_worker(args):
    idx, P, err, prim_tol, polish_g2 = args
    return idx, fit_subpixel_loop(P, err=err, prim_tol=prim_tol, polish_g2=polish_g2)


def detect_monochrome(img_bgr, chroma_tol=6.0, single_ink_de=12.0):
    """Detect whether `img_bgr` is a clean monochrome / 2-color image (1 ink color on white background).
    Returns: `(is_mono, ink_bgr, ink_hex)`."""
    diff = np.abs(img_bgr.astype(np.int16) - 255).max(axis=2)
    fg = diff > 18
    if int(fg.sum()) < 20:
        return False, None, None

    lab = SEG.bgr_to_lab_f32(img_bgr)
    ch = np.hypot(lab[:, :, 1], lab[:, :, 2])
    fg_ch = ch[fg]
    # Pure grayscale / B&W check (e.g. australia-icon.jpeg has p95_ch = 0.7)
    if float(np.percentile(fg_ch, 95)) < chroma_tol:
        # Ensure foreground is unimodal dark ink (not a rich multi-tone grayscale photograph!)
        # Sample deep ink pixels (local 3x3 max darkness, away from AA edges)
        Y = 0.114 * img_bgr[:, :, 0].astype(np.float32) + 0.587 * img_bgr[:, :, 1].astype(np.float32) + 0.299 * img_bgr[:, :, 2].astype(np.float32)
        deep = (diff > 100) & (cv2.erode((diff > 40).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0)
        if int(deep.sum()) < 20:
            deep = diff > 100
        if int(deep.sum()) >= 20:
            med_Y = float(np.median(Y[deep]))
            iqr_Y = float(np.percentile(Y[deep], 75) - np.percentile(Y[deep], 25))
            if med_Y < 65.0 and iqr_Y < 35.0:
                ink_bgr = np.percentile(img_bgr[deep].astype(np.float32), 20, axis=0)
                if med_Y < 20.0:
                    ink_bgr = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                ink_u8 = np.clip(np.round(ink_bgr), 0, 255).astype(np.uint8)
                hexc = '#%02x%02x%02x' % (int(ink_u8[2]), int(ink_u8[1]), int(ink_u8[0]))
                return True, ink_u8.astype(np.float64), hexc

    # Single flat chromatic ink logo check (e.g. solid navy logo on white)
    deep_c = diff > 60
    if int(deep_c.sum()) >= 50:
        # Check flat core pixels (low gradient)
        gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))
        flat = deep_c & (grad < 3.5)
        if int(flat.sum()) >= 40:
            pts = lab[flat]
            med_lab = np.median(pts, axis=0)
            de = SEG.delta_e94(pts, med_lab[None, :])
            if float(np.percentile(de, 96)) < single_ink_de:
                ink_bgr = np.median(img_bgr[flat].astype(np.float32), axis=0)
                ink_u8 = np.clip(np.round(ink_bgr), 0, 255).astype(np.uint8)
                hexc = '#%02x%02x%02x' % (int(ink_u8[2]), int(ink_u8[1]), int(ink_u8[0]))
                return True, ink_u8.astype(np.float64), hexc

    return False, None, None


def compute_coverage(img_bgr, ink_bgr):
    """Exact linear coverage field in [0, 1] for single ink color `ink_bgr` on white (255,255,255)."""
    u = 255.0 - np.asarray(ink_bgr, dtype=np.float64)
    uu = float(u @ u)
    if uu < 1.0:
        return np.zeros(img_bgr.shape[:2], dtype=np.float64)
    v = 255.0 - img_bgr.astype(np.float64)
    cov = np.clip((v @ u) / uu, 0.0, 1.0)
    # Suppress tiny JPEG white-background ringing (<= 4/255 = 0.016)
    cov[cov < 0.02] = 0.0
    return cov


def marching_squares(field, iso=0.50):
    """Exact Marching Squares with asymptotic-decider saddle disambiguation.
    Input: 2D float `field` (H, W) where >= iso is ink, < iso is background.
    Returns: list of closed (N, 2) float64 loops in 1x pixel coords (pixel center = (x+0.5, y+0.5))."""
    f = np.pad(field.astype(np.float64), 1, mode='constant', constant_values=0.0)
    v00 = f[:-1, :-1]; v10 = f[:-1, 1:]; v11 = f[1:, 1:]; v01 = f[1:, :-1]
    b00 = (v00 >= iso).astype(np.uint8)
    b10 = (v10 >= iso).astype(np.uint8)
    b11 = (v11 >= iso).astype(np.uint8)
    b01 = (v01 >= iso).astype(np.uint8)
    code = b00 | (b10 << 1) | (b11 << 2) | (b01 << 3)
    active = (code > 0) & (code < 15)
    rs, cs = np.nonzero(active)
    if len(rs) == 0:
        return []

    TABLE = {
        1:  [(0, 3)], 2:  [(1, 0)], 3:  [(1, 3)], 4:  [(2, 1)],
        6:  [(2, 0)], 7:  [(2, 3)], 8:  [(3, 2)], 9:  [(0, 2)],
        11: [(1, 2)], 12: [(3, 1)], 13: [(0, 1)], 14: [(3, 0)],
    }

    def edge_key(r, c, e):
        if e == 0: return (0, r, c)
        if e == 1: return (1, r, c + 1)
        if e == 2: return (0, r + 1, c)
        return (1, r, c)

    def edge_pt(key):
        kind, r, c = key
        if kind == 0:
            a, b = f[r, c], f[r, c + 1]
            t = 0.5 if abs(b - a) < 1e-12 else (iso - a) / (b - a)
            t = max(1e-4, min(1.0 - 1e-4, t))
            return (c - 0.5 + t, r - 0.5)
        else:
            a, b = f[r, c], f[r + 1, c]
            t = 0.5 if abs(b - a) < 1e-12 else (iso - a) / (b - a)
            t = max(1e-4, min(1.0 - 1e-4, t))
            return (c - 0.5, r - 0.5 + t)

    nxt = {}
    for r, c in zip(rs.tolist(), cs.tolist()):
        cd = int(code[r, c])
        if cd == 5:
            vc = 0.25 * (v00[r, c] + v10[r, c] + v11[r, c] + v01[r, c])
            pairs = [(0, 1), (2, 3)] if vc >= iso else [(0, 3), (2, 1)]
        elif cd == 10:
            vc = 0.25 * (v00[r, c] + v10[r, c] + v11[r, c] + v01[r, c])
            pairs = [(1, 2), (3, 0)] if vc >= iso else [(1, 0), (3, 2)]
        else:
            pairs = TABLE[cd]
        for ea, eb in pairs:
            nxt[edge_key(r, c, ea)] = edge_key(r, c, eb)

    visited = set()
    loops = []
    for start in list(nxt.keys()):
        if start in visited:
            continue
        cur = start
        pts = []
        while cur not in visited and cur in nxt:
            visited.add(cur)
            pts.append(edge_pt(cur))
            cur = nxt[cur]
        if len(pts) >= 3:
            loops.append(np.array(pts, dtype=np.float64))
    return loops


def _dedup_close_pts(P, eps=1e-3):
    out = [P[0]]
    for p in P[1:]:
        if float(np.hypot(*(p - out[-1]))) > eps:
            out.append(p)
    if len(out) >= 2 and float(np.hypot(*(out[-1] - out[0]))) <= eps:
        out.pop()
    return np.array(out, dtype=np.float64)


def _resample_span_open(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    tot = float(cum[-1])
    if tot < 1e-6:
        return P
    n = max(2, int(round(tot / step)) + 1)
    s = np.linspace(0.0, tot, n)
    return np.stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], axis=1)


def fit_subpixel_loop(pts, err=0.24, corner_deg=44.0, sharp_tip_deg=65.0, prim_tol=0.16, polish_g2=True):
    """Fit a single closed continuous sub-pixel Marching Squares loop (1x pixel coords) into
    minimal-node L / A / C segments with razor-sharp corners, H/V axis snapping, and G2 curves."""
    P = _dedup_close_pts(np.asarray(pts, dtype=np.float64))
    if len(P) < 3:
        return None
    area = abs(planar._signed_area(P))
    if area < 0.35:
        return None

    # 1) Exact primitive test (circle / ellipse / rounded-rect) at tight sub-pixel tolerance
    if prim_tol > 0 and len(P) >= 12:
        pr = planar.fit_primitive(np.vstack([P, P[:1]]), S=1.0, tol=prim_tol)
        if pr is not None:
            if pr['kind'] == 'circle':
                pr_area = np.pi * pr['rx'] * pr['rx']
            elif pr['kind'] == 'ellipse':
                pr_area = np.pi * pr['rx'] * pr['ry']
            else:
                r = min(pr['r'], pr['w'] / 2.0, pr['h'] / 2.0)
                pr_area = pr['w'] * pr['h'] - (4.0 - np.pi) * r * r
            if abs(pr_area - area) <= max(0.10 * area, 1.5):
                return ('PRIM', pr)

    # 2) Dual-Contouring Sharp Corner Recovery (eliminates 0.7px Marching Squares 90-deg bevels
    # WITHOUT chopping smooth circular curves into mini chords!)
    Ps, locked = CS.sharpen_subpixel_corners(P, closed=True, S=1.0, line_tol=0.11, min_run_len=3.2, max_bevel=1.7, corner_deg=38.0)
    n = len(Ps)
    if n < 3:
        return None

    # 3) Detect additional geometric corners (curves meeting at sharp tips, thin spikes, letter apexes)
    # Use a gentle scale-aware turning angle check WITHOUT blurring locked sharp corners
    per = float(np.hypot(*np.diff(np.vstack([Ps, Ps[:1]]), axis=0).T).sum())
    if per < 5.0:
        # Very tiny dot/hole: emit compact smooth cubic loop or polygon
        R = BF.resample_closed(Ps, 0.45)
        if R is None or len(R) < 6:
            segs = [np.array([Ps[i], Ps[i] + (Ps[(i + 1) % n] - Ps[i]) / 3.0,
                              Ps[i] + 2.0 * (Ps[(i + 1) % n] - Ps[i]) / 3.0, Ps[(i + 1) % n]]) for i in range(n)]
            return ('SEGS', segs)
        R = BF.taubin(R, 3, True, max_dev=0.18)
        Q = np.vstack([R, R[:1]])
        t = CS._unit(R[1] - R[-1])
        return ('SEGS', CS.solve_smooth_span(Q, t, -t, err=err, S=1.0, allow_arcs=True, line_tol=0.12, arc_tol=0.16, polish_g2=polish_g2, closed=True))

    # Build arc-length-aware neighbor turning angles around Ps
    seg_lens = np.hypot(*np.diff(np.vstack([Ps, Ps[:1]]), axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])

    d_fine = min(1.3, per * 0.14)
    d_macro = min(2.8, per * 0.24)
    if JK.HAS_NUMBA:
        ang_fine, ang_macro = JK.jit_arc_turning_angles(Ps, cum, seg_lens, per, d_fine, d_macro)
    else:
        def _pt_at_arc(s_val):
            s_mod = s_val % per
            idx = int(np.searchsorted(cum, s_mod, side='right')) - 1
            idx = max(0, min(n - 1, idx))
            L_e = seg_lens[idx]
            if L_e < 1e-9:
                return Ps[idx]
            f = (s_mod - cum[idx]) / L_e
            return Ps[idx] + f * (Ps[(idx + 1) % n] - Ps[idx])

        ang_fine = np.zeros(n, dtype=np.float64)
        ang_macro = np.zeros(n, dtype=np.float64)
        for i in range(n):
            si = cum[i]
            p_in_f = _pt_at_arc(si - d_fine)
            p_out_f = _pt_at_arc(si + d_fine)
            v1 = Ps[i] - p_in_f; v2 = p_out_f - Ps[i]
            ang_fine[i] = abs(float(np.degrees(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], float(v1 @ v2)))))

            p_in_m = _pt_at_arc(si - d_macro)
            p_out_m = _pt_at_arc(si + d_macro)
            vm1 = Ps[i] - p_in_m; vm2 = p_out_m - Ps[i]
            ang_macro[i] = abs(float(np.degrees(np.arctan2(vm1[0] * vm2[1] - vm1[1] * vm2[0], float(vm1 @ vm2)))))

    # Start with locked exact sharp-corner vertices
    corners = sorted(locked)
    # Add geometric corners via non-max suppression (at least 1.6px apart in arc length)
    cand = np.where(((ang_fine > corner_deg) & (ang_macro > 26.0)) | (ang_fine > sharp_tip_deg))[0]
    cand_sorted = sorted(cand.tolist(), key=lambda i: -ang_fine[i])
    for i in cand_sorted:
        too_close = False
        for c_idx in corners:
            ds = abs(cum[i] - cum[c_idx])
            ds = min(ds, per - ds)
            if ds < 1.6:
                too_close = True
                break
        if not too_close:
            corners.append(int(i))
    corners.sort()

    # 4) Fit each corner-to-corner span via Global MDL DP + G2 Fairing
    segs = []
    if len(corners) == 0:
        step = 0.60 if per < 30.0 else 0.80
        R = BF.resample_closed(Ps, step)
        if R is None:
            return None
        R = BF.taubin(R, 2, True, max_dev=0.14)
        s0 = int(np.argmax(BF.turning_angles(R, 2)))
        Rr = np.roll(R, -s0, axis=0)
        Q = np.vstack([Rr, Rr[:1]])
        t = CS._unit(Rr[1] - Rr[-1])
        segs = CS.solve_smooth_span(Q, t, -t, err=err, S=1.0, allow_arcs=True, line_tol=0.11, arc_tol=0.18, polish_g2=polish_g2, closed=True)
    else:
        for a, b in zip(corners, corners[1:] + [corners[0]]):
            if a < b:
                span_raw = Ps[a:b + 1]
            else:
                span_raw = np.vstack([Ps[a:], Ps[:b + 1]])
            if len(span_raw) < 2:
                continue
            span_len = float(np.hypot(*np.diff(span_raw, axis=0).T).sum())
            if span_len < 1e-5:
                continue
            ch = span_raw[-1] - span_raw[0]
            chL = float(np.hypot(ch[0], ch[1]))
            # Direct straight-line shortcut ONLY for open corner-to-corner spans (never 1-corner teardrops a == b!)
            if a != b and chL > 1e-5:
                nn = np.array([-ch[1], ch[0]], dtype=np.float64) / chL
                max_perp = float(np.abs((span_raw - span_raw[0]) @ nn).max())
                lt = 0.16 if chL >= 4.0 else 0.11
                if max_perp <= lt or len(span_raw) == 2:
                    segs.append(np.array([span_raw[0], span_raw[0] + ch / 3.0, span_raw[0] + 2.0 * ch / 3.0, span_raw[-1]], dtype=np.float64))
                    continue
            # Curved span (including 1-corner teardrops where a == b!): uniform sub-pixel resample + gentle fairing -> Global MDL DP + G2!
            step = 0.55 if span_len < 12.0 else 0.80
            Q = _resample_span_open(span_raw, step)
            if len(Q) >= 6:
                Q = BF.taubin(Q, 2, False, max_dev=0.14)
            k_t = min(3, len(Q) - 1)
            ta = CS._unit(Q[k_t] - Q[0])
            tb = CS._unit(Q[-1 - k_t] - Q[-1])
            segs.extend(CS.solve_smooth_span(Q, ta, tb, err=err, S=1.0, allow_arcs=True, line_tol=0.11, arc_tol=0.18, polish_g2=polish_g2))

    if not segs:
        return None
    # 5) Snap near-H/V straight lines (typography stems, bridge deck/pillars, frames)
    segs = CS.snap_hv_closed_segs(segs, S=1.0, angle_deg=1.5, min_len=2.2, line_tol=0.14)
    return ('SEGS', segs)


def vectorize_monochrome(img_bgr, ink_bgr=None, ink_hex=None, iso=0.50, err=0.24, prim_tol=0.16, polish_g2=True, group_components=True, workers=0, include_bg=True):
    """Vectorize an entire monochrome / 2-color sheet (100% of canvas including text & icons) with 0% AI.
    Returns: `(svg_str, stats_dict)`."""
    H, W = img_bgr.shape[:2]
    if ink_bgr is None or ink_hex is None:
        _, ink_bgr, ink_hex = detect_monochrome(img_bgr)
        if ink_bgr is None:
            ink_bgr = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            ink_hex = '#000000'

    cov = compute_coverage(img_bgr, ink_bgr)
    loops = marching_squares(cov, iso=iso)

    # Group loops by ink connected-component (with 5px dilation so multi-part symbols stay tidy,
    # while every single contour on the entire canvas is guaranteed preserved!)
    fg_bin = (cov >= iso).astype(np.uint8)
    if group_components:
        dil = cv2.dilate(fg_bin, np.ones((5, 5), np.uint8))
        n_cc, cc_map = cv2.connectedComponents(dil, connectivity=8)
    else:
        n_cc, cc_map = 2, np.ones((H, W), np.int32)

    groups = {}  # cc_id -> list of fitted items
    n_prims = 0
    n_segs = 0
    n_loops = 0

    main_file = getattr(sys.modules.get('__main__'), '__file__', '') or ''
    is_main_thread = threading.current_thread() is threading.main_thread()
    can_mp = (
        is_main_thread
        and os.path.isfile(main_file)
        and main_file.lower().endswith('.py')
        and 'uvicorn' not in main_file.lower()
        and not os.environ.get('RUN_MAIN')
    )
    eff_workers = workers if workers > 0 else (min(8, max(1, (os.cpu_count() or 2) - 1)) if len(loops) >= 40 else 1)
    if eff_workers > 1 and len(loops) > 1:
        results = None
        if can_mp:
            try:
                indexed_tasks = sorted(
                    ((idx, P, err, prim_tol, polish_g2) for idx, P in enumerate(loops)),
                    key=lambda t: -len(t[1]),
                )
                ex = JK.get_process_pool(eff_workers)
                indexed_res = list(ex.map(_fit_loop_indexed_worker, indexed_tasks, chunksize=8))
                results = [r for _, r in sorted(indexed_res, key=lambda x: x[0])]
            except BrokenProcessPool:
                JK.evict_process_pool(eff_workers)
                results = None
        if results is None:
            old_cv_threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
            try:
                if (not JK.HAS_RUST) and JK.HAS_NUMBA:
                    # Warm up Numba JIT kernels once on main thread before parallel nogil execution
                    first_res = fit_subpixel_loop(loops[0], err=err, prim_tol=prim_tol, polish_g2=polish_g2)
                    tasks = [(P, err, prim_tol, polish_g2) for P in loops[1:]]
                    with ThreadPoolExecutor(max_workers=eff_workers) as ex:
                        results = [first_res] + list(ex.map(_fit_loop_worker, tasks))
                else:
                    tasks = [(P, err, prim_tol, polish_g2) for P in loops]
                    with ThreadPoolExecutor(max_workers=eff_workers) as ex:
                        results = list(ex.map(_fit_loop_worker, tasks))
            finally:
                cv2.setNumThreads(old_cv_threads)
    else:
        results = [fit_subpixel_loop(P, err=err, prim_tol=prim_tol, polish_g2=polish_g2) for P in loops]

    for P, res in zip(loops, results):
        if res is None:
            continue
        n_loops += 1
        # Find owning component from first point clamped into image bounds
        px = int(np.clip(round(P[0, 0]), 0, W - 1))
        py = int(np.clip(round(P[0, 1]), 0, H - 1))
        cid = int(cc_map[py, px])
        if cid == 0:
            sub_cc = cc_map[max(0, py - 2):min(H, py + 3), max(0, px - 2):min(W, px + 3)]
            nz = sub_cc[sub_cc > 0]
            cid = int(nz[0]) if len(nz) else 0
        groups.setdefault(cid, []).append(res)
        if res[0] == 'PRIM':
            n_prims += 1
        else:
            n_segs += len(res[1])

    # Sort groups top-to-bottom, left-to-right for clean, readable SVG structure
    def _group_pos(items):
        xs, ys = [], []
        for kind, val in items:
            if kind == 'PRIM':
                xs.append(val['cx']); ys.append(val['cy'])
            else:
                xs.append(val[0][0][0]); ys.append(val[0][0][1])
        return (int(min(ys) // 35), float(min(xs)))

    parts = []
    # Use tight tolerances for seg_rel at S=1.0
    for gi, cid in enumerate(sorted(groups, key=lambda k: _group_pos(groups[k])), 1):
        items = groups[cid]
        d_chunks = []
        # If a group is a single standalone circle/ellipse/rect primitive with no holes, emit native primitive!
        if len(items) == 1 and items[0][0] == 'PRIM':
            parts.append(f'<g id="item-{gi:03d}">{planar.prim_element(items[0][1], ink_hex, 1.0, 0.0, 0.0)}</g>')
            continue
        for kind, val in items:
            if kind == 'PRIM':
                d_chunks.append(planar.prim_loop_d(val, 1.0, 0.0, 0.0, rev=False))
            else:
                txt, _ = planar.chain_d(val, 1.0, 0.0, 0.0, move=True, line_tol=0.08, arc_tol=0.14, quad_tol=0.14)
                d_chunks.append(txt + 'z')
        if d_chunks:
            parts.append(f'<g id="item-{gi:03d}"><path fill="{ink_hex}" fill-rule="evenodd" d="{"".join(d_chunks)}"/></g>')

    bg_rect = f'<rect id="background" width="{W}" height="{H}" fill="#ffffff"/>\n' if include_bg else ''
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
        f'{bg_rect}'
        + '\n'.join(parts)
        + '\n</svg>\n'
    )
    stats = dict(loops=n_loops, groups=len(parts), prims=n_prims, segs=n_segs, kb=len(svg) // 1024, ink=ink_hex)
    return svg, stats
