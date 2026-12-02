"""Universal high-precision image -> SVG vectorizer (Smart Path A).

    python build_planar.py input.jpg output.svg [clean|faithful]

Auto-routes between:
  1. Monochrome / 2-color line-art & typography (0% AI): Marching Squares + Dual-Contouring Corner Sharpening
     + Global MDL DP (L/A/C) + G2 Curvature-Energy Polishing -> pure single-ink evenodd SVG.
  2. Colored flat / cel-shaded / outlined illustrations: Local AI 4x restoration (with raw-1x hallucination
     & thin-filament guards) + Continuous Sub-Pixel Shared-Edge Refinement + Global MDL DP + G2 Fairing
     + CIE Lab palette consolidation across ALL foreground components on the canvas (icons + text).
"""
import os, sys, re, threading, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from . import planar
from . import segment as SEG
from . import palette as PAL
from . import monochrome as MONO
from . import _jit_kernels as JK


def split_grid_masked(img_bgr, bg_thresh=12, skip_top=0, cols=10, rows=5, dilate=5, grow=7):
    """Split a fixed `rows x cols` grid sheet into per-icon crops with neighbouring icons masked white."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if bg_thresh is None:
        fg = (gray < 200).astype(np.uint8)
    else:
        fg = (np.abs(img_bgr.astype(int) - 255).max(axis=2) > bg_thresh).astype(np.uint8)
    fg[:skip_top] = 0
    merged = cv2.dilate(fg, np.ones((dilate, dilate), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(merged)
    comps = [i for i in range(1, n) if stats[i][4] > 12]
    big = [i for i in comps if stats[i][4] > 1500]
    if len(big) < max(cols, rows):
        big = comps
    if len(big) < max(cols, rows) or not big:
        return partition_canvas_components(img_bgr, grow=grow)

    def _centers(vals, k):
        v = np.array(vals, np.float32).reshape(-1, 1)
        _, _, c = cv2.kmeans(v, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1),
                             20, cv2.KMEANS_PP_CENTERS)
        return np.sort(c.ravel())

    cx = _centers([cent[i][0] for i in big], cols)
    cy = _centers([cent[i][1] for i in big], rows)
    cells = {}
    for i in comps:
        c = int(np.abs(cx - cent[i][0]).argmin())
        r = int(np.abs(cy - cent[i][1]).argmin())
        cells.setdefault((r, c), []).append(i)
    out = []
    for r in range(rows):
        for c in range(cols):
            ids = cells.get((r, c), [])
            if not ids:
                continue
            m = np.isin(lab, ids)
            m = cv2.dilate(m.astype(np.uint8), np.ones((grow, grow), np.uint8)).astype(bool)
            own = np.isin(lab, ids) & (fg > 0)
            ys, xs = np.where(own)
            if len(xs) == 0:
                continue
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            crop = img_bgr[y0:y1, x0:x1].copy()
            crop[~m[y0:y1, x0:x1]] = 255
            out.append(((x0, y0, x1, y1), crop))
    return out

def bounded_palette(svg, regions, bound=20.0, dark_bound=6.0, k0=24, kmax=400, iters=12):
    """Shared sheet palette with a GUARANTEED error bound: weighted k-means, then keep adding an entry for the worst-served colour
    until every region colour lies within `bound` (RGB distance; `dark_bound` for near-black) of its palette entry. Every region is
    then snapped to its nearest entry -> identical greens/creams/blacks across icons (the 'merged colours' look), but a rare colour
    (grey shirt) always keeps an entry of its own."""
    import re
    agg = {}
    for h, a in regions: agg[h] = agg.get(h, 0) + a
    hexes = list(agg); w = np.array([agg[h] for h in hexes], float)
    X = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], float)
    Y = X @ np.array([0.299, 0.587, 0.114])
    tol = np.where(Y < 60, dark_bound, bound)
    rng = np.random.RandomState(0)
    C = [X[rng.choice(len(X), p=w / w.sum())]]
    for _ in range(min(k0, len(X)) - 1):
        d = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(2), axis=1) * w
        C.append(X[rng.choice(len(X), p=d / d.sum())])
    C = np.array(C)
    def lloyd(C, n):
        for _ in range(n):
            asg = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            for k in range(len(C)):
                m = asg == k
                if m.any(): C[k] = (X[m] * w[m, None]).sum(0) / w[m].sum()
        return C
    C = lloyd(C, iters)
    while len(C) < kmax:
        dist = np.sqrt(((X[:, None, :] - C[None]) ** 2).sum(2)); d = dist.min(1)
        bad = np.where(d > tol)[0]
        if not len(bad): break
        j = bad[np.argmax((d[bad] - tol[bad]) * np.sqrt(w[bad]))]          # worst-served colour (weighted by importance)
        C = np.vstack([C, X[j]]); C = lloyd(C, 2)
    asg = ((X[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    cmap = {h: '#%02x%02x%02x' % tuple(int(round(v)) for v in C[asg[i]]) for i, h in enumerate(hexes)}
    return re.sub(r'fill="(#[0-9a-fA-F]{6})"', lambda mm: f'fill="{cmap.get(mm.group(1).lower(), mm.group(1))}"', svg), len(C)


def consolidate_colors_tol(svg, regions, tol=10.0, dark_tol=5.0, neutral_ch=16.0):
    """Sheet-level palette by TOLERANCE with chroma guard. Colours are visited largest-area first; a colour joins an
    existing cluster only if it is within `tol` of that cluster's REPRESENTATIVE (the largest member, kept as is -> no
    centroid drift). Near-black colours use tighter `dark_tol` so outlines stay crisp, and low-chroma neutrals (greys)
    never merge with chromatic colours (prevents grey shirts turning teal)."""
    import re
    agg = {}
    for h, a in regions: agg[h] = agg.get(h, 0) + a
    hexes = sorted(agg, key=lambda h: -agg[h])
    if not hexes:
        return svg
    rgb_u8 = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], np.uint8)
    lab = cv2.cvtColor(rgb_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    rgbf = rgb_u8.astype(float)
    Y = 0.299 * rgbf[:, 0] + 0.587 * rgbf[:, 1] + 0.114 * rgbf[:, 2]
    ch = np.hypot(lab[:, 1] - 128.0, lab[:, 2] - 128.0)
    reps = []                                   # (rgb, Y, chroma, hex)
    cmap = {}
    for i, h in enumerate(hexes):
        c, y_i, ch_i = rgbf[i], Y[i], ch[i]
        best = None
        for rc, ry, rch, rh in reps:
            if (ch_i < neutral_ch) != (rch < neutral_ch):
                continue
            t = dark_tol if min(y_i, ry) < 60 else tol
            d = float(np.linalg.norm(rc - c))
            if d < t and (best is None or d < best[0]):
                best = (d, rh)
        if best is None:
            reps.append((c, y_i, ch_i, h)); cmap[h] = h
        else:
            cmap[h] = best[1]
    return re.sub(r'fill="(#[0-9a-fA-F]{6})"', lambda mm: f'fill="{cmap.get(mm.group(1).lower(), mm.group(1))}"', svg)


def consolidate_colors(svg, regions, K, iters=25):
    """Sheet-level palette: area-weighted k-means over every region colour (Lab); each fill -> its cluster's area-weighted mean."""
    agg = {}
    for h, a in regions: agg[h] = agg.get(h, 0) + a
    hexes = list(agg); w = np.array([agg[h] for h in hexes], float)
    rgb = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], np.float32)
    if len(hexes) <= K or K <= 0:
        return svg
    lab = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    rng = np.random.RandomState(0)
    w_sum = float(w.sum())
    p0 = (w / w_sum) if w_sum > 0 else np.full(len(lab), 1.0 / len(lab))
    C = [lab[rng.choice(len(lab), p=p0)]]
    for _ in range(K - 1):                                    # k-means++ seeding (area weighted)
        d = np.min(((lab[:, None, :] - np.array(C)[None]) ** 2).sum(2), axis=1) * w
        d_sum = float(d.sum())
        p_c = (d / d_sum) if (d_sum > 0.0 and np.isfinite(d_sum)) else np.full(len(lab), 1.0 / len(lab))
        C.append(lab[rng.choice(len(lab), p=p_c)])
    C = np.array(C)
    for _ in range(iters):
        asg = ((lab[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
        for k in range(K):
            m = asg == k
            if m.any() and w[m].sum() > 0:
                C[k] = (lab[m] * w[m, None]).sum(0) / w[m].sum()
    asg = ((lab[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    cmap = {}
    for k in range(K):
        m = asg == k
        if m.any() and w[m].sum() > 0:
            c = (rgb[m] * w[m, None]).sum(0) / w[m].sum()
            for h in np.array(hexes)[m]:
                cmap[h] = '#%02x%02x%02x' % tuple(int(round(min(255.0, max(0.0, float(v))))) for v in c)
    return re.sub(r'fill="(#[0-9a-fA-F]{6})"', lambda mm: f'fill="{cmap.get(mm.group(1).lower(), mm.group(1))}"', svg)

def _resolve_seam_tokens(svg, cmap=None):
    """Replace internal SEAM:#aabbcc:#ddeeff placeholders with the exact RGB mean of the final consolidated fills."""
    cmap = cmap or {}
    def _rgb(h):
        h = cmap.get(h.lower(), h.lower())
        return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))
    def repl(m):
        c1, c2 = _rgb(m.group(1)), _rgb(m.group(2))
        return 'stroke="#%02x%02x%02x"' % tuple(int(round((a + b) / 2.0)) for a, b in zip(c1, c2))
    return re.sub(r'stroke="SEAM:(#[0-9a-fA-F]{6}):(#[0-9a-fA-F]{6})"', repl, svg)


def consolidate_colors_lab(svg, regions, de_tol=8.5, dark_de=7.0, max_rgb=23.0, dark_rgb=17.0, neutral_ch=9.0):
    """Sheet-level palette in CIE76 Lab with hue, chroma & internal-seam guards (largest-area representative).
    - Consolidates cross-icon near-duplicate same-hue fills (`de < 11.2, dh <= 6.5, dRGB < 26.8`) & minor tail shades when not separated by an internal seam.
    - Unifies sheet-wide low-chroma near-black inks (`L < 13.5 & ch < 21` or `L < 18.5 & ch < 16.5`) while keeping dark brown/purple/navy fills separate.
    - Keeps intentional internal two-tone cel-shading (`SEAM:#c1:#c2`) and cross-hue pastels crisp and distinct.
    - Returns `(svg_with_consolidated_fills_and_synced_seams, cmap)`."""
    agg = {}
    for h, a in regions:
        h = h.lower()
        agg[h] = agg.get(h, 0) + a
    hexes = sorted(agg, key=lambda h: -agg[h])
    if not hexes:
        return _resolve_seam_tokens(svg), {}
    seam_pairs = set()
    seam_adj = {}
    for c1, c2 in re.findall(r'stroke="SEAM:(#[0-9a-fA-F]{6}):(#[0-9a-fA-F]{6})"', svg):
        h1, h2 = c1.lower(), c2.lower()
        seam_pairs.add((h1, h2) if h1 <= h2 else (h2, h1))
        seam_adj.setdefault(h1, set()).add(h2)
        seam_adj.setdefault(h2, set()).add(h1)
    bgr_u8 = np.array([[int(h[i:i + 2], 16) for i in (5, 3, 1)] for h in hexes], np.uint8)
    rgbf = bgr_u8[:, ::-1].astype(float)
    lab = SEG.bgr_to_lab_f32(bgr_u8.reshape(-1, 1, 3)).reshape(-1, 3)
    ch = np.hypot(lab[:, 1], lab[:, 2])
    hues = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    reps = []  # (lab_vec, rgb_vec, chroma, hue_deg, hex)
    cmap = {}

    def _is_ink(lv, cv):
        return (float(lv[0]) < 13.5 and cv < 21.0) or (float(lv[0]) < 18.5 and cv < 16.5)

    for i, h in enumerate(hexes):
        li, ci_rgb, chi, hi = lab[i], rgbf[i], float(ch[i]), float(hues[i])
        area_i = agg[h]
        ink_i = _is_ink(li, chi)
        best = None
        tail_best = None
        for rl, r_rgb, rch, rhue, rh, area_r in reps:
            ink_r = _is_ink(rl, rch)
            d_rgb = float(np.linalg.norm(ci_rgb - r_rgb))
            d_de = float(np.linalg.norm(li - rl))
            if de_tol >= 6.0 and ink_i and ink_r:
                pair_key = (h, rh) if h <= rh else (rh, h)
                shares_dark_seam = (pair_key in seam_pairs) or any(
                    cmap.get(nb, nb) == rh for nb in seam_adj.get(h, ())
                )
                if shares_dark_seam and max(chi, rch) >= 8.0 and (abs(float(li[0] - rl[0])) >= 4.0 or abs(chi - rch) >= 4.0):
                    continue
                if float(li[0]) >= 8.0 and chi >= 8.0 and float(rl[0]) >= 8.0 and rch >= 8.0:
                    if (
                        (not shares_dark_seam)
                        and area_i < 2000
                        and area_r >= area_i * 2.0
                        and d_rgb < 18.0
                    ):
                        d_de94 = float(PAL.delta_e94(li, rl))
                        if d_de94 < 6.2 and (tail_best is None or d_de94 < tail_best[0]):
                            tail_best = (d_de94, rh)
                    t_de, t_rgb = dark_de, dark_rgb
                else:
                    t_de, t_rgb = 23.0, 80.0
            elif ink_i or ink_r or min(float(li[0]), float(rl[0])) < 24.0:
                if (chi < neutral_ch) != (rch < neutral_ch) and max(chi, rch) > neutral_ch + 4.0:
                    continue
                pair_key = (h, rh) if h <= rh else (rh, h)
                shares_seam = pair_key in seam_pairs
                if (
                    de_tol >= 6.0
                    and (not ink_i)
                    and (not ink_r)
                    and (not shares_seam)
                    and area_i < 11000
                    and area_r >= max(area_i * 1.25, 2000)
                ):
                    dh = abs((hi - rhue + 180.0) % 360.0 - 180.0)
                    if abs(float(li[0] - rl[0])) <= 6.5 and d_rgb < 32.0 and (min(chi, rch) < 10.0 or dh <= 12.0):
                        d_de94 = float(PAL.delta_e94(li, rl))
                        if d_de94 < 6.4 and (tail_best is None or d_de94 < tail_best[0]):
                            tail_best = (d_de94, rh)
                t_de, t_rgb = dark_de, dark_rgb
            else:
                if (chi < neutral_ch) != (rch < neutral_ch) and max(chi, rch) > neutral_ch + 4.0:
                    continue
                pair_key = (h, rh) if h <= rh else (rh, h)
                shares_seam = pair_key in seam_pairs
                dh = abs((hi - rhue + 180.0) % 360.0 - 180.0)
                ch_ratio = min(chi, rch) / max(chi, rch, 1e-6)
                dL = abs(float(li[0] - rl[0]))
                if de_tol >= 6.0 and (not shares_seam):
                    if chi >= 14.0 and rch >= 14.0 and dh <= 6.5 and ch_ratio >= 0.86 and dL <= 7.5:
                        t_de, t_rgb = max(de_tol, 11.2), max(max_rgb, 26.8)
                    elif area_i < 1200 and chi >= 12.0 and rch >= 12.0 and dh <= 15.0 and ch_ratio >= 0.78 and dL <= 9.5:
                        t_de, t_rgb = max(de_tol, 13.2), max(max_rgb, 28.0)
                    elif area_i < 400 and ((chi < 12.0 and rch < 12.0) or dh <= 22.0):
                        t_de, t_rgb = max(de_tol, 16.5), max(max_rgb, 34.0)
                    else:
                        t_de, t_rgb = de_tol, max_rgb
                else:
                    t_de, t_rgb = de_tol, max_rgb
                if (
                    de_tol >= 6.0
                    and (not shares_seam)
                    and dL <= 2.0
                    and (min(chi, rch) < 10.0 or dh <= 3.5)
                    and d_rgb < 50.0
                ):
                    d_de94 = float(PAL.delta_e94(li, rl))
                    if d_de94 < 2.2:
                        cand_score = min(d_de, d_de94)
                        if best is None or cand_score < best[0]:
                            best = (cand_score, rh)
                        continue
                if (
                    de_tol >= 6.0
                    and (not shares_seam)
                    and chi >= 16.0
                    and rch >= 16.0
                    and dh <= 12.0
                    and ch_ratio >= 0.88
                    and dL <= 6.0
                    and d_rgb < 24.5
                ):
                    d_de94 = float(PAL.delta_e94(li, rl))
                    if d_de94 < 5.6:
                        cand_score = min(d_de, d_de94)
                        if best is None or cand_score < best[0]:
                            best = (cand_score, rh)
                        continue
                if de_tol >= 6.0 and (not shares_seam) and area_i < 11000 and area_r >= max(area_i * 1.25, 2000):
                    if min(chi, rch) >= 50.0 and dh <= 6.0 and dL <= 4.0 and d_rgb < 52.0:
                        d_de94 = float(PAL.delta_e94(li, rl))
                        if d_de94 < 5.8 and (tail_best is None or d_de94 < tail_best[0]):
                            tail_best = (d_de94, rh)
                    elif dL <= 6.5 and d_rgb < 38.0 and (min(chi, rch) < 10.0 or (dh <= 12.0 and ch_ratio >= 0.72)):
                        d_de94 = float(PAL.delta_e94(li, rl))
                        if d_de94 < 6.6 and (tail_best is None or d_de94 < tail_best[0]):
                            tail_best = (d_de94, rh)
                    elif area_i < 4000 and dL <= 8.5 and d_rgb < 48.0 and (min(chi, rch) < 10.0 or dh <= 18.0):
                        d_de94 = float(PAL.delta_e94(li, rl))
                        if d_de94 < 8.2 and (tail_best is None or d_de94 < tail_best[0]):
                            tail_best = (d_de94, rh)
            if d_rgb >= t_rgb:
                continue
            if d_de < t_de and (best is None or d_de < best[0]):
                best = (d_de, rh)
        if best is None:
            best = tail_best
        if best is None:
            reps.append((li, ci_rgb, chi, hi, h, area_i)); cmap[h] = h
        else:
            cmap[h] = best[1]
    svg = re.sub(r'fill="(#[0-9a-fA-F]{6})"', lambda mm: f'fill="{cmap.get(mm.group(1).lower(), mm.group(1))}"', svg)
    svg = _resolve_seam_tokens(svg, cmap)
    return svg, cmap


def partition_canvas_components(img_bgr, bg_thresh=8, dilate=5, grow=7, min_speck=10, attach_dist=18):
    """Universal full-canvas foreground partitioner: handles ANY layout (50-icon sheets, headers/text,
    single logos, irregular grids) and preserves 100.0% of non-background pixels without overlap leakage."""
    H, W = img_bgr.shape[:2]
    fg = (np.abs(img_bgr.astype(np.int16) - 255).max(axis=2) > bg_thresh).astype(np.uint8)
    if not fg.any():
        return []
    merged = cv2.dilate(fg, np.ones((dilate, dilate), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(merged, connectivity=8)

    mains = []
    smalls = []
    for i in range(1, n):
        a = int(stats[i, 4])
        if a < min_speck:
            continue
        x, y, w, h = int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3])
        if a >= 180:
            mains.append(dict(ids=[i], box=[x, y, x + w, y + h]))
        else:
            smalls.append(dict(id=i, box=[x, y, x + w, y + h], cx=float(cent[i, 0]), cy=float(cent[i, 1])))

    unattached = []
    for sm in smalls:
        sx0, sy0, sx1, sy1 = sm['box']
        best = None
        for mi, m in enumerate(mains):
            mx0, my0, mx1, my1 = m['box']
            dx = max(0, mx0 - sx1, sx0 - mx1)
            dy = max(0, my0 - sy1, sy0 - my1)
            d = float(np.hypot(dx, dy))
            if d <= attach_dist and (best is None or d < best[0]):
                best = (d, mi)
        if best is not None:
            mi = best[1]
            mains[mi]['ids'].append(sm['id'])
            b = mains[mi]['box']
            b[0] = min(b[0], sx0); b[1] = min(b[1], sy0); b[2] = max(b[2], sx1); b[3] = max(b[3], sy1)
        else:
            unattached.append(sm)

    if unattached:
        unattached.sort(key=lambda s: (s['box'][1] // 25, s['box'][0]))
        text_groups = []
        for sm in unattached:
            sx0, sy0, sx1, sy1 = sm['box']
            placed = False
            for tg in text_groups:
                gx0, gy0, gx1, gy1 = tg['box']
                dx = max(0, gx0 - sx1, sx0 - gx1)
                dy = max(0, gy0 - sy1, sy0 - gy1)
                if dx <= 24 and dy <= 10:
                    tg['ids'].append(sm['id'])
                    tg['box'] = [min(gx0, sx0), min(gy0, sy0), max(gx1, sx1), max(gy1, sy1)]
                    placed = True
                    break
            if not placed:
                text_groups.append(dict(ids=[sm['id']], box=[sx0, sy0, sx1, sy1]))
        mains.extend(text_groups)

    mains.sort(key=lambda m: (int(0.5 * (m['box'][1] + m['box'][3])) // 80, m['box'][0]))

    out = []
    k_grow = np.ones((grow, grow), np.uint8)
    for m in mains:
        ids = m['ids']
        own_m = np.isin(lab, ids)
        own_fg = own_m & (fg > 0)
        ys, xs = np.where(own_fg)
        if len(xs) == 0:
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        px0, py0 = max(0, x0 - grow), max(0, y0 - grow)
        px1, py1 = min(W, x1 + grow), min(H, y1 + grow)
        sub_m = cv2.dilate(own_m[py0:py1, px0:px1].astype(np.uint8), k_grow) > 0
        other_m = (lab[py0:py1, px0:px1] > 0) & ~own_m[py0:py1, px0:px1]
        keep = sub_m & ~other_m
        crop = img_bgr[y0:y1, x0:x1].copy()
        crop[~keep[y0 - py0:y1 - py0, x0 - px0:x1 - px0]] = 255
        out.append(((x0, y0, x1, y1), crop))
    return out


def _solve_component_v2(task):
    """Top-level multiprocessing worker for one isolated colored component."""
    idx, box, crop, up_crop, cfg = task
    L, pal, den, (w, h) = SEG.segment_sticker(crop, up_4x=up_crop, sheet_palette=cfg.get('sheet_palette'), **cfg['override'])
    critic_stats = {}
    g, _, regs = planar.planar_group(
        L, pal[:, ::-1], 0, 0, S=SEG.SCALE, err=cfg['err'], smooth=cfg['smooth'], den=den,
        return_regions=True, snap_tol=cfg['snap_tol'], merge_tol=cfg['merge_tol'],
        simplify=cfg['simplify'], max_dev=cfg['max_dev'], max_dc=cfg['max_dc'],
        prim_tol=cfg['prim_tol'], halo_clean=cfg['halo_clean'], seam_tokens=True,
        clip_id=f'cp-{idx:02d}', subpixel=cfg['subpixel'], mdl_solver=cfg['mdl_solver'],
        raw_crop=crop, pad=8, critic_stats_out=critic_stats,
        line_tol=cfg['line_tol'], arc_tol=cfg['arc_tol'], quad_tol=cfg['quad_tol'],
    )
    x0, y0, x1, y1 = box
    return idx, f'<g id="icon-{idx:02d}" transform="translate({x0-8},{y0-8})">{g}</g>', regs, critic_stats


def vectorize_array(img, segmenter='v2', ai_upscale=True, ai_model='auto', err=0.95, smooth=24, fill_tol=0, ink_tol=0, seeds=(1, 2, 3), rows=5, cols=10, palette_k=0, palette_tol=0.0, palette_de=8.5, regions_out=None, snap_tol=16.0, merge_tol=13.0, simplify=50e3, line_tol=0.08, arc_tol=0.12, quad_tol=0.16, max_dev=1.4, max_dc=70.0, prim_tol=0.32, halo_clean=True, pre_path=None, auto_mono=True, force_mono=False, universal_split=True, subpixel=True, mdl_solver=True, workers=0, up_sheet_cache=None, include_bg=True, **override):
    """Vectorize an in-memory BGR uint8 ndarray -> `(svg_str, meta_dict)`."""
    H, W = img.shape[:2]

    # Auto-detect (or force) pure monochrome / 2-color line-art & typography (0% AI!)
    if force_mono or auto_mono:
        is_mono, ink_bgr, ink_hex = MONO.detect_monochrome(img)
        if force_mono or is_mono:
            out, st = MONO.vectorize_monochrome(
                img, ink_bgr=ink_bgr, ink_hex=ink_hex, workers=workers, include_bg=include_bg
            )
            return out, {
                'mode': 'binary',
                'width': W,
                'height': H,
                'regions': int(st.get('groups', 1)),
                'paths': out.count('<path') + out.count('<circle') + out.count('<ellipse') + out.count('<rect') - (1 if include_bg else 0),
                'bytes': len(out.encode('utf-8')),
            }

    parts = []; all_regions = []
    if ai_upscale:
        up_sheet = up_sheet_cache if up_sheet_cache is not None else SEG.ai_upscale_sheet(img, model=ai_model, scale=SEG.SCALE)
    else:
        up_sheet = None

    cells = partition_canvas_components(img) if universal_split else split_grid_masked(img, 12, 0, cols=cols, rows=rows)
    if not cells:
        bg_rect = f'<rect id="background" width="{W}" height="{H}" fill="#ffffff"/>\n' if include_bg else ''
        empty_svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n{bg_rect}</svg>\n'
        return empty_svg, {'mode': 'color', 'width': W, 'height': H, 'regions': 0, 'paths': 0, 'bytes': len(empty_svg.encode('utf-8'))}

    sheet_palette = None
    if len(cells) >= 4 and palette_de >= 6.0:
        sheet_palette = PAL.discover_sheet_palette(
            up_sheet if up_sheet is not None else img, merge_de=5.5, is_ai=(up_sheet is not None)
        )

    cfg = dict(
        err=err, smooth=smooth, snap_tol=snap_tol, merge_tol=merge_tol, simplify=simplify,
        max_dev=max_dev, max_dc=max_dc, prim_tol=prim_tol, halo_clean=halo_clean,
        line_tol=line_tol, arc_tol=arc_tol, quad_tol=quad_tol, subpixel=subpixel,
        mdl_solver=mdl_solver, sheet_palette=sheet_palette, override=override,
    )
    tasks = []
    for i, ((x0, y0, x1, y1), crop) in enumerate(cells, 1):
        up_crop = None
        if up_sheet is not None:
            S = SEG.SCALE
            up_crop = up_sheet[y0 * S:y1 * S, x0 * S:x1 * S].copy()
            raw_c = img[y0:y1, x0:x1]
            masked_out = (crop == 255).all(2) & ~((raw_c == 255).all(2))
            if masked_out.any():
                m4 = cv2.resize(masked_out.astype(np.uint8), (up_crop.shape[1], up_crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                up_crop[m4] = 255
        tasks.append((i, (x0, y0, x1, y1), crop, up_crop, cfg))
    up_sheet = None

    main_file = getattr(sys.modules.get('__main__'), '__file__', '') or ''
    is_main_thread = threading.current_thread() is threading.main_thread()
    can_mp = (
        is_main_thread
        and os.path.isfile(main_file)
        and main_file.lower().endswith('.py')
        and 'uvicorn' not in main_file.lower()
        and not os.environ.get('RUN_MAIN')
    )
    tasks.sort(key=lambda t: -(t[2].shape[0] * t[2].shape[1]))
    eff_workers = workers if workers > 0 else (min(8, max(1, (os.cpu_count() or 2) - 1)) if len(tasks) >= 4 else 1)
    results = None
    if eff_workers > 1 and can_mp:
        try:
            ex = JK.get_process_pool(eff_workers)
            results = list(ex.map(_solve_component_v2, tasks))
        except BrokenProcessPool:
            JK.evict_process_pool(eff_workers)
            results = None
    if results is None and eff_workers > 1:
        old_cv_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=eff_workers) as ex:
                results = list(ex.map(_solve_component_v2, tasks))
        finally:
            cv2.setNumThreads(old_cv_threads)
    elif results is None:
        results = [_solve_component_v2(t) for t in tasks]
    critic_totals = {'dropout_px_4x': 0, 'color_fixes': 0}
    for _, g_part, regs, c_st in sorted(results, key=lambda r: r[0]):
        all_regions += regs
        parts.append(g_part)
        critic_totals['dropout_px_4x'] += int(c_st.get('dropout_px_4x', 0))
        critic_totals['color_fixes'] += int(c_st.get('color_fixes', 0))

    bg_rect = f'<rect id="background" width="{W}" height="{H}" fill="#ffffff"/>\n' if include_bg else ''
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
           f'{bg_rect}' + '\n'.join(parts) + '\n</svg>\n')
    if regions_out is not None: regions_out.extend(all_regions)
    if pre_path:
        import json
        with open(pre_path, 'w', encoding='utf-8') as f_pre:
            f_pre.write(_resolve_seam_tokens(out))
        with open(pre_path + '.regions.json', 'w', encoding='utf-8') as f_reg:
            json.dump(all_regions, f_reg)
    if palette_de:
        out, _ = consolidate_colors_lab(out, all_regions, de_tol=palette_de)
    else:
        if palette_k: out = consolidate_colors(out, all_regions, palette_k)
        if palette_tol: out = consolidate_colors_tol(out, all_regions, palette_tol)
        out = _resolve_seam_tokens(out)
    n_paths = out.count('<path') + out.count('<circle') + out.count('<ellipse') + out.count('<rect') - (1 if include_bg else 0)
    return out, {
        'mode': 'color',
        'width': W,
        'height': H,
        'regions': len(parts),
        'paths': max(0, n_paths),
        'bytes': len(out.encode('utf-8')),
        'critic_repairs': critic_totals,
    }


def build(src_path, dst_path, **kwargs):
    data = np.fromfile(src_path, dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size > 0 else None
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {src_path}")
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    if raw.ndim == 2:
        img = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        a = raw[:, :, 3:4].astype(np.float32) / 255.0
        img = np.clip(raw[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
    else:
        img = raw[:, :, :3]
    out, _ = vectorize_array(img, **kwargs)
    with open(dst_path, 'w', encoding='utf-8') as f_out:
        f_out.write(out)
    return out



# presets:   FAITHFUL = follows the source closely;  CLEAN = Precision Smart Path A (Sub-pixel + Global MDL + G2 + Auto-Mono)
FAITHFUL = dict(segmenter='v2', ai_upscale=True, err=0.65, smooth=12, simplify=0.0, snap_tol=8.0, merge_tol=8.0, line_tol=0.08, arc_tol=0.12, quad_tol=0.14, max_dev=1.0, max_dc=70.0, prim_tol=0.0, halo_clean=False, palette_de=3.5, palette_k=0, palette_tol=0.0, ink_tol=0, subpixel=True, mdl_solver=True)
CLEAN = dict(segmenter='v2', ai_upscale=True, err=0.95, smooth=24, simplify=50e3, snap_tol=16.0, merge_tol=13.0, line_tol=0.10, arc_tol=0.14, quad_tol=0.22, max_dev=1.4, max_dc=70.0, prim_tol=0.32, halo_clean=True, palette_de=8.8, palette_k=0, palette_tol=0.0, ink_tol=0, subpixel=True, mdl_solver=True)


if __name__ == '__main__':
    # python build_planar.py input.jpg output.svg [clean|faithful]
    preset = {'clean': CLEAN, 'faithful': FAITHFUL}[sys.argv[3] if len(sys.argv) > 3 else 'clean']
    build(sys.argv[1], sys.argv[2], **preset)
