"""Adaptive CIE Lab palette discovery, flat-interior / 1D-ridge detection, and thin-ribbon pruning."""
import math
import cv2
import numpy as np
from .unmix import _edt

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None


def _lut_mask(cc, n_labels, keep_ids):
    lut = np.zeros(n_labels, dtype=bool)
    if len(keep_ids):
        lut[list(keep_ids)] = True
    return lut[cc]

def _u8_median_gt(arr_int, thr=14):
    hist = np.bincount(arr_int.ravel(), minlength=256)
    hist[:thr + 1] = 0
    total = int(hist.sum())
    if total == 0:
        return 0.0
    cdf = np.cumsum(hist)
    if total & 1:
        return float(np.searchsorted(cdf, (total + 1) // 2))
    lo = int(np.searchsorted(cdf, total // 2))
    hi = int(np.searchsorted(cdf, total // 2 + 1))
    return 0.5 * (lo + hi)

def _bgr_luma_u8(arr):
    if _TC is not None:
        return _TC.bgr_luma_u8_rs(np.ascontiguousarray(arr, dtype=np.uint8))
    return 0.114 * arr[:, :, 0].astype(np.float32) + 0.587 * arr[:, :, 1].astype(np.float32) + 0.299 * arr[:, :, 2].astype(np.float32)

def _el(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

def bgr_to_lab_f32(bgr_u8):
    """Exact float32 CIE Lab: L in [0,100], a,b in [-128,127]. Euclidean distance = true Delta-E76."""
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

def delta_e94(lab1, lab2):
    """Perceptual CIE94 colour difference (handles CIE76's 3.5x over-sensitivity at high chroma!).
    Works on (3,) vs (3,) or (N,3) vs (M,3) broadcasting."""
    dL = lab1[..., 0] - lab2[..., 0]
    da = lab1[..., 1] - lab2[..., 1]
    db = lab1[..., 2] - lab2[..., 2]
    C1 = np.hypot(lab1[..., 1], lab1[..., 2])
    C2 = np.hypot(lab2[..., 1], lab2[..., 2])
    dC = C1 - C2
    dH2 = np.maximum(0.0, da * da + db * db - dC * dC)
    Cm = np.sqrt(C1 * C2)
    sC = 1.0 + 0.045 * Cm
    sH = 1.0 + 0.015 * Cm
    return np.sqrt(dL * dL + (dC / sC) ** 2 + dH2 / (sH * sH))

def _seg_eval_rgb(c, a, b):
    """Per-pixel RGB projection of `c` onto finite segment `[a, b]`.
    Returns: (dist_to_seg, alpha_clamped, ab_len)."""
    ab = b - a
    ab2 = (ab * ab).sum(axis=2)
    ab_len = np.sqrt(ab2)
    t = np.clip(((c - a) * ab).sum(axis=2) / (ab2 + 1e-6), 0.0, 1.0)
    proj = a + t[:, :, None] * ab
    dist = np.sqrt(((c - proj) ** 2).sum(axis=2))
    return dist, t, ab_len


def _lin_aa_perp_dist(bgr_c, bgr_a, bgr_b):
    """Perpendicular distance (255-scaled) of `bgr_c` to linear-light segment `[bgr_a, bgr_b]`; returns None if off-segment."""
    a_l = (bgr_a / 255.0) ** 2.2
    b_l = (bgr_b / 255.0) ** 2.2
    c_l = (bgr_c / 255.0) ** 2.2
    ab_l = b_l - a_l
    ab2_l = float((ab_l * ab_l).sum())
    if ab2_l <= 1e-6:
        return None
    al_l = float(np.clip(((c_l - a_l) @ ab_l) / ab2_l, 0.0, 1.0))
    if 0.08 < al_l < 0.92:
        return float(np.linalg.norm(c_l - (a_l + al_l * ab_l))) * 255.0
    return None

def detect_flat_and_ridges(den, lab, mask, flat_grad=2.6, flat_span=10.0, ridge_rgb=28.0, is_ai=False):
    """Separate pure flat interiors & genuine thin 1D ridges from linear RGB anti-aliasing transitions.

    - `flat_core`: low Lab gradient and low local color span -> strictly interior pixels (zero AA transitions).
      On AI-restored 4x images (`is_ai=True`), transitions are only 1-2px wide, so a 3x3 span preserves narrow
      outer outlines cleanly without touching AA edges.
    - `is_aa_edge`: true if along ANY of the 4 axes, opposing neighbors (a, b) differ sharply (||a-b|| > 42 RGB)
      and c lies strictly on the linear RGB blend segment [a, b].
    - `ridge`: NOT an AA edge, and sticks far off `[a, b]` in RGB (`seg_dist > ridge_rgb`) at the ridge crest ->
      captures BOTH internal thin drawing lines (pumpkin ribs, leaf vein) AND thin outer outlines against white!
    """
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))

    ksz = 3 if is_ai else 5
    ks = np.ones((ksz, ksz), np.uint8)
    lmax = cv2.dilate(lab, ks)
    lmin = cv2.erode(lab, ks)
    span = np.sqrt(((lmax - lmin) ** 2).sum(axis=2))

    inner_mask = cv2.erode(mask.astype(np.uint8), _el(1 if is_ai else 2)) > 0
    flat_core = inner_mask & (grad < (3.0 if is_ai else flat_grad)) & (span < (11.0 if is_ai else flat_span))
    if not is_ai:
        flat_core = cv2.morphologyEx(flat_core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    rgb = den.astype(np.float32)
    H, W = mask.shape
    if _TC is not None:
        aa_u8, crest_u8 = _TC.detect_aa_and_ridges_rs(
            np.ascontiguousarray(den, dtype=np.uint8),
            np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(inner_mask, dtype=np.uint8),
            bool(is_ai),
            float(ridge_rgb),
        )
        is_aa = aa_u8.astype(bool)
        best_crest = crest_u8.astype(bool)
    else:
        is_aa = np.zeros((H, W), bool)
        best_crest = np.zeros((H, W), bool)

        d_list = (3, 6) if is_ai else (5, 8)
        aa_d_list = (2,) if is_ai else d_list
        for d in d_list:
            for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
                ys_lo = abs(dy); ys_hi = H - abs(dy)
                xs_lo = abs(dx); xs_hi = W - abs(dx)
                if ys_hi <= ys_lo or xs_hi <= xs_lo:
                    continue
                c = rgb[ys_lo:ys_hi, xs_lo:xs_hi]
                m1 = mask[ys_lo - dy:ys_hi - dy, xs_lo - dx:xs_hi - dx]
                m2 = mask[ys_lo + dy:ys_hi + dy, xs_lo + dx:xs_hi + dx]
                a = rgb[ys_lo - dy:ys_hi - dy, xs_lo - dx:xs_hi - dx]
                b = rgb[ys_lo + dy:ys_hi + dy, xs_lo + dx:xs_hi + dx]
                sd, al, ab_len = _seg_eval_rgb(c, a, b)

                if d in aa_d_list:
                    aa_local = (ab_len > 42.0) & (al > 0.12) & (al < 0.88) & (sd < 22.0)
                    is_aa[ys_lo:ys_hi, xs_lo:xs_hi] |= aa_local

                valid = (m1 | m2) & inner_mask[ys_lo:ys_hi, xs_lo:xs_hi]
                sd_v = np.where(valid, sd, 0.0)
                sdy, sdx = int(np.sign(dy)), int(np.sign(dx))
                sd_full = np.zeros((H, W), np.float32)
                sd_full[ys_lo:ys_hi, xs_lo:xs_hi] = sd_v
                sd_m = np.roll(np.roll(sd_full, sdy, axis=0), sdx, axis=1)
                sd_p = np.roll(np.roll(sd_full, -sdy, axis=0), -sdx, axis=1)
                sd_m2 = np.roll(np.roll(sd_full, 2 * sdy, axis=0), 2 * sdx, axis=1)
                sd_p2 = np.roll(np.roll(sd_full, -2 * sdy, axis=0), -2 * sdx, axis=1)
                loc_max = np.maximum.reduce([sd_full, sd_m, sd_p, sd_m2, sd_p2])
                crest = (sd_full > ridge_rgb) & (sd_full >= 0.85 * loc_max)
                best_crest |= crest

        if is_ai:
            for d in aa_d_list:
                for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
                    ys_lo = abs(dy); ys_hi = H - abs(dy)
                    xs_lo = abs(dx); xs_hi = W - abs(dx)
                    if ys_hi <= ys_lo or xs_hi <= xs_lo:
                        continue
                    c = rgb[ys_lo:ys_hi, xs_lo:xs_hi]
                    a = rgb[ys_lo - dy:ys_hi - dy, xs_lo - dx:xs_hi - dx]
                    b = rgb[ys_lo + dy:ys_hi + dy, xs_lo + dx:xs_hi + dx]
                    sd, al, ab_len = _seg_eval_rgb(c, a, b)
                    aa_local = (ab_len > 42.0) & (al > 0.12) & (al < 0.88) & (sd < 22.0)
                    is_aa[ys_lo:ys_hi, xs_lo:xs_hi] |= aa_local

    flat_core &= ~is_aa
    ridge = best_crest & ~is_aa & ~flat_core

    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _el(5)) > 0
    thin_fg = mask & ~(cv2.dilate(opened.astype(np.uint8), _el(2)) > 0)
    if thin_fg.any():
        d_tfg = _edt(mask)
        loc_d = cv2.dilate(d_tfg.astype(np.float32), _el(2))
        thin_crest = thin_fg & (d_tfg >= 0.75 * loc_d) & (d_tfg >= 1.5)
        ridge |= (thin_crest & ~flat_core)

    return flat_core, ridge


def _is_dark_ink_lab(lab_c, is_ai=False):
    """Identify dark outline ink clusters while preserving rich chromatic dark fills."""
    ch = float(np.hypot(lab_c[1], lab_c[2]))
    if is_ai:
        return (lab_c[0] < 5.8) or (lab_c[0] < 17.5 and ch < 9.0)
    return (lab_c[0] < 14.0) or (lab_c[0] < 22.0 and ch > 18.0) or (lab_c[0] < 19.0 and ch < 16.0)


def discover_sheet_palette(img_bgr, merge_de=5.5, max_samples=45000, is_ai=True):
    """Discover sheet-wide canonical flat-interior palette anchors `(sh_bgr, sh_lab)` across multi-sticker sheets."""
    sub = img_bgr[::4, ::4] if max(img_bgr.shape[:2]) > 2000 else img_bgr
    fg = (255 - sub.min(axis=2)) >= 20
    k3 = np.ones((3, 3), np.uint8)
    grad = (cv2.dilate(sub, k3) - cv2.erode(sub, k3)).max(axis=2)
    flat = fg & (grad <= 14)
    n_flat = int(flat.sum())
    if n_flat < 200:
        return None, None

    pts_bgr = sub[flat]
    rng = np.random.RandomState(42)
    n_s = min(n_flat, int(max_samples))
    idx = rng.choice(n_flat, n_s, replace=False) if n_flat > n_s else np.arange(n_flat)
    samp_bgr = pts_bgr[idx]
    samp_lab = bgr_to_lab_f32(samp_bgr.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float32)

    k_init = min(72, max(8, n_flat // 180))
    if _TC is not None:
        klabels, centers = _TC.kmeans_lab_rs(
            np.ascontiguousarray(samp_lab, dtype=np.float32), int(k_init), 35, 2, 0.25, 42
        )
    else:
        cv2.setRNGSeed(42)
        _, klabels, centers = cv2.kmeans(
            samp_lab, k_init, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 35, 0.25),
            2, cv2.KMEANS_PP_CENTERS,
        )
    counts = np.bincount(klabels.ravel(), minlength=k_init).astype(np.float64)
    order = np.argsort(-counts)
    C = [centers[i].astype(np.float64) for i in order if counts[i] > 0]
    W = [float(counts[i]) for i in order if counts[i] > 0]

    while len(C) > 1:
        best = None
        n_c = len(C)
        for a in range(n_c):
            ca = math.hypot(float(C[a][1]), float(C[a][2]))
            ha = math.degrees(math.atan2(float(C[a][2]), float(C[a][1])))
            da_dk = _is_dark_ink_lab(C[a], is_ai=is_ai)
            for b in range(a + 1, n_c):
                cb = math.hypot(float(C[b][1]), float(C[b][2]))
                db_dk = _is_dark_ink_lab(C[b], is_ai=is_ai)
                both_dk = da_dk and db_dk
                if (not both_dk) and min(ca, cb) >= 14.0:
                    hb = math.degrees(math.atan2(float(C[b][2]), float(C[b][1])))
                    if abs((ha - hb + 180.0) % 360.0 - 180.0) > 14.0:
                        continue
                de = float(delta_e94(C[a], C[b]))
                neutral_mis = ((ca < 9.0) != (cb < 9.0)) and (max(ca, cb) > 14.0)
                if both_dk:
                    thr = 14.0
                elif da_dk != db_dk:
                    thr = 4.5
                elif neutral_mis:
                    thr = 4.2
                else:
                    thr = merge_de
                if de < thr and (best is None or de < best[0]):
                    best = (de, a, b, both_dk)
        if best is None:
            break
        _, a, b, both_dk = best
        if both_dk:
            ca = float(np.hypot(C[a][1], C[a][2]))
            cb = float(np.hypot(C[b][1], C[b][2]))
            C[a] = C[a] if (C[a][0] + 0.35 * ca) <= (C[b][0] + 0.35 * cb) else C[b]
            W[a] += W[b]
        else:
            C[a] = (C[a] * W[a] + C[b] * W[b]) / (W[a] + W[b])
            W[a] += W[b]
        C.pop(b)
        W.pop(b)

    min_w = max(25.0, 0.0005 * len(samp_lab))
    kept = [C[i] for i in range(len(C)) if W[i] >= min_w]
    if not kept:
        kept = [C[0]]
    C_kept = np.asarray(kept, dtype=np.float32)

    assign = delta_e94(samp_lab[:, None, :], C_kept[None, :, :]).argmin(axis=1)
    sh_bgr_list = []
    for k in range(len(C_kept)):
        mk = assign == k
        if mk.any():
            sh_bgr_list.append(np.median(samp_bgr[mk].astype(np.float32), axis=0))
        else:
            bgr_fb = np.clip(cv2.cvtColor(C_kept[k:k + 1].reshape(1, 1, 3), cv2.COLOR_Lab2BGR)[0, 0] * 255.0, 0.0, 255.0)
            sh_bgr_list.append(bgr_fb.astype(np.float32))
    sh_bgr = np.asarray(sh_bgr_list, dtype=np.float32)
    sh_lab = bgr_to_lab_f32(sh_bgr.reshape(-1, 1, 3).clip(0, 255).astype(np.uint8)).reshape(-1, 3).astype(np.float32)
    return sh_bgr, sh_lab


def _cluster_flat_core(lab, src_mask, merge_de, dark_de, is_ai):
    """Stage A: fine seeded Lab k-means on flat interior seeds, followed by greedy CIE94 merging."""
    pts = lab[src_mask]
    rng = np.random.RandomState(42)
    n_samp = min(len(pts), 45000)
    samp = pts[rng.choice(len(pts), n_samp, replace=False)].astype(np.float32)

    k_init = min(28, max(2, len(pts) // 250))
    if _TC is not None:
        klabels, centers = _TC.kmeans_lab_rs(
            np.ascontiguousarray(samp, dtype=np.float32), int(k_init), 40, 3, 0.2, 42
        )
    else:
        cv2.setRNGSeed(42)
        _, klabels, centers = cv2.kmeans(
            samp, k_init, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2),
            3, cv2.KMEANS_PP_CENTERS,
        )
    counts = np.bincount(klabels.ravel(), minlength=k_init).astype(np.float64)
    order = np.argsort(-counts)
    C = [centers[i].astype(np.float64) for i in order if counts[i] > 0]
    W = [float(counts[i]) for i in order if counts[i] > 0]

    while len(C) > 1:
        best = None
        n = len(C)
        for a in range(n):
            la, aa, ba = float(C[a][0]), float(C[a][1]), float(C[a][2])
            ca = math.hypot(aa, ba)
            da_ink = _is_dark_ink_lab(C[a], is_ai=is_ai)
            for b in range(a + 1, n):
                lb, ab, bb = float(C[b][0]), float(C[b][1]), float(C[b][2])
                cb = math.hypot(ab, bb)
                db_ink = _is_dark_ink_lab(C[b], is_ai=is_ai)
                dL = la - lb
                da = aa - ab
                db = ba - bb
                dC = ca - cb
                dH2 = da * da + db * db - dC * dC
                if dH2 < 0.0:
                    dH2 = 0.0
                Cm = math.sqrt(ca * cb)
                sC = 1.0 + 0.045 * Cm
                sH = 1.0 + 0.015 * Cm
                de = math.sqrt(dL * dL + (dC / sC) ** 2 + dH2 / (sH * sH))
                is_dark = da_ink and db_ink
                neutral_mismatch = ((ca < 9.0) != (cb < 9.0)) and (max(ca, cb) > 15.0)
                if is_dark:
                    thr = dark_de
                elif is_ai and (da_ink != db_ink) and min(W[a], W[b]) >= 400.0:
                    thr = min(merge_de, 5.0)
                elif neutral_mismatch:
                    thr = 5.0
                elif min(W[a], W[b]) >= 900.0:
                    thr = min(merge_de, 5.8)
                else:
                    thr = merge_de
                if de < thr and (best is None or de < best[0]):
                    best = (de, a, b, is_dark)
        if best is None:
            break
        _, a, b, is_dark = best
        if is_dark:
            ca = float(np.hypot(C[a][1], C[a][2])); cb = float(np.hypot(C[b][1], C[b][2]))
            score_a = C[a][0] + 0.35 * ca; score_b = C[b][0] + 0.35 * cb
            C[a] = C[a] if score_a <= score_b else C[b]
            W[a] += W[b]
        elif W[b] >= 0.25 * W[a]:
            C[a] = (C[a] * W[a] + C[b] * W[b]) / (W[a] + W[b])
            W[a] += W[b]
        else:
            W[a] += W[b]
        C.pop(b); W.pop(b)
    return C, W


def _complete_residual_clusters(den, lab, flat_core, pure_seeds, C_arr, ys, xs, mask, merge_de, comp_de, comp_min, is_ai):
    """Stage B: 3-round residual coherent-blob & ridge completion while rejecting AA blends and JPEG ghosts."""
    from_flat = [flat_core.sum() >= 200] * len(C_arr)
    body_open = cv2.dilate(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _el(5)), _el(2)) > 0 if mask is not None else None
    ext_bg_near = cv2.dilate((~mask).astype(np.uint8), _el(3)) > 0 if mask is not None else None
    pts_seed_lab = np.ascontiguousarray(lab[ys, xs], dtype=np.float32) if _TC is not None else None
    has_dark_ink = any(_is_dark_ink_lab(c, is_ai=is_ai) for c in C_arr)
    for _round in range(3):
        if _TC is not None:
            dmin = _TC.min_delta_e94_rs(pts_seed_lab, np.ascontiguousarray(C_arr, dtype=np.float32))
        else:
            dmin = delta_e94(lab[ys, xs][:, None, :], C_arr[None, :, :]).min(axis=1)
        res = np.zeros(pure_seeds.shape, np.uint8)
        sel = dmin > comp_de
        if not sel.any():
            break
        res[ys[sel], xs[sel]] = 1
        n_r, lab_r, st_r, _ = cv2.connectedComponentsWithStats(res, connectivity=8)
        added = False
        idxs = sorted(range(1, n_r), key=lambda j: -st_r[j, 4])
        for j in idxs:
            area = int(st_r[j, 4])
            if area < comp_min:
                continue
            pix = lab[lab_r == j]
            iqr = np.percentile(pix, 75, axis=0) - np.percentile(pix, 25, axis=0)
            if float(iqr.max()) > 16.0:
                continue
            med_p = np.median(pix, axis=0)
            m_blob = (lab_r == j)
            flat_ratio = float((m_blob & flat_core).sum()) / max(area, 1)
            ch_p = float(np.hypot(med_p[1], med_p[2]))
            if has_dark_ink and (_is_dark_ink_lab(med_p, is_ai=is_ai) or (flat_ratio < 0.30 and med_p[0] < (22.0 if is_ai else 40.0) and ch_p < 18.0)):
                continue
            if flat_ratio < 0.45 and len(C_arr) >= 1:
                med_bgr = np.median(den[m_blob].astype(np.float32), axis=0)
                c_bgr = np.clip(cv2.cvtColor(C_arr.reshape(1, -1, 3).astype(np.float32), cv2.COLOR_Lab2BGR)[0] * 255.0, 0.0, 255.0)
                dark_ink_idxs = [ci for ci, c in enumerate(C_arr) if _is_dark_ink_lab(c, is_ai=is_ai)]
                c_ink_bgr = c_bgr[min(dark_ink_idxs, key=lambda ci: float(C_arr[ci][0]))] if dark_ink_idxs else None
                y0_b, y1_b = max(0, int(st_r[j, 1]) - 4), min(den.shape[0], int(st_r[j, 1] + st_r[j, 3]) + 4)
                x0_b, x1_b = max(0, int(st_r[j, 0]) - 4), min(den.shape[1], int(st_r[j, 0] + st_r[j, 2]) + 4)
                mb_sub = (lab_r[y0_b:y1_b, x0_b:x1_b] == j)
                ring_sub = (cv2.dilate(mb_sub.astype(np.uint8), _el(3)) > 0) & ~mb_sub & pure_seeds[y0_b:y1_b, x0_b:x1_b]
                adj_c = []
                if ring_sub.any():
                    ring_lab = lab[y0_b:y1_b, x0_b:x1_b][ring_sub]
                    d_ring = delta_e94(ring_lab[:, None, :], C_arr[None, :, :])
                    nearest = d_ring.argmin(axis=1)
                    good_n = nearest[d_ring.min(axis=1) < comp_de]
                    if len(good_n):
                        u_n, c_n = np.unique(good_n, return_counts=True)
                        adj_c = [int(u) for u, cnt in zip(u_n, c_n) if cnt >= 4]
                is_aa_blob = False
                for ii in range(len(adj_c)):
                    ia = adj_c[ii]
                    for jj in range(ii + 1, len(adj_c)):
                        ib = adj_c[jj]
                        ab = c_bgr[ib] - c_bgr[ia]
                        ab2 = float((ab * ab).sum())
                        if ab2 < 55.0 * 55.0:
                            continue
                        al = float(np.clip(((med_bgr - c_bgr[ia]) @ ab) / ab2, 0.0, 1.0))
                        if 0.10 < al < 0.90:
                            proj = c_bgr[ia] + al * ab
                            if float(np.linalg.norm(med_bgr - proj)) < 22.0:
                                is_aa_blob = True
                                break
                    if is_aa_blob:
                        break
                if (not is_aa_blob) and ext_bg_near is not None and area < 260 and flat_ratio < 0.20 and (m_blob & ext_bg_near).any():
                    white_bgr = np.array([255.0, 255.0, 255.0], dtype=np.float32)
                    for ia in adj_c:
                        ab = white_bgr - c_bgr[ia]
                        ab2 = float((ab * ab).sum())
                        if ab2 < 45.0 * 45.0:
                            continue
                        al = float(np.clip(((med_bgr - c_bgr[ia]) @ ab) / ab2, 0.0, 1.0))
                        if 0.08 < al < 0.92:
                            proj = c_bgr[ia] + al * ab
                            if float(np.linalg.norm(med_bgr - proj)) < 25.0:
                                is_aa_blob = True
                                break
                if (not is_aa_blob) and has_dark_ink and c_ink_bgr is not None and float(med_p[0]) < 56.0:
                    is_compact_enclosed = (
                        area >= 48
                        and flat_ratio >= 0.18
                        and float(iqr.max()) <= 11.5
                        and (ext_bg_near is None or not (m_blob & ext_bg_near).any())
                    )
                    perp_thr = 16.0 if is_compact_enclosed else 36.0
                    for ia in adj_c:
                        if float(C_arr[ia][0]) <= float(med_p[0]) + 8.0:
                            continue
                        ab = c_ink_bgr - c_bgr[ia]
                        ab2 = float((ab * ab).sum())
                        if ab2 < 45.0 * 45.0:
                            continue
                        al = float(np.clip(((med_bgr - c_bgr[ia]) @ ab) / ab2, 0.0, 1.0))
                        if 0.08 < al < 0.92:
                            proj = c_bgr[ia] + al * ab
                            perp_s = float(np.linalg.norm(med_bgr - proj))
                            lin_d = _lin_aa_perp_dist(med_bgr, c_bgr[ia], c_ink_bgr) if (is_ai and (not is_compact_enclosed) and perp_s >= perp_thr and flat_ratio < 0.28 and area < 200) else None
                            if perp_s < perp_thr or (lin_d is not None and lin_d < 28.0):
                                is_aa_blob = True
                                break
                if is_aa_blob:
                    continue
                if is_ai and area < 480 and flat_ratio < 0.35 and float(med_p[0]) >= 22.0 and ch_p >= 14.0 and ring_sub.any():
                    hue_b = float(np.degrees(np.arctan2(med_p[2], med_p[1])))
                    ring_med_bgr = np.median(den[y0_b:y1_b, x0_b:x1_b][ring_sub].astype(np.float32), axis=0)
                    step_bgr = float(np.linalg.norm(med_bgr - ring_med_bgr))
                    for ci_ex, c_ex in enumerate(C_arr):
                        if not from_flat[ci_ex]:
                            continue
                        ch_ex = float(np.hypot(c_ex[1], c_ex[2]))
                        dL_ex = float(c_ex[0] - med_p[0])
                        if ch_ex >= 14.0 and 4.0 < dL_ex < 20.0:
                            hue_ex = float(np.degrees(np.arctan2(c_ex[2], c_ex[1])))
                            dh_ex = abs((hue_b - hue_ex + 180.0) % 360.0 - 180.0)
                            if dh_ex <= 16.0 and (step_bgr < 22.0 or flat_ratio < 0.12):
                                is_aa_blob = True
                                break
                if is_aa_blob:
                    continue
            if body_open is not None and flat_ratio < 0.15 and med_p[0] >= 18.0:
                ext_frac = float((m_blob & ~body_open).sum()) / max(area, 1)
                if ext_frac >= 0.50:
                    hue_p = float(np.degrees(np.arctan2(med_p[2], med_p[1])))
                    ghost = False
                    for ci_ex, c_ex in enumerate(C_arr):
                        if not from_flat[ci_ex]:
                            continue
                        ch_ex = float(np.hypot(c_ex[1], c_ex[2]))
                        if ch_ex >= 18.0 and ch_ex >= ch_p * 1.02:
                            hue_ex = float(np.degrees(np.arctan2(c_ex[2], c_ex[1])))
                            dh = abs((hue_p - hue_ex + 180.0) % 360.0 - 180.0)
                            if dh <= 28.0:
                                ghost = True
                                break
                    if ghost:
                        continue
            if area < 90 and med_p[0] > 70.0:
                col = np.percentile(pix, 85, axis=0).astype(np.float32)
            elif area < 90 and med_p[0] < 35.0:
                col = np.percentile(pix, 15, axis=0).astype(np.float32)
            else:
                col = med_p.astype(np.float32)
            if float(delta_e94(C_arr, col[None, :]).min()) > merge_de * 0.9:
                C_arr = np.vstack([C_arr, col[None]])
                from_flat.append(flat_ratio >= 0.25)
                if _is_dark_ink_lab(col, is_ai=is_ai):
                    has_dark_ink = True
                added = True
        if not added:
            break
    return C_arr


def _prune_thin_aa_ribbons(lab, pure_seeds, ys, xs, seed_lbl, C_arr_kept, mask, is_ai):
    """Stage C: Phase 5B thin-ribbon collinear AA-blend pruner before unmix_edges."""
    K = len(C_arr_kept)
    if K < 3:
        return seed_lbl, K
    c_bgr_k = np.clip(
        cv2.cvtColor(C_arr_kept.reshape(1, -1, 3).astype(np.float32), cv2.COLOR_Lab2BGR)[0] * 255.0,
        0.0, 255.0,
    )
    counts_k = np.array([int((seed_lbl == k).sum()) for k in range(K)], dtype=np.int64)
    total_seeds = max(1, int(counts_k.sum()))
    p90_r = np.zeros(K, dtype=np.float32)
    ys_k, xs_k = np.where(seed_lbl >= 0)
    lbl_k = seed_lbl[ys_k, xs_k]
    H_l, W_l = seed_lbl.shape
    for k in range(K):
        mk = lbl_k == k
        if not mk.any():
            continue
        yk0, yk1 = int(ys_k[mk].min()), int(ys_k[mk].max()) + 1
        xk0, xk1 = int(xs_k[mk].min()), int(xs_k[mk].max()) + 1
        sub = np.pad((seed_lbl[yk0:yk1, xk0:xk1] == k), 1, mode="constant", constant_values=False)
        d_sub = _edt(sub)
        vals = d_sub[sub]
        if vals.size:
            p90_r[k] = float(np.percentile(vals, 90))

    is_dark_k = [bool(_is_dark_ink_lab(C_arr_kept[k], is_ai=is_ai)) for k in range(K)]
    is_anchor = [is_dark_k[k] or (p90_r[k] >= 4.2) or (counts_k[k] >= 0.15 * total_seeds) for k in range(K)]
    active = set(range(K))
    k_dil = _el(3)

    for k in sorted(range(K), key=lambda idx: counts_k[idx]):
        if len(active) <= 2 or is_anchor[k] or p90_r[k] >= 4.2 or counts_k[k] >= 0.15 * total_seeds:
            continue
        mk = lbl_k == k
        if not mk.any():
            continue
        yk0 = max(0, int(ys_k[mk].min()) - 4)
        yk1 = min(H_l, int(ys_k[mk].max()) + 5)
        xk0 = max(0, int(xs_k[mk].min()) - 4)
        xk1 = min(W_l, int(xs_k[mk].max()) + 5)
        sub_lbl = seed_lbl[yk0:yk1, xk0:xk1]
        sub_m = (sub_lbl == k)
        ring_all = (cv2.dilate(sub_m.astype(np.uint8), k_dil) > 0) & (~sub_m)
        bg_ring_frac = 0.0
        if mask is not None and ring_all.any():
            bg_ring_frac = float((~mask[yk0:yk1, xk0:xk1][ring_all]).sum()) / float(ring_all.sum())
        ring = ring_all & (sub_lbl >= 0)
        adj_ids: set[int] = set()
        if ring.any():
            u_a, c_a = np.unique(sub_lbl[ring], return_counts=True)
            tot_r = max(1, int(c_a.sum()))
            min_cnt = max(4, int(round(0.05 * tot_r)))
            adj_ids = {int(u) for u, cnt in zip(u_a, c_a) if int(u) in active and cnt >= min_cnt}

        cands = sorted(a for a in active if a != k and counts_k[a] > counts_k[k])
        has_non_dark_adj = any(not is_dark_k[a] for a in adj_ids)
        pruned = False
        for ii in range(len(cands)):
            ia = cands[ii]
            for jj in range(ii + 1, len(cands)):
                ib = cands[jj]
                both_adj = (ia in adj_ids) and (ib in adj_ids)
                ink_adj = (
                    has_non_dark_adj
                    and (bg_ring_frac < 0.20)
                    and (
                        ((ia in adj_ids) and (not is_dark_k[ia]) and is_dark_k[ib])
                        or ((ib in adj_ids) and (not is_dark_k[ib]) and is_dark_k[ia])
                    )
                )
                if not (both_adj or ink_adj):
                    continue
                ab = c_bgr_k[ib] - c_bgr_k[ia]
                ab2 = float((ab * ab).sum())
                if ab2 < 50.0 * 50.0:
                    continue
                al = float(np.clip(((c_bgr_k[k] - c_bgr_k[ia]) @ ab) / ab2, 0.0, 1.0))
                if 0.08 < al < 0.92:
                    perp = float(np.linalg.norm(c_bgr_k[k] - (c_bgr_k[ia] + al * ab)))
                    is_dark_valley = (
                        ink_adj
                        and bg_ring_frac < 0.20
                        and p90_r[k] < 3.8
                        and max(float(C_arr_kept[ia][0]), float(C_arr_kept[ib][0])) > 62.0
                    )
                    perp_thr = 36.0 if is_dark_valley else 25.0
                    lin_d = _lin_aa_perp_dist(c_bgr_k[k], c_bgr_k[ia], c_bgr_k[ib]) if (is_ai and perp >= perp_thr and is_dark_valley and p90_r[k] < 3.0) else None
                    if perp < perp_thr or (lin_d is not None and lin_d < 28.0):
                        active.discard(k)
                        pruned = True
                        break
            if pruned:
                break

    if len(active) < K:
        kept_idx = sorted(active)
        C_pruned = C_arr_kept[kept_idx]
        d_re = delta_e94(lab[ys, xs][:, None, :], C_pruned[None, :, :])
        seed_lbl = np.full(pure_seeds.shape, -1, np.int32)
        seed_lbl[ys, xs] = d_re.argmin(1)
        K = len(C_pruned)
    return seed_lbl, K


def _detect_solid_dark_fill(lab, flat_core, m_l, is_ai):
    """Detect thick chromatic dark fills so Phase 11A/12B keep them distinct from dark outlines."""
    m_flat = m_l & flat_core
    fc_cnt = int(m_flat.sum())
    m_use_chk = m_flat if fc_cnt >= 16 else m_l
    med_lab_chk = np.median(lab[m_use_chk], axis=0)
    ch_chk = float(np.hypot(med_lab_chk[1], med_lab_chk[2]))
    if is_ai and 6.0 <= float(med_lab_chk[0]) < 20.0:
        is_large_dark = (fc_cnt >= 1200 and ch_chk >= (9.0 if float(med_lab_chk[0]) < 7.5 else 7.5))
        is_compact_chroma_dark = (fc_cnt >= 450 and ch_chk >= 9.5)
        if is_large_dark or is_compact_chroma_dark:
            ys_m, xs_m = np.where(m_l)
            if ys_m.size:
                y0_m, y1_m = int(ys_m.min()), int(ys_m.max()) + 1
                x0_m, x1_m = int(xs_m.min()), int(xs_m.max()) + 1
                sub_m_l = np.pad(m_l[y0_m:y1_m, x0_m:x1_m], 1, mode="constant", constant_values=False)
                d_m_l = _edt(sub_m_l)
                p90_l = float(np.percentile(d_m_l[sub_m_l], 90))
                min_p90 = 5.5 if is_large_dark else 4.2
                return p90_l >= min_p90
    return False


def _sample_cluster_bgr(den, lab, flat_core, m_l, is_solid_dark_l, is_ai, raw_4x):
    """Sample crisp representative BGR & Lab colour for cluster mask `m_l`."""
    m_flat = m_l & flat_core
    fc_cnt = int(m_flat.sum())
    m_use = m_flat if fc_cnt >= 16 else m_l
    if int(m_use.sum()) >= 60:
        er = cv2.erode(m_use.astype(np.uint8), _el(2)) > 0
        if int(er.sum()) >= 20:
            m_use = er
    pix_bgr = den[m_use].astype(np.float32)
    pix_lab = lab[m_use]
    med_lab = np.median(pix_lab, axis=0)
    ch = float(np.hypot(med_lab[1], med_lab[2]))
    med_den_bgr = np.median(pix_bgr, axis=0)
    is_dk = _is_dark_ink_lab(med_lab, is_ai=is_ai) and (not is_solid_dark_l)

    if is_dk:
        if is_ai:
            p35_den_bgr = np.percentile(pix_bgr, 35, axis=0)
            if float(p35_den_bgr.max()) < 18.0:
                if float(med_den_bgr.max()) >= 18.0:
                    bgr_out = 0.65 * med_den_bgr + 0.35 * p35_den_bgr
                elif raw_4x is not None:
                    m_raw = cv2.erode(m_use.astype(np.uint8), _el(2)) > 0
                    pix_raw = raw_4x[m_raw if int(m_raw.sum()) >= 16 else m_use].astype(np.float32)
                    med_raw_bgr = np.median(pix_raw, axis=0)
                    if float(med_raw_bgr.mean()) < 60.0 and float(med_raw_bgr.max()) > float(med_den_bgr.max()) + 4.0:
                        bgr_out = med_raw_bgr
                    else:
                        bgr_out = p35_den_bgr
                else:
                    bgr_out = p35_den_bgr
            else:
                bgr_out = p35_den_bgr
        else:
            bgr_out = np.percentile(den[m_l].astype(np.float32), 10, axis=0)
    elif med_lab[0] > 94.0 and ch < 5.0 and float(np.percentile(np.abs(pix_bgr - 255.0).max(axis=1), 25)) < 12.0:
        bgr_out = np.array([255.0, 255.0, 255.0], np.float32)
    else:
        bgr_out = med_den_bgr
    lab_out = bgr_to_lab_f32(bgr_out.reshape(1, 1, 3).clip(0, 255).astype(np.uint8))[0, 0]
    return bgr_out, lab_out


def _dedup_palette_clusters(den, lab, flat_core, seed_lbl, pal_bgr, pal_lab, cnt_l, is_solid_dark, merge_de, dark_de, is_ai, raw_4x):
    """Stage E: final CIE94 dedup pass and dark-ink re-sampling after absorbing near-duplicate ink clusters."""
    K = len(pal_bgr)
    used = []
    absorbed_any = []
    final_remap = np.arange(K, dtype=np.int32)
    for l in range(K):
        is_dl = _is_dark_ink_lab(pal_lab[l], is_ai=is_ai) and (not is_solid_dark[l])
        matched = -1
        for ui, u in enumerate(used):
            is_du = _is_dark_ink_lab(pal_lab[u], is_ai=is_ai) and (not is_solid_dark[u])
            de = float(delta_e94(pal_lab[l], pal_lab[u]))
            if is_dl and is_du:
                dedup_thr = dark_de * 0.85
            elif (is_solid_dark[l] and is_du) or (is_solid_dark[u] and is_dl):
                dedup_thr = 3.5
                if is_ai and is_dl and is_solid_dark[u] and float(pal_lab[u, 0]) < 12.0 and int(cnt_l[u]) >= 4 * int(cnt_l[l]) and float(np.linalg.norm(pal_bgr[l] - pal_bgr[u])) < 28.0:
                    ys_r, xs_r = np.where(seed_lbl == l)
                    if ys_r.size:
                        y0_r, y1_r = int(ys_r.min()), int(ys_r.max()) + 1
                        x0_r, x1_r = int(xs_r.min()), int(xs_r.max()) + 1
                        sub_r = np.pad(seed_lbl[y0_r:y1_r, x0_r:x1_r] == l, 1, mode="constant", constant_values=False)
                        d_r = _edt(sub_r)
                        vals_r = d_r[sub_r]
                        if vals_r.size and float(np.percentile(vals_r, 90)) <= 2.2:
                            dedup_thr = 10.5
            elif int(cnt_l[l]) >= 900 and int(cnt_l[u]) >= 900:
                dedup_thr = min(merge_de * 0.75, 4.9)
            else:
                dedup_thr = merge_de * 0.75
            if de < dedup_thr:
                matched = ui
                break
        if matched >= 0:
            final_remap[l] = matched
            absorbed_any[matched] = True
        else:
            final_remap[l] = len(used)
            used.append(l)
            absorbed_any.append(False)

    if len(used) < K:
        seed_lbl = np.where(seed_lbl >= 0, final_remap[np.clip(seed_lbl, 0, None)], -1)
        pal_bgr = pal_bgr[used]
        for ui, u in enumerate(used):
            if absorbed_any[ui] and _is_dark_ink_lab(pal_lab[u], is_ai=is_ai) and (not is_solid_dark[u]):
                pal_bgr[ui], _ = _sample_cluster_bgr(den, lab, flat_core, seed_lbl == ui, False, is_ai, raw_4x)
    return seed_lbl, pal_bgr


def _reclaim_nonwhite_seeds(den, seed_lbl, pal_bgr):
    """Stage F: pull distinctly non-white interior seeds off near-white palette clusters."""
    if len(pal_bgr) < 2:
        return seed_lbl
    diff_den = np.abs(den.astype(np.int32) - 255).max(axis=2)
    for w in range(len(pal_bgr)):
        if float(pal_bgr[w].min()) >= 252.0:
            m_w = (seed_lbl == w) & (diff_den >= 15)
            if m_w.any():
                px_w = den[m_w].astype(np.float32)
                d2 = ((px_w[:, None, :] - pal_bgr[None, :, :]) ** 2).sum(axis=2)
                d2[:, w] = 1e12
                d2_w = ((px_w - pal_bgr[w]) ** 2).sum(axis=1)
                best_other = d2.argmin(axis=1)
                d2_o = d2[np.arange(len(px_w)), best_other]
                re_mask = d2_o <= 1.5625 * d2_w
                if re_mask.any():
                    ys_w, xs_w = np.where(m_w)
                    seed_lbl[ys_w[re_mask], xs_w[re_mask]] = best_other[re_mask]
    return seed_lbl


def _reproject_seeds_to_palette(den, lab, seed_lbl, pal_bgr, is_ai=False):
    """Protect dark-outline ink borders from being stolen by adjacent dark-brown fills
    after anti-crush & medoid refinement lifts the dark-ink palette entry."""
    if len(pal_bgr) < 2:
        return seed_lbl
    pal_f = pal_bgr.astype(np.float32)
    pal_Y = 0.114 * pal_f[:, 0] + 0.587 * pal_f[:, 1] + 0.299 * pal_f[:, 2]
    ink_k = int(np.argmin(pal_Y))
    if pal_Y[ink_k] >= 26.0:
        return seed_lbl

    ys, xs = np.where(seed_lbl >= 0)
    if len(ys) == 0:
        return seed_lbl

    cur = seed_lbl[ys, xs]
    px_f = den[ys, xs].astype(np.float32)
    Y_px = 0.114 * px_f[:, 0] + 0.587 * px_f[:, 1] + 0.299 * px_f[:, 2]
    d2_ink = ((px_f - pal_f[ink_k]) ** 2).sum(axis=1)
    d2_cur = ((px_f - pal_f[cur]) ** 2).sum(axis=1)
    upd = (
        (cur != ink_k)
        & (pal_Y[cur] > pal_Y[ink_k] + 18.0)
        & (Y_px < pal_Y[ink_k] + 15.0)
        & (d2_ink < 0.65 * d2_cur)
    )
    if not upd.any():
        return seed_lbl

    cand = np.where(upd, ink_k, cur)
    orig_counts = np.bincount(cur, minlength=len(pal_bgr))
    new_counts = np.bincount(cand, minlength=len(pal_bgr))
    for c in range(len(pal_bgr)):
        if orig_counts[c] >= 12 and new_counts[c] < 12:
            cand[(cur == c) & (cand != c)] = c

    out = seed_lbl.copy()
    out[ys, xs] = cand
    return out


def _snap_to_sheet_palette(seed_lbl, pal_bgr, sheet_palette):
    """Stage G: Phase 11C/12A canonical sheet-palette snapping for eligible local clusters."""
    if sheet_palette is None or sheet_palette[0] is None or len(sheet_palette[0]) == 0 or len(pal_bgr) < 1:
        return pal_bgr
    sh_bgr, sh_lab = sheet_palette
    loc_lab = bgr_to_lab_f32(pal_bgr.reshape(-1, 1, 3).clip(0, 255).astype(np.uint8)).reshape(-1, 3)
    loc_cnt = [int((seed_lbl == l).sum()) for l in range(len(pal_bgr))]
    D = delta_e94(loc_lab[:, None, :], sh_lab[None, :, :])
    claimed_sh = set()
    for l in sorted(range(len(pal_bgr)), key=lambda idx: loc_cnt[idx]):
        if loc_cnt[l] >= 4800 or float(pal_bgr[l].min()) >= 250.0 or float(loc_lab[l, 0]) < 24.0:
            continue
        j = int(np.argmin(D[l]))
        d94 = float(D[l, j])
        if j in claimed_sh or any(float(D[l2, j]) <= d94 + 1e-6 for l2 in range(len(pal_bgr)) if l2 != l):
            continue
        if any(float(delta_e94(sh_lab[j], loc_lab[l2])) < 4.5 for l2 in range(len(pal_bgr)) if l2 != l):
            continue
        ch_l = float(np.hypot(loc_lab[l, 1], loc_lab[l, 2]))
        ch_j = float(np.hypot(sh_lab[j, 1], sh_lab[j, 2]))
        if ((ch_l < 9.0) != (ch_j < 9.0)) and (max(ch_l, ch_j) > 13.0):
            continue
        if min(ch_l, ch_j) >= 12.0:
            hl = float(np.degrees(np.arctan2(loc_lab[l, 2], loc_lab[l, 1])))
            hj = float(np.degrees(np.arctan2(sh_lab[j, 2], sh_lab[j, 1])))
            in_red_orange = (-20.0 <= hl <= 65.0) and (-20.0 <= hj <= 65.0) and (min(ch_l, ch_j) >= 20.0)
            dh_lim = 8.5 if in_red_orange else 12.0
            if abs((hl - hj + 180.0) % 360.0 - 180.0) > dh_lim:
                continue
        if loc_cnt[l] < 2000:
            dL_lim, d94_lim, drgb_lim = 7.0, 6.8, 38.0
        else:
            dL_lim, d94_lim, drgb_lim = 6.0, 4.5, 24.0
        if abs(float(loc_lab[l, 0] - sh_lab[j, 0])) > dL_lim:
            continue
        d_rgb = float(np.linalg.norm(pal_bgr[l] - sh_bgr[j]))
        if d94 < d94_lim and d_rgb < drgb_lim:
            pal_bgr[l] = sh_bgr[j]
            loc_lab[l] = sh_lab[j]
            claimed_sh.add(j)
    return pal_bgr


def build_adaptive_palette(den, lab, flat_core, ridge, merge_de=8.5, dark_de=15.0, comp_de=10.5, comp_min=20, is_ai=False, mask=None, raw_4x=None, sheet_palette=None):
    """Discover the icon's true adaptive palette strictly from pure interior & ridge pixels (no forced k=16)."""
    pure_seeds = flat_core | ridge
    if pure_seeds.sum() < 100:
        pure_seeds = np.ones(flat_core.shape, bool)

    src_mask = flat_core if flat_core.sum() >= 200 else pure_seeds
    C, _ = _cluster_flat_core(lab, src_mask, merge_de, dark_de, is_ai)
    ys, xs = np.where(pure_seeds)
    C_arr = _complete_residual_clusters(
        den, lab, flat_core, pure_seeds, np.array(C, np.float32), ys, xs, mask, merge_de, comp_de, comp_min, is_ai
    )

    d_all = delta_e94(lab[ys, xs][:, None, :], C_arr[None, :, :])
    seed_lbl = np.full(pure_seeds.shape, -1, np.int32)
    seed_lbl[ys, xs] = d_all.argmin(1)

    K = len(C_arr)
    keep = [l for l in range(K) if int((seed_lbl == l).sum()) >= 12]
    if not keep:
        keep = [0]
    remap = np.full(K, -1, np.int32)
    for new_i, old_i in enumerate(keep):
        remap[old_i] = new_i
    seed_lbl = np.where(seed_lbl >= 0, remap[np.clip(seed_lbl, 0, None)], -1)
    seed_lbl, K = _prune_thin_aa_ribbons(lab, pure_seeds, ys, xs, seed_lbl, C_arr[keep].copy(), mask, is_ai)

    pal_bgr = np.zeros((K, 3), np.float32)
    pal_lab = np.zeros((K, 3), np.float32)
    cnt_l = np.zeros(K, dtype=np.int32)
    is_solid_dark = [False] * K
    for l in range(K):
        m_l = seed_lbl == l
        cnt_l[l] = int(m_l.sum())
        is_solid_dark[l] = _detect_solid_dark_fill(lab, flat_core, m_l, is_ai)
        pal_bgr[l], pal_lab[l] = _sample_cluster_bgr(den, lab, flat_core, m_l, is_solid_dark[l], is_ai, raw_4x)

    seed_lbl, pal_bgr = _dedup_palette_clusters(
        den, lab, flat_core, seed_lbl, pal_bgr, pal_lab, cnt_l, is_solid_dark, merge_de, dark_de, is_ai, raw_4x
    )
    seed_lbl = _reclaim_nonwhite_seeds(den, seed_lbl, pal_bgr)
    seed_lbl = _reproject_seeds_to_palette(den, lab, seed_lbl, pal_bgr, is_ai=is_ai)
    pal_bgr = _snap_to_sheet_palette(seed_lbl, pal_bgr, sheet_palette)
    return seed_lbl, np.clip(np.round(pal_bgr), 0, 255).astype(np.uint8)
