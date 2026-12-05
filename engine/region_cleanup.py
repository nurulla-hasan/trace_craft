"""Label-map region cleanup, halo absorption, sharpness MDL merging, and self-critic repair."""
import numpy as np
import cv2
from collections import defaultdict
from scipy import ndimage as ndi

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None


def _edt(mask, return_indices=False):
    if _TC is not None:
        m_u8 = np.ascontiguousarray(mask != 0, dtype=np.uint8)
        if return_indices:
            d, iy, ix = _TC.edt_2d_with_indices(m_u8)
            return d, (iy, ix)
        return _TC.edt_2d(m_u8)
    from scipy.ndimage import distance_transform_edt as _scipy_edt
    return _scipy_edt(mask, return_indices=return_indices)

def clean_labels(L, min_area=14):
    """Tiny connected components (single pixels, specks) are absorbed without tearing thin foreground filaments.
    Foreground patches `< min_area` only merge into valid foreground neighbours (never `-1` background)."""
    if _TC is not None:
        return _TC.clean_labels_rs(np.ascontiguousarray(L, dtype=np.int32), int(min_area))
    L = L.copy()
    fg = L >= 0
    if not fg.any():
        return L
    n_fg, cc_fg, st_fg, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    lut_fg = st_fg[:, 4] < min_area
    lut_fg[0] = False
    L[lut_fg[cc_fg]] = -1

    small_fg = np.zeros(L.shape, bool)
    small_bg = np.zeros(L.shape, bool)
    for l in np.unique(L):
        n, cc, st, _ = cv2.connectedComponentsWithStats((L == l).astype(np.uint8), connectivity=4)
        lut = st[:, 4] < min_area
        lut[0] = False
        if l < 0:
            small_bg |= lut[cc]
        else:
            small_fg |= lut[cc]

    if small_bg.any() and not small_bg.all():
        valid_bg = (L >= 0) & ~small_fg
        if not valid_bg.any():
            valid_bg = ~small_bg
        _, (iy, ix) = _edt(~valid_bg, return_indices=True)
        L = np.where(small_bg, L[iy, ix], L)

    valid_fg = (L >= 0) & ~small_fg
    if small_fg.any() and valid_fg.any():
        _, (iy, ix) = _edt(~valid_fg, return_indices=True)
        L = np.where(small_fg, L[iy, ix], L)
    return L

def relabel_components(L):
    """One id per connected region (4-connectivity); parent[id] = original palette label."""
    out = np.full(L.shape, -1, np.int32); parent = {}; nid = 0
    for l in np.unique(L):
        if l < 0:
            continue
        n, cc = cv2.connectedComponents((L == l).astype(np.uint8), connectivity=4)
        if n <= 1:
            continue
        m = cc > 0
        out[m] = cc[m] + (nid - 1)
        li = int(l)
        for i in range(n - 1):
            parent[nid + i] = li
        nid += (n - 1)
    return out, parent

def region_colors(Lc, parent, den, pal_bgr, r=3, snap_tol=0.0, thin_mean=False):
    """Colour of each region = median of its DEEP interior pixels (so shading differences between regions of the same
    palette label survive); thin regions with no interior keep their palette colour."""
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    el_deep = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (r + 1) + 1, 2 * (r + 1) + 1))
    cols = {}
    objs = ndi.find_objects(Lc + 1)
    for cid, l in parent.items():
        sl = objs[cid] if cid < len(objs) else None
        bgr = np.asarray(pal_bgr[l], float)
        y_pal = 0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2]
        if sl is not None and y_pal >= 52.0:
            sl = (slice(max(0, sl[0].start - 1), sl[0].stop + 1), slice(max(0, sl[1].start - 1), sl[1].stop + 1))
            m = (Lc[sl] == cid).astype(np.uint8)
            deep2 = cv2.erode(m, el_deep) > 0
            deep = deep2 if deep2.sum() >= 24 else (cv2.erode(m, el) > 0)
            if deep.sum() >= 12:
                pix = den[sl][deep].reshape(-1, 3)
                med = np.median(pix, axis=0)
                y_med = 0.114 * med[0] + 0.587 * med[1] + 0.299 * med[2]
                if y_med < 60:
                    med = np.percentile(pix, 25, axis=0)
                keep_pal = False
                if deep2.sum() < 64:
                    ch_pal = float(bgr.max() - bgr.min())
                    ch_med = float(med.max() - med.min())
                    if (ch_pal >= 35.0 and ch_med < 0.82 * ch_pal) or (y_med < 60.0 and y_pal >= 75.0):
                        keep_pal = True
                d_rgb = float(np.linalg.norm(med - bgr))
                if (not keep_pal) and y_pal >= 125.0 and snap_tol >= 12.0 and snap_tol <= d_rgb < snap_tol * 1.32:
                    pair_u8 = np.clip(np.round(np.array([bgr, med])), 0, 255).astype(np.uint8).reshape(2, 1, 3)
                    lab_p = cv2.cvtColor(pair_u8, cv2.COLOR_BGR2LAB).reshape(2, 3).astype(np.float32)
                    lab_p[:, 0] *= (100.0 / 255.0)
                    lab_p[:, 1:] -= 128.0
                    dL = abs(float(lab_p[1, 0] - lab_p[0, 0]))
                    dE = float(np.linalg.norm(lab_p[1] - lab_p[0]))
                    ch_pal = float(np.hypot(lab_p[0, 1], lab_p[0, 2]))
                    ch_med = float(np.hypot(lab_p[1, 1], lab_p[1, 2]))
                    dh_ok = True
                    if min(ch_pal, ch_med) >= 12.0:
                        h_pal = float(np.degrees(np.arctan2(lab_p[0, 2], lab_p[0, 1])))
                        h_med = float(np.degrees(np.arctan2(lab_p[1, 2], lab_p[1, 1])))
                        dh_ok = abs((h_med - h_pal + 180.0) % 360.0 - 180.0) < 3.5
                    if dL < 4.5 and dE < 5.0 and dh_ok:
                        keep_pal = True
                if not keep_pal and d_rgb >= snap_tol:       # keep real shading, drop JPEG-noise level deviations
                    bgr = med
            elif thin_mean and m.sum() >= 3:
                bgr = den[sl][m > 0].reshape(-1, 3).mean(0)
        cols[cid] = bgr[::-1]
    return cols

def _min_hull_dist_rgb(c_rgb, nbr_rgbs):
    """Exact minimum sRGB distance from `c_rgb` to all 2-way segments and 3-way triangles
    formed by `nbr_rgbs` evaluated in both sRGB and linear light (gamma 2.2).
    Returns `(min_dist_srgb, max_barycentric_weight_at_best)`."""
    if len(nbr_rgbs) < 2:
        return 999.0, 1.0
    c = np.asarray(c_rgb, dtype=np.float64)
    C = [np.asarray(x, dtype=np.float64) for x in nbr_rgbs[:6]]
    k = len(C)
    best_d = 1e9
    best_mw = 1.0

    def _to_lin(v):
        return (np.clip(v, 0.0, 255.0) / 255.0) ** 2.2

    def _to_srgb(v):
        return (np.clip(v, 0.0, 1.0) ** (1.0 / 2.2)) * 255.0

    for use_lin in (False, True):
        pt = _to_lin(c) if use_lin else c
        cs = [_to_lin(x) if use_lin else x for x in C]
        for i in range(k):
            ai = cs[i]
            for j in range(i + 1, k):
                aj = cs[j]
                v = aj - ai
                vv = float(v @ v)
                t = float(np.clip(((pt - ai) @ v) / vv, 0.0, 1.0)) if vv > 1e-12 else 0.0
                q = ai + t * v
                qs = _to_srgb(q) if use_lin else q
                d = float(np.linalg.norm(c - qs))
                if d < best_d:
                    best_d = d
                    best_mw = max(t, 1.0 - t)
                for m in range(j + 1, k):
                    am = cs[m]
                    e1 = aj - ai
                    e2 = am - ai
                    m00 = float(e1 @ e1)
                    m01 = float(e1 @ e2)
                    m11 = float(e2 @ e2)
                    det = m00 * m11 - m01 * m01
                    if abs(det) <= 1e-12:
                        continue
                    dp = pt - ai
                    r0 = float(dp @ e1)
                    r1 = float(dp @ e2)
                    u = (r0 * m11 - r1 * m01) / det
                    w_ = (m00 * r1 - m01 * r0) / det
                    w0 = 1.0 - u - w_
                    if u >= 0.0 and w_ >= 0.0 and w0 >= 0.0:
                        q = w0 * ai + u * aj + w_ * am
                        qs = _to_srgb(q) if use_lin else q
                        d = float(np.linalg.norm(c - qs))
                        if d < best_d:
                            best_d = d
                            best_mw = max(w0, u, w_)
    return best_d, best_mw


def absorb_halos(L, cols, den, S=4, halo_thick=2.4, halo_dc=42.0, blend_thick=1.2, blend_tol=24.0, topology_safe=True):
    """Topology-safe cleanup for residual thin AA slivers, exterior-rim AI sharpening crusts, and double-ring dark eyes.
    When `topology_safe=True` (default for segment.py v2):
    - NEVER merges an internal thin region flanked by only ONE fill colour (protects pumpkin ribs, leaf veins, shadows!).
    - (1) Splits genuine residual AA slivers (< blend_thick 1x-px) sitting strictly between TWO DIFFERENT neighbours (a != c).
    - (1e) Dissolves multi-neighbor thin AA-junction pinwheel webs into their flanking fills via sRGB/linear-light hull check.
    - (2) Absorbs ultra-thin (< 0.90 1x-px) disconnected exterior-rim crusts touching transparent bg (-1) with only ONE
          foreground neighbour of similar hue (removes anime-upscaler dark-green fringes on un-outlined vines/tails).
    - (3) Unifies thin dark-black rings (< 1.2 1x-px, area < 40 1x-px) wrapping a small dark-brown eye island into one solid eye."""
    if len(cols) < 2:
        return L, cols
    L = L.copy()
    cols = dict(cols)
    only_1e = False
    for _pass in range(3):
        ids = [i for i in cols if i >= 0]
        if len(ids) < 2:
            break
        N = max(ids) + 1
        area4 = np.bincount(L[L >= 0].ravel(), minlength=N).astype(float)
        perim4 = np.zeros(N, float)
        bg_border4 = np.zeros(N, float)
        adj = defaultdict(lambda: defaultdict(int))
        for a, b in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
            m = a != b
            if m.any():
                aa, bb = a[m], b[m]
                ma = aa >= 0; mb = bb >= 0
                if ma.any():
                    u, c = np.unique(aa[ma], return_counts=True)
                    perim4[u] += c
                if mb.any():
                    u, c = np.unique(bb[mb], return_counts=True)
                    perim4[u] += c
                # Track shared border with transparent exterior background (-1)
                m_abg = ma & ~mb
                if m_abg.any():
                    u, c = np.unique(aa[m_abg], return_counts=True)
                    bg_border4[u] += c
                m_bbg = mb & ~ma
                if m_bbg.any():
                    u, c = np.unique(bb[m_bbg], return_counts=True)
                    bg_border4[u] += c
                mab = ma & mb
                if mab.any():
                    codes, cnt = np.unique(aa[mab].astype(np.int64) * N + bb[mab], return_counts=True)
                    for cd, c in zip(codes.tolist(), cnt.tolist()):
                        x, y = cd // N, cd % N
                        adj[x][y] += c; adj[y][x] += c
        thick1 = (area4 / np.maximum(perim4, 1.0)) / S
        area1 = area4 / (S * S)
        col = {i: np.asarray(cols[i], float) for i in ids if area4[i] > 0}
        # Precompute HSV hue/sat and luminance for hue-aware exterior rim check
        rgb_u8 = np.array([col[i] for i in col], np.uint8) if col else np.zeros((0, 3), np.uint8)
        col_keys = list(col.keys())
        hsv_map = {}
        lab_map = {}
        lum_map = {}
        if len(col_keys):
            hsv_arr = cv2.cvtColor(rgb_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
            lab_arr = cv2.cvtColor((rgb_u8.astype(np.float32) / 255.0).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3).astype(float)
            for idx_k, k_id in enumerate(col_keys):
                hsv_map[k_id] = hsv_arr[idx_k]
                lab_map[k_id] = lab_arr[idx_k]
                c_rgb = col[k_id]
                lum_map[k_id] = 0.299 * c_rgb[0] + 0.587 * c_rgb[1] + 0.114 * c_rgb[2]

        changed = False
        changed_1e = False
        for b in sorted(col, key=lambda i: (thick1[i], area4[i])):
            if area4[b] <= 0 or b not in adj or not adj[b]:
                continue
            nbrs = sorted(adj[b].items(), key=lambda kv: -kv[1])
            fg_border = float(sum(cnt for _, cnt in nbrs))

            # (1) Residual AA blend sliver strictly between TWO DIFFERENT neighbours (a != c):
            # A genuine 2-sided AA ribbon has BOTH neighbours covering a full flank (>=22% of fg_border each,
            # >=74% combined) and thin cross-section (< 0.85, or small corner wedge < 1.15 & area1 < 18).
            if (not only_1e) and ((thick1[b] < min(blend_thick, 0.85)) or (thick1[b] < 1.15 and area1[b] < 18.0)) and len(nbrs) >= 2 and fg_border > 0:
                best = None
                top_n = [n for n, cnt in nbrs[:4] if n in col and area4[n] > area4[b] * 0.7]
                for i1 in range(len(top_n)):
                    for i2 in range(i1 + 1, len(top_n)):
                        a, c = top_n[i1], top_n[i2]
                        if float(np.linalg.norm(col[a] - col[c])) < 45.0:
                            continue
                        cov_a = sum(
                            cnt for n, cnt in nbrs
                            if n in col and (n == a or float(np.linalg.norm(col[n] - col[a])) < 34.0)
                        )
                        cov_c = sum(
                            cnt for n, cnt in nbrs
                            if n in col and n != a and (
                                n == c or (
                                    float(np.linalg.norm(col[n] - col[c])) < 34.0
                                    and float(np.linalg.norm(col[n] - col[a])) >= 34.0
                                )
                            )
                        )
                        if cov_a < 0.22 * fg_border or cov_c < 0.22 * fg_border:
                            continue
                        if cov_a + cov_c < 0.74 * fg_border:
                            continue
                        va = col[a] - col[c]; vv = float((va * va).sum()) + 1e-6
                        al = float(np.clip(((col[b] - col[c]) @ va) / vv, 0.0, 1.0))
                        dist = float(np.linalg.norm(col[b] - (col[c] + al * va)))
                        max_d = 32.0 if (area1[b] < 10.0 and min(lum_map[a], lum_map[c]) < 28.0 and max(lum_map[a], lum_map[c]) > 175.0) else max(blend_tol, 26.0)
                        if 0.12 < al < 0.88 and dist < max_d and (best is None or dist < best[0]):
                            best = (dist, a, c)
                if best is not None:
                    _, a, c = best
                    m = L == b
                    pix_rgb = den[m][:, ::-1].astype(float)
                    da = ((pix_rgb - col[a]) ** 2).sum(1)
                    dc_ = ((pix_rgb - col[c]) ** 2).sum(1)
                    L[m] = np.where(da <= dc_, a, c)
                    area4[b] = 0; changed = True
                    continue

            # (1b) Chroma-bled dark-ink edge smudge (JPEG 4:2:0 / AI warm-hue darkening at concave V-corners):
            # A tiny thin dark sliver (area < 14 1x-px, thick < 1.05, lum < 65) wedged between jet-black (lum < 25)
            # and a brighter same-hue fill (lum > lum_b + 30, hue diff < 32 deg) -> split cleanly between fill & black.
            if (not only_1e) and thick1[b] < 1.05 and area1[b] < 14.0 and lum_map[b] < 65.0 and len(nbrs) >= 2:
                blk_n = [n for n, cnt in nbrs if n in col and lum_map[n] < 25.0 and cnt >= 0.20 * perim4[b]]
                if blk_n:
                    a_blk = blk_n[0]
                    hb, sb, _ = hsv_map[b]
                    best_f = None
                    for n, cnt in nbrs:
                        if n == a_blk or n not in col or cnt < 0.25 * perim4[b]:
                            continue
                        if lum_map[n] > lum_map[b] + 30.0:
                            hn, sn, _ = hsv_map[n]
                            dh = min(abs(hb - hn), 180.0 - abs(hb - hn)) * 2.0
                            if sb > 30.0 and sn > 30.0 and dh < 32.0:
                                if best_f is None or cnt > best_f[0]:
                                    best_f = (cnt, n)
                    if best_f is not None:
                        c_fill = best_f[1]
                        m = L == b
                        pix_rgb = den[m][:, ::-1].astype(float)
                        da = ((pix_rgb - col[a_blk]) ** 2).sum(1)
                        dc_ = ((pix_rgb - col[c_fill]) ** 2).sum(1)
                        L[m] = np.where(da <= dc_, a_blk, c_fill)
                        area4[b] = 0; changed = True
                        continue

            # (1c) Misassigned-color AA / faded dark-rib fragment rescue:
            # Small thin region whose region colour `col[b]` strongly disagrees (>42 RGB) with its actual `den` pixels,
            # while actual `den` sits cleanly between two flanking neighbours (a, c) -> dissolve and reconnect dark ribs.
            if (not only_1e) and thick1[b] < 1.35 and area1[b] < 16.0 and len(nbrs) >= 2 and fg_border > 0:
                m_b = (L == b)
                pix_rgb = den[m_b][:, ::-1].astype(float)
                den_mean = pix_rgb.mean(axis=0)
                if float(np.linalg.norm(col[b] - den_mean)) > 42.0:
                    best_1c = None
                    top_n = [n for n, _ in nbrs[:4] if n in col and area4[n] > area4[b] * 0.7]
                    for i1 in range(len(top_n)):
                        for i2 in range(i1 + 1, len(top_n)):
                            a, c = top_n[i1], top_n[i2]
                            if float(np.linalg.norm(col[a] - col[c])) < 50.0:
                                continue
                            cov_a = sum(
                                cnt for n, cnt in nbrs
                                if n in col and (n == a or float(np.linalg.norm(col[n] - col[a])) < 34.0)
                            )
                            cov_c = sum(
                                cnt for n, cnt in nbrs
                                if n in col and n != a and (
                                    n == c or (
                                        float(np.linalg.norm(col[n] - col[c])) < 34.0
                                        and float(np.linalg.norm(col[n] - col[a])) >= 34.0
                                    )
                                )
                            )
                            if cov_a < 0.18 * fg_border or cov_c < 0.18 * fg_border:
                                continue
                            if cov_a + cov_c < 0.65 * fg_border:
                                continue
                            va = col[a] - col[c]; vv = float((va * va).sum()) + 1e-6
                            al = float(np.clip(((den_mean - col[c]) @ va) / vv, 0.0, 1.0))
                            dist_den = float(np.linalg.norm(den_mean - (col[c] + al * va)))
                            if 0.08 < al < 0.92 and dist_den < 40.0 and (best_1c is None or dist_den < best_1c[0]):
                                best_1c = (dist_den, a, c)
                    if best_1c is not None:
                        _, a, c = best_1c
                        va = col[a] - col[c]; vv = float((va * va).sum()) + 1e-6
                        al_px = np.clip(((pix_rgb - col[c]) @ va) / vv, 0.0, 1.0)
                        if min(lum_map[a], lum_map[c]) < 28.0 and max(lum_map[a], lum_map[c]) > 175.0:
                            thr = 0.42 if lum_map[a] < 28.0 else 0.58
                        else:
                            thr = 0.50
                        L[m_b] = np.where(al_px >= thr, a, c)
                        area4[b] = 0; changed = True
                        continue

            # (1d) Misassigned tiny isolated AA dot or anomalous high-chroma leak inside interior fills:
            if (not only_1e) and area1[b] < 9.0 and bg_border4[b] == 0 and len(nbrs) >= 1 and fg_border > 0:
                a_dom, cnt_dom = nbrs[0]
                m_b = (L == b)
                den_mean = den[m_b][:, ::-1].astype(float).mean(axis=0)
                lum_den = 0.299 * den_mean[0] + 0.587 * den_mean[1] + 0.114 * den_mean[2]
                is_dark_pupil = (lum_map[b] < 32.0) and (lum_den < 95.0)
                absorbed_1d = False
                if (area1[b] < 6.5 and thick1[b] < 1.35 and a_dom in col
                        and cnt_dom >= 0.80 * fg_border and area4[a_dom] > area4[b] * 2.0):
                    is_bright_hl = (lum_map[b] >= 165.0) and (lum_den > lum_map[a_dom] + 45.0)
                    if (not is_dark_pupil) and (not is_bright_hl) and float(np.linalg.norm(col[b] - den_mean)) > 46.0:
                        if float(np.linalg.norm(den_mean - col[a_dom])) < float(np.linalg.norm(col[b] - col[a_dom])):
                            L[m_b] = a_dom
                            area4[a_dom] += area4[b]; area4[b] = 0; changed = True
                            absorbed_1d = True
                if (not absorbed_1d) and (not is_dark_pupil):
                    pal_ch_b = float(np.hypot(lab_map[b][1], lab_map[b][2]))
                    if pal_ch_b >= 35.0 and float(np.linalg.norm(col[b] - den_mean)) > 38.0:
                        den_lab = cv2.cvtColor(
                            (np.clip(den_mean, 0.0, 255.0).reshape(1, 1, 3) / 255.0).astype(np.float32),
                            cv2.COLOR_RGB2Lab,
                        )[0, 0]
                        den_ch = float(np.hypot(float(den_lab[1]), float(den_lab[2])))
                        if den_ch < 16.0:
                            cands_1d = [n for n, _ in nbrs if n in col and area4[n] > area4[b] * 2.0]
                            if cands_1d:
                                a_best = min(cands_1d, key=lambda n: float(np.linalg.norm(den_mean - col[n])))
                                if float(np.linalg.norm(den_mean - col[a_best])) < float(np.linalg.norm(col[b] - den_mean)):
                                    L[m_b] = a_best
                                    area4[a_best] += area4[b]; area4[b] = 0; changed = True
                                    absorbed_1d = True
                if absorbed_1d:
                    continue

            # (1e) Multi-neighbor thin AA-junction web dissolution (e.g. swirl/pinwheel center hubs):
            # A strictly internal, sub-1px-thick blob caught between >= 3 contrasting bright fill colors
            # whose `den` pixels lack a solid flat core and lie inside the linear-light convex hull
            # of those flanking fills splits cleanly along spatially nearest matching neighbour boundaries.
            if (bg_border4[b] == 0 and lum_map[b] >= 45.0 and thick1[b] < 0.65
                    and area1[b] < 60.0 and fg_border > 0 and len(nbrs) >= 3):
                big_fill_nbrs = [
                    (n, cnt) for n, cnt in nbrs
                    if n in col and area4[n] > area4[b] * 1.5 and lum_map[n] >= 45.0
                ]
                len_ok_1e = (
                    (thick1[b] < 0.65 and area1[b] < 60.0)
                    if len(big_fill_nbrs) >= 4
                    else (thick1[b] < 0.50 and area1[b] < 36.0)
                )
                if len_ok_1e and len(big_fill_nbrs) >= 3 and sum(cnt for _, cnt in big_fill_nbrs) >= 0.68 * fg_border:
                    col_clusters: list[tuple[np.ndarray, list[int]]] = []
                    for n_id, _ in big_fill_nbrs:
                        cn = col[n_id]
                        placed = False
                        for rep_c, mems in col_clusters:
                            if float(np.linalg.norm(cn - rep_c)) < 38.0:
                                mems.append(n_id)
                                placed = True
                                break
                        if not placed:
                            col_clusters.append((cn, [n_id]))
                    top_clusters = col_clusters[:6]
                    distinct_cols = [rep_c for rep_c, _ in top_clusters]
                    if len(distinct_cols) >= 3:
                        max_pair = 0.0
                        for i1 in range(len(distinct_cols)):
                            for i2 in range(i1 + 1, len(distinct_cols)):
                                dp_c = float(np.linalg.norm(distinct_cols[i1] - distinct_cols[i2]))
                                if dp_c > max_pair:
                                    max_pair = dp_c
                        if max_pair >= 65.0:
                            m_b = (L == b)
                            pix_rgb = den[m_b][:, ::-1].astype(float)
                            den_mean = pix_rgb.mean(axis=0)
                            den_iqr = float((np.percentile(pix_rgb, 75, axis=0) - np.percentile(pix_rgb, 25, axis=0)).max())
                            if den_iqr >= 18.0 or area1[b] < 8.0:
                                hd_col, mw_col = _min_hull_dist_rgb(col[b], distinct_cols)
                                hd_den, mw_den = _min_hull_dist_rgb(den_mean, distinct_cols)
                                d_cd = float(np.linalg.norm(col[b] - den_mean))
                                hull_ok = (
                                    (hd_den <= 30.0 and hd_col <= 42.0)
                                    or (hd_den <= 28.0 and d_cd >= 22.0)
                                )
                                if hull_ok and min(mw_col, mw_den) <= 0.86:
                                    c_mat = np.clip(np.array(distinct_cols, dtype=np.float32), 0.0, 255.0) / 255.0
                                    c_lab = cv2.cvtColor(c_mat.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
                                    p_mat = np.clip(pix_rgb.astype(np.float32), 0.0, 255.0) / 255.0
                                    p_lab = cv2.cvtColor(p_mat.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
                                    d2 = ((p_lab[:, None, :] - c_lab[None, :, :]) ** 2).sum(axis=2)
                                    best_c = d2.argmin(axis=1)
                                    ys_b, xs_b = np.where(m_b)
                                    H_l, W_l = L.shape
                                    y0 = max(0, int(ys_b.min()) - 4)
                                    y1 = min(H_l, int(ys_b.max()) + 5)
                                    x0 = max(0, int(xs_b.min()) - 4)
                                    x1 = min(W_l, int(xs_b.max()) + 5)
                                    L_sub = L[y0:y1, x0:x1]
                                    ly_b = ys_b - y0
                                    lx_b = xs_b - x0
                                    n_dist_map: dict[int, np.ndarray] = {}
                                    for n_id, _ in big_fill_nbrs:
                                        m_n = (L_sub == n_id)
                                        if np.any(m_n):
                                            n_dist_map[n_id] = _edt(~m_n)[ly_b, lx_b]
                                    pick = np.empty(len(ys_b), dtype=np.int32)
                                    for c_idx, c_rep in enumerate(distinct_cols):
                                        sel = (best_c == c_idx)
                                        if not np.any(sel):
                                            continue
                                        cand_ids = [
                                            n_id for n_id, _ in big_fill_nbrs
                                            if n_id in n_dist_map and float(np.linalg.norm(col[n_id] - c_rep)) < 38.0
                                        ]
                                        if not cand_ids:
                                            cand_ids = top_clusters[c_idx][1]
                                        if len(cand_ids) == 1:
                                            pick[sel] = cand_ids[0]
                                        else:
                                            d_stack = np.stack([n_dist_map[n_id][sel] for n_id in cand_ids], axis=0)
                                            pick[sel] = np.array(cand_ids, dtype=np.int32)[d_stack.argmin(axis=0)]
                                    L[m_b] = pick
                                    for n_p in np.unique(pick):
                                        area4[int(n_p)] += float((pick == n_p).sum())
                                    area4[b] = 0
                                    changed = True
                                    changed_1e = True
                                    continue

            if only_1e:
                continue

            # (2) Exterior-rim crust: ultra-thin small sliver touching transparent background (-1) whose foreground
            # border is dominated (>=72%) by a single neighbour `a` of similar hue or linear white AA. Never absorbs jet-black outlines.
            if (thick1[b] < 1.15 and area1[b] < 24.0 and lum_map[b] >= 25.0
                    and bg_border4[b] > 0.25 * perim4[b] and fg_border > 0
                    and nbrs[0][1] >= 0.72 * fg_border):
                a = nbrs[0][0]
                if a in col and area4[a] > area4[b] * 1.4:
                    hb, sb, vb = hsv_map[b]
                    ha, sa, va_ = hsv_map[a]
                    dh = min(abs(hb - ha), 180.0 - abs(hb - ha)) * 2.0  # degrees [0..180]
                    same_hue = (sb > 35.0 and sa > 35.0 and dh < 38.0)
                    close_col = float(np.linalg.norm(col[a] - col[b])) < 65.0
                    white_aa = False
                    if lum_map[b] > lum_map[a] + 8.0:
                        vw = np.array([255.0, 255.0, 255.0]) - col[a]
                        vww = float((vw * vw).sum())
                        if vww >= 20.0 * 20.0:
                            al_w = float(np.clip(((col[b] - col[a]) @ vw) / vww, 0.0, 1.0))
                            if al_w > 0.12 and float(np.linalg.norm(col[b] - (col[a] + al_w * vw))) < 24.0:
                                white_aa = True
                    if same_hue or close_col or white_aa:
                        L[L == b] = a
                        area4[a] += area4[b]; area4[b] = 0; changed = True
                        continue

            # (2b) Internal ultra-thin same-hue sharpening hairline (e.g. Gummy Bear's #045213 overshoot rim between
            # green outline and green belly): < 0.55 1x-px thick, flanked on both sides by two different neighbours
            # where one dominant much-larger neighbour `a` shares the exact same hue (< 22 deg, dc < 75).
            if thick1[b] < 0.55 and area1[b] < 25.0 and bg_border4[b] < 0.15 * perim4[b] and len(nbrs) >= 2:
                a_id, a_cnt = nbrs[0]
                c_id, c_cnt = nbrs[1]
                if (a_id in col and c_id in col and area4[a_id] > area4[b] * 3.0
                        and a_cnt >= 0.35 * perim4[b] and c_cnt >= 0.30 * perim4[b]):
                    hb, sb, _ = hsv_map[b]
                    ha, sa, _ = hsv_map[a_id]
                    dh = min(abs(hb - ha), 180.0 - abs(hb - ha)) * 2.0
                    if sb > 35.0 and sa > 35.0 and dh < 22.0 and float(np.linalg.norm(col[a_id] - col[b])) < 75.0:
                        L[L == b] = a_id
                        area4[a_id] += area4[b]; area4[b] = 0; changed = True
                        continue

            # (2c) Minor same-hue JPEG transition / non-island micro-scrap absorption BEFORE curve fitting:
            # Dissolves boundaries of minor tint bands / edge fragments so `fit_chain`/`fit_loop` trace one smooth curve,
            # while protecting enclosed islands (eye highlights, cupcake sprinkles) & thick cel-shading (`thick1 >= 1.35`).
            is_enclosed_island_b = (bg_border4[b] == 0 and len(nbrs) == 1)
            if (not is_enclosed_island_b and lum_map[b] >= 25.0 and fg_border > 0
                    and area1[b] < 20.0 and thick1[b] < 1.15):
                a_dom, cnt_dom = nbrs[0]
                if a_dom in col and area4[a_dom] >= 4.0 * area4[b] and cnt_dom >= 0.45 * fg_border:
                    d_rgb = float(np.linalg.norm(col[a_dom] - col[b]))
                    d_de = float(np.linalg.norm(lab_map[a_dom] - lab_map[b]))
                    hb, sb, _ = hsv_map[b]
                    ha, sa, _ = hsv_map[a_dom]
                    dh = min(abs(hb - ha), 180.0 - abs(hb - ha)) * 2.0
                    if (sb > 35.0 and sa > 35.0 and dh < 14.0 and d_rgb < 28.0 and d_de < 12.0) or (
                        area1[b] < 8.0 and d_rgb < 26.0
                    ):
                        L[L == b] = a_dom
                        area4[a_dom] += area4[b]; area4[b] = 0; changed = True
                        continue

            # (3) Symmetric double-ring / crescent dark eye unifier: purely internal thin dark ring or crescent
            # hugging a small dark eye island (e.g. anime dark ring around dark eye OR dark crescent inside black eye).
            if thick1[b] < 1.35 and area1[b] < 45.0 and lum_map[b] < 58.0 and bg_border4[b] < 0.05 * perim4[b]:
                for a, cnt in nbrs:
                    if a in col and area1[a] < 120.0 and lum_map[a] < 64.0 and min(lum_map[a], lum_map[b]) < 32.0 and cnt >= 0.30 * perim4[b]:
                        if area4[a] >= area4[b] and float(np.linalg.norm(col[a] - col[b])) < 95.0:
                            wa, wb = area4[a], area4[b]
                            merged_c = (col[a] * wa + col[b] * wb) / max(wa + wb, 1.0)
                            col[a] = merged_c; cols[a] = merged_c
                            lum_map[a] = 0.299 * merged_c[0] + 0.587 * merged_c[1] + 0.114 * merged_c[2]
                            L[L == b] = a
                            area4[a] += area4[b]; area4[b] = 0; changed = True
                            break
                if area4[b] == 0:
                    continue

            # (3b) Dark-on-dark outline noise cleanup: tiny dark speck/streak (< 22 1x-px, thick < 1.0, lum < 72)
            # embedded inside a dark outline (dark outline covers >=55% of its fg border, dc < 85), e.g. brown streaks
            # inside a black basket rim or V-notch -> absorb cleanly into the dark outline.
            if (thick1[b] < 1.0 and area1[b] < 22.0 and lum_map[b] < 72.0
                    and bg_border4[b] < 0.10 * perim4[b] and fg_border > 0):
                ch_b_3b = float(np.hypot(lab_map[b][1], lab_map[b][2]))
                dk_nbrs = [(n, cnt) for n, cnt in nbrs if n in col and lum_map[n] < 32.0 and area4[n] > area4[b] * 2.5]
                dk_cnt = sum(cnt for _, cnt in dk_nbrs)
                if dk_nbrs and dk_cnt >= 0.55 * fg_border:
                    a_dk = dk_nbrs[0][0]
                    if (not (ch_b_3b >= 8.5 and area1[b] >= 10.0 and lum_map[b] >= lum_map[a_dk] + 24.0)) and float(np.linalg.norm(col[a_dk] - col[b])) < 85.0:
                        L[L == b] = a_dk
                        area4[a_dk] += area4[b]; area4[b] = 0; changed = True
                        continue

            # (3c) Dark-ink blotch consolidation: small or narrow JPEG/AA dark/olive blotches bordering a larger dark ink region
            # unify cleanly into a single crisp ink shade, while protecting thinner darker outlines & thick chromatic dark fills.
            ch_b = float(np.hypot(lab_map[b][1], lab_map[b][2]))
            if (lum_map[b] < 54.0 or (lum_map[b] < 78.0 and ch_b < 24.0)) and (area1[b] < 140.0 or thick1[b] < 1.45) and fg_border > 0:
                absorbed_dk = False
                for a_dk, cnt in nbrs:
                    if (a_dk in col and lum_map[a_dk] < 32.0 and area1[a_dk] > area1[b]
                            and cnt >= 0.35 * fg_border):
                        # Never let a lighter dark body fill swallow a significantly darker thin outline!
                        if lum_map[a_dk] > lum_map[b] + 6.0:
                            continue
                        # Never let dark outline ink swallow a compact, thick chromatic dark body fill
                        # or distinct dark-purple/brown/charcoal rib-gap fill!
                        if (ch_b >= 9.0 and area1[b] >= 35.0 and thick1[b] >= 1.35 and lum_map[b] >= lum_map[a_dk] + 10.0) or (
                            ch_b >= 8.5 and area1[b] >= 12.0 and lum_map[b] >= lum_map[a_dk] + 22.0
                        ):
                            continue
                        if (bg_border4[b] == 0 and area1[b] >= 18.0 and thick1[b] >= 1.20
                                and lum_map[b] >= lum_map[a_dk] + 10.0):
                            den_px_b = den[L == b][:, ::-1].astype(np.float32)
                            if den_px_b.size and float(np.median(
                                    0.299 * den_px_b[:, 0] + 0.587 * den_px_b[:, 1] + 0.114 * den_px_b[:, 2]
                            )) >= lum_map[a_dk] + 12.0:
                                continue
                        d_rgb = float(np.linalg.norm(col[a_dk] - col[b]))
                        d_de = float(np.linalg.norm(lab_map[a_dk] - lab_map[b]))
                        if d_rgb < 58.0 and d_de < 18.0:
                            L[L == b] = a_dk
                            area4[a_dk] += area4[b]; area4[b] = 0; changed = True
                            absorbed_dk = True
                            break
                if absorbed_dk:
                    continue

            # (4) Tiny specular-donut hole fill: an ultra-tiny enclosed speck (< 3.5 1x-px) inside a tiny highlight
            # dot (< 18 1x-px) whose colour matches the surrounding body colour (dc < 25) is an AI bubble artifact,
            # never a real button hole or eye highlight -> fill the dot solid.
            if area1[b] < 3.5 and bg_border4[b] == 0 and len(nbrs) == 1:
                a = nbrs[0][0]
                if a in col and area1[a] < 18.0 and area4[a] > area4[b]:
                    # Check if any outer neighbour of `a` (other than `b`) matches `b`'s colour
                    outer_match = any(
                        gp != b and gp in col and float(np.linalg.norm(col[gp] - col[b])) < 28.0
                        for gp in adj[a]
                    )
                    if outer_match:
                        L[L == b] = a
                        area4[a] += area4[b]; area4[b] = 0; changed = True
                        continue

            # Legacy halo ring absorption only when topology_safe=False
            if not topology_safe and thick1[b] < halo_thick:
                best_a = None
                for a, cnt in nbrs:
                    if a not in col or area4[a] < area4[b] * 1.4:
                        continue
                    dc = float(np.linalg.norm(col[a] - col[b]))
                    thr = 28.0 if min(lum_map[a], lum_map[b]) < 55 else halo_dc
                    if dc < thr and (best_a is None or dc < best_a[0]):
                        best_a = (dc, a)
                if best_a is not None:
                    a = best_a[1]
                    L[L == b] = a
                    area4[a] += area4[b]; area4[b] = 0; changed = True
        if not changed:
            break
        if topology_safe and (_pass >= 1 or not changed_1e):
            if only_1e:
                break
            only_1e = True
    uniq = sorted(int(u) for u in np.unique(L) if u >= 0)
    remap = {u: k for k, u in enumerate(uniq)}
    lut = np.full(max(uniq) + 1 if uniq else 1, -1, np.int32)
    for u, k in remap.items(): lut[u] = k
    L2 = np.where(L >= 0, lut[np.clip(L, 0, None)], -1).astype(np.int32)
    return L2, {remap[u]: cols[u] for u in uniq}

def unify_thin_appendages(L, cols, S=4):
    """Unify patchy JPEG-desaturated exterior thin appendages (antennae, feelers, thin legs) into one crisp color.

    Preserves dark-outlined strokes (`>= 20%` dark Y<26 AND `>= 20%` bright Y>80) and distinct multi-hue
    tentacles while absorbing muddy same-hue JPEG 4:2:0 brown/grey patches into the appendage's true chromatic shade.
    """
    if len(cols) < 2:
        return L, cols
    fg = L >= 0
    if not fg.any():
        return L, cols

    el_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * S + 3, 2 * S + 3))
    body_core = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, el_body) > 0
    if not body_core.any():
        return L, cols
    body_zone = cv2.dilate(body_core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    thin_ext = fg & ~body_zone
    n_t, cc_t, st_t, _ = cv2.connectedComponentsWithStats(thin_ext.astype(np.uint8), connectivity=8)
    if n_t <= 1:
        return L, cols

    col_ids = sorted(int(k) for k in cols if k >= 0)
    if not col_ids:
        return L, cols
    N_max = max(col_ids) + 1
    reg_area = np.bincount(L[fg].ravel(), minlength=N_max)
    rgb_u8 = np.array([np.clip(np.round(cols[k]), 0, 255) for k in col_ids], dtype=np.uint8)
    lab_arr = cv2.cvtColor(rgb_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    info = {}
    for idx_k, k in enumerate(col_ids):
        r, g, b_ = cols[k]
        Y = 0.299 * r + 0.587 * g + 0.114 * b_
        a_s = lab_arr[idx_k, 1] - 128.0
        b_s = lab_arr[idx_k, 2] - 128.0
        ch = float(np.hypot(a_s, b_s))
        hue = float(np.degrees(np.arctan2(b_s, a_s)))
        info[k] = (Y, ch, hue)

    H, W = L.shape
    L_out = L.copy()
    k7 = np.ones((7, 7), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    min_a4 = 3 * S * S
    max_rad = 1.6 * S

    solved_apps = []
    for j in range(1, n_t):
        a4 = int(st_t[j, 4])
        if a4 < min_a4:
            continue
        x0, y0, bw, bh = int(st_t[j, 0]), int(st_t[j, 1]), int(st_t[j, 2]), int(st_t[j, 3])
        bx0, by0 = max(0, x0 - 4), max(0, y0 - 4)
        bx1, by1 = min(W, x0 + bw + 4), min(H, y0 + bh + 4)

        sub_c = np.pad(cc_t[by0:by1, bx0:bx1] == j, 1, mode='constant', constant_values=False)
        max_dt = float(_edt(sub_c).max())
        if max_dt > max_rad or (a4 / max(max_dt * max_dt, 1.0)) < 6.5:
            continue

        comp_sub = cc_t[by0:by1, bx0:bx1] == j
        comp_full_sub = comp_sub | ((cv2.dilate(comp_sub.astype(np.uint8), k7) > 0) & fg[by0:by1, bx0:bx1] & ~body_core[by0:by1, bx0:bx1])
        area_full = int(comp_full_sub.sum())
        if area_full <= 0:
            continue

        u_ids, u_cnts = np.unique(L_out[by0:by1, bx0:bx1][comp_full_sub], return_counts=True)
        cnt_map = {int(r): int(c) for r, c in zip(u_ids, u_cnts) if r >= 0 and int(r) in info}
        if not cnt_map:
            continue

        # Preserve two-tone outlined appendages (dark outline + dark/mid/bright fill)
        dark_ids = [r for r in cnt_map if info[r][0] < 26.0]
        dark_px = sum(cnt_map[r] for r in dark_ids)
        y_dk = min((info[r][0] for r in dark_ids), default=26.0)
        fill_px = sum(c for r, c in cnt_map.items() if info[r][0] >= max(36.0, y_dk + 22.0))
        if dark_px >= 0.16 * area_full and fill_px >= 0.18 * area_full:
            continue

        Y_comp = sum(info[r][0] * c for r, c in cnt_map.items()) / max(sum(cnt_map.values()), 1)

        adj_ring = (cv2.dilate(comp_full_sub.astype(np.uint8), k5) > 0) & fg[by0:by1, bx0:bx1] & ~comp_full_sub
        root_ids = set()
        if adj_ring.any():
            for r_val in np.unique(L_out[by0:by1, bx0:bx1][adj_ring]):
                rv = int(r_val)
                if rv >= 0 and rv in info and int(reg_area[rv]) >= 36:
                    root_ids.add(rv)

        min_cnt = max(10, int(0.02 * area_full))
        comp_cands = [r for r, c in cnt_map.items() if c >= min_cnt] or list(cnt_map.keys())
        r_chr = max(comp_cands, key=lambda r: info[r][1])
        ch_chr = info[r_chr][1]

        if ch_chr >= 11.0:
            hue_ref = info[r_chr][2]
            pool = []
            for r in set(comp_cands) | root_ids:
                Yr, chr_, huer = info[r]
                dh = abs((huer - hue_ref + 180.0) % 360.0 - 180.0)
                if dh <= 24.0 and Yr >= 24.0 and (Y_comp - 48.0) <= Yr <= (Y_comp + 18.0):
                    pool.append(r)
            if pool:
                max_ch = max(info[r][1] for r in pool)
                clean_pool = [r for r in pool if info[r][1] >= 0.82 * max_ch]
                best_r = max(clean_pool, key=lambda r: (cnt_map.get(r, 0), int(reg_area[r])))
            else:
                best_r = max(cnt_map, key=lambda r: cnt_map[r])
        else:
            best_r = max(cnt_map, key=lambda r: cnt_map[r])

        orig_single = next(iter(cnt_map)) if len(cnt_map) == 1 else None
        solved_apps.append([by0, by1, bx0, bx1, comp_full_sub, Y_comp, best_r, orig_single])

    # Pass 2: sibling thin-appendage consistency across the same icon
    if len(solved_apps) >= 2:
        sib_ids = {item[6] for item in solved_apps}
        for item in solved_apps:
            Y_comp, best_r = item[5], item[6]
            Y_s, ch_s, hue_s = info[best_r]
            if 10.5 <= ch_s < 38.0:
                matches = []
                for r_sib in sib_ids:
                    Y_sib, ch_sib, hue_sib = info[r_sib]
                    dh = abs((hue_sib - hue_s + 180.0) % 360.0 - 180.0)
                    if (
                        ch_sib >= max(28.0, 1.40 * ch_s)
                        and dh <= 18.0
                        and (Y_comp - 48.0) <= Y_sib <= (Y_comp + 14.0)
                        and Y_sib >= 24.0
                    ):
                        matches.append(r_sib)
                if matches:
                    item[6] = max(matches, key=lambda r: info[r][1])

    for by0, by1, bx0, bx1, comp_full_sub, _Y_comp, best_r, orig_single in solved_apps:
        if orig_single == best_r:
            continue
        sub_L = L_out[by0:by1, bx0:bx1]
        sub_L[comp_full_sub] = best_r

    return L_out, cols

def merge_similar(L, cols, tol):
    """Region-adjacency merge: neighbouring regions whose colours differ by < tol (RGB distance) become one region.
    Colour of a merged group = area-weighted mean. Removes the chain between them (fewer nodes, flatter colour)."""
    ids = [i for i in cols]
    if tol <= 0 or len(ids) < 2:
        return L, cols
    N = max(ids) + 1
    pairs = set()
    for a, b in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
        m = (a != b) & (a >= 0) & (b >= 0)
        if m.any():
            u = np.unique(np.minimum(a[m], b[m]).astype(np.int64) * N + np.maximum(a[m], b[m]))
            pairs.update(u.tolist())
    area = np.bincount(L[L >= 0].ravel(), minlength=N).astype(float)
    col = {i: np.asarray(cols[i], float) for i in ids}
    rgb_arr_m = np.array([np.clip(np.round(col[i]), 0, 255) for i in ids], dtype=np.uint8)
    lab_arr_m = cv2.cvtColor((rgb_arr_m.astype(np.float32) / 255.0).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)
    ink_ok = {
        ids[idx]: (
            (float(lab_arr_m[idx, 0]) < 6.0 and float(np.hypot(lab_arr_m[idx, 1], lab_arr_m[idx, 2])) < 13.0)
            or (float(lab_arr_m[idx, 0]) < 14.0 and float(np.hypot(lab_arr_m[idx, 1], lab_arr_m[idx, 2])) < 9.0)
        )
        for idx in range(len(ids))
    }
    lum_m = {i: 0.299 * col[i][0] + 0.587 * col[i][1] + 0.114 * col[i][2] for i in ids}
    parent = {i: i for i in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    order = sorted(pairs, key=lambda p: np.linalg.norm(col[p // N] - col[p % N]))
    for p in order:
        a, b = find(p // N), find(p % N)
        if a == b: continue
        d_ab = float(np.linalg.norm(col[a] - col[b]))
        both_dk = ink_ok.get(a, False) and ink_ok.get(b, False)
        if d_ab < tol or (both_dk and d_ab < 42.0 and abs(lum_m[a] - lum_m[b]) < 22.0):
            wa, wb = area[a], area[b]
            if both_dk:
                if max(wa, wb) >= 3.0 * min(wa, wb):
                    dom = a if wa >= wb else b
                    if lum_m[dom] > min(lum_m[a], lum_m[b]) + 6.0:
                        col[a] = col[dom]
                        lum_m[a] = lum_m[dom]
                    else:
                        col[a] = col[a] if lum_m[a] <= lum_m[b] else col[b]
                        lum_m[a] = min(lum_m[a], lum_m[b])
                else:
                    col[a] = col[a] if lum_m[a] <= lum_m[b] else col[b]
                    lum_m[a] = min(lum_m[a], lum_m[b])
            else:
                col[a] = (col[a] * wa + col[b] * wb) / max(wa + wb, 1)
                ink_ok[a] = False
            area[a] = wa + wb; parent[b] = a
    root = np.arange(N); 
    for i in ids: root[i] = find(i)
    L2 = np.where(L >= 0, root[np.clip(L, 0, None)], -1)
    uniq = sorted(set(root[i] for i in ids))
    remap = {u: k for k, u in enumerate(uniq)}
    lut = np.full(N, -1, np.int64)
    for u in uniq: lut[u] = remap[u]
    L3 = np.where(L2 >= 0, lut[np.clip(L2, 0, None)], -1).astype(np.int32)
    return L3, {remap[u]: col[u] for u in uniq}

def _compute_crack_sharpness(L, N, den):
    """Median 3-px cross-boundary RGB gradient magnitude in `den` per unordered pair `(min(a,b), max(a,b))`."""
    if den is None or N <= 1 or L.shape[0] < 4 or L.shape[1] < 4:
        return {}
    den_f = den.astype(np.float32)
    codes_all = []
    grads_all = []
    mv = (L[:, 1:-2] != L[:, 2:-1]) & (L[:, 1:-2] >= 0) & (L[:, 2:-1] >= 0)
    if mv.any():
        gx = np.linalg.norm(den_f[:, 3:] - den_f[:, :-3], axis=2)
        a = L[:, 1:-2][mv].astype(np.int64)
        b = L[:, 2:-1][mv].astype(np.int64)
        codes_all.append(np.minimum(a, b) * N + np.maximum(a, b))
        grads_all.append(gx[mv])
    mh = (L[1:-2, :] != L[2:-1, :]) & (L[1:-2, :] >= 0) & (L[2:-1, :] >= 0)
    if mh.any():
        gy = np.linalg.norm(den_f[3:, :] - den_f[:-3, :], axis=2)
        a = L[1:-2, :][mh].astype(np.int64)
        b = L[2:-1, :][mh].astype(np.int64)
        codes_all.append(np.minimum(a, b) * N + np.maximum(a, b))
        grads_all.append(gy[mh])
    if not codes_all:
        return {}
    codes = np.concatenate(codes_all)
    grads = np.concatenate(grads_all)
    order = np.argsort(codes, kind='mergesort')
    sc = codes[order]
    sg = grads[order]
    uniq, idx = np.unique(sc, return_index=True)
    ends = np.append(idx[1:], len(sc))
    out = {}
    for k_i in range(len(uniq)):
        cd = int(uniq[k_i])
        out[(cd // N, cd % N)] = float(np.median(sg[idx[k_i]:ends[k_i]]))
    return out

def merge_blur_transitions_mdl(L, cols, den, S=4):
    """Boundary-sharpness MDL region merge: eliminates smooth JPEG/gradient puddles and trapped same-hue
    specks whose boundary gradient in `den` is diffuse (`sharp < 0.46..0.62`), while preserving crisp step edges."""
    if den is None or len(cols) < 2:
        return L, cols
    L = L.copy()
    for _pass in range(3):
        ids = sorted(cols)
        if len(ids) < 2:
            break
        N = max(ids) + 1
        area4 = np.bincount(L[L >= 0].ravel(), minlength=N).astype(float)
        area1 = area4 / (S * S)
        perim4 = np.zeros(N, float)
        adj = defaultdict(lambda: defaultdict(int))
        touches_bg = np.zeros(N, dtype=bool)
        for a_s, b_s in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
            m_diff = a_s != b_s
            if m_diff.any():
                aa, bb = a_s[m_diff], b_s[m_diff]
                ma = aa >= 0; mb = bb >= 0
                if ma.any():
                    u, c = np.unique(aa[ma], return_counts=True)
                    perim4[u] += c
                if mb.any():
                    u, c = np.unique(bb[mb], return_counts=True)
                    perim4[u] += c
                mab = ma & mb
                if mab.any():
                    codes, cnt = np.unique(aa[mab].astype(np.int64) * N + bb[mab], return_counts=True)
                    for cd, c in zip(codes.tolist(), cnt.tolist()):
                        x, y = cd // N, cd % N
                        adj[x][y] += c; adj[y][x] += c
                m_abg = ma & ~mb
                if m_abg.any():
                    touches_bg[np.unique(aa[m_abg])] = True
                m_bbg = mb & ~ma
                if m_bbg.any():
                    touches_bg[np.unique(bb[m_bbg])] = True
        thick1 = (area4 / np.maximum(perim4, 1.0)) / S
        g_med_map = _compute_crack_sharpness(L, N, den)
        col = {i: np.asarray(cols[i], float) for i in ids if area4[i] > 0}
        keys = list(col.keys())
        if len(keys) < 2:
            break
        rgb_u8 = np.array([np.clip(np.round(col[i]), 0, 255) for i in keys], np.uint8)
        hsv_arr = cv2.cvtColor(rgb_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
        lab_arr = cv2.cvtColor((rgb_u8.astype(np.float32) / 255.0).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3).astype(float)
        hsv_m = {keys[idx]: hsv_arr[idx] for idx in range(len(keys))}
        lab_m = {keys[idx]: lab_arr[idx] for idx in range(len(keys))}
        lum_m = {i: 0.299 * col[i][0] + 0.587 * col[i][1] + 0.114 * col[i][2] for i in keys}

        changed = False
        parent = {i: i for i in keys}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        pairs = sorted(g_med_map.keys(), key=lambda pr: g_med_map[pr] / max(float(np.linalg.norm(col.get(pr[0], 0) - col.get(pr[1], 0))), 1.0))
        for u0, v0 in pairs:
            if adj[u0].get(v0, 0) < 6:
                continue
            a, b = find(u0), find(v0)
            if a == b or a not in col or b not in col:
                continue
            if area4[b] > area4[a]:
                a, b = b, a
            if min(lum_m[a], lum_m[b]) < 26.0:
                continue
            dc = float(np.linalg.norm(col[a] - col[b]))
            d_de = float(np.linalg.norm(lab_m[a] - lab_m[b]))
            g_med = g_med_map.get((min(u0, v0), max(u0, v0)), dc)
            sharp = g_med / max(dc, 1.0)
            ha, sa, _ = hsv_m[a]
            hb, sb, _ = hsv_m[b]
            dh = min(abs(ha - hb), 180.0 - abs(ha - hb)) * 2.0

            case1 = (
                dc < 46.0
                and area1[b] < 220.0
                and (
                    (d_de < 18.5 and area1[b] <= 0.26 * area1[a])
                    or (d_de < 22.0 and sharp < 0.30 and g_med < 12.0 and dh <= 12.0 and area1[b] < 80.0 and area1[b] <= 0.46 * area1[a])
                )
                and ((sa > 30.0 and sb > 30.0 and dh <= 20.0) or max(sa, sb) <= 32.0)
                and sharp < 0.46 and g_med < 16.5
            )
            case2 = (
                len(adj[b]) == 1 and (not touches_bg[b]) and area1[b] < 16.0
                and sa > 35.0 and sb > 35.0 and dh <= 16.0
                and (lum_m[a] - 50.0) < lum_m[b] < (lum_m[a] - 6.0)
                and dc < 48.0 and sharp < 0.62
            )
            case3 = (
                dc < 72.0 and d_de < 30.0
                and area1[b] < 36.0 and thick1[b] < 0.95 and area1[b] <= 0.65 * area1[a]
                and min(lum_m[a], lum_m[b]) >= 170.0
                and sa > 30.0 and sb > 30.0 and dh <= 10.0
                and sharp < 0.25 and g_med < 14.0
            )
            shared_ab = float(adj[b].get(a, 0))
            case4 = (
                len(adj[b]) >= 2
                and shared_ab >= 0.25 * max(perim4[b], 1.0)
                and area1[b] < 125.0 and thick1[b] < 1.38 and area1[b] <= 0.12 * area1[a]
                and sa > 30.0 and sb > 30.0 and dh <= 10.0
                and d_de < 10.5 and dc < 44.0
            )
            if not (case1 or case2 or case3 or case4):
                continue
            wa, wb = area4[a], area4[b]
            if case1 and (not case2) and (not case3) and (not case4) and wa < 2.5 * wb:
                col[a] = (col[a] * wa + col[b] * wb) / max(wa + wb, 1.0)
                lum_m[a] = 0.299 * col[a][0] + 0.587 * col[a][1] + 0.114 * col[a][2]
            area4[a] = wa + wb; area4[b] = 0.0; parent[b] = a; changed = True

        if not changed:
            break
        root = np.arange(N, dtype=np.int32)
        for i in keys:
            root[i] = find(i)
        L = np.where(L >= 0, root[np.clip(L, 0, None)], -1).astype(np.int32)
        uniq = sorted(set(int(root[i]) for i in keys))
        remap = {u: k for k, u in enumerate(uniq)}
        lut = np.full(N, -1, np.int32)
        for u in uniq:
            lut[u] = remap[u]
        L = np.where(L >= 0, lut[np.clip(L, 0, None)], -1).astype(np.int32)
        cols = {remap[u]: col[u] for u in uniq}
    return L, cols

def simplify_regions(L, cols, lam, S=4, a_small=0.0, max_dc=75.0, min_protect_area=1.6, den=None):
    """Ward-style agglomeration: merge the pair (a, b) of ADJACENT regions with the lowest cost
         cost = (A_a * A_b / (A_a + A_b)) * |c_a - c_b|^2        (areas in 1x pixels)
    until the cheapest merge costs more than `lam`.
    High-contrast features (|dc| > max_dc and area >= min_protect_area, e.g. button holes, eye highlights, stitches)
    are protected from being swallowed. When a small patch is absorbed into a dominant region (area[b] < 0.25*area[a]),
    the dominant region keeps its pure interior colour instead of being muddied by the patch."""
    import heapq
    if lam <= 0 or len(cols) < 2:
        return L, cols
    N = max(cols) + 1
    area = np.bincount(L[L >= 0].ravel(), minlength=N).astype(float) / (S * S)
    adj = defaultdict(lambda: defaultdict(int))
    touches_bg = np.zeros(N, dtype=bool)
    for a, b in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
        m = (a != b) & (a >= 0) & (b >= 0)
        if m.any():
            codes, cnt = np.unique(a[m].astype(np.int64) * N + b[m], return_counts=True)
            for cd, c in zip(codes.tolist(), cnt.tolist()):
                x, y = cd // N, cd % N
                adj[x][y] += c; adj[y][x] += c
        m_abg = (a >= 0) & (b < 0)
        if m_abg.any():
            touches_bg[np.unique(a[m_abg])] = True
        m_bbg = (b >= 0) & (a < 0)
        if m_bbg.any():
            touches_bg[np.unique(b[m_bbg])] = True
    col = {i: np.asarray(cols[i], float) for i in cols}
    g_med_map = _compute_crack_sharpness(L, N, den) if den is not None else {}
    adj_g = defaultdict(dict)
    for (x_g, y_g), gv in g_med_map.items():
        adj_g[x_g][y_g] = gv
        adj_g[y_g][x_g] = gv
    alive = {i: True for i in cols}; ver = defaultdict(int); parent = {i: i for i in cols}; deleted = set()
    cost = lambda a, b: area[a] * area[b] / (area[a] + area[b] + 1e-9) * float(((col[a] - col[b]) ** 2).sum())
    heap = []
    for a in list(adj):
        for b in adj[a]:
            if a < b: heapq.heappush(heap, (cost(a, b), a, b, 0, 0))
    while heap:
        c, a, b, va, vb = heapq.heappop(heap)
        if c > lam: break
        if not (alive.get(a) and alive.get(b)) or ver[a] != va or ver[b] != vb: continue
        # merge b into a (keep the larger one's identity)
        if area[b] > area[a]: a, b = b, a
        if max_dc > 0 and area[b] >= min_protect_area:
            dc = float(np.linalg.norm(col[a] - col[b]))
            if area[b] >= 22.0 and dc >= 22.0:
                continue
            if den is not None and area[b] >= 5.0 and dc >= 30.0:
                g_ab = adj_g[a].get(b, 0.0)
                if (g_ab / max(dc, 1.0)) >= 0.78:
                    continue
            # True enclosed islands (button holes, eye highlights, Beluga dorsal shine, pearl highlight) are NEVER
            # AA slivers -> protect them down to gentle contrast (34 RGB); exterior border scraps get normal max_dc.
            is_enclosed_island = (len(adj[b]) == 1) and (not touches_bg[b])
            thr = min(max_dc, 34.0) if is_enclosed_island else (max_dc if len(adj[b]) == 1 else max_dc * 2.0)
            if dc > thr:
                continue
        if area[b] < a_small:
            # a sliver/speck: do NOT shift the boundary by dumping it into one neighbour -> delete it and later give every
            # pixel to its nearest surviving region (the sliver is split between its neighbours)
            alive[b] = False; deleted.add(b); ver[a] += 1
            for n in list(adj[b]):
                adj[n].pop(b, None)
            del adj[b]
            for n in adj[a]:
                if alive.get(n): heapq.heappush(heap, (cost(a, n), min(a, n), max(a, n), ver[min(a, n)], ver[max(a, n)]))
            continue
        if area[b] >= 0.25 * area[a]:
            col[a] = (col[a] * area[a] + col[b] * area[b]) / (area[a] + area[b])
        area[a] += area[b]
        if touches_bg[b]:
            touches_bg[a] = True
        alive[b] = False; parent[b] = a; ver[a] += 1
        for n, cnt in list(adj[b].items()):
            if n == a: continue
            adj[a][n] += cnt; adj[n][a] += cnt; adj[n].pop(b, None)
            gv = max(adj_g[a].get(n, 0.0), adj_g[b].get(n, 0.0))
            adj_g[a][n] = gv; adj_g[n][a] = gv; adj_g[n].pop(b, None)
        adj[a].pop(b, None); del adj[b]
        for n in adj[a]:
            if alive.get(n): heapq.heappush(heap, (cost(a, n), min(a, n), max(a, n), ver[min(a, n)], ver[max(a, n)]))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    root = {i: find(i) for i in cols}
    survivors = [i for i in cols if i not in deleted]
    uniq = sorted(set(root[i] for i in survivors)); remap = {u: k for k, u in enumerate(uniq)}
    lut = np.full(N, -1, np.int64)
    for i in survivors: lut[i] = remap[root[i]]
    L2 = np.where(L >= 0, lut[np.clip(L, 0, None)], -1).astype(np.int32)
    if deleted:
        gone = np.isin(L, list(deleted))
        if gone.any() and (~gone & (L >= 0)).any():
            _, (iy, ix) = _edt(gone, return_indices=True)
            L2 = np.where(gone, L2[iy, ix], L2)
    return L2, {remap[u]: col[u] for u in uniq}

def self_critic_repair(L, cols, raw_crop_bgr, pad=8, S=4):
    """Fast (< 5ms per icon) deterministic post-segmentation critic & local self-repair.
    1. Restores missing foreground holes (`L == -1`) inside eroded solid non-white raw 1x cores.
    2. Corrects extreme flat-interior fill color drift (> 34 RGB) caused by AI hallucination/erosion."""
    stats = {'dropout_px_4x': 0, 'color_fixes': 0}
    if raw_crop_bgr is None or not cols:
        return L, cols, stats
    h, w = raw_crop_bgr.shape[:2]
    if L.shape != ((h + 2 * pad) * S, (w + 2 * pad) * S):
        return L, cols, stats

    L_out = L
    cols_out = dict(cols)
    y_off, x_off = pad * S, pad * S
    L_crop = L_out[y_off:y_off + h * S, x_off:x_off + w * S]

    fg_frac_1x = (L_crop >= 0).reshape(h, S, w, S).mean(axis=(1, 3))
    raw_f = raw_crop_bgr.astype(np.float32)
    raw_diff_1x = np.abs(raw_crop_bgr.astype(np.int16) - 255).max(axis=2)
    Y_raw_1x = 0.114 * raw_f[:, :, 0] + 0.587 * raw_f[:, :, 1] + 0.299 * raw_f[:, :, 2]
    raw_solid = (raw_diff_1x >= 46) & ((255.0 - Y_raw_1x) >= 26.0)
    k3 = np.ones((3, 3), np.uint8)
    raw_core = cv2.erode(raw_solid.astype(np.uint8), k3) > 0
    drop_1x = raw_core & (fg_frac_1x < 0.15)

    if drop_1x.any():
        n_dr, cc_dr, st_dr, _ = cv2.connectedComponentsWithStats(drop_1x.astype(np.uint8), connectivity=8)
        fg_dil_1x = cv2.dilate((fg_frac_1x >= 0.5).astype(np.uint8), k3) > 0
        keep_dr = []
        for j in range(1, n_dr):
            area_j = int(st_dr[j, 4])
            mj = cc_dr == j
            if (area_j >= 2 and fg_dil_1x[mj].any()) or (area_j >= 6 and float(raw_diff_1x[mj].mean()) >= 60.0):
                keep_dr.append(j)
        if keep_dr:
            L_out = L.copy()
            L_crop = L_out[y_off:y_off + h * S, x_off:x_off + w * S]
            for j in keep_dr:
                comp_1x = (cc_dr == j)
                comp_dil = (cv2.dilate(comp_1x.astype(np.uint8), k3) > 0) & raw_solid & (fg_frac_1x < 0.35)
                if not comp_dil.any():
                    comp_dil = comp_1x
                comp_4x = cv2.resize(comp_dil.astype(np.uint8), (w * S, h * S), interpolation=cv2.INTER_NEAREST) > 0
                fix_4x = comp_4x & (L_crop < 0)
                if not fix_4x.any():
                    continue
                fix_ys, fix_xs = np.where(fix_4x)
                pix_rgb = raw_crop_bgr[fix_ys // S, fix_xs // S, ::-1].astype(np.float32)
                cids = sorted(cols_out)
                pal_arr = np.array([cols_out[c] for c in cids], np.float32)
                dists = np.linalg.norm(pix_rgb[:, None, :] - pal_arr[None, :, :], axis=2)
                best_idx = dists.argmin(axis=1)
                best_dist = dists[np.arange(len(pix_rgb)), best_idx]
                cids_arr = np.array(cids, np.int32)
                assigned = cids_arr[best_idx]
                far = best_dist > 55.0
                if far.any():
                    med_rgb = np.median(raw_crop_bgr[comp_dil][:, ::-1].astype(np.float32), axis=0)
                    new_cid = (max(cols_out) + 1) if cols_out else 0
                    cols_out[new_cid] = med_rgb.astype(float)
                    assigned = np.where(far, new_cid, assigned)
                L_crop[fix_ys, fix_xs] = assigned
                stats['dropout_px_4x'] += int(fix_4x.sum())

    # Check 2: Extreme flat-interior color drift repair
    for cid in list(cols_out):
        reg_m = L_crop == cid
        if not reg_m.any():
            continue
        c_cur = np.asarray(cols_out[cid], np.float32)
        lum_cur = float(0.299 * c_cur[0] + 0.587 * c_cur[1] + 0.114 * c_cur[2])
        m_1x = reg_m.reshape(h, S, w, S).mean(axis=(1, 3)) >= 0.90
        if int(m_1x.sum()) < 9:
            continue
        m_core = cv2.erode(m_1x.astype(np.uint8), k3) > 0
        if int(m_core.sum()) >= 6:
            pix_rgb = raw_crop_bgr[m_core][:, ::-1].astype(np.float32)
            raw_med = np.median(pix_rgb, axis=0)
            raw_lum = float(0.299 * raw_med[0] + 0.587 * raw_med[1] + 0.114 * raw_med[2])
            if lum_cur < 45.0 and raw_lum >= 38.0:
                continue
            iqr = float((np.percentile(pix_rgb, 75, axis=0) - np.percentile(pix_rgb, 25, axis=0)).max())
            if iqr < 22.0 and float(np.linalg.norm(c_cur - raw_med)) >= 34.0:
                cols_out[cid] = raw_med.astype(float)
                stats['color_fixes'] += 1

    # Check 3: Localized ink-swallowed interior core rescue (e.g. candies inside bucket, pelvis holes)
    for cid in list(cols_out):
        c_cur = np.asarray(cols_out[cid], np.float32)
        lum_cur = float(0.299 * c_cur[0] + 0.587 * c_cur[1] + 0.114 * c_cur[2])
        if lum_cur >= 26.0:
            continue
        reg_m = (L_crop == cid)
        if not reg_m.any():
            continue
        m_1x = reg_m.reshape(h, S, w, S).mean(axis=(1, 3)) >= 0.90
        eroded_1x = cv2.erode(m_1x.astype(np.uint8), k3) > 0
        cand_1x = eroded_1x & (Y_raw_1x >= lum_cur + 34.0)
        if not cand_1x.any():
            continue
        n_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(cand_1x.astype(np.uint8), connectivity=8)
        for j in range(1, n_c):
            area_1x = int(st_c[j, 4])
            if area_1x < 4:
                continue
            comp_1x = (cc_c == j)
            pix_rgb = raw_crop_bgr[comp_1x][:, ::-1].astype(np.float32)
            iqr = float((np.percentile(pix_rgb, 75, axis=0) - np.percentile(pix_rgb, 25, axis=0)).max())
            if iqr >= 24.0:
                continue
            raw_med = np.median(pix_rgb, axis=0)
            if float(0.299 * raw_med[0] + 0.587 * raw_med[1] + 0.114 * raw_med[2]) < lum_cur + 34.0:
                continue
            if L_out is L:
                L_out = L.copy()
                L_crop = L_out[y_off:y_off + h * S, x_off:x_off + w * S]
            comp_4x = (cv2.resize(comp_1x.astype(np.uint8), (w * S, h * S), interpolation=cv2.INTER_NEAREST) > 0) & (L_crop == cid)
            if not comp_4x.any():
                continue
            new_cid = (max(cols_out) + 1) if cols_out else 0
            cols_out[new_cid] = raw_med.astype(float)
            L_crop[comp_4x] = new_cid
            stats['dropout_px_4x'] += int(comp_4x.sum())
            stats['color_fixes'] += 1

    return L_out, cols_out, stats
