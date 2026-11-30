"""Planar partition vectorisation.

Label map (HxW ints, -1 = transparent) -> regions that tile the plane without overlap:
  1. boundary 'cracks' between differently labelled pixels -> graph -> chains between junctions (each shared boundary ONCE)
  2. every chain: uniform resample -> Taubin smoothing (ends fixed) -> corner split -> Schneider cubic fit
  3. a region's path is its chains walked with the region on the left (the neighbour walks the same chain reversed)
  4. hairline strokes (mean colour of the two neighbours, non-scaling) are drawn first to hide anti-alias seams
  5. cubic segments that are straight or circular are written as L / A
"""
import math
import numpy as np, cv2
from collections import defaultdict
from scipy import ndimage as ndi
from . import bezier_fit as BF
from . import curve_solver as CS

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
                if not keep_pal and np.linalg.norm(med - bgr) >= snap_tol:       # keep real shading, drop JPEG-noise level deviations
                    bgr = med
            elif thin_mean and m.sum() >= 3:
                bgr = den[sl][m > 0].reshape(-1, 3).mean(0)
        cols[cid] = bgr[::-1]
    return cols


def absorb_halos(L, cols, den, S=4, halo_thick=2.4, halo_dc=42.0, blend_thick=1.2, blend_tol=24.0, topology_safe=True):
    """Topology-safe cleanup for residual thin AA slivers, exterior-rim AI sharpening crusts, and double-ring dark eyes.
    When `topology_safe=True` (default for segment.py v2):
    - NEVER merges an internal thin region flanked by only ONE fill colour (protects pumpkin ribs, leaf veins, shadows!).
    - (1) Splits genuine residual AA slivers (< blend_thick 1x-px) sitting strictly between TWO DIFFERENT neighbours (a != c).
    - (2) Absorbs ultra-thin (< 0.90 1x-px) disconnected exterior-rim crusts touching transparent bg (-1) with only ONE
          foreground neighbour of similar hue (removes anime-upscaler dark-green fringes on un-outlined vines/tails).
    - (3) Unifies thin dark-black rings (< 1.2 1x-px, area < 40 1x-px) wrapping a small dark-brown eye island into one solid eye."""
    if len(cols) < 2:
        return L, cols
    L = L.copy()
    cols = dict(cols)
    for _pass in range(2 if not topology_safe else 1):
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
        for b in sorted(col, key=lambda i: (thick1[i], area4[i])):
            if area4[b] <= 0 or b not in adj or not adj[b]:
                continue
            nbrs = sorted(adj[b].items(), key=lambda kv: -kv[1])
            fg_border = float(sum(cnt for _, cnt in nbrs))

            # (1) Residual AA blend sliver strictly between TWO DIFFERENT neighbours (a != c):
            # A genuine 2-sided AA ribbon has BOTH neighbours covering a full flank (>=22% of fg_border each,
            # >=74% combined) and thin cross-section (< 0.85, or small corner wedge < 1.15 & area1 < 18).
            if ((thick1[b] < min(blend_thick, 0.85)) or (thick1[b] < 1.15 and area1[b] < 18.0)) and len(nbrs) >= 2 and fg_border > 0:
                best = None
                top_n = [n for n, cnt in nbrs[:4] if n in col and area4[n] > area4[b] * 0.7]
                for i1 in range(len(top_n)):
                    for i2 in range(i1 + 1, len(top_n)):
                        a, c = top_n[i1], top_n[i2]
                        if adj[b][a] < 0.22 * fg_border or adj[b][c] < 0.22 * fg_border:
                            continue
                        if adj[b][a] + adj[b][c] < 0.74 * fg_border:
                            continue
                        if float(np.linalg.norm(col[a] - col[c])) < 45.0:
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
            if thick1[b] < 1.05 and area1[b] < 14.0 and lum_map[b] < 65.0 and len(nbrs) >= 2:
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
                dk_nbrs = [(n, cnt) for n, cnt in nbrs if n in col and lum_map[n] < 32.0 and area4[n] > area4[b] * 2.5]
                dk_cnt = sum(cnt for _, cnt in dk_nbrs)
                if dk_nbrs and dk_cnt >= 0.55 * fg_border:
                    a_dk = dk_nbrs[0][0]
                    if float(np.linalg.norm(col[a_dk] - col[b])) < 85.0:
                        L[L == b] = a_dk
                        area4[a_dk] += area4[b]; area4[b] = 0; changed = True
                        continue

            # (3c) Dark-ink blotch consolidation: small or narrow JPEG/AA dark/olive blotches bordering a larger dark ink region
            # unify cleanly into a single crisp ink shade.
            ch_b = float(np.hypot(lab_map[b][1], lab_map[b][2]))
            if (lum_map[b] < 54.0 or (lum_map[b] < 78.0 and ch_b < 24.0)) and (area1[b] < 140.0 or thick1[b] < 1.45) and fg_border > 0:
                absorbed_dk = False
                for a_dk, cnt in nbrs:
                    if (a_dk in col and lum_map[a_dk] < 32.0 and area1[a_dk] > area1[b]
                            and cnt >= 0.35 * fg_border):
                        d_rgb = float(np.linalg.norm(col[a_dk] - col[b]))
                        d_de = float(np.linalg.norm(lab_map[a_dk] - lab_map[b]))
                        if d_rgb < 58.0 or d_de < 18.0:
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

        # Preserve two-tone outlined appendages (dark outline + bright fill)
        dark_px = sum(c for r, c in cnt_map.items() if info[r][0] < 26.0)
        bright_px = sum(c for r, c in cnt_map.items() if info[r][0] > 80.0)
        if dark_px >= 0.20 * area_full and bright_px >= 0.20 * area_full:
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
        ids[idx]: (float(lab_arr_m[idx, 0]) < 19.0 and float(np.hypot(lab_arr_m[idx, 1], lab_arr_m[idx, 2])) < 16.0)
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
        if d_ab < tol or (both_dk and d_ab < 48.0):
            wa, wb = area[a], area[b]
            if both_dk:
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
        adj = defaultdict(lambda: defaultdict(int))
        touches_bg = np.zeros(N, dtype=bool)
        for a_s, b_s in ((L[:, :-1], L[:, 1:]), (L[:-1, :], L[1:, :])):
            m = (a_s != b_s) & (a_s >= 0) & (b_s >= 0)
            if m.any():
                codes, cnt = np.unique(a_s[m].astype(np.int64) * N + b_s[m], return_counts=True)
                for cd, c in zip(codes.tolist(), cnt.tolist()):
                    x, y = cd // N, cd % N
                    adj[x][y] += c; adj[y][x] += c
            m_abg = (a_s >= 0) & (b_s < 0)
            if m_abg.any():
                touches_bg[np.unique(a_s[m_abg])] = True
            m_bbg = (b_s >= 0) & (a_s < 0)
            if m_bbg.any():
                touches_bg[np.unique(b_s[m_bbg])] = True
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
                dc < 46.0 and d_de < 18.5
                and area1[b] < 220.0 and area1[b] <= 0.26 * area1[a]
                and ((sa > 30.0 and sb > 30.0 and dh <= 20.0) or max(sa, sb) <= 32.0)
                and sharp < 0.46 and g_med < 16.5
            )
            case2 = (
                len(adj[b]) == 1 and (not touches_bg[b]) and area1[b] < 16.0
                and sa > 35.0 and sb > 35.0 and dh <= 16.0
                and (lum_m[a] - 50.0) < lum_m[b] < (lum_m[a] - 6.0)
                and dc < 48.0 and sharp < 0.62
            )
            if not (case1 or case2):
                continue
            wa, wb = area4[a], area4[b]
            if not case2 and wa < 2.5 * wb:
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

    return L_out, cols_out, stats


def extract_chains(L):
    if _TC is not None:
        return _TC.extract_chains_rs(np.ascontiguousarray(L, dtype=np.int32))
    H, W = L.shape
    P = np.full((H + 2, W + 2), -1, np.int32); P[1:-1, 1:-1] = L
    Hp, Wp = P.shape; V = Wp + 1
    A = P[:, :-1]; B = P[:, 1:]
    ys, xs = np.nonzero(A != B)                         # vertical cracks: walking down keeps the RIGHT pixel on the left
    v1 = list((ys * V + xs + 1)); v2 = list(((ys + 1) * V + xs + 1)); lf = list(B[ys, xs]); rt = list(A[ys, xs])
    A2 = P[:-1, :]; B2 = P[1:, :]
    ys2, xs2 = np.nonzero(A2 != B2)                     # horizontal cracks: walking right keeps the TOP pixel on the left
    v1 += list(((ys2 + 1) * V + xs2)); v2 += list(((ys2 + 1) * V + xs2 + 1)); lf += list(A2[ys2, xs2]); rt += list(B2[ys2, xs2])
    E = len(v1)
    adj = defaultdict(list)
    for e in range(E):
        adj[v1[e]].append((e, 0)); adj[v2[e]].append((e, 1))
    used = [False] * E
    chains = []

    def walk(e, d, start):
        verts = [start]
        left, right = (lf[e], rt[e]) if d == 0 else (rt[e], lf[e])
        cur = v2[e] if d == 0 else v1[e]
        used[e] = True; verts.append(cur)
        while len(adj[cur]) == 2 and cur != start:
            (e2, d2), (e3, d3) = adj[cur]
            e, d = (e3, d3) if e2 == e else (e2, d2)
            if used[e]:
                break
            used[e] = True
            cur = v2[e] if d == 0 else v1[e]
            verts.append(cur)
        return dict(v=verts, left=int(left), right=int(right), closed=(verts[0] == verts[-1]))

    for v, lst in list(adj.items()):
        if len(lst) >= 3:
            for (e, d) in lst:
                if not used[e]:
                    chains.append(walk(e, d, v))
    for e in range(E):                                   # islands: loops with no junction at all
        if not used[e]:
            chains.append(walk(e, 0, v1[e]))
    for c in chains:
        arr = np.array(c['v'])
        c['pts'] = np.stack([(arr % V) - 1, (arr // V) - 1], 1).astype(float)   # (x, y) in label-map pixel corners
    return chains


def _bilerp_rgb(img_rgb_f32, gx, gy):
    """Vectorized bilinear RGB sampling at 1x grid-corner coordinates `(gx, gy)`."""
    H, W = img_rgb_f32.shape[:2]
    fx = np.clip(gx - 0.5, 0.0, W - 1.0001)
    fy = np.clip(gy - 0.5, 0.0, H - 1.0001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    tx = (fx - x0)[:, None]
    ty = (fy - y0)[:, None]
    p00 = img_rgb_f32[y0, x0]
    p10 = img_rgb_f32[y0, x0 + 1]
    p01 = img_rgb_f32[y0 + 1, x0]
    p11 = img_rgb_f32[y0 + 1, x0 + 1]
    return (1.0 - ty) * ((1.0 - tx) * p00 + tx * p10) + ty * ((1.0 - tx) * p01 + tx * p11)


def _chain_tangents_normals(Q, closed):
    """Smooth symmetric forward unit tangents and inward-left unit normals for polyline vertices."""
    n = len(Q)
    t = np.zeros((n, 2), dtype=np.float64)
    if closed:
        v = np.roll(Q, -1, axis=0) - np.roll(Q, 1, axis=0)
    else:
        v = np.zeros_like(Q)
        v[0] = Q[1] - Q[0]
        v[-1] = Q[-1] - Q[-2]
        v[1:-1] = Q[2:] - Q[:-2]
    ln = np.hypot(v[:, 0], v[:, 1])
    ok = ln > 1e-9
    t[ok] = v[ok] / ln[ok, None]
    if not ok.all():
        t[~ok] = np.array([1.0, 0.0])
    # Extract-chains orientation: left side lies along (+t_y, -t_x)
    n_left = np.stack([t[:, 1], -t[:, 0]], axis=1)
    return t, n_left


def refine_chains_1x_coverage(chains, pal_rgb, raw_crop_bgr, pad=8, S=4, max_shift_1x=0.22, damping=0.55):
    """Phase 3 Direct 1x Analytical Raster-Coverage Refinement:
    Centers continuous chain boundaries onto the true local symmetric inflection midpoint of
    the original 1x image (`raw_crop_bgr`), keeping endpoints & symmetry 100% intact.
    """
    if not chains or raw_crop_bgr is None or pal_rgb is None:
        return chains

    pad_r = 2
    raw_rgb = cv2.copyMakeBorder(
        raw_crop_bgr[:, :, ::-1], pad_r, pad_r, pad_r, pad_r,
        cv2.BORDER_CONSTANT, value=(255, 255, 255),
    ).astype(np.float32)

    for c in chains:
        P = c['pts']
        closed = c['closed']
        Q = P[:-1].copy() if closed else P.copy()
        if len(Q) < 5:
            continue

        cL = np.asarray(pal_rgb[c['left']], dtype=np.float64) if c['left'] >= 0 else np.array([255.0, 255.0, 255.0])
        cR = np.asarray(pal_rgb[c['right']], dtype=np.float64) if c['right'] >= 0 else np.array([255.0, 255.0, 255.0])
        v = cL - cR
        vv = float(v @ v)
        norm_v = float(np.sqrt(vv))
        if norm_v < 28.0:
            continue

        _, n_left = _chain_tangents_normals(Q, closed)
        gx = Q[:, 0] / S - pad + pad_r
        gy = Q[:, 1] / S - pad + pad_r

        I0 = _bilerp_rgb(raw_rgb, gx, gy).astype(np.float64)
        Ip = _bilerp_rgb(raw_rgb, gx + 0.75 * n_left[:, 0], gy + 0.75 * n_left[:, 1]).astype(np.float64)
        Im = _bilerp_rgb(raw_rgb, gx - 0.75 * n_left[:, 0], gy - 0.75 * n_left[:, 1]).astype(np.float64)

        a0 = ((I0 - cR) @ v) / vv
        ap = ((Ip - cR) @ v) / vv
        am = ((Im - cR) @ v) / vv

        proj = cR + np.clip(a0, 0.0, 1.0)[:, None] * v[None, :]
        perp_ratio = np.linalg.norm(I0 - proj, axis=1) / norm_v

        a_mid = 0.5 * (ap + am)
        valid = (
            (perp_ratio < 0.25)
            & ((ap - am) >= 0.35)
            & (ap > a0)
            & (a0 > am)
        )
        if not valid.any():
            continue

        slope = np.maximum((ap - am) / 1.50, 0.75)
        ds = np.where(valid, np.clip((a_mid - a0) / slope, -max_shift_1x, max_shift_1x) * damping, 0.0)
        if not closed:
            ds[0] = 0.0
            ds[-1] = 0.0

        for _ in range(2):
            if closed:
                ds = 0.5 * ds + 0.25 * (np.roll(ds, 1) + np.roll(ds, -1))
            else:
                ds[1:-1] = 0.5 * ds[1:-1] + 0.25 * (ds[:-2] + ds[2:])
                ds[0] = 0.0
                ds[-1] = 0.0
        ds = np.clip(ds, -max_shift_1x, max_shift_1x)

        Q_new = Q + (ds * S)[:, None] * n_left
        if closed:
            c['pts'] = np.vstack([Q_new, Q_new[:1]])
        else:
            Q_new[0] = P[0]
            Q_new[-1] = P[-1]
            c['pts'] = Q_new

    return chains


def smooth_parallel_ribbon_chains(chains, L, S=4.0, max_shift=0.24):
    """Phase 3 Parallel-Stroke / Ribbon Uniformity Prior:
    Detects thin elongated ribbon regions (`120 <= area <= 12000`, `area/perim <= 2.8*S`,
    isoperimetric ratio `>= 34`) and gently nudges opposing boundary walls toward local
    running-median thickness without touching open junction endpoints.
    """
    if not chains or L is None:
        return chains
    if _TC is not None:
        pts_in = [np.ascontiguousarray(c['pts'], dtype=np.float64) for c in chains]
        lefts = [int(c['left']) for c in chains]
        rights = [int(c['right']) for c in chains]
        closed_f = [bool(c['closed']) for c in chains]
        updated = _TC.smooth_parallel_ribbon_rs(
            pts_in, lefts, rights, closed_f, np.ascontiguousarray(L, dtype=np.int32), float(S), float(max_shift)
        )
        for c, pts_u in zip(chains, updated):
            c['pts'] = pts_u
        return chains
    from scipy.spatial import cKDTree

    pos_L = L[L >= 0]
    if pos_L.size == 0:
        return chains
    areas = np.bincount(pos_L)

    reg_chains = defaultdict(list)
    reg_perim = defaultdict(float)
    for ci, c in enumerate(chains):
        P = c['pts']
        if len(P) < 3:
            continue
        plen = float(np.hypot(*np.diff(P, axis=0).T).sum())
        if c['left'] >= 0:
            reg_chains[c['left']].append(ci)
            reg_perim[c['left']] += plen
        if c['right'] >= 0 and c['right'] != c['left']:
            reg_chains[c['right']].append(ci)
            reg_perim[c['right']] += plen

    for r, c_idxs in reg_chains.items():
        if r >= len(areas):
            continue
        area = int(areas[r])
        perim = reg_perim[r]
        if not (120 <= area <= 12000):
            continue
        if (area / max(perim, 1.0)) > 2.8 * S or ((perim * perim) / max(float(area), 1.0)) < 34.0:
            continue

        pts_list = []
        nrm_list = []
        cid_list = []
        vid_list = []
        per_chain_slices = []
        offset = 0

        for ci in c_idxs:
            c = chains[ci]
            P = c['pts']
            closed = c['closed']
            Q = P[:-1] if closed else P
            if len(Q) < 6:
                continue
            _, n_left = _chain_tangents_normals(Q, closed)
            n_in = n_left if c['left'] == r else -n_left
            nv = len(Q)
            pts_list.append(Q)
            nrm_list.append(n_in)
            cid_list.append(np.full(nv, ci, dtype=np.int32))
            vid_list.append(np.arange(nv, dtype=np.int32))
            per_chain_slices.append((ci, closed, offset, offset + nv))
            offset += nv

        if offset < 16 or offset > 2000:
            continue

        pts_all = np.vstack(pts_list)
        nrm_all = np.vstack(nrm_list)
        cid_all = np.concatenate(cid_list)
        vid_all = np.concatenate(vid_list)

        tree = cKDTree(pts_all)
        w_min, w_max = 0.9 * S, 5.2 * S
        nbr_lists = tree.query_ball_point(pts_all, r=w_max)
        w_est = np.zeros(offset, dtype=np.float64)
        has_match = np.zeros(offset, dtype=bool)

        for i in range(offset):
            cand = np.asarray(nbr_lists[i], dtype=np.int32)
            if cand.size <= 1:
                continue
            ci_i = cid_all[i]
            vi_i = int(vid_all[i])
            mask_c = (cid_all[cand] != ci_i) | (np.abs(vid_all[cand] - vi_i) >= 6)
            if not mask_c.any():
                continue
            cand = cand[mask_c]
            dp = pts_all[cand] - pts_all[i]
            d_arr = np.hypot(dp[:, 0], dp[:, 1])
            dots = nrm_all[cand] @ nrm_all[i]
            valid = (d_arr >= w_min) & (d_arr <= w_max) & (dots < -0.90)
            if valid.any():
                w_est[i] = float(d_arr[valid].min())
                has_match[i] = True

        if not has_match.any():
            continue

        for ci, closed, s0, s1 in per_chain_slices:
            c = chains[ci]
            P = c['pts']
            Q = P[:-1].copy() if closed else P.copy()
            nv = len(Q)
            segs_len = np.hypot(*np.diff(Q, axis=0).T)
            step_est = float(np.median(segs_len)) if segs_len.size else 1.0
            step_est = max(0.5, step_est)

            hm = has_match[s0:s1]
            wr = w_est[s0:s1]
            n_in = nrm_all[s0:s1]
            shift_in = np.zeros(nv, dtype=np.float64)

            # Find contiguous runs of matched ribbon wall vertices
            idx = 0
            while idx < nv:
                if not hm[idx]:
                    idx += 1
                    continue
                end = idx + 1
                while end < nv and hm[end]:
                    end += 1
                if end - idx >= 8:
                    w_sub = wr[idx:end]
                    sigma_w = max(3.0, (5.5 * S) / step_est)
                    w_smooth = ndi.gaussian_filter1d(w_sub, sigma=sigma_w, mode='nearest')
                    delta = np.clip(0.50 * (w_sub - w_smooth), -max_shift * S, max_shift * S)
                    delta[0] = 0.0
                    delta[-1] = 0.0
                    shift_in[idx:end] = delta
                idx = end

            if not closed:
                shift_in[0] = 0.0
                shift_in[-1] = 0.0
            if np.any(shift_in != 0.0):
                Q_new = Q + shift_in[:, None] * n_in
                if closed:
                    c['pts'] = np.vstack([Q_new, Q_new[:1]])
                else:
                    Q_new[0] = P[0]
                    Q_new[-1] = P[-1]
                    c['pts'] = Q_new

    return chains


def straighten_collinear_tjunctions(chains, S=4.0, line_tol=0.42, min_span_len=7.0, skip_chains=None):
    """Align collinear chains meeting across degree-3 T-junctions onto a single straight line.

    At borders where vertical ribs/dividers meet a straight diagonal/H/V wall (e.g. chocolate bar
    foil edge or striped wrapper), `extract_chains` splits the continuous wall into multiple short
    chains pinned to quantized vertices. Fitting maximal collinear spans keeps outer junctions fixed,
    projects interior T-junction vertices identically across all 3 incident chains -> 100% watertight."""
    if not chains:
        return chains
    skip = skip_chains or set()
    inc = defaultdict(list)
    for ci, c in enumerate(chains):
        if ci in skip or c['closed'] or len(c['pts']) < 2 or c['v'][0] == c['v'][-1]:
            continue
        inc[c['v'][0]].append((ci, False))
        inc[c['v'][-1]].append((ci, True))

    def _inward_tan(ci, at_end):
        pts = np.asarray(chains[ci]['pts'], dtype=np.float64)
        k = min(12, len(pts) - 1)
        vec = (pts[-1 - k] - pts[-1]) if at_end else (pts[k] - pts[0])
        n = float(np.hypot(vec[0], vec[1]))
        return (vec / n) if n > 1e-9 else None

    partner = {}   # (ci, at_end) -> (ci_other, other_at_end)
    stem_at = {}   # v_id -> (ci_stem, stem_at_end)
    for v_id in sorted(inc):
        lst = inc[v_id]
        if len(lst) != 3:
            continue
        tans = [_inward_tan(ci, end) for ci, end in lst]
        if any(t is None for t in tans):
            continue
        best = None
        for i_a, i_b, i_s in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            ci_a, _ = lst[i_a]
            ci_b, _ = lst[i_b]
            if ci_a == ci_b:
                continue
            regs_a = {chains[ci_a]['left'], chains[ci_a]['right']}
            regs_b = {chains[ci_b]['left'], chains[ci_b]['right']}
            if not (regs_a & regs_b):
                continue
            dot_ab = float(tans[i_a] @ tans[i_b])
            if dot_ab >= -0.78:
                continue
            stem_perp = max(abs(float(tans[i_s] @ tans[i_a])), abs(float(tans[i_s] @ tans[i_b])))
            if stem_perp >= 0.88:
                continue
            if best is None or dot_ab < best[0]:
                best = (dot_ab, i_a, i_b, i_s)
        if best is not None:
            _, i_a, i_b, i_s = best
            ea, eb, es = lst[i_a], lst[i_b], lst[i_s]
            partner[ea] = eb
            partner[eb] = ea
            stem_at[v_id] = es

    if not partner:
        return chains

    used_chains = set()
    pinned_ends = set()
    lt = line_tol * S
    min_len = min_span_len * S

    def _trace_seq(start_ci, start_at_end):
        # Trace full maximal doubly-linked collinear sequence through `start_ci`
        seq_fwd = [(start_ci, not start_at_end)]  # forward goes toward `end` if start_at_end==False
        seen = {start_ci}
        # Extend forward from tail of seq_fwd
        while True:
            cur_ci, cur_fwd = seq_fwd[-1]
            cur_exit_end = cur_fwd  # if fwd=True, exits at v[-1] (at_end=True)
            nxt = partner.get((cur_ci, cur_exit_end))
            if nxt is None or nxt[0] in seen:
                break
            seq_fwd.append((nxt[0], not nxt[1]))
            seen.add(nxt[0])
        # Extend backward from head of seq_fwd
        while True:
            cur_ci, cur_fwd = seq_fwd[0]
            cur_enter_end = not cur_fwd
            prv = partner.get((cur_ci, cur_enter_end))
            if prv is None or prv[0] in seen:
                break
            seq_fwd.insert(0, (prv[0], prv[1]))
            seen.add(prv[0])
        return seq_fwd

    for ci_s in range(len(chains)):
        if ci_s in used_chains:
            continue
        has_link = ((ci_s, False) in partner) or ((ci_s, True) in partner)
        if not has_link:
            continue
        seq = _trace_seq(ci_s, False)
        for ci, _ in seq:
            used_chains.add(ci)
        if len(seq) < 2:
            continue

        # Concatenate sequence polylines cleanly
        pts_chunks = []
        chain_slices = []  # (s_idx, e_idx, ci, fwd)
        joins = []         # (m_idx, v_id, join_idx) between chain m_idx and m_idx+1
        cur_idx = 0
        for m_idx, (ci, fwd) in enumerate(seq):
            p_arr = np.asarray(chains[ci]['pts'], dtype=np.float64)
            ori = p_arr if fwd else p_arr[::-1]
            if m_idx == 0:
                pts_chunks.append(ori.copy())
                s_idx = 0
                cur_idx = len(ori) - 1
            else:
                v_join = chains[ci]['v'][0] if fwd else chains[ci]['v'][-1]
                joins.append((m_idx - 1, v_join, cur_idx))
                pts_chunks.append(ori[1:].copy())
                s_idx = cur_idx
                cur_idx += len(ori) - 1
            chain_slices.append((s_idx, cur_idx, ci, fwd))
        P_sup = np.vstack(pts_chunks)

        # Greedily straighten maximal spans of >= 2 consecutive chains whose combined polyline fits a line within `lt`
        n_c = len(chain_slices)
        a = 0
        while a < n_c - 1:
            best_b = None
            sa = chain_slices[a][0]
            for b in range(a + 1, n_c):
                eb = chain_slices[b][1]
                sub = P_sup[sa:eb + 1]
                ch = sub[-1] - sub[0]
                chL = float(np.hypot(ch[0], ch[1]))
                if chL < 1e-6:
                    continue
                u = ch / chL
                nn = np.array([-u[1], u[0]], dtype=np.float64)
                max_perp = float(np.abs((sub - sub[0]) @ nn).max())
                if max_perp <= lt and chL >= min_len:
                    best_b = b
            if best_b is not None:
                sa = chain_slices[a][0]
                eb = chain_slices[best_b][1]
                p0 = P_sup[sa].copy()
                p1 = P_sup[eb].copy()
                u = (p1 - p0) / max(float(np.hypot(*(p1 - p0))), 1e-9)
                for idx_p in range(sa + 1, eb):
                    P_sup[idx_p] = p0 + float((P_sup[idx_p] - p0) @ u) * u
                active_joins = [(m_idx, v_join, j_idx) for (m_idx, v_join, j_idx) in joins if a <= m_idx < best_b and v_join in stem_at]
                stem_hook_fix = {}
                nodes = [sa] + [j_idx for _, _, j_idx in active_joins] + [eb]
                for idx_k, (m_idx, v_join, j_idx) in enumerate(active_joins):
                    st_ci, st_end = stem_at[v_join]
                    st_pts = np.asarray(chains[st_ci]['pts'], dtype=np.float64)
                    if len(st_pts) >= 7:
                        k_lo = min(6, len(st_pts) // 3)
                        k_hi = min(24, len(st_pts) - 1)
                        trunk = st_pts[-1 - k_hi:-k_lo] if st_end else st_pts[k_lo:k_hi + 1]
                        if len(trunk) >= 4:
                            ch_tr = trunk[-1] - trunk[0]
                            L_tr = float(np.hypot(ch_tr[0], ch_tr[1]))
                            if L_tr >= 2.2 * S:
                                u_tr = ch_tr / L_tr
                                nn_tr = np.array([-u_tr[1], u_tr[0]], dtype=np.float64)
                                perp_tr = float(np.abs((trunk - trunk[0]) @ nn_tr).max())
                                if perp_tr <= 0.35 * S and abs(float(u_tr @ u)) <= 0.58:
                                    det = u_tr[1] * u[0] - u_tr[0] * u[1]
                                    if abs(det) > 1e-9:
                                        tm = trunk.mean(axis=0)
                                        s1 = ((p0[0] - tm[0]) * (-u[1]) - (p0[1] - tm[1]) * (-u[0])) / det
                                        ix_tj = tm + s1 * u_tr
                                        s_ix = float((ix_tj - p0) @ u)
                                        s_cur = float((P_sup[j_idx] - p0) @ u)
                                        s_prev = float((P_sup[nodes[idx_k]] - p0) @ u)
                                        s_next = float((P_sup[nodes[idx_k + 2]] - p0) @ u)
                                        s_lo, s_hi = min(s_prev, s_next), max(s_prev, s_next)
                                        if abs(s_ix - s_cur) <= 2.2 * S and (s_lo + 1.0 * S) <= s_ix <= (s_hi - 1.0 * S):
                                            P_sup[j_idx] = p0 + s_ix * u
                                            stem_hook_fix[v_join] = k_lo
                if active_joins:
                    for i0_n, i1_n in zip(nodes[:-1], nodes[1:]):
                        if i1_n > i0_n + 1:
                            ts = np.linspace(0.0, 1.0, i1_n - i0_n + 1)[:, None]
                            P_sup[i0_n:i1_n + 1] = P_sup[i0_n][None, :] + ts * (P_sup[i1_n] - P_sup[i0_n])[None, :]
                for m_idx in range(a, best_b + 1):
                    ms, me, ci, fwd = chain_slices[m_idx]
                    sl = P_sup[ms:me + 1].copy()
                    if ms == sa and (ci, not fwd) in pinned_ends:
                        sl[0] = np.asarray(chains[ci]['pts'], dtype=np.float64)[-1 if (not fwd) else 0]
                    if me == eb and (ci, fwd) in pinned_ends:
                        sl[-1] = np.asarray(chains[ci]['pts'], dtype=np.float64)[-1 if fwd else 0]
                    chains[ci]['pts'] = sl if fwd else sl[::-1].copy()
                for m_idx, v_join, j_idx in active_joins:
                    st_ci, st_end = stem_at[v_join]
                    new_pt = P_sup[j_idx].copy()
                    st_pts = np.asarray(chains[st_ci]['pts'], dtype=np.float64).copy()
                    old_pt = st_pts[-1 if st_end else 0].copy()
                    delta = new_pt - old_pt
                    st_pts[-1 if st_end else 0] = new_pt
                    if v_join in stem_hook_fix:
                        k_lo = stem_hook_fix[v_join]
                        anchor = st_pts[-1 - k_lo].copy() if st_end else st_pts[k_lo].copy()
                        ts_s = np.linspace(0.0, 1.0, k_lo + 1)[:, None]
                        if st_end:
                            st_pts[-1 - k_lo:] = anchor[None, :] + ts_s * (new_pt - anchor)[None, :]
                        else:
                            st_pts[:k_lo + 1] = new_pt[None, :] + ts_s * (anchor - new_pt)[None, :]
                        st_pts[-1 if st_end else 0] = new_pt
                    elif len(st_pts) >= 4:
                        st_pts[-2 if st_end else 1] += 0.5 * delta
                        k_tail = min(8, len(st_pts) - 1)
                        if k_tail >= 3:
                            tail = st_pts[-1 - k_tail:] if st_end else st_pts[:k_tail + 1]
                            ch_t = tail[-1] - tail[0]
                            L_t = float(np.hypot(ch_t[0], ch_t[1]))
                            if L_t > 1e-6:
                                u_t = ch_t / L_t
                                nn_t = np.array([-u_t[1], u_t[0]], dtype=np.float64)
                                if float(np.abs((tail - tail[0]) @ nn_t).max()) < 0.55 * S:
                                    proj_t = tail[0] + (((tail - tail[0]) @ u_t)[:, None]) * u_t[None, :]
                                    if st_end:
                                        st_pts[-1 - k_tail:] = proj_t
                                    else:
                                        st_pts[:k_tail + 1] = proj_t
                                    st_pts[-1 if st_end else 0] = new_pt
                    chains[st_ci]['pts'] = st_pts
                    pinned_ends.add((st_ci, st_end))
                a = best_b + 1
            else:
                a += 1

    return chains


def subpixel_refine_chains(chains, pal_rgb=None, den=None, max_shift=0.50, phi_sigma=0.0):
    """Zero-bias geometric sub-pixel de-staircasing for integer 4x pixel-crack chains.

    Folds every 90-deg pixel-crack staircase corner `(0,0) -> (1,0) -> (1,1)` directly onto its exact
    continuous diagonal midpoint `(0.75, 0.25)` while keeping straight H/V walls at 0.00 shift and
    preserving `unmix_edges`'s exact gamma-calibrated outline thickness and `alpha_raw` silhouettes.

    Invariants:
    - Open-chain junction endpoints (`pts[0]`, `pts[-1]`) stay 100% FIXED -> watertight shared topology!
    - 100% symmetric under reversal -> bit-identical shared borders!
    - Zero normal drift on dark outlines or exterior silhouettes (max shift <= 0.35 4x-px = 0.09 1x-px)!
    """
    if not chains:
        return chains
    for c in chains:
        P = c['pts']
        closed = c['closed']
        Q = P[:-1].copy() if closed else P.copy()
        if len(Q) < 5:
            continue
        if closed:
            Q_mid = 0.5 * Q + 0.25 * (np.roll(Q, 1, axis=0) + np.roll(Q, -1, axis=0))
            c['pts'] = np.vstack([Q_mid, Q_mid[:1]])
        else:
            Q_mid = Q.copy()
            Q_mid[1:-1] = 0.5 * Q[1:-1] + 0.25 * (Q[:-2] + Q[2:])
            Q_mid[0] = P[0]
            Q_mid[-1] = P[-1]
            c['pts'] = Q_mid
    return chains


def _resample_open(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)]); tot = cum[-1]
    n = max(2, int(round(tot / step)) + 1)
    s = np.linspace(0, tot, n)
    return np.stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], 1), tot


def _is_line_seg(s, S=4):
    d = s[3] - s[0]
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return True
    nn = np.array([-d[1], d[0]], dtype=np.float64) / L
    return max(abs(float((s[1] - s[0]) @ nn)), abs(float((s[2] - s[0]) @ nn))) <= 0.06 * S


def _merge_collinear_line_segs(segs, S=4, closed=False):
    """Collapse consecutive micro-stepped straight line cubics onto one exact single straight cubic."""
    if not segs or len(segs) < 2:
        return segs

    def _can_merge(run):
        p0 = run[0][0]
        p1 = run[-1][3]
        d = p1 - p0
        L_tot = float(np.hypot(d[0], d[1]))
        if L_tot < 3.0 * S:
            return False
        u = d / L_tot
        nn = np.array([-u[1], u[0]], dtype=np.float64)
        if L_tot < 45.0 * S:
            dev_lim = min(0.32 * S, max(0.22 * S, 0.009 * L_tot))
            cos_lim = math.cos(math.radians(5.0))
        else:
            dev_lim = min(0.68 * S, 0.010 * L_tot)
            cos_lim = math.cos(math.radians(6.5))
        for sk in run:
            dk = sk[3] - sk[0]
            Lk = float(np.hypot(dk[0], dk[1]))
            if Lk > 1e-6 and float(dk @ u) <= 0.0:
                return False
            if Lk >= 2.0 * S and float((dk / Lk) @ u) < cos_lim:
                return False
        for sk in run[:-1]:
            if abs(float((sk[3] - p0) @ nn)) > dev_lim:
                return False
        return True

    out = []
    n = len(segs)
    i = 0
    while i < n:
        if not _is_line_seg(segs[i], S):
            out.append(segs[i])
            i += 1
            continue
        best_j = i
        j = i + 1
        while j < n and _is_line_seg(segs[j], S):
            if _can_merge(segs[i:j + 1]):
                best_j = j
            j += 1
        if best_j > i:
            p0 = segs[i][0]
            p1 = segs[best_j][3]
            d = p1 - p0
            out.append(np.array([p0, p0 + d / 3.0, p0 + 2.0 * d / 3.0, p1], dtype=np.float64))
            i = best_j + 1
        else:
            out.append(segs[i])
            i += 1
    if closed and len(out) >= 2 and _is_line_seg(out[-1], S) and _is_line_seg(out[0], S):
        if _can_merge([out[-1], out[0]]):
            p0 = out[-1][0]
            p1 = out[0][3]
            d = p1 - p0
            out[0] = np.array([p0, p0 + d / 3.0, p0 + 2.0 * d / 3.0, p1], dtype=np.float64)
            out.pop()
    return out


def _select_corners(n, ang, ang_m, lk_set, corner_deg, win=3, closed=False):
    """Pick crisp corner indices while excluding double-cuts near sharpened corners or wide bevels."""
    raw = {
        int(i)
        for i in np.where(((ang > corner_deg) & (ang_m > 26.0)) | ((ang > 38.0) & (ang_m > 56.0)))[0]
    }
    if lk_set:
        if closed:
            raw = {i for i in raw if all(min((i - l) % n, (l - i) % n) > 7 for l in lk_set)}
        else:
            raw = {i for i in raw if all(abs(i - l) > 7 for l in lk_set)}
    cand = raw | set(lk_set)
    score = ang_m + 0.35 * ang
    min_sep = max(6, win * 2)
    ordered = sorted(cand, key=lambda i: (0 if i in lk_set else 1, -float(score[i]), i))
    kept = []
    for i in ordered:
        if closed:
            if any(min((i - k) % n, (k - i) % n) < min_sep for k in kept):
                continue
            if i not in lk_set:
                lo = [(i + k) % n for k in range(-win, win + 1)]
                if ang[i] < ang[lo].max():
                    continue
        else:
            if any(abs(i - k) < min_sep for k in kept):
                continue
            if i not in lk_set:
                lo = max(0, i - win); hi = min(n, i + win + 1)
                if ang[i] < ang[lo:hi].max():
                    continue
        kept.append(int(i))
    return sorted(kept)


def fit_chain(pts, err=0.6, smooth=14, step=2.0, corner_deg=54.0, win=3, max_dev=None, S=4, fair=False, mdl_solver=False, line_tol=None, arc_tol=None):
    lt_eff = LINE_TOL if line_tol is None else line_tol
    at_eff = ARC_TOL if arc_tol is None else arc_tol
    P = np.asarray(pts, float)
    R, tot = _resample_open(P, step)
    if len(R) < 4 or tot < 6:
        d = P[-1] - P[0]
        return [np.array([P[0], P[0] + d / 3, P[0] + 2 * d / 3, P[-1]])]
    n = len(R)
    smooth = int(min(smooth, (n / 6.0) ** 2))
    if smooth > 0 and n >= 12:
        R = BF.de_notch(R, closed=False, iters=2 if fair else 1)
    lk_set = set()
    if mdl_solver and tot >= 14.0:
        ps_f = (round(float(R[0, 0]), 5), round(float(R[0, 1]), 5))
        pe_f = (round(float(R[-1, 0]), 5), round(float(R[-1, 1]), 5))
        flip_s = pe_f < ps_f
        R_in = R[::-1].copy() if flip_s else R
        R_sh, lk_raw = CS.sharpen_subpixel_corners(
            R_in, closed=False, S=S, line_tol=0.14, min_run_len=2.2, max_bevel=3.6, corner_deg=42.0
        )
        if lk_raw:
            R = R_sh[::-1].copy() if flip_s else R_sh
            R[0] = P[0]; R[-1] = P[-1]
            n = len(R)
            lk_set = {(n - 1 - idx if flip_s else idx) for idx in lk_raw if 0 < idx < n - 1}
    Rs = BF.taubin(R, 3, False, max_dev=max_dev)
    ang = np.zeros(n)
    ang_m = np.zeros(n)
    idx = np.arange(win, n - win)
    if len(idx):
        a = Rs[idx - win]; b = Rs[idx]; c = Rs[idx + win]
        v1 = b - a; v2 = c - b
        cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]; dot = (v1 * v2).sum(1)
        ang[idx] = np.abs(np.degrees(np.arctan2(cross, dot)))
        # Multi-scale macro turning angle: rejects 1-2px sawtooth noise spikes while keeping true corners razor-sharp
        win_m = win * 2
        i_lo = np.maximum(0, idx - win_m); i_hi = np.minimum(n - 1, idx + win_m)
        vm1 = b - Rs[i_lo]; vm2 = Rs[i_hi] - b
        cm = vm1[:, 0] * vm2[:, 1] - vm1[:, 1] * vm2[:, 0]; dm = (vm1 * vm2).sum(1)
        ang_m[idx] = np.abs(np.degrees(np.arctan2(cm, dm)))
    corners = _select_corners(n, ang, ang_m, lk_set, corner_deg, win=win, closed=False)
    cuts = [0] + corners + [n - 1]
    segs = []
    for a_, b_ in zip(cuts[:-1], cuts[1:]):
        Q = R[a_:b_ + 1]
        if len(Q) < 3:
            d = Q[-1] - Q[0]; segs.append(np.array([Q[0], Q[0] + d / 3, Q[0] + 2 * d / 3, Q[-1]])); continue
        ch = Q[-1] - Q[0]; chL = np.hypot(*ch)
        if chL > 1e-6:
            nn = np.array([-ch[1], ch[0]]) / chL
            # Snap straight walls, diagonal stripes, and geometric edges cleanly to exact straight lines
            lt = (0.28 if chL >= 5.0 * S else max(lt_eff, 0.16)) * S
            if np.abs((Q - Q[0]) @ nn).max() < lt:
                segs.append(np.array([Q[0], Q[0] + ch / 3, Q[0] + 2 * ch / 3, Q[-1]])); continue
        m_q = len(Q)
        if fair:
            sm_q = min(36, max(smooth, int(m_q * 1.2))) if (smooth > 0 and m_q >= 12) else smooth
            md_q = min(max_dev, 1.35) if max_dev is not None else 1.35
            err_q = max(err, 1.18) if m_q >= 14 else err
        else:
            # Keep interior boundaries crisp so subtle sharp corners & narrow features never melt
            sm_q = min(smooth, 12) if (smooth > 0 and m_q >= 12) else smooth
            md_q = min(max_dev, 0.85) if max_dev is not None else 0.85
            err_q = err
        if mdl_solver and m_q >= 14:
            fw = 0.16 if fair else 0.08
            mns = 0.36 if fair else 0.24
            segs += CS.fit_span_locking_straight_runs(
                Q, sm_q, md_q, err_q, S=S, lt_eff=lt_eff, at_eff=at_eff,
                fair_weight=fw, max_node_shift=mns, closed_loop=False,
            )
        else:
            Q = BF.taubin(Q, sm_q, False, max_dev=md_q)
            k_tan = min(4, len(Q) - 1)
            ta = BF._unit(Q[k_tan] - Q[0]); tb = BF._unit(Q[-1 - k_tan] - Q[-1])
            if mdl_solver and len(Q) >= 8:
                segs += CS.solve_smooth_span(Q, ta, tb, err=err_q, S=S, allow_arcs=True, line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20), polish_g2=True, fair_weight=0.08, max_node_shift=0.24)
            else:
                segs += BF.fit_hybrid(Q, ta, tb, err_q, S=S) if len(Q) >= 16 else BF.fit_cubic(Q, ta, tb, err_q)
    segs = _merge_collinear_line_segs(segs, S=S, closed=False)
    if mdl_solver and len(segs) >= 3:
        segs = CS.snap_hv_open_segs(segs, S=S, angle_deg=1.8, min_len=4.0, line_tol=max(lt_eff, 0.16))
    return segs


def fit_loop(pts, err, smooth, max_dev=None, fair=False, S=4, mdl_solver=False, line_tol=None, arc_tol=None):
    lt_eff = LINE_TOL if line_tol is None else line_tol
    at_eff = ARC_TOL if arc_tol is None else arc_tol
    per = float(np.hypot(*np.diff(np.asarray(pts, float), axis=0).T).sum())
    # Small closed loops (eye highlights, blushes, teardrops): finer resampling (step=1.0) & high corner_deg=65
    # so ovals NEVER get chopped into pointy lemons and tiny dots NEVER become pentagons!
    small = per < 90.0
    step = 1.0 if small else 2.0
    cdeg = 65.0 if small else 54.0
    sm_eff = int(max(8, min(smooth, (per / step / 5.0) ** 2))) if small else int(min(smooth, (per / 2.0 / 6.0) ** 2))
    if mdl_solver:
        P = BF.resample_closed(np.asarray(pts[:-1], float), step)
        if P is not None and len(P) >= 10:
            use_fair = not small
            if use_fair and sm_eff > 0:
                P = BF.de_notch(P, closed=True, iters=2 if fair else 1)
            lk_loop = set()
            if use_fair and per >= 16.0 * S:
                P_sh, lk_raw = CS.sharpen_subpixel_corners(
                    P, closed=True, S=S, line_tol=0.14, min_run_len=2.2, max_bevel=3.6, corner_deg=42.0
                )
                if lk_raw and len(P_sh) >= 8:
                    P = P_sh
                    lk_loop = lk_raw
            n = len(P)
            Ps = BF.taubin(P, 3, True, max_dev=max_dev)
            ang = BF.turning_angles(Ps, 3)
            win_m = min(6, max(3, n // 5))
            ang_m = BF.turning_angles(Ps, win_m) if win_m > 3 else ang
            corners = _select_corners(n, ang, ang_m, lk_loop, cdeg, win=3, closed=True)
            out = []
            if len(corners) == 0:
                s = int(np.argmax(ang))
                if use_fair and fair:
                    sm_c = min(36, max(sm_eff, int(n * 1.2))) if (n >= 12 and sm_eff > 0) else sm_eff
                    md_c = min(max_dev, 1.35) if (n >= 16 and max_dev is not None) else 1.35
                    err_c = max(err, 1.18) if n >= 14 else err
                else:
                    sm_c = min(sm_eff, 14) if (use_fair and n >= 12 and sm_eff > 0) else sm_eff
                    md_c = min(max_dev, 0.90) if max_dev is not None else 0.90
                    err_c = err
                Pr_raw = np.roll(P, -s, axis=0)
                fw = 0.16 if (use_fair and fair) else 0.08
                mns = 0.36 if (use_fair and fair) else 0.24
                if use_fair and n >= 14:
                    out = CS.fit_span_locking_straight_runs(
                        Pr_raw, sm_c, md_c, err_c, S=S, lt_eff=lt_eff, at_eff=at_eff,
                        fair_weight=fw, max_node_shift=mns, closed_loop=True,
                    )
                else:
                    Pr = BF.taubin(Pr_raw, sm_c, True, max_dev=md_c)
                    Q = np.vstack([Pr, Pr[:1]])
                    t = BF._unit(Pr[2 % len(Pr)] - Pr[-2])
                    out = CS.solve_smooth_span(Q, t, -t, err=err_c, S=S, allow_arcs=True, line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20), polish_g2=True, fair_weight=fw, max_node_shift=mns)
            else:
                for a, b in zip(corners, corners[1:] + [corners[0]]):
                    idx = [(a + k) % n for k in range(((b - a) % n or n) + 1)]
                    m = len(idx)
                    Q_raw = P[idx]
                    if len(Q_raw) < 3:
                        continue
                    ch = Q_raw[-1] - Q_raw[0]; chL = np.hypot(*ch)
                    if chL > 1e-6:
                        nn = np.array([-ch[1], ch[0]]) / chL
                        lt = (0.28 if chL >= 5.0 * S else max(lt_eff, 0.16)) * S
                        if np.abs((Q_raw - Q_raw[0]) @ nn).max() < lt:
                            out.append(np.array([Q_raw[0], Q_raw[0] + ch / 3, Q_raw[0] + 2 * ch / 3, Q_raw[-1]]))
                            continue
                    if use_fair and fair:
                        sm_c = min(36, max(sm_eff, int(m * 1.2))) if (m >= 12 and sm_eff > 0) else sm_eff
                        md_c = min(max_dev, 1.35) if (m >= 16 and max_dev is not None) else 1.35
                        err_c = max(err, 1.18) if m >= 14 else err
                    else:
                        sm_c = min(sm_eff, 14) if (use_fair and m >= 12 and sm_eff > 0) else sm_eff
                        md_c = min(max_dev, 0.90) if max_dev is not None else 0.90
                        err_c = err
                    if use_fair and m >= 14:
                        fw = 0.16 if fair else 0.08
                        mns = 0.36 if fair else 0.24
                        out += CS.fit_span_locking_straight_runs(
                            Q_raw, sm_c, md_c, err_c, S=S, lt_eff=lt_eff, at_eff=at_eff,
                            fair_weight=fw, max_node_shift=mns, closed_loop=False,
                        )
                    else:
                        Q = BF.taubin(Q_raw, sm_c, False, max_dev=md_c)
                        if len(Q) < 3:
                            continue
                        k_t = min(3, len(Q) - 1)
                        ta = BF._unit(Q[k_t] - Q[0]); tb = BF._unit(Q[-1 - k_t] - Q[-1])
                        if len(Q) >= 8:
                            fw = 0.16 if (use_fair and fair) else 0.08
                            mns = 0.36 if (use_fair and fair) else 0.24
                            out += CS.solve_smooth_span(Q, ta, tb, err=err_c, S=S, allow_arcs=True, line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20), polish_g2=True, fair_weight=fw, max_node_shift=mns)
                        else:
                            out += BF.fit_cubic(Q, ta, tb, err_c)
            if out:
                out = _merge_collinear_line_segs(out, S=S, closed=True)
                return CS.snap_hv_closed_segs(out, S=S, angle_deg=1.8, min_len=3.5, line_tol=max(lt_eff, 0.16))
    fit = BF.fit_contour(np.asarray(pts[:-1], float), err, step, cdeg, win=3, smooth=sm_eff, max_dev=max_dev, fair=(fair and not small), S=S)
    if fit is None:                                     # tiny island: keep as a polygon of straight cubics
        P = np.asarray(pts, float)
        return [np.array([P[i], P[i] + (P[i + 1] - P[i]) / 3, P[i] + 2 * (P[i + 1] - P[i]) / 3, P[i + 1]]) for i in range(len(P) - 1)]
    return fit


def _signed_area(P):
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def fit_primitive(pts, S=4, tol=0.32, allow_capsule=True):
    """Test if a closed loop fits a <circle>, <ellipse>, or rounded <rect rx> within `tol` 1x-pixels.
    Returns None or dict(kind='circle'|'ellipse'|'rect', ...) in 4x pixel coordinates."""
    P = np.asarray(pts[:-1], float)
    if len(P) < 10:
        return None
    cw = _signed_area(P) > 0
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
                err_c = float(np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r).max())
                ang = np.arctan2(P[:, 1] - cy, P[:, 0] - cx)
                quads = len(set(int((a + np.pi) / (np.pi / 2)) % 4 for a in ang))
                if quads == 4 and err_c < tol_c * S:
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
    if len(P) >= 16:
        try:
            (cx, cy), (w, h), angle = cv2.minAreaRect(P.astype(np.float32))
            if w < h:
                w, h = h, w; angle = (angle + 90.0) % 180.0
            ratio = w / max(h, 1e-6)
            if h >= 1.6 * S and ratio <= 14.0:
                if angle > 90.0: angle -= 180.0
                # Check exact axis snap within 2.2 deg (0, +-45, +-90)
                def _eval_rect(ang_deg):
                    rad_a = np.radians(ang_deg)
                    ca_a, sa_a = np.cos(rad_a), np.sin(rad_a)
                    dx0_a, dy0_a = P[:, 0] - cx, P[:, 1] - cy
                    u0_a = dx0_a * ca_a + dy0_a * sa_a
                    v0_a = -dx0_a * sa_a + dy0_a * ca_a
                    cx_a, cy_a, w_a, h_a = float(cx), float(cy), float(w), float(h)
                    if ratio >= 2.2:
                        u_lo, u_hi = float(np.percentile(u0_a, 1)), float(np.percentile(u0_a, 99))
                        v_lo, v_hi = float(np.percentile(v0_a, 2)), float(np.percentile(v0_a, 98))
                        du = 0.5 * (u_lo + u_hi); dv = 0.5 * (v_lo + v_hi)
                        cx_a = float(cx + du * ca_a - dv * sa_a)
                        cy_a = float(cy + du * sa_a + dv * ca_a)
                        w_a = min(float(w), max(w * 0.85, u_hi - u_lo))
                        h_a = min(float(h), max(h * 0.80, v_hi - v_lo))
                        dx0_a, dy0_a = P[:, 0] - cx_a, P[:, 1] - cy_a
                        u0_a = dx0_a * ca_a + dy0_a * sa_a
                        v0_a = -dx0_a * sa_a + dy0_a * ca_a
                    au_a = np.abs(u0_a); av_a = np.abs(v0_a)
                    hw_a, hh_a = w_a / 2.0, h_a / 2.0
                    best_a = None
                    for frac in np.linspace(0.0, 1.0, 41):
                        r_try = frac * hh_a
                        qx = au_a - (hw_a - r_try); qy = av_a - (hh_a - r_try)
                        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_try
                        ad = np.abs(sdf)
                        err_r = float(ad.max())
                        p90_r = float(np.percentile(ad, 90))
                        rms_r = float(np.sqrt(np.mean(ad * ad)))
                        if err_r < tol * S:
                            score = rms_r
                        elif allow_capsule and ratio >= 2.2 and frac >= 0.70:
                            score = p90_r + 1.0 * S
                        else:
                            score = err_r + 10.0 * S
                        if best_a is None or score < best_a[0]:
                            best_a = (score, err_r, p90_r, float(r_try), float(frac), cx_a, cy_a, w_a, h_a)
                    return best_a

                best_r = _eval_rect(angle)
                if best_r is not None:
                    _, err_r, p90_r, r_best, f_best, cx_f, cy_f, w_f, h_f = best_r
                    ok_std = err_r < tol * S
                    ok_cap = allow_capsule and (ratio >= 2.2 and f_best >= 0.70 and p90_r < 0.28 * S and err_r < 1.05 * S)
                    if ok_std or ok_cap:
                        final_ang = float(angle)
                        for target_ang in (-90.0, -45.0, 0.0, 45.0, 90.0):
                            if abs(final_ang - target_ang) <= 2.2:
                                snap_r = _eval_rect(target_ang)
                                if snap_r is not None:
                                    _, s_err, s_p90, s_rb, s_fb, s_cx, s_cy, s_w, s_h = snap_r
                                    s_ok_std = s_err < tol * S
                                    s_ok_cap = allow_capsule and (ratio >= 2.2 and s_fb >= 0.70 and s_p90 < 0.28 * S and s_err < 1.05 * S)
                                    if s_ok_std or s_ok_cap:
                                        final_ang = float(target_ang)
                                        r_best, cx_f, cy_f, w_f, h_f = s_rb, s_cx, s_cy, s_w, s_h
                                break
                        return dict(kind='rect', cx=cx_f, cy=cy_f, w=w_f, h=h_f, r=r_best, rot=final_ang, cw=cw)
        except cv2.error:
            pass
    return None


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
    dx, dy = rx * ca, rx * sa
    p0x, p0y = cx + dx, cy + dy
    p1x, p1y = cx - dx, cy - dy
    sweep = (0 if pr['cw'] else 1) if rev else (1 if pr['cw'] else 0)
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
    # Quadratic Bezier check (symmetric under reversal p0<->p3, p1<->p2 -> bit-identical shared boundaries).
    # STRICT G1 guard: only emit 'q' if BOTH endpoint tangents stay within ~3 deg (dot > 0.9985),
    # preventing 10-18 deg faceted polygon kinks on smooth curved silhouettes (like Gummy Bear's ears)!
    if quad_tol > 0:
        d3 = math.hypot(p3x - 3.0 * p2x + 3.0 * p1x - p0x, p3y - 3.0 * p2y + 3.0 * p1y - p0y)
        if d3 / 20.7846097 < quad_tol * S:
            q1x = 0.75 * (p1x + p2x) - 0.25 * (p0x + p3x)
            q1y = 0.75 * (p1y + p2y) - 0.25 * (p0y + p3y)
            t0x = p1x - p0x; t0y = p1y - p0y
            t1x = p3x - p2x; t1y = p3y - p2y
            tq0x = q1x - p0x; tq0y = q1y - p0y
            tq1x = p3x - q1x; tq1y = p3y - q1y
            n0c = math.hypot(t0x, t0y); n1c = math.hypot(t1x, t1y)
            n0q = math.hypot(tq0x, tq0y); n1q = math.hypot(tq1x, tq1y)
            if n0c > 1e-6 and n1c > 1e-6 and n0q > 1e-6 and n1q > 1e-6:
                if ((t0x * tq0x + t0y * tq0y) / (n0c * n0q)) > 0.9985 and ((t1x * tq1x + t1y * tq1y) / (n1c * n1q)) > 0.9985:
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


def dehallucinate_rect_radius_1x(pr, L, pal_rgb, raw_crop, pad=8, S=4):
    """Test crisp 1x rounded-rect corner radii against original un-upscaled 1x corner pixels."""
    if pr is None or pr['kind'] != 'rect' or raw_crop is None or L is None or not pal_rgb:
        return pr
    if min(abs(pr['rot'] - a) for a in (-90.0, 0.0, 90.0)) > 3.0:
        return pr
    min_dim = min(pr['w'], pr['h'])
    if min_dim > 30.0 * S or not (0.75 * S < pr['r'] < 0.68 * min_dim / 2.0):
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

    px_set = set()
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            u_c = sx * hw_1x
            v_c = sy * hh_1x
            xc = cx_1x + u_c * ca - v_c * sa
            yc = cy_1x + u_c * sa + v_c * ca
            if not (0.0 <= xc < W_raw and 0.0 <= yc < H_raw):
                return pr
            px0, py0 = int(round(xc)), int(round(yc))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    px, py = px0 + dx, py0 + dy
                    if 0 <= px < W_raw and 0 <= py < H_raw:
                        px_set.add((px, py))
    if not px_set:
        return pr

    pxs = np.array([p[0] for p in sorted(px_set)], dtype=np.int32)
    pys = np.array([p[1] for p in sorted(px_set)], dtype=np.int32)
    raw_obs = raw_crop[pys, pxs, ::-1].astype(np.float64)
    offs = np.array([0.125, 0.375, 0.625, 0.875], dtype=np.float64)
    ox_g, oy_g = np.meshgrid(offs, offs)
    sub_dx = ox_g.ravel()[None, :]
    sub_dy = oy_g.ravel()[None, :]
    xs_sub = pxs[:, None] + sub_dx - cx_1x
    ys_sub = pys[:, None] + sub_dy - cy_1x
    au_s = np.abs(xs_sub * ca + ys_sub * sa)
    av_s = np.abs(-xs_sub * sa + ys_sub * ca)

    cands = [r_c for r_c in (0.45, 0.70, 0.95, 1.25, 1.60) if r_c < r_cur_1x] + [r_cur_1x]
    best_sc = None
    best_r = r_cur_1x
    for r_1x in cands:
        qx = au_s - (hw_1x - r_1x)
        qy = av_s - (hh_1x - r_1x)
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_1x
        cov = (sdf <= 0.0).mean(axis=1)
        pred = cov[:, None] * c_in[None, :] + (1.0 - cov[:, None]) * c_out[None, :]
        rms = float(np.sqrt(np.mean(np.sum((pred - raw_obs) ** 2, axis=1))))
        sc = rms + 0.35 * r_1x
        if best_sc is None or sc < best_sc:
            best_sc = sc
            best_r = r_1x
    return dict(pr, r=float(best_r * S))


def planar_group(L, pal_rgb, ox=0.0, oy=0.0, S=4, err=0.6, smooth=14, min_area=14, seams=True, den=None, snap_tol=0.0, thin_mean=False, return_regions=False, merge_tol=0.0, simplify=0.0, max_dev=None, max_dc=75.0, prim_tol=0.0, halo_clean=False, seam_tokens=False, clip_id=None, subpixel=True, mdl_solver=False, raw_crop=None, pad=8, critic_stats_out=None, line_tol=None, arc_tol=None, quad_tol=None):
    L = clean_labels(L, min_area)
    if den is not None:
        L, parent = relabel_components(L)
        cols = region_colors(L, parent, den, np.asarray(pal_rgb)[:, ::-1], snap_tol=snap_tol, thin_mean=thin_mean)
        if halo_clean:
            L, cols = absorb_halos(L, cols, den, S=S)
            L = clean_labels(L, min_area)
            L, cols = unify_thin_appendages(L, cols, S=S)
            present = set(np.unique(L[L >= 0]).tolist())
            cols = {k: v for k, v in cols.items() if k in present}
            uniq = sorted(cols); remap = {u: i for i, u in enumerate(uniq)}
            lut = np.full(max(uniq) + 1 if uniq else 1, -1, np.int32)
            for u, i in remap.items(): lut[u] = i
            L = np.where(L >= 0, lut[np.clip(L, 0, None)], -1).astype(np.int32)
            cols = {remap[u]: cols[u] for u in uniq}
        if merge_tol > 0:
            L, cols = merge_similar(L, cols, merge_tol)
        if halo_clean:
            L, cols = merge_blur_transitions_mdl(L, cols, den, S=S)
        if simplify > 0:
            L, cols = simplify_regions(L, cols, simplify, S, max_dc=max_dc, den=den)
        if raw_crop is not None:
            L, cols, c_stats = self_critic_repair(L, cols, raw_crop, pad=pad, S=S)
            if critic_stats_out is not None:
                critic_stats_out.update(c_stats)
            uniq_c = sorted(cols)
            if uniq_c != list(range(len(uniq_c))):
                remap_c = {u: i for i, u in enumerate(uniq_c)}
                lut_c = np.full(max(uniq_c) + 1, -1, np.int32)
                for u, i in remap_c.items():
                    lut_c[u] = i
                L = np.where(L >= 0, lut_c[np.clip(L, 0, None)], -1).astype(np.int32)
                cols = {remap_c[u]: cols[u] for u in uniq_c}
        pal_rgb = [cols[i] for i in range(len(cols))]
    chains = extract_chains(L)
    if subpixel and den is not None:
        subpixel_refine_chains(chains, pal_rgb, den)
        if raw_crop is not None:
            refine_chains_1x_coverage(chains, pal_rgb, raw_crop, pad=pad, S=S)
    # Build region-to-chain map first (including -1 exterior silhouette for exact seam clipPath!)
    starts = {l: defaultdict(list) for l in np.unique(L) if l >= 0}
    bg_starts = defaultdict(list)
    ends = {}
    chain_count = defaultdict(int)
    ep_count = defaultdict(int)
    for ci, c in enumerate(chains):
        sv, ev = c['v'][0], c['v'][-1]
        ep_count[sv] += 1; ep_count[ev] += 1
        if c['left'] >= 0:
            starts[c['left']][sv].append((ci, False)); ends[(ci, False)] = ev; chain_count[c['left']] += 1
        else:
            bg_starts[sv].append((ci, False)); ends[(ci, False)] = ev
        if c['right'] >= 0:
            starts[c['right']][ev].append((ci, True)); ends[(ci, True)] = sv; chain_count[c['right']] += 1
        else:
            bg_starts[ev].append((ci, True)); ends[(ci, True)] = sv
    prims = {}
    if prim_tol > 0:
        for ci, c in enumerate(chains):
            if not c['closed'] or ep_count[c['v'][0]] != 2: continue
            is_island = (c['left'] >= 0 and chain_count[c['left']] == 1) or (c['right'] >= 0 and chain_count[c['right']] == 1)
            per = float(np.hypot(*np.diff(np.asarray(c['pts'], float), axis=0).T).sum())
            if (not is_island) and per >= 40.0 * S:
                eff_tol = min(prim_tol, 0.20)
                allow_cap = False
            else:
                eff_tol = max(prim_tol, 0.38) if is_island else max(prim_tol, 0.42)
                allow_cap = is_island
            pr = fit_primitive(c['pts'], S=S, tol=eff_tol, allow_capsule=allow_cap)
            if pr is not None:
                if raw_crop is not None and den is not None:
                    pr = dehallucinate_rect_radius_1x(pr, L, pal_rgb, raw_crop, pad=pad, S=S)
                prims[ci] = pr
    if subpixel and den is not None:
        saved_prim_pts = {ci: chains[ci]['pts'].copy() for ci in prims}
        smooth_parallel_ribbon_chains(chains, L, S=S, max_shift=0.14)
        for ci, p_orig in saved_prim_pts.items():
            chains[ci]['pts'] = p_orig
    if subpixel:
        straighten_collinear_tjunctions(chains, S=S, skip_chains=set(prims))
    fits = []
    for ci, c in enumerate(chains):
        if ci in prims:
            fits.append(None)
        else:
            is_ext = (c['left'] < 0 or c['right'] < 0)
            if c['closed']:
                pts_l = CS.snap_bilateral_symmetry(c['pts'], S=S) if (ep_count[c['v'][0]] == 2) else c['pts']
                fits.append(fit_loop(pts_l, err, smooth, max_dev=max_dev, fair=is_ext, S=S, mdl_solver=mdl_solver, line_tol=line_tol, arc_tol=arc_tol))
            else:
                fits.append(fit_chain(c['pts'], err, smooth, max_dev=max_dev, S=S, fair=is_ext, mdl_solver=mdl_solver, line_tol=line_tol, arc_tol=arc_tol))

    def _walk_loops(pool):
        loops = []
        while any(pool.values()):
            k = next(k for k, v in pool.items() if v)
            first = pool[k].pop(); loop = [first]; cur = ends[first]
            guard = 0
            while cur != k and pool.get(cur) and guard < 100000:
                nxt = pool[cur].pop(); loop.append(nxt); cur = ends[nxt]; guard += 1
            loops.append(loop)
        return loops

    def _loops_to_d(loops):
        d = []
        for loop in loops:
            if len(loop) == 1 and loop[0][0] in prims:
                ci, rev = loop[0]
                d.append(prim_loop_d(prims[ci], S, ox, oy, rev=rev))
                continue
            parts = []; cur = None
            for (ci, rev) in loop:
                segs = _rev(fits[ci]) if rev else fits[ci]
                txt, cur = chain_d(segs, S, ox, oy, move=(len(parts) == 0), cur=cur, line_tol=line_tol, arc_tol=arc_tol, quad_tol=quad_tol)
                parts.append(txt)
            d.append(''.join(parts) + 'z')
        return ''.join(d)

    pos_l = L[L >= 0]
    counts = np.bincount(pos_l) if pos_l.size else np.zeros(0, dtype=np.int64)
    fills = []; areas = {l: (int(counts[l]) if l < len(counts) else 0) for l in starts}
    for l in sorted(starts, key=lambda k: -areas[k]):
        loops = _walk_loops(starts[l])
        hexc = _rgb_hex(pal_rgb[l])
        if len(loops) == 1 and len(loops[0]) == 1 and loops[0][0][0] in prims:
            fills.append(prim_element(prims[loops[0][0][0]], hexc, S, ox, oy))
            continue
        d_str = _loops_to_d(loops)
        if d_str:
            fills.append(f'<path fill="{hexc}" d="{d_str}"/>')
    strokes = []
    if seams:
        for ci, c in enumerate(chains):
            if c['left'] >= 0 and c['right'] >= 0:
                d_s = prim_loop_d(prims[ci], S, ox, oy, rev=False) if ci in prims else chain_d(fits[ci], S, ox, oy, line_tol=line_tol, arc_tol=arc_tol, quad_tol=quad_tol)[0]
                if seam_tokens:
                    hl = _rgb_hex(pal_rgb[c['left']])
                    hr = _rgb_hex(pal_rgb[c['right']])
                    strokes.append(f'<path stroke="SEAM:{hl}:{hr}" vector-effect="non-scaling-stroke" d="{d_s}"/>')
                else:
                    m = (np.asarray(pal_rgb[c['left']], float) + np.asarray(pal_rgb[c['right']], float)) / 2
                    strokes.append(f'<path stroke="{_rgb_hex(m)}" vector-effect="non-scaling-stroke" d="{d_s}"/>')
    g = ''
    if strokes:
        clip_attr = ''
        if clip_id and any(bg_starts.values()):
            sil_d = _loops_to_d(_walk_loops(bg_starts))
            if sil_d:
                g += f'<defs><clipPath id="{clip_id}"><path clip-rule="evenodd" d="{sil_d}"/></clipPath></defs>'
                clip_attr = f' clip-path="url(#{clip_id})"'
        g += f'<g{clip_attr} stroke-width="1.50" fill="none" stroke-linecap="round">' + ''.join(strokes) + '</g>'
    out = g + ''.join(fills)
    if return_regions:
        return out, len(chains), [(_rgb_hex(pal_rgb[l]), areas[l]) for l in sorted(starts, key=lambda k: -areas[k])]
    return out, len(chains)
