"""Sheet-level palette consolidation and SVG seam-token resolution."""
import re
import cv2
import numpy as np
from . import palette as PAL


def bounded_palette(svg, regions, bound=20.0, dark_bound=6.0, k0=24, kmax=400, iters=12):
    """Shared sheet palette with a GUARANTEED error bound: weighted k-means, then keep adding an entry for the worst-served colour
    until every region colour lies within `bound` (RGB distance; `dark_bound` for near-black) of its palette entry. Every region is
    then snapped to its nearest entry -> identical greens/creams/blacks across icons (the 'merged colours' look), but a rare colour
    (grey shirt) always keeps an entry of its own."""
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


def _parse_seam_graph(svg):
    """Extract sorted seam pair set and per-hex adjacency dict from SEAM:#c1:#c2 placeholders."""
    seam_pairs = set()
    seam_adj = {}
    for c1, c2 in re.findall(r'stroke="SEAM:(#[0-9a-fA-F]{6}):(#[0-9a-fA-F]{6})"', svg):
        h1, h2 = c1.lower(), c2.lower()
        seam_pairs.add((h1, h2) if h1 <= h2 else (h2, h1))
        seam_adj.setdefault(h1, set()).add(h2)
        seam_adj.setdefault(h2, set()).add(h1)
    return seam_pairs, seam_adj


def _is_sheet_ink_lab(lv, cv):
    """Return True if a Lab vector is a low-chroma near-black sheet outline ink."""
    return (float(lv[0]) < 13.5 and cv < 21.0) or (float(lv[0]) < 18.5 and cv < 16.5)


def _match_consolidated_rep(
    h, li, ci_rgb, chi, hi, area_i, reps, seam_pairs, seam_adj, cmap,
    de_tol, dark_de, max_rgb, dark_rgb, neutral_ch,
):
    """Find the best existing representative hex for colour `h`, or None if `h` should start a new rep."""
    ink_i = _is_sheet_ink_lab(li, chi)
    best = None
    tail_best = None
    for rl, r_rgb, rch, rhue, rh, area_r in reps:
        ink_r = _is_sheet_ink_lab(rl, rch)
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
                dh_dk = abs((hi - rhue + 180.0) % 360.0 - 180.0)
                if area_i >= 2000 and max(chi, rch) >= 14.0 and (abs(chi - rch) >= 4.5 or dh_dk >= 12.0):
                    continue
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
        elif ink_i or ink_r or min(float(li[0]), float(rl[0])) < 18.0:
            if (chi < neutral_ch) != (rch < neutral_ch) and max(chi, rch) > neutral_ch + 4.0:
                continue
            pair_key = (h, rh) if h <= rh else (rh, h)
            shares_seam = (pair_key in seam_pairs) or any(
                cmap.get(nb, nb) == rh for nb in seam_adj.get(h, ())
            )
            if shares_seam:
                seam_near_id = (
                    d_rgb < 8.0
                    and abs(float(li[0] - rl[0])) <= 1.5
                    and (d_de < 3.0 or float(PAL.delta_e94(li, rl)) < 3.2)
                )
                if not seam_near_id:
                    continue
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
            has_pure_white = (float(ci_rgb.min()) >= 250.0 or float(r_rgb.min()) >= 250.0)
            is_cream_pair = (min(float(li[0]), float(rl[0])) >= 90.0) and (max(chi, rch) < 16.0) and ((not has_pure_white) or max(chi, rch) < 7.0)
            if (not is_cream_pair) and (chi < neutral_ch) != (rch < neutral_ch) and max(chi, rch) > neutral_ch + 4.0:
                continue
            pair_key = (h, rh) if h <= rh else (rh, h)
            shares_seam = (pair_key in seam_pairs) or any(
                cmap.get(nb, nb) == rh for nb in seam_adj.get(h, ())
            )
            if shares_seam:
                seam_near_id = (
                    d_rgb < 8.0
                    and abs(float(li[0] - rl[0])) <= 1.5
                    and (d_de < 3.0 or float(PAL.delta_e94(li, rl)) < 3.2)
                )
                if not seam_near_id:
                    continue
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
                and (
                    (ch_ratio >= 0.88 and dL <= 6.0 and d_rgb < 24.5)
                    or (dh <= 5.5 and dL <= 4.3 and ch_ratio >= 0.70 and d_rgb < 24.5)
                    or (area_i < 4850 and dh <= 5.5 and dL <= 4.3 and ch_ratio >= 0.70 and d_rgb < 55.0)
                )
            ):
                d_de94 = float(PAL.delta_e94(li, rl))
                if d_de94 < 5.68:
                    cand_score = min(d_de, d_de94)
                    if best is None or cand_score < best[0]:
                        best = (cand_score, rh)
                    continue
            if de_tol >= 6.0 and (not shares_seam) and area_i < 11000 and area_r >= max(area_i * 1.25, 2000):
                if min(chi, rch) >= 50.0 and dh <= 6.0 and dL <= 4.0 and d_rgb < 52.0:
                    d_de94 = float(PAL.delta_e94(li, rl))
                    if d_de94 < 5.8 and (tail_best is None or d_de94 < tail_best[0]):
                        tail_best = (d_de94, rh)
                elif (dL <= (4.5 if area_i >= 2500 else 6.5)) and d_rgb < 38.0 and (min(chi, rch) < 10.0 or (dh <= 12.0 and ch_ratio >= 0.72)):
                    d_de94 = float(PAL.delta_e94(li, rl))
                    de94_lim = 5.6 if area_i >= 2500 else 6.6
                    if d_de94 < de94_lim and (tail_best is None or d_de94 < tail_best[0]):
                        tail_best = (d_de94, rh)
                elif area_i < 4000 and dL <= 8.5 and d_rgb < 48.0 and (min(chi, rch) < 10.0 or dh <= 18.0) and (max(chi, rch) < 38.0 or ch_ratio >= 0.76):
                    d_de94 = float(PAL.delta_e94(li, rl))
                    if d_de94 < 8.2 and (tail_best is None or d_de94 < tail_best[0]):
                        tail_best = (d_de94, rh)
        if d_rgb >= t_rgb:
            continue
        if d_de < t_de and (best is None or d_de < best[0]):
            best = (d_de, rh)
    if best is None:
        best = tail_best
    return best[1] if best is not None else None


def _parse_icon_graph(svg):
    """Build per-hex icon ID sets and co-occurrence adjacency across `<g id="icon-...">` groups."""
    chunks = svg.split('<g id="icon-')[1:]
    n_icons = len(chunks)
    if n_icons < 4:
        return {}, {}, n_icons
    icon_sets = {}
    same_icon_adj = {}
    for icon_idx, chunk in enumerate(chunks):
        uniq = sorted({h.lower() for h in re.findall(r'fill="(#[0-9a-fA-F]{6})"', chunk)})
        for h in uniq:
            icon_sets.setdefault(h, set()).add(icon_idx)
            same_icon_adj.setdefault(h, set())
        for i in range(len(uniq)):
            hi = uniq[i]
            for j in range(i + 1, len(uniq)):
                hj = uniq[j]
                same_icon_adj[hi].add(hj)
                same_icon_adj[hj].add(hi)
    return icon_sets, same_icon_adj, n_icons


def _consolidate_sheet_strays(agg, cmap, seam_adj, icon_sets, same_icon_adj):
    """Stage-2 area-budgeted & cross-icon consolidation preserving transitive seams and same-icon fills."""
    rep_areas = {}
    rep_icon_sets = {}
    for h, a in agg.items():
        r = cmap[h]
        rep_areas[r] = rep_areas.get(r, 0) + a
        rep_icon_sets.setdefault(r, set()).update(icon_sets.get(h, ()))

    rep_seam_adj = {}
    for h, nbs in seam_adj.items():
        rh = cmap[h]
        s_set = rep_seam_adj.setdefault(rh, set())
        for nb in nbs:
            rn = cmap.get(nb, nb)
            if rn != rh:
                s_set.add(rn)

    rep_same_icon_adj = {}
    for h, nbs in same_icon_adj.items():
        rh = cmap[h]
        s_set = rep_same_icon_adj.setdefault(rh, set())
        for nb in nbs:
            rn = cmap.get(nb, nb)
            if rn != rh:
                s_set.add(rn)

    reps_s1 = sorted(rep_areas.keys(), key=lambda r: (-rep_areas[r], -len(rep_icon_sets[r])))
    if len(reps_s1) < 2:
        return cmap
    bgr_u8 = np.array([[int(r[i:i + 2], 16) for i in (5, 3, 1)] for r in reps_s1], np.uint8)
    rgbf = bgr_u8[:, ::-1].astype(float)
    lab = PAL.bgr_to_lab_f32(bgr_u8.reshape(-1, 1, 3)).reshape(-1, 3)
    ch = np.hypot(lab[:, 1], lab[:, 2])
    hues = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))

    final_reps = []
    rep_map = {}
    for i, r in enumerate(reps_s1):
        li, rgb_i, ch_r, h_r = lab[i], rgbf[i], float(ch[i]), float(hues[i])
        a_r = rep_areas[r]
        ic_r = len(rep_icon_sets[r])
        L_r = float(li[0])
        is_dark_r = L_r < 18.0
        best = None
        base_multi_ok = (ic_r <= 3) or (a_r < 9200 and (a_r / max(ic_r, 1)) < 2600)
        ic4_cross_only = (not base_multi_ok) and (ic_r == 4 and a_r < 28000 and (not is_dark_r))
        multi_small_ok = base_multi_ok or ic4_cross_only
        if float(rgb_i.min()) < 250.0 and multi_small_ok:
            if is_dark_r and L_r >= 7.5 and a_r < 16000 and ic_r <= 3:
                dark_seam = {rep_map.get(nb, nb) for nb in rep_seam_adj.get(r, ())}
                for rl, r_rgb, rch, rhue, rh, a_m, _ic_m in final_reps:
                    if float(rl[0]) >= 22.0 or float(rl[0]) < 6.0 or rch < 10.0 or a_m < max(a_r * 1.25, 2000):
                        continue
                    shares_dk = (rh in dark_seam)
                    d_rgb = float(np.linalg.norm(rgb_i - r_rgb))
                    dL = abs(L_r - float(rl[0]))
                    dh_dk = abs((h_r - rhue + 180.0) % 360.0 - 180.0)
                    d94 = float(PAL.delta_e94(li, rl))
                    if a_r < 2600 and ic_r <= 2 and a_m >= max(a_r * 5.0, 5000):
                        ok_dk_tiny = (
                            (L_r >= 10.0 and d94 < 10.5 and d_rgb < 34.0 and dL <= 8.0)
                            or (d94 < 8.5 and d_rgb < 34.0 and dL <= 8.5 and dh_dk <= 6.0)
                        )
                        if ok_dk_tiny and (best is None or d94 < best[0]):
                            best = (d94, rh)
                        continue
                    if L_r < 10.0:
                        continue
                    if shares_dk:
                        continue
                    co_dk = any(rep_map.get(nb, nb) == rh for nb in rep_same_icon_adj.get(r, ()))
                    if co_dk and (a_r >= 2400 or ic_r > 2):
                        continue
                    if rch < 13.5:
                        continue
                    max_94 = 6.2 if co_dk else 7.6
                    max_dL = 4.5 if co_dk else 6.8
                    if d94 < max_94 and d_rgb < 23.0 and dL <= max_dL and (best is None or d94 < best[0]):
                        best = (d94, rh)
            elif (not is_dark_r) and a_r < 28000:
                min_master_a = max(a_r * 1.12, 600 if a_r < 1200 else 2000)
                seam_mapped = {rep_map.get(nb, nb) for nb in rep_seam_adj.get(r, ())}
                for rl, r_rgb, rch, rhue, rh, a_m, _ic_m in final_reps:
                    if float(rl[0]) < 18.0 or a_m < min_master_a:
                        continue
                    if float(r_rgb.min()) >= 250.0 and ch_r >= 7.0:
                        continue
                    shares_s = (rh in seam_mapped)
                    co = any(rep_map.get(nb, nb) == rh for nb in rep_same_icon_adj.get(r, ()))
                    is_cream_s2 = (min(L_r, float(rl[0])) >= 86.0) and (max(ch_r, rch) < 19.0)
                    is_grey_s2 = (max(ch_r, rch) < 12.0)
                    tiny_neutral_micro = (
                        a_r < 850
                        and ic_r <= 2
                        and (rh not in seam_mapped)
                        and float(np.linalg.norm(rgb_i - r_rgb)) < 26.0
                    )
                    tiny_pale_speck = (a_r < 800 and ic_r == 1 and a_m >= max(8.0 * a_r, 6000) and (ch_r < 22.0 or L_r >= 82.0))
                    if (not is_cream_s2) and (not is_grey_s2) and (not tiny_neutral_micro) and (not tiny_pale_speck) and (ch_r < 9.0) != (rch < 9.0) and max(ch_r, rch) > 13.0:
                        continue
                    d_rgb = float(np.linalg.norm(rgb_i - r_rgb))
                    dL = abs(L_r - float(rl[0]))
                    dh = abs((h_r - rhue + 180.0) % 360.0 - 180.0)
                    d94 = float(PAL.delta_e94(li, rl))
                    ch_ratio = min(ch_r, rch) / max(ch_r, rch, 1e-6)
                    cross_icon_dup_40b = (
                        (not shares_s)
                        and (not co)
                        and ic_r <= 4
                        and a_m >= max(2.5 * a_r, 2000)
                        and d94 < 5.2
                        and d_rgb < 24.0
                        and dL <= 3.8
                        and (
                            (max(ch_r, rch) < 22.0 and dh <= 20.0 and ch_ratio >= 0.78)
                            or (dh <= 9.0 and ch_ratio >= 0.80)
                        )
                    )
                    if ic4_cross_only:
                        if cross_icon_dup_40b and (best is None or d94 < best[0]):
                            best = (d94, rh)
                        continue
                    if a_r >= 8000 and not is_cream_s2:
                        if not (cross_icon_dup_40b or ((not shares_s) and (not co) and a_m >= 6.0 * a_r and d94 < 5.65 and dh <= 5.5 and dL <= 4.5)):
                            continue
                    not_hl = not (L_r >= 88.0 and float(rl[0]) < 72.0)
                    # Rule C: ultra-tiny single-icon pale/low-chroma specks (< 50 1x-px)
                    if tiny_pale_speck and L_r >= 22.0 and not_hl and d94 < 15.2 and d_rgb < 58.0 and dL <= 9.5 and max(ch_r, rch) < 42.0:
                        if best is None or d94 < best[0]:
                            best = (d94, rh)
                        continue
                    if shares_s:
                        if a_m < max(a_r * 1.35, 600 if a_r < 1200 else 2000):
                            continue
                        if a_r < 1000 and L_r >= 22.0 and not_hl and a_m >= 4.0 * a_r and d94 < 14.5 and d_rgb < 48.0:
                            if best is None or d94 < best[0]:
                                best = (d94, rh)
                        elif 1000 <= a_r < 1950 and ic_r <= 2 and L_r >= 22.0 and not_hl and a_m >= max(10.0 * a_r, 12000):
                            if d94 < 11.8 and d_rgb < 55.0 and dL <= 8.5 and ((max(ch_r, rch) < 15.0) or dh <= 18.0) and (max(ch_r, rch) < 28.0 or ch_ratio >= 0.58):
                                if best is None or d94 < best[0]:
                                    best = (d94, rh)
                        elif 1950 <= a_r < 7600 and ic_r <= 3 and 22.0 <= L_r < 82.0 and not_hl and a_m >= max(6.0 * a_r, 20000):
                            if d94 < 8.0 and d_rgb < 36.0 and dL <= 3.5 and ((min(ch_r, rch) < 12.0) or dh <= 7.0) and ch_ratio >= 0.62:
                                if best is None or d94 < best[0]:
                                    best = (d94, rh)
                        elif (ic_r >= 4 and a_r < 7600 and (a_r / ic_r) < 1600) and L_r >= 22.0 and not_hl:
                            if d94 < 10.2 and d_rgb < 44.0 and (max(ch_r, rch) < 15.0 or dh <= 22.0) and ch_ratio >= 0.56:
                                if best is None or d94 < best[0]:
                                    best = (d94, rh)
                        if a_r < 7600 and ic_r == 1 and 22.0 <= L_r < 82.0 and not_hl and a_m >= max(15.0 * a_r, 30000):
                            if d94 < 7.2 and d_rgb < 20.0 and dL <= 1.8 and max(ch_r, rch) < 25.0:
                                if best is None or d94 < best[0]:
                                    best = (d94, rh)
                        continue
                    # Rule A: cross-icon near-duplicate under 200 1x-px with stronger major area
                    if (not co) and a_r < 3200 and ic_r <= 2 and L_r < 82.0 and a_m >= max(a_r * 1.35, 2000):
                        if d94 < 6.4 and d_rgb < 28.0 and dL <= 3.5 and (min(ch_r, rch) < 12.0 or dh <= 10.0):
                            if best is None or d94 < best[0]:
                                best = (d94, rh)
                            continue
                    if a_m < max(a_r * 1.35, 600 if a_r < 1200 else 2000):
                        continue
                    hue_ok_tiny = (min(ch_r, rch) < 14.0) or (dh <= 26.0) or (d_rgb < 28.0 and dh <= 32.0)
                    ch_ok = (max(ch_r, rch) < 38.0) or (ch_ratio >= 0.74)
                    matched = False
                    if is_grey_s2 and a_r < 4200 and ic_r <= 3 and a_m >= max(1.4 * a_r, 3800):
                        matched = (d94 < 12.0 and d_rgb < 45.0 and dL <= 11.0)
                    if (not matched) and is_grey_s2 and (not co) and a_r < 1000 and ic_r == 1 and a_m >= 5000:
                        matched = (d94 < 13.4 and d_rgb < 58.0 and dL <= 10.5)
                    if (not matched) and a_r < 3600:
                        max_d94_t = 10.5 if co else 13.2
                        max_drgb_t = 44.0 if co else 58.0
                        matched = (d94 < max_d94_t and d_rgb < max_drgb_t and dL <= 11.5 and hue_ok_tiny and ch_ok)
                    if (not matched) and a_r < 8000:
                        hue_ok_med = (min(ch_r, rch) < 12.0) or (dh <= 20.0) or (d_rgb < 26.0 and dh <= 26.0)
                        max_d94_m = 8.4 if co else 10.5
                        max_drgb_m = 39.0 if co else 46.0
                        matched = (d94 < max_d94_m and d_rgb < max_drgb_m and dL <= 9.5 and hue_ok_med and ch_ok)
                    if (not matched) and cross_icon_dup_40b:
                        matched = True
                    if (not matched) and (not co) and a_r >= 8000 and ic_r <= 3:
                        matched = (a_m >= 6.0 * a_r and d94 < 5.65 and d_rgb < 42.0 and dL <= 4.5 and dh <= 5.5 and ch_ok)
                    if (not matched) and a_r < 650 and ic_r <= 2:
                        matched = (
                            d94 < 10.5
                            and d_rgb < 42.0
                            and dL <= 8.0
                            and (min(ch_r, rch) < 14.0 or dh <= 14.0)
                            and ch_ratio >= 0.45
                        )
                    if (not matched) and a_r < 1000 and ic_r <= 2:
                        matched = (
                            d94 < 9.2
                            and d_rgb < 56.0
                            and dL <= 8.0
                            and dh <= 3.0
                            and ch_ratio >= 0.70
                        )
                    if (not matched) and (not co) and a_r < 2200 and ic_r <= 2 and a_m >= max(2.5 * a_r, 3000):
                        matched = (
                            d94 < 8.5
                            and d_rgb < 42.0
                            and dL <= 6.5
                            and (min(ch_r, rch) < 14.0 or dh <= 12.0)
                            and ch_ratio >= 0.66
                        )
                    if (not matched) and (not co) and a_r < 1600 and ic_r == 1 and a_m >= max(4.0 * a_r, 5000):
                        matched = (
                            d94 < 11.2
                            and d_rgb < 45.0
                            and dL <= 8.0
                            and (min(ch_r, rch) < 14.0 or dh <= 14.0)
                            and ch_ratio >= 0.65
                        )
                    if matched and (best is None or d94 < best[0]):
                        best = (d94, rh)
        if best is None:
            final_reps.append((li, rgb_i, ch_r, h_r, r, a_r, ic_r))
            rep_map[r] = r
        else:
            rep_map[r] = best[1]
    return {h: rep_map.get(v, v) for h, v in cmap.items()}


def consolidate_colors_lab(svg, regions, de_tol=8.5, dark_de=7.0, max_rgb=23.0, dark_rgb=17.0, neutral_ch=9.0):
    """Sheet-level palette in CIE76 Lab with hue, chroma & internal-seam guards (largest-area representative).
    - Consolidates cross-icon near-duplicate same-hue fills (`de < 11.2, dh <= 6.5, dRGB < 26.8`) & minor tail shades when not separated by an internal seam.
    - Unifies sheet-wide low-chroma near-black inks (`L < 13.5 & ch < 21` or `L < 18.5 & ch < 16.5`) while keeping dark brown/purple/navy fills separate.
    - Runs Stage-2 multi-icon (`>= 4` icons) area-budgeted stray & cross-icon cleanup while preserving transitive seams & same-icon fills.
    - Returns `(svg_with_consolidated_fills_and_synced_seams, cmap)`."""
    agg = {}
    for h, a in regions:
        h = h.lower()
        agg[h] = agg.get(h, 0) + a
    hexes = sorted(agg, key=lambda h: -agg[h])
    if not hexes:
        return _resolve_seam_tokens(svg), {}
    seam_pairs, seam_adj = _parse_seam_graph(svg)
    bgr_u8 = np.array([[int(h[i:i + 2], 16) for i in (5, 3, 1)] for h in hexes], np.uint8)
    rgbf = bgr_u8[:, ::-1].astype(float)
    lab = PAL.bgr_to_lab_f32(bgr_u8.reshape(-1, 1, 3)).reshape(-1, 3)
    ch = np.hypot(lab[:, 1], lab[:, 2])
    hues = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    reps = []  # [lab_vec, rgb_vec, chroma, hue_deg, hex, area]
    cmap = {}

    for i, h in enumerate(hexes):
        li, ci_rgb, chi, hi = lab[i], rgbf[i], float(ch[i]), float(hues[i])
        area_i = agg[h]
        ink_i = _is_sheet_ink_lab(li, chi)
        cand_reps = []
        for r_item in reps:
            rl, r_rgb, rch, rhue, _rh, area_r = r_item
            ink_r = _is_sheet_ink_lab(rl, rch)
            if de_tol >= 6.0 and (not ink_i) and (not ink_r) and min(float(li[0]), float(rl[0])) >= 18.0:
                has_pure_white = (float(ci_rgb.min()) >= 250.0 or float(r_rgb.min()) >= 250.0)
                is_cream = (min(float(li[0]), float(rl[0])) >= 89.5) and (max(chi, rch) < 16.5) and ((not has_pure_white) or max(chi, rch) < 7.0)
                if not is_cream:
                    d_rgb = float(np.linalg.norm(ci_rgb - r_rgb))
                    dL = abs(float(li[0] - rl[0]))
                    dh = abs((hi - rhue + 180.0) % 360.0 - 180.0)
                    d94 = float(PAL.delta_e94(li, rl))
                    dup_ok = (
                        d94 < 3.69
                        and (d_rgb < 25.0 or (min(chi, rch) >= 50.0 and d_rgb < 35.0))
                        and dL <= 3.5
                        and (min(chi, rch) < 10.0 or dh <= 6.8)
                    )
                    near_id_dup_ok = (d_rgb < 8.0 and dL <= 1.5 and d94 < 3.2)
                    warm_dup_ok = (max(float(li[0]), float(rl[0])) < 34.0 and dh <= 2.6 and d94 < 4.25 and d_rgb < 17.5 and min(chi, rch) >= 18.0)
                    dark_slate_dup_ok = (max(float(li[0]), float(rl[0])) < 28.0 and dh <= 2.2 and d94 < 3.95 and d_rgb <= 10.0)
                    if area_i >= 12000 and area_r >= 12000:
                        if not (dup_ok or near_id_dup_ok or warm_dup_ok or dark_slate_dup_ok):
                            continue
                    elif area_i >= 8000 and area_r >= 8000:
                        huge_master_ok = (area_r >= 6.0 * area_i and d94 < 5.65 and dh <= 5.5 and dL <= 4.5)
                        if not (dup_ok or near_id_dup_ok or warm_dup_ok or dark_slate_dup_ok or huge_master_ok):
                            continue
            cand_reps.append(r_item)
        matched_rh = _match_consolidated_rep(
            h, li, ci_rgb, chi, hi, area_i, cand_reps, seam_pairs, seam_adj, cmap,
            de_tol, dark_de, max_rgb, dark_rgb, neutral_ch,
        )
        if matched_rh is None:
            reps.append([li, ci_rgb, chi, hi, h, area_i])
            cmap[h] = h
        else:
            cmap[h] = matched_rh
            for r_item in reps:
                if r_item[4] == matched_rh:
                    r_item[5] += area_i
                    break
    if de_tol >= 6.0:
        icon_sets, same_icon_adj, n_icons = _parse_icon_graph(svg)
        if n_icons >= 4:
            cmap = _consolidate_sheet_strays(agg, cmap, seam_adj, icon_sets, same_icon_adj)
    svg = re.sub(r'fill="(#[0-9a-fA-F]{6})"', lambda mm: f'fill="{cmap.get(mm.group(1).lower(), mm.group(1))}"', svg)
    svg = _resolve_seam_tokens(svg, cmap)
    return svg, cmap
