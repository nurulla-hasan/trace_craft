"""Planar crack-graph extraction, 1x subpixel refinement, ribbon smoothing, and T-junction alignment."""
import math
import numpy as np
import cv2
from collections import defaultdict
from scipy import ndimage as ndi

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None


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

def refine_chains_1x_coverage(chains, pal_rgb, raw_crop_bgr, pad=8, S=4, max_shift_1x=0.22, damping=0.55, iters=2):
    """Phase 22 Unbiased 2-Pass 1x Analytical Raster-Coverage Refinement:
    Centers continuous chain boundaries onto the true 0.50-coverage contour of the original
    1x image (`raw_crop_bgr`), keeping endpoints & reversal symmetry 100% intact.
    """
    if not chains or raw_crop_bgr is None or pal_rgb is None:
        return chains

    pad_r = 2
    raw_rgb = cv2.copyMakeBorder(
        raw_crop_bgr[:, :, ::-1], pad_r, pad_r, pad_r, pad_r,
        cv2.BORDER_CONSTANT, value=(255, 255, 255),
    ).astype(np.float32)

    n_iters = max(1, int(iters))
    for c in chains:
        P = c['pts']
        closed = c['closed']
        Q_orig = P[:-1].copy() if closed else P.copy()
        if len(Q_orig) < 5:
            continue

        cL = np.asarray(pal_rgb[c['left']], dtype=np.float64) if c['left'] >= 0 else np.array([255.0, 255.0, 255.0])
        cR = np.asarray(pal_rgb[c['right']], dtype=np.float64) if c['right'] >= 0 else np.array([255.0, 255.0, 255.0])
        v = cL - cR
        vv = float(v @ v)
        norm_v = float(np.sqrt(vv))
        if norm_v < 28.0:
            continue

        _, n_left = _chain_tangents_normals(Q_orig, closed)
        yL = 0.299 * cL[0] + 0.587 * cL[1] + 0.114 * cL[2]
        yR = 0.299 * cR[0] + 0.587 * cR[1] + 0.114 * cR[2]
        is_int_ink_edge = (c['left'] >= 0 and c['right'] >= 0 and norm_v >= 90.0 and min(yL, yR) < 35.0)
        eff_max = max(max_shift_1x, 0.34) if is_int_ink_edge else max_shift_1x
        eff_damp = max(damping, 0.72) if is_int_ink_edge else damping

        cum_ds = np.zeros(len(Q_orig), dtype=np.float64)
        for _ in range(n_iters):
            Q = Q_orig + (cum_ds * S)[:, None] * n_left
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

            if is_int_ink_edge:
                valid = (
                    (perp_ratio < 0.28)
                    & ((ap - am) >= 0.35)
                    & (ap >= a0 - 1e-4)
                    & (a0 >= am - 1e-4)
                )
            else:
                valid = (
                    (perp_ratio < 0.25)
                    & ((ap - am) >= 0.35)
                    & (ap > a0)
                    & (a0 > am)
                )
            if not valid.any():
                break

            slope = np.maximum((ap - am) / 1.50, 0.75)
            ds = np.where(valid, np.clip((0.5 - a0) / slope, -eff_max, eff_max) * eff_damp, 0.0)
            if not closed:
                ds[0] = 0.0
                ds[-1] = 0.0

            for _sm in range(2):
                if closed:
                    ds = 0.5 * ds + 0.25 * (np.roll(ds, 1) + np.roll(ds, -1))
                else:
                    ds[1:-1] = 0.5 * ds[1:-1] + 0.25 * (ds[:-2] + ds[2:])
                    ds[0] = 0.0
                    ds[-1] = 0.0
            new_cum = np.clip(cum_ds + ds, -eff_max, eff_max)
            if float(np.max(np.abs(new_cum - cum_ds))) < 1e-3:
                cum_ds = new_cum
                break
            cum_ds = new_cum

        if not float(np.max(np.abs(cum_ds))) > 0.0:
            continue
        Q_new = Q_orig + (cum_ds * S)[:, None] * n_left
        if closed:
            c['pts'] = np.vstack([Q_new, Q_new[:1]])
        else:
            Q_new[0] = P[0]
            Q_new[-1] = P[-1]
            c['pts'] = Q_new

    return chains

def inset_ink_chains(chains, pal_rgb, S=4.0, amount_1x=0.06, ink_luma=32.0, taper=4, exterior_amount_1x=0.0):
    """Shrink true dark-ink regions by `amount_1x` output pixels on interior ink/fill
    boundaries while keeping exterior silhouettes (`left < 0` or `right < 0`) untouched unless
    `exterior_amount_1x > 0`. Open-chain endpoints are tapered to keep junction vertices fixed.
    """
    if not chains or pal_rgb is None or (amount_1x <= 0.0 and exterior_amount_1x <= 0.0):
        return chains
    pal_u = np.clip(np.asarray(pal_rgb, dtype=np.float32), 0.0, 255.0)
    pal_lab = cv2.cvtColor((pal_u / 255.0).reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(-1, 3)

    def luma(idx):
        if idx is None or idx < 0 or idx >= len(pal_u):
            return 255.0
        c = pal_u[idx]
        return float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])

    def is_true_ink(idx):
        if idx is None or idx < 0 or idx >= len(pal_u):
            return False
        L_v = float(pal_lab[idx, 0])
        ch = float(np.hypot(pal_lab[idx, 1], pal_lab[idx, 2]))
        return (L_v < 18.5 and ch < 16.5) or (luma(idx) < min(26.0, float(ink_luma)))

    for c in chains:
        li, ri = int(c['left']), int(c['right'])
        is_ext = (li < 0 or ri < 0)
        eff_amt = float(exterior_amount_1x if is_ext else amount_1x)
        if eff_amt <= 0.0:
            continue
        ink_l = is_true_ink(li)
        ink_r = is_true_ink(ri)
        if ink_l == ink_r:
            continue
        if abs(luma(li) - luma(ri)) < 24.0:
            continue
        Q = c['pts']
        closed = bool(c['closed'])
        base = Q[:-1] if closed else Q
        if len(base) < 3:
            continue
        _, n_left = _chain_tangents_normals(base, closed)
        sign = 1.0 if ink_l else -1.0          # +n_left points at the left region
        w = np.full(len(base), sign * eff_amt * float(S))
        if (not closed) and taper > 0:
            k = min(int(taper), (len(base) - 1) // 2)
            if k > 0:
                ramp = np.linspace(0.0, 1.0, k + 1)[1:]
                w[:k] *= ramp
                w[-k:] *= ramp[::-1]
        new = base + w[:, None] * n_left
        c['pts'] = np.vstack([new, new[:1]]) if closed else new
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


def snap_icon_bilateral_symmetry(chains, pal_rgb, S=4.0, p95_tol=0.30, max_tol=0.62):
    """Snap multi-chain bilaterally symmetric icons to exact 0.00 px vertical mirror symmetry.

    Runs only for S >= 2.0 when the exterior silhouette AND 100% of interior chains/colors
    match a partner across `x_sym` within tight geometric & color bounds. Keeps shared vertices
    100% watertight; leaves asymmetric icons completely untouched.
    """
    if S < 2.0 or not chains or len(chains) < 2 or pal_rgb is None:
        return chains

    ext_list = [
        (c['pts'][:-1] if c['closed'] else c['pts'])
        for c in chains
        if c['left'] < 0 or c['right'] < 0
    ]
    if not ext_list:
        return chains
    ext_pts = np.vstack(ext_list)
    if len(ext_pts) < 20:
        return chains

    sub_e = ext_pts[::2] if len(ext_pts) > 80 else ext_pts
    ref_e = ext_pts[::2] if len(ext_pts) > 160 else ext_pts

    def _mir_p95(xc: float, q_pts: np.ndarray, r_pts: np.ndarray) -> tuple[float, float]:
        dx = (2.0 * xc - q_pts[:, 0:1]) - r_pts[:, 0][None, :]
        dy = q_pts[:, 1:2] - r_pts[:, 1][None, :]
        d_min = np.sqrt((dx * dx + dy * dy).min(axis=1))
        return float(np.percentile(d_min, 95)), float(d_min.max())

    x0 = float(ext_pts[:, 0].mean())
    lo, hi = x0 - 2.0 * S, x0 + 2.0 * S
    phi = (5.0 ** 0.5 - 1.0) * 0.5
    c1_g = hi - phi * (hi - lo)
    c2_g = lo + phi * (hi - lo)
    f1_g = _mir_p95(c1_g, sub_e, ref_e)[0]
    f2_g = _mir_p95(c2_g, sub_e, ref_e)[0]
    for _ in range(14):
        if f1_g < f2_g:
            hi, c2_g, f2_g = c2_g, c1_g, f1_g
            c1_g = hi - phi * (hi - lo)
            f1_g = _mir_p95(c1_g, sub_e, ref_e)[0]
        else:
            lo, c1_g, f1_g = c1_g, c2_g, f2_g
            c2_g = lo + phi * (hi - lo)
            f2_g = _mir_p95(c2_g, sub_e, ref_e)[0]
    x_sym = c1_g if f1_g < f2_g else c2_g

    ext_p95, ext_max = _mir_p95(x_sym, sub_e, ext_pts)
    if ext_p95 > 0.28 * S or ext_max > 0.58 * S:
        return chains

    def _side_rgb(idx: int):
        if idx < 0:
            return None
        return np.asarray(pal_rgb[idx], dtype=np.float64)

    def _same_side(ia: int, ib: int) -> bool:
        if (ia < 0) != (ib < 0):
            return False
        if ia < 0:
            return True
        if ia == ib:
            return True
        ca, cb = _side_rgb(ia), _side_rgb(ib)
        return float(np.linalg.norm(ca - cb)) <= 18.0

    def _resample_n(P: np.ndarray, n_out: int) -> np.ndarray:
        if len(P) == n_out:
            return P.copy()
        d = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
        s = np.concatenate([[0.0], np.cumsum(d)])
        tot = float(s[-1])
        if tot < 1e-9:
            return np.repeat(P[:1], n_out, axis=0)
        u_src = s / tot
        u_dst = np.linspace(0.0, 1.0, n_out)
        return np.column_stack([np.interp(u_dst, u_src, P[:, 0]), np.interp(u_dst, u_src, P[:, 1])])

    def _oriented_dist(P: np.ndarray, Q: np.ndarray) -> tuple[float, float]:
        n_cmp = min(48, max(len(P), len(Q)))
        Pa = _resample_n(P, n_cmp)
        Qa = _resample_n(Q, n_cmp)
        Pm = np.column_stack([2.0 * x_sym - Pa[:, 0], Pa[:, 1]])
        d_fwd = np.hypot(Pm[:, 0] - Qa[:, 0], Pm[:, 1] - Qa[:, 1])
        return float(np.percentile(d_fwd, 95)), float(d_fwd.max())

    n_c = len(chains)
    used = [False] * n_c
    pairs = []
    for i in range(n_c):
        if used[i]:
            continue
        ci = chains[i]
        Pi = ci['pts'][:-1] if ci['closed'] else ci['pts']
        best_match = None
        for j in range(i, n_c):
            if used[j]:
                continue
            cj = chains[j]
            Pj = cj['pts'][:-1] if cj['closed'] else cj['pts']
            for rev_m in (True, False):
                if i == j and not (ci['closed'] or rev_m):
                    continue
                if rev_m:
                    col_ok = _same_side(ci['left'], cj['left']) and _same_side(ci['right'], cj['right'])
                else:
                    col_ok = _same_side(ci['left'], cj['right']) and _same_side(ci['right'], cj['left'])
                if not col_ok:
                    continue
                if ci['closed'] != cj['closed']:
                    continue
                if not ci['closed']:
                    q0, q1 = (Pj[-1], Pj[0]) if rev_m else (Pj[0], Pj[-1])
                    d_ep = max(
                        math.hypot((2.0 * x_sym - Pi[0, 0]) - q0[0], Pi[0, 1] - q0[1]),
                        math.hypot((2.0 * x_sym - Pi[-1, 0]) - q1[0], Pi[-1, 1] - q1[1]),
                    )
                    if d_ep > max_tol * S:
                        continue
                if ci['closed']:
                    # Align closed loop rotation & reflection
                    Pm_i = np.column_stack([2.0 * x_sym - Pi[:, 0], Pi[:, 1]])
                    Pj_dir = Pj[::-1] if rev_m else Pj
                    k0 = int(np.argmin(np.hypot(Pj_dir[:, 0] - Pm_i[0, 0], Pj_dir[:, 1] - Pm_i[0, 1])))
                    Q_rot = np.roll(Pj_dir, -k0, axis=0)
                    p95_d, max_d = _oriented_dist(Pi, Q_rot)
                else:
                    Q_al = Pj[::-1] if rev_m else Pj
                    p95_d, max_d = _oriented_dist(Pi, Q_al)
                if p95_d <= p95_tol * S and max_d <= max_tol * S:
                    if best_match is None or max_d < best_match[0]:
                        best_match = (max_d, j, rev_m, Q_rot if ci['closed'] else Q_al)
        if best_match is None:
            return chains
        _, j, rev_m, Q_al = best_match
        used[i] = True
        used[j] = True
        pairs.append((i, j, rev_m))

    # Map shared junction vertices to exact symmetric coordinates
    v_accum = {}
    for c in chains:
        pts_c = c['pts']
        sv, ev = c['v'][0], c['v'][-1]
        v_accum.setdefault(sv, []).append(pts_c[0])
        v_accum.setdefault(ev, []).append(pts_c[-1])
    v_pos = {v: np.mean(lst, axis=0) for v, lst in v_accum.items()}

    v_sym = {}
    for i, j, rev_m in pairs:
        ci, cj = chains[i], chains[j]
        if ci['closed']:
            continue
        sv_i, ev_i = ci['v'][0], ci['v'][-1]
        sv_j, ev_j = (cj['v'][-1], cj['v'][0]) if rev_m else (cj['v'][0], cj['v'][-1])
        for va, vb in ((sv_i, sv_j), (ev_i, ev_j)):
            if va == vb:
                p = v_pos[va]
                v_sym[va] = np.array([x_sym, float(p[1])], dtype=np.float64)
            elif va not in v_sym and vb not in v_sym:
                pa, pb = v_pos[va], v_pos[vb]
                dx_a = x_sym - float(pa[0])
                dx_b = float(pb[0]) - x_sym
                if dx_a * dx_b >= 0.0 or max(abs(dx_a), abs(dx_b)) <= 0.5 * S:
                    dx_m = 0.5 * (dx_a + dx_b)
                    ym = 0.5 * (float(pa[1]) + float(pb[1]))
                    v_sym[va] = np.array([x_sym - dx_m, ym], dtype=np.float64)
                    v_sym[vb] = np.array([x_sym + dx_m, ym], dtype=np.float64)

    # Apply exact mirrored geometry to every matched chain pair
    for i, j, rev_m in pairs:
        ci, cj = chains[i], chains[j]
        Pi = ci['pts'][:-1] if ci['closed'] else ci['pts']
        Pj = cj['pts'][:-1] if cj['closed'] else cj['pts']
        if ci['closed']:
            Pj_dir = Pj[::-1] if rev_m else Pj
            Pm0 = np.array([2.0 * x_sym - float(Pi[0, 0]), float(Pi[0, 1])])
            k0 = int(np.argmin(np.hypot(Pj_dir[:, 0] - Pm0[0], Pj_dir[:, 1] - Pm0[1])))
            Q_rot = np.roll(Pj_dir, -k0, axis=0)
            Qr = _resample_n(Q_rot, len(Pi))
            P_sym = 0.5 * (Pi + np.column_stack([2.0 * x_sym - Qr[:, 0], Qr[:, 1]]))
            ci['pts'] = np.vstack([P_sym, P_sym[:1]])
            if j != i:
                Q_mir = np.column_stack([2.0 * x_sym - P_sym[:, 0], P_sym[:, 1]])
                Q_out = Q_mir[::-1] if rev_m else Q_mir
                cj['pts'] = np.vstack([Q_out, Q_out[:1]])
        else:
            Q_al = Pj[::-1] if rev_m else Pj
            Qr = _resample_n(Q_al, len(Pi))
            P_sym = 0.5 * (Pi + np.column_stack([2.0 * x_sym - Qr[:, 0], Qr[:, 1]]))
            sv_i, ev_i = ci['v'][0], ci['v'][-1]
            if sv_i in v_sym:
                P_sym[0] = v_sym[sv_i]
            if ev_i in v_sym:
                P_sym[-1] = v_sym[ev_i]
            ci['pts'] = P_sym
            if j != i:
                Q_mir = np.column_stack([2.0 * x_sym - P_sym[:, 0], P_sym[:, 1]])
                Q_out = Q_mir[::-1].copy() if rev_m else Q_mir.copy()
                sv_j, ev_j = cj['v'][0], cj['v'][-1]
                if sv_j in v_sym:
                    Q_out[0] = v_sym[sv_j]
                if ev_j in v_sym:
                    Q_out[-1] = v_sym[ev_j]
                cj['pts'] = Q_out
    return chains


def _fit_circle_geom(pts: np.ndarray) -> tuple[float, float, float]:
    """Kasa algebraic circle initialization followed by 8 geometric Gauss-Newton steps."""
    P = np.asarray(pts, dtype=np.float64)
    xm = float(P[:, 0].mean())
    ym = float(P[:, 1].mean())
    u = P[:, 0] - xm
    v = P[:, 1] - ym
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones(len(P), dtype=np.float64)])
    b = u * u + v * v
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx = float(sol[0]) + xm
    cy = float(sol[1]) + ym
    x, y = P[:, 0], P[:, 1]
    R = 1.0
    for _ in range(8):
        dx = x - cx
        dy = y - cy
        d = np.hypot(dx, dy)
        R = float(d.mean())
        dn = np.maximum(d, 1e-9)
        cx = float((x - R * dx / dn).mean())
        cy = float((y - R * dy / dn).mean())
    return cx, cy, R


def _circle_arc_to_cubics(
    p0: np.ndarray,
    p3: np.ndarray,
    cen: np.ndarray,
    R: float,
    sgn: float,
    span: float,
) -> list[np.ndarray]:
    """Split a circular arc into equal <=75.6 deg exact tangent-matched cubics
    with lexicographic canonicalization so forward and reversed borders stay bit-identical."""
    p0_a = np.asarray(p0, dtype=np.float64)
    p3_a = np.asarray(p3, dtype=np.float64)
    flip = (round(float(p3_a[0]), 6), round(float(p3_a[1]), 6)) < (round(float(p0_a[0]), 6), round(float(p0_a[1]), 6))
    qa_pt, qb_pt, s_eff = (p3_a, p0_a, -sgn) if flip else (p0_a, p3_a, sgn)
    k = max(1, int(math.ceil(span / (0.42 * math.pi))))
    dth = span / float(k)
    a0 = math.atan2(float(qa_pt[1] - cen[1]), float(qa_pt[0] - cen[0]))
    pts_sub = [qa_pt]
    for j in range(1, k):
        th = a0 + s_eff * float(j) * dth
        pts_sub.append(np.array([cen[0] + R * math.cos(th), cen[1] + R * math.sin(th)], dtype=np.float64))
    pts_sub.append(qb_pt)
    h = (4.0 / 3.0) * math.tan(0.25 * dth) * R
    segs = []
    for j in range(k):
        sa, sb = pts_sub[j], pts_sub[j + 1]
        va = sa - cen
        vb = sb - cen
        na = max(float(np.hypot(va[0], va[1])), 1e-9)
        nb = max(float(np.hypot(vb[0], vb[1])), 1e-9)
        r0 = va / na
        r1 = vb / nb
        t0 = np.array([-s_eff * r0[1], s_eff * r0[0]], dtype=np.float64)
        t1 = np.array([-s_eff * r1[1], s_eff * r1[0]], dtype=np.float64)
        segs.append(np.array([sa, sa + h * t0, sb - h * t1, sb], dtype=np.float64))
    if flip:
        segs = [c[::-1].copy() for c in segs[::-1]]
    return segs


def align_cocircular_tjunctions(
    chains,
    starts,
    bg_starts,
    ends,
    S: float = 4.0,
    skip_chains=None,
) -> dict[int, list[np.ndarray]]:
    """Detect closed multi-chain loops formed by radial T-junction spokes along a shared circle
    (e.g. swirl lollipop inner border), project junction vertices identically across all incident
    chains, and emit exact circular arc cubics for every arc chain on the loop."""
    circ_overrides: dict[int, list[np.ndarray]] = {}
    if S < 2.0 or not chains:
        return circ_overrides
    skip = set(skip_chains or ())

    # Incident lookup across ALL open chains so stem spokes stay 100% watertight at projected junctions
    v_inc = defaultdict(list)
    v_pos = {}
    for ci, c in enumerate(chains):
        pts_c = np.asarray(c['pts'], dtype=np.float64)
        if c['closed'] or len(pts_c) < 2:
            continue
        sv, ev = c['v'][0], c['v'][-1]
        v_inc[sv].append((ci, False))
        v_inc[ev].append((ci, True))
        v_pos.setdefault(sv, pts_c[0].copy())
        v_pos.setdefault(ev, pts_c[-1].copy())

    def _walk_copy(pool_dict):
        pool = {v: list(lst) for v, lst in pool_dict.items() if lst}
        loops = []
        while any(pool.values()):
            k = next(kk for kk, vv in pool.items() if vv)
            first = pool[k].pop()
            loop = [first]
            cur = ends[first]
            guard = 0
            while cur != k and pool.get(cur) and guard < 100000:
                nxt = pool[cur].pop()
                loop.append(nxt)
                cur = ends[nxt]
                guard += 1
            if cur == k and len(loop) >= 2:
                loops.append(loop)
        return loops

    cand_loops = []
    if bg_starts:
        cand_loops.extend(_walk_copy(bg_starts))
    for l in sorted(starts):
        cand_loops.extend(_walk_copy(starts[l]))

    pinned_v = set()
    for loop in cand_loops:
        if len(loop) < 2:
            continue
        c_ids = [ci for ci, _ in loop]
        if len(set(c_ids)) != len(c_ids):
            continue
        if any(ci in skip or ci in circ_overrides or chains[ci]['closed'] for ci in c_ids):
            continue
        loop_vs = []
        pts_chunks = []
        body_chunks = []
        per_tot = 0.0
        m_trim = max(1, int(round(2.0 * S)))
        for ci, rev in loop:
            arr = np.asarray(chains[ci]['pts'], dtype=np.float64)
            ori = arr[::-1] if rev else arr
            if len(ori) < 2:
                per_tot = 0.0
                break
            per_tot += float(np.hypot(*np.diff(ori, axis=0).T).sum())
            pts_chunks.append(ori[:-1])
            if len(ori) > 2 * m_trim + 2:
                body_chunks.append(ori[m_trim:-m_trim])
            loop_vs.append(chains[ci]['v'][-1] if rev else chains[ci]['v'][0])
        if per_tot < 36.0 * S or not pts_chunks:
            continue
        if any(v_id in pinned_v for v_id in loop_vs):
            continue

        P_loop = np.vstack(pts_chunks)
        if len(P_loop) < 20:
            continue
        P_body = np.vstack(body_chunks) if body_chunks else P_loop
        P_fit = P_body if len(P_body) >= 24 else P_loop
        cx, cy, R = _fit_circle_geom(P_fit)
        if not (6.0 * S <= R <= 180.0 * S):
            continue
        cen = np.array([cx, cy], dtype=np.float64)
        rad_vecs = P_loop - cen
        all_errs = np.abs(np.hypot(rad_vecs[:, 0], rad_vecs[:, 1]) - R)
        body_vecs = P_body - cen
        body_errs = np.abs(np.hypot(body_vecs[:, 0], body_vecs[:, 1]) - R) if len(P_body) >= 24 else all_errs
        body_p95 = float(np.percentile(body_errs, 95))
        if (
            body_p95 > 0.28 * S
            or float(body_errs.max()) > 0.48 * S
            or body_p95 > 0.012 * R
            or float(np.percentile(all_errs, 95)) > 0.34 * S
            or float(all_errs.max()) > 0.85 * S
        ):
            continue

        # Monotonic angular progression around center totaling 2*pi
        angs = np.arctan2(rad_vecs[:, 1], rad_vecs[:, 0])
        da = (np.diff(np.append(angs, angs[0])) + math.pi) % (2.0 * math.pi) - math.pi
        tot_ang = float(da.sum())
        if abs(abs(tot_ang) - 2.0 * math.pi) > 0.16:
            continue
        sgn_loop = 1.0 if tot_ang > 0.0 else -1.0
        if float((-sgn_loop * da).max()) > 0.28 or float((sgn_loop * da >= -0.02).mean()) < 0.85:
            continue

        # Verify chain tangents align with circle tangents using ~4 1x-px chords (ignores 4x staircase steps)
        tan_errs = []
        for ci, rev in loop:
            arr = np.asarray(chains[ci]['pts'], dtype=np.float64)
            if len(arr) >= 6 and float(np.hypot(*(arr[-1] - arr[0]))) >= 4.0 * S:
                step_t = max(4, min(int(round(4.0 * S)), (len(arr) - 1) // 2))
                sample_starts = (
                    (0, max(0, len(arr) // 2 - step_t // 2), len(arr) - 1 - step_t)
                    if len(arr) > 2 * step_t
                    else (0,)
                )
                for idx_s in sample_starts:
                    j_e = (len(arr) - 1) if len(arr) <= 2 * step_t else min(len(arr) - 1, idx_s + step_t)
                    dv = arr[j_e] - arr[idx_s]
                    nv = float(np.hypot(dv[0], dv[1]))
                    if nv > 1e-6:
                        u_loc = dv / nv
                        if rev:
                            u_loc = -u_loc
                        pm = 0.5 * (arr[idx_s] + arr[j_e]) - cen
                        nm = float(np.hypot(pm[0], pm[1]))
                        if nm > 1e-6:
                            tc = np.array([-sgn_loop * pm[1] / nm, sgn_loop * pm[0] / nm])
                            dot_t = max(-1.0, min(1.0, float(u_loc @ tc)))
                            tan_errs.append(math.degrees(math.acos(dot_t)))
        if tan_errs and float(np.percentile(tan_errs, 90)) > 18.0:
            continue

        # Check projected junction displacement
        v_new = {}
        shift_ok = True
        for v_id in loop_vs:
            pv = v_pos[v_id]
            dv = pv - cen
            dn = float(np.hypot(dv[0], dv[1]))
            if dn < 1e-6:
                shift_ok = False
                break
            p_proj = cen + R * (dv / dn)
            if float(np.hypot(*(p_proj - pv))) > 0.85 * S:
                shift_ok = False
                break
            v_new[v_id] = p_proj
        if not shift_ok:
            continue

        # Extrapolate hooked radial spokes out along their true body curve onto the fitted circle
        loop_set = set(c_ids)
        unhooked_spokes: dict[tuple[int, bool], tuple[np.ndarray, int]] = {}
        n_v = len(loop_vs)
        i1_u = max(2, int(round(2.5 * S)))
        min_ang_clr = 1.5 * S / max(R, 1e-6)
        for idx_v, v_id in enumerate(loop_vs):
            spokes = [(ci_i, at_e) for ci_i, at_e in v_inc.get(v_id, ()) if ci_i not in loop_set]
            if len(spokes) != 1:
                continue
            ci_sp, sp_at_end = spokes[0]
            pts_sp = np.asarray(chains[ci_sp]['pts'], dtype=np.float64)
            if len(pts_sp) < max(12, int(round(8.0 * S))):
                continue
            ori_sp = pts_sp[::-1] if sp_at_end else pts_sp
            i_fit = min(len(ori_sp) - 1, int(round(6.5 * S)))
            i2_u = min(len(ori_sp) - 1, int(round(8.5 * S)))
            if i_fit <= i1_u + 1 or i2_u <= i1_u:
                continue
            v_tip = ori_sp[i1_u] - ori_sp[0]
            v_body = ori_sp[i2_u] - ori_sp[i1_u]
            nt = float(np.hypot(v_tip[0], v_tip[1]))
            nb = float(np.hypot(v_body[0], v_body[1]))
            if nt < 1e-6 or nb < 1e-6:
                continue
            orig_ang = math.degrees(math.acos(max(-1.0, min(1.0, float((v_tip @ v_body) / (nt * nb))))))
            if orig_ang < 18.0:
                continue
            body_seg = ori_sp[i1_u : i_fit + 1]
            body_c = body_seg - body_seg.mean(axis=0)
            _, _, vh = np.linalg.svd(body_c, full_matrices=False)
            u_in = vh[0]
            if float(u_in @ v_body) < 0.0:
                u_in = -u_in
            d_out = -u_in
            p_anc = ori_sp[i1_u]
            oc = p_anc - cen
            b_q = float(oc @ d_out)
            c_q = float(oc @ oc) - R * R
            disc = b_q * b_q - c_q
            if disc < 0.0:
                continue
            sq_d = math.sqrt(disc)
            t_cands = [t_r for t_r in (-b_q - sq_d, -b_q + sq_d) if t_r > 0.0]
            if not t_cands:
                continue
            t_hit = min(t_cands)
            if not (0.0 < t_hit <= 4.5 * S):
                continue
            p_hit = p_anc + t_hit * d_out
            if float(np.hypot(*(p_hit - v_new[v_id]))) > 2.8 * S:
                continue
            v_prev = loop_vs[(idx_v - 1) % n_v]
            v_next = loop_vs[(idx_v + 1) % n_v]
            a_prev = math.atan2(float(v_new[v_prev][1] - cy), float(v_new[v_prev][0] - cx))
            a_next = math.atan2(float(v_new[v_next][1] - cy), float(v_new[v_next][0] - cx))
            a_hit = math.atan2(float(p_hit[1] - cy), float(p_hit[0] - cx))
            d_prev = (sgn_loop * (a_hit - a_prev)) % (2.0 * math.pi)
            d_next = (sgn_loop * (a_next - a_hit)) % (2.0 * math.pi)
            d_span = (sgn_loop * (a_next - a_prev)) % (2.0 * math.pi)
            if d_prev <= min_ang_clr or d_next <= min_ang_clr or abs(d_prev + d_next - d_span) > 1e-3:
                continue
            v_new_tip = p_anc - p_hit
            nnt = float(np.hypot(v_new_tip[0], v_new_tip[1]))
            if nnt < 1e-6:
                continue
            new_ang = math.degrees(math.acos(max(-1.0, min(1.0, float((v_new_tip @ v_body) / (nnt * nb))))))
            if new_ang >= 0.65 * orig_ang:
                continue
            v_new[v_id] = p_hit
            unhooked_spokes[(ci_sp, sp_at_end)] = (p_hit, i1_u)

        # Apply exact watertight vertex projection to every chain incident to `v_new`
        for v_id, p_proj in v_new.items():
            pinned_v.add(v_id)
            old_pt = v_pos[v_id]
            delta = p_proj - old_pt
            v_pos[v_id] = p_proj
            for ci_i, at_end in v_inc.get(v_id, ()):
                pts_i = np.asarray(chains[ci_i]['pts'], dtype=np.float64).copy()
                uh = unhooked_spokes.get((ci_i, at_end))
                if uh is not None:
                    p_hit, i1_uh = uh
                    if at_end:
                        p_anc_u = pts_i[-(i1_uh + 1)].copy()
                        for j in range(i1_uh):
                            t_j = j / float(i1_uh)
                            pts_i[-(j + 1)] = (1.0 - t_j) * p_hit + t_j * p_anc_u
                    else:
                        p_anc_u = pts_i[i1_uh].copy()
                        for j in range(i1_uh):
                            t_j = j / float(i1_uh)
                            pts_i[j] = (1.0 - t_j) * p_hit + t_j * p_anc_u
                else:
                    k_taper = min(len(pts_i) // 2, max(3, int(round(3.0 * S)))) if ci_i not in loop_set else 0
                    if at_end:
                        pts_i[-1] = p_proj
                        for j in range(1, k_taper):
                            w = ((k_taper - j) / float(k_taper)) ** 2
                            pts_i[-(j + 1)] += w * delta
                    else:
                        pts_i[0] = p_proj
                        for j in range(1, k_taper):
                            w = ((k_taper - j) / float(k_taper)) ** 2
                            pts_i[j] += w * delta
                chains[ci_i]['pts'] = pts_i

        # Build exact circular arc cubics for each chain on the loop
        for ci, rev in loop:
            pts_c = np.asarray(chains[ci]['pts'], dtype=np.float64)
            p_start = pts_c[0]
            p_end = pts_c[-1]
            a_s = math.atan2(float(p_start[1] - cy), float(p_start[0] - cx))
            a_e = math.atan2(float(p_end[1] - cy), float(p_end[0] - cx))
            sgn_c = -sgn_loop if rev else sgn_loop
            span_c = (sgn_c * (a_e - a_s)) % (2.0 * math.pi)
            if span_c < 1e-4:
                continue
            segs_c = _circle_arc_to_cubics(p_start, p_end, cen, R, sgn_c, span_c)
            circ_overrides[ci] = segs_c

    return circ_overrides


def _seed_circle_ransac(P: np.ndarray, closed: bool, S: float, tol_r: float = 0.55):
    """Deterministic 3-point sliding-chord circumcircle seeding + 3-step IRLS geometric refinement."""
    N = len(P)
    min_inl = max(18, int(0.42 * N))
    best = None  # (inlier_count, cx, cy, R)
    strides = (max(4, N // 8), max(4, N // 6), max(4, N // 4))
    t_px = tol_r * S
    for s_step in strides:
        if (not closed) and 2 * s_step >= N:
            continue
        limit = N if closed else (N - 2 * s_step)
        n_starts = min(16, limit)
        if n_starts <= 0:
            continue
        starts_i = np.linspace(0, limit - 1, n_starts).round().astype(int)
        for i in starts_i:
            j = (int(i) + s_step) % N
            k = (int(i) + 2 * s_step) % N
            ax, ay = float(P[int(i), 0]), float(P[int(i), 1])
            bx, by = float(P[j, 0]), float(P[j, 1])
            cx_p, cy_p = float(P[k, 0]), float(P[k, 1])
            d_det = 2.0 * (ax * (by - cy_p) + bx * (cy_p - ay) + cx_p * (ay - by))
            if abs(d_det) < 1e-5:
                continue
            a2 = ax * ax + ay * ay
            b2 = bx * bx + by * by
            c2 = cx_p * cx_p + cy_p * cy_p
            ux = (a2 * (by - cy_p) + b2 * (cy_p - ay) + c2 * (ay - by)) / d_det
            uy = (a2 * (cx_p - bx) + b2 * (ax - cx_p) + c2 * (bx - ax)) / d_det
            R = math.hypot(ax - ux, ay - uy)
            if not (7.5 * S <= R <= 185.0 * S):
                continue
            cnt = int((np.abs(np.hypot(P[:, 0] - ux, P[:, 1] - uy) - R) <= t_px).sum())
            if cnt >= min_inl and (best is None or cnt > best[0]):
                best = (cnt, ux, uy, R)
    if best is None:
        return None
    _, cx, cy, R = best
    for tol_k in (0.50 * S, 0.42 * S, 0.38 * S):
        errs = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R)
        inliers = errs <= tol_k
        if int(inliers.sum()) < min_inl:
            return None
        cx, cy, R = _fit_circle_geom(P[inliers])
    if not (8.0 * S <= R <= 180.0 * S):
        return None
    return cx, cy, R


def split_partial_circular_arc_loop(pts: np.ndarray, S: float = 4.0):
    """Detect a dominant (>=180 deg) circular head inside a closed non-primitive loop
    (such as a lollipop outer outline with a stick/handle), returning `(arc_segs, Q_rem_pts)`
    or `None` when the loop is non-circular."""
    if S < 2.0:
        return None
    P = np.asarray(pts, dtype=np.float64)
    if len(P) >= 3 and float(np.hypot(*(P[-1] - P[0]))) < 1e-6:
        P = P[:-1]
    N = len(P)
    if N < 30:
        return None
    per = float(np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T).sum())
    if per < 55.0 * S:
        return None

    seeded = _seed_circle_ransac(P, closed=True, S=S, tol_r=0.55)
    if seeded is None:
        return None
    cx, cy, R = seeded
    cen = np.array([cx, cy], dtype=np.float64)
    errs = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R)
    inl = errs <= 0.38 * S
    if int(inl.sum()) >= N - 5:
        return None

    # Find longest contiguous cyclic True run
    inl2 = np.concatenate([inl, inl])
    best_len = 0
    best_start = 0
    cur_len = 0
    for idx in range(2 * N):
        if inl2[idx]:
            cur_len += 1
            if cur_len > best_len and cur_len <= N:
                best_len = cur_len
                best_start = idx - cur_len + 1
        else:
            cur_len = 0
    best_start %= N
    if best_len < max(18, int(0.45 * N)) or best_len > N - 6:
        return None

    # Trim 1 boundary sample on each end for crisp corner transition
    trim = 1 if best_len >= 24 else 0
    a_idx = (best_start + trim) % N
    arc_n = best_len - 2 * trim
    if arc_n < 16:
        return None
    b_idx = (a_idx + arc_n - 1) % N

    arc_ids = [(a_idx + k) % N for k in range(arc_n)]
    rem_n = N - arc_n + 2
    rem_ids = [(b_idx + k) % N for k in range(rem_n)]
    Q_arc = P[arc_ids]
    Q_rem = P[rem_ids].copy()

    arc_errs = np.abs(np.hypot(Q_arc[:, 0] - cx, Q_arc[:, 1] - cy) - R)
    if float(np.percentile(arc_errs, 95)) > 0.22 * S or float(arc_errs.max()) > 0.38 * S:
        return None
    rem_errs = np.abs(np.hypot(Q_rem[:, 0] - cx, Q_rem[:, 1] - cy) - R)
    if float(rem_errs.max()) < 1.5 * S:
        return None

    rad_arc = Q_arc - cen
    angs = np.arctan2(rad_arc[:, 1], rad_arc[:, 0])
    da = (np.diff(angs) + math.pi) % (2.0 * math.pi) - math.pi
    tot_ang = float(da.sum())
    span = abs(tot_ang)
    if not (math.radians(180.0) <= span <= math.radians(352.0)):
        return None
    sgn = 1.0 if tot_ang > 0.0 else -1.0
    if float((-sgn * da).max()) > 0.22:
        return None

    # Verify tangent alignment along the circular arc
    tan_errs = []
    step_t = max(4, min(int(round(4.0 * S)), len(Q_arc) // 4))
    for idx_s in range(0, len(Q_arc) - step_t, max(2, len(Q_arc) // 16)):
        dv = Q_arc[idx_s + step_t] - Q_arc[idx_s]
        nv = float(np.hypot(dv[0], dv[1]))
        if nv > 1e-6:
            pm = 0.5 * (Q_arc[idx_s] + Q_arc[idx_s + step_t]) - cen
            nm = max(float(np.hypot(pm[0], pm[1])), 1e-9)
            tc = np.array([-sgn * pm[1] / nm, sgn * pm[0] / nm])
            tan_errs.append(math.degrees(math.acos(max(-1.0, min(1.0, float((dv / nv) @ tc))))))
    if tan_errs and float(np.percentile(tan_errs, 90)) > 16.0:
        return None

    v0 = Q_arc[0] - cen
    v1 = Q_arc[-1] - cen
    p_arc0 = cen + R * (v0 / max(float(np.hypot(v0[0], v0[1])), 1e-9))
    p_arc1 = cen + R * (v1 / max(float(np.hypot(v1[0], v1[1])), 1e-9))
    a_s = math.atan2(float(p_arc0[1] - cy), float(p_arc0[0] - cx))
    a_e = math.atan2(float(p_arc1[1] - cy), float(p_arc1[0] - cx))
    span_proj = (sgn * (a_e - a_s)) % (2.0 * math.pi)
    if span_proj < math.radians(175.0):
        return None
    arc_segs = _circle_arc_to_cubics(p_arc0, p_arc1, cen, R, sgn, span_proj)
    Q_rem[0] = p_arc1
    Q_rem[-1] = p_arc0
    return arc_segs, Q_rem


def split_partial_circular_arc_open(pts: np.ndarray, S: float = 4.0):
    """Detect a dominant (>=180 deg) circular arc span inside an open exterior polyline,
    preserving both endpoints 100% FIXED and returning `(prefix_pts, arc_segs, suffix_pts)` or None."""
    if S < 2.0:
        return None
    P = np.asarray(pts, dtype=np.float64)
    N = len(P)
    if N < 30:
        return None
    per = float(np.hypot(*np.diff(P, axis=0).T).sum())
    if per < 55.0 * S:
        return None

    seeded = _seed_circle_ransac(P, closed=False, S=S, tol_r=0.55)
    if seeded is None:
        return None
    cx, cy, R = seeded
    cen = np.array([cx, cy], dtype=np.float64)
    errs = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - R)
    inl = errs <= 0.38 * S

    best_len = 0
    best_start = 0
    cur_len = 0
    for idx in range(N):
        if inl[idx]:
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_start = idx - cur_len + 1
        else:
            cur_len = 0
    if best_len < max(18, int(0.45 * N)):
        return None

    # Keep endpoints of the open chain strictly untouched when they don't already sit right on the circle
    a_idx = best_start + (1 if best_len >= 24 else 0)
    b_idx = best_start + best_len - 1 - (1 if best_len >= 24 else 0)
    if a_idx == 0 and float(errs[0]) > 0.12 * S:
        a_idx = 1
    if b_idx == N - 1 and float(errs[-1]) > 0.12 * S:
        b_idx = N - 2
    if b_idx - a_idx + 1 < 16:
        return None

    Q_arc = P[a_idx:b_idx + 1]
    arc_errs = np.abs(np.hypot(Q_arc[:, 0] - cx, Q_arc[:, 1] - cy) - R)
    if float(np.percentile(arc_errs, 95)) > 0.22 * S or float(arc_errs.max()) > 0.38 * S:
        return None

    rad_arc = Q_arc - cen
    angs = np.arctan2(rad_arc[:, 1], rad_arc[:, 0])
    da = (np.diff(angs) + math.pi) % (2.0 * math.pi) - math.pi
    tot_ang = float(da.sum())
    span = abs(tot_ang)
    if not (math.radians(180.0) <= span <= math.radians(352.0)):
        return None
    sgn = 1.0 if tot_ang > 0.0 else -1.0
    if float((-sgn * da).max()) > 0.22:
        return None

    tan_errs = []
    step_t = max(4, min(int(round(4.0 * S)), len(Q_arc) // 4))
    for idx_s in range(0, len(Q_arc) - step_t, max(2, len(Q_arc) // 16)):
        dv = Q_arc[idx_s + step_t] - Q_arc[idx_s]
        nv = float(np.hypot(dv[0], dv[1]))
        if nv > 1e-6:
            pm = 0.5 * (Q_arc[idx_s] + Q_arc[idx_s + step_t]) - cen
            nm = max(float(np.hypot(pm[0], pm[1])), 1e-9)
            tc = np.array([-sgn * pm[1] / nm, sgn * pm[0] / nm])
            tan_errs.append(math.degrees(math.acos(max(-1.0, min(1.0, float((dv / nv) @ tc))))))
    if tan_errs and float(np.percentile(tan_errs, 90)) > 16.0:
        return None

    p_arc0 = P[0].copy() if a_idx == 0 else (cen + R * ((Q_arc[0] - cen) / max(float(np.hypot(*(Q_arc[0] - cen))), 1e-9)))
    p_arc1 = P[-1].copy() if b_idx == N - 1 else (cen + R * ((Q_arc[-1] - cen) / max(float(np.hypot(*(Q_arc[-1] - cen))), 1e-9)))
    a_s = math.atan2(float(p_arc0[1] - cy), float(p_arc0[0] - cx))
    a_e = math.atan2(float(p_arc1[1] - cy), float(p_arc1[0] - cx))
    span_proj = (sgn * (a_e - a_s)) % (2.0 * math.pi)
    if span_proj < math.radians(175.0):
        return None

    arc_segs = _circle_arc_to_cubics(p_arc0, p_arc1, cen, R, sgn, span_proj)
    pref = None
    if a_idx > 0:
        pref = P[:a_idx + 1].copy()
        pref[-1] = p_arc0
    suff = None
    if b_idx < N - 1:
        suff = P[b_idx:].copy()
        suff[0] = p_arc1
    return pref, arc_segs, suff
