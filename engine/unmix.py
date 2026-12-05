"""Sub-pixel boundary AA unmixing, optical corridor rescue, and hue-pair ghost suppression."""
import cv2
import numpy as np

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

def unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=0.65, max_pair_dist=22.0):
    """Vectorized local-neighbor sub-pixel AA unmixing.

    Every edge/transition pixel `p` (`mask & seed_lbl < 0`) is resolved STRICTLY between its 2 (or 3 at
    T-junctions) spatially nearest seed labels by linear RGB projection `alpha = 0.5`.
    This makes 3rd-color AA halos mathematically impossible and yields uniform sub-pixel outline widths.
    """
    K = len(pal_bgr)
    H, W = mask.shape
    if K == 1:
        L = np.where(mask, 0, -1).astype(np.int32)
        return L

    # Clean tiny isolated seed specks (< 8 4x-px) so stray pixels don't act as fake local neighbors
    if _TC is not None:
        clean_seed = _TC.clean_seed_specks_rs(np.ascontiguousarray(seed_lbl, dtype=np.int32), int(K), 8)
    else:
        clean_seed = seed_lbl.copy()
        for l in range(K):
            n_cc, cc, st, _ = cv2.connectedComponentsWithStats((clean_seed == l).astype(np.uint8), connectivity=8)
            lut = st[:, 4] < 8
            lut[0] = False
            if lut.any():
                clean_seed[lut[cc]] = -1
        # Guard: ensure every palette label still has >= 1 seed (else restore it)
        for l in range(K):
            if not (clean_seed == l).any():
                clean_seed[seed_lbl == l] = l

    # Per-label Euclidean distance transform & 2/3-way AA unmixing (Rust native core)
    if _TC is not None:
        L = _TC.unmix_edges_rs(
            np.ascontiguousarray(den, dtype=np.uint8),
            np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(clean_seed, dtype=np.int32),
            np.ascontiguousarray(pal_bgr, dtype=np.float32),
            float(max_pair_dist),
        )
    else:
        D = np.empty((K, H, W), np.float32)
        for l in range(K):
            m = clean_seed == l
            if m.any():
                D[l] = _edt(~m).astype(np.float32)
            else:
                D[l] = 1e6

        L = clean_seed.copy()
        unk = mask & (clean_seed < 0)
        ys, xs = np.where(unk)
        if len(ys) > 0:
            d_unk = D[:, ys, xs]  # (K, N)
            k_top = min(3, K)
            part = np.argpartition(d_unk, k_top - 1, axis=0)[:k_top]  # (k_top, N)
            d_top = np.take_along_axis(d_unk, part, axis=0)
            ord_top = np.argsort(d_top, axis=0)
            top_lbl = np.take_along_axis(part, ord_top, axis=0)      # (k_top, N)
            top_d = np.take_along_axis(d_top, ord_top, axis=0)       # (k_top, N)

            I_p = den[ys, xs].astype(np.float32)  # (N, 3) BGR
            P = pal_bgr.astype(np.float32)        # (K, 3) BGR
            PY = 0.114 * P[:, 0] + 0.587 * P[:, 1] + 0.299 * P[:, 2]

            a = top_lbl[0]
            b = top_lbl[1]
            db = top_d[1]

            def _pair_eval(u_idx, w_idx):
                Pu = P[u_idx]
                Pw = P[w_idx]
                v = Pu - Pw
                vv = (v * v).sum(axis=1) + 1e-6
                al = np.clip(((I_p - Pw) * v).sum(axis=1) / vv, 0.0, 1.0)
                proj = Pw + al[:, None] * v
                res2 = ((I_p - proj) ** 2).sum(axis=1)
                yu = PY[u_idx]; yw = PY[w_idx]
                u_is_dark = (yu < 58.0) & (yw - yu > 55.0)
                w_is_dark = (yw < 58.0) & (yu - yw > 55.0)
                thr = np.where(u_is_dark, 0.52, np.where(w_is_dark, 0.48, 0.50))
                pick = np.where(al >= thr, u_idx, w_idx)
                return pick, res2

            pick_ab, res_ab = _pair_eval(a, b)
            chosen = np.where(db <= max_pair_dist, pick_ab, a)

            if k_top == 3:
                c = top_lbl[2]
                dc = top_d[2]
                tri = (dc <= max_pair_dist) & (dc <= db + 5.0)
                if tri.any():
                    pick_ac, res_ac = _pair_eval(a, c)
                    pick_bc, res_bc = _pair_eval(b, c)
                    best_res = res_ab.copy()
                    best_pick = pick_ab.copy()
                    m_ac = tri & (res_ac < best_res)
                    best_res = np.where(m_ac, res_ac, best_res)
                    best_pick = np.where(m_ac, pick_ac, best_pick)
                    m_bc = tri & (res_bc < best_res)
                    best_pick = np.where(m_bc, pick_bc, best_pick)
                    chosen = np.where(tri, best_pick, chosen)

            L[ys, xs] = chosen

    # Rescue poorly explained boundary/corridor pixels (2/3-way AA or max_pair_dist overshoot):
    # if a nearby seed (<= 28px) directly explains the color or is the dominant linear AA contributor, rescue it.
    if K >= 3:
        unk_m = mask & (clean_seed < 0) & (L >= 0)
        if unk_m.any():
            pal_f = pal_bgr.astype(np.float32)
            ys_u, xs_u = np.where(unk_m)
            ip_u = den[ys_u, xs_u].astype(np.float32)
            la_u = L[ys_u, xs_u]
            res_u = ((ip_u - pal_f[la_u]) ** 2).sum(axis=1)
            bad = res_u > (21.0 ** 2)
            if bad.any():
                by = ys_u[bad]
                bx = xs_u[bad]
                ip_b = ip_u[bad]
                la_b = la_u[bad]
                res_b = res_u[bad]
                pa_b = pal_f[la_b]
                best_dir_lbl = np.full(len(by), -1, dtype=np.int32)
                best_dir_d2 = np.minimum(res_b * 0.52, np.float32(24.0 ** 2))
                best_aa_lbl = np.full(len(by), -1, dtype=np.int32)
                best_aa_sc = np.full(len(by), np.float32(1e9), dtype=np.float32)
                for k in range(K):
                    seed_k = clean_seed == k
                    if not seed_k.any():
                        continue
                    dk = _edt(~seed_k)[by, bx]
                    idx_n = np.where((dk <= 28.0) & (la_b != k))[0]
                    if not len(idx_n):
                        continue
                    pk = pal_f[k]
                    ip_n = ip_b[idx_n]
                    d2_k = ((ip_n - pk) ** 2).sum(axis=1)
                    hit_dir = d2_k < best_dir_d2[idx_n]
                    if hit_dir.any():
                        upd = idx_n[hit_dir]
                        best_dir_lbl[upd] = k
                        best_dir_d2[upd] = d2_k[hit_dir]
                    pa_n = pa_b[idx_n]
                    v_ak = pk[None, :] - pa_n
                    vv_ak = (v_ak * v_ak).sum(axis=1) + 1e-6
                    al_k = np.clip(((ip_n - pa_n) * v_ak).sum(axis=1) / vv_ak, 0.0, 1.0)
                    proj_k = pa_n + al_k[:, None] * v_ak
                    res_mix = ((ip_n - proj_k) ** 2).sum(axis=1)
                    aa_sc = res_mix + (1.0 - al_k) * np.float32(100.0)
                    hit_aa = (al_k >= 0.46) & (res_mix < np.float32(14.0 ** 2)) & (d2_k < res_b[idx_n]) & (aa_sc < best_aa_sc[idx_n])
                    if hit_aa.any():
                        upd = idx_n[hit_aa]
                        best_aa_lbl[upd] = k
                        best_aa_sc[upd] = aa_sc[hit_aa]
                rescued = np.where(best_dir_lbl >= 0, best_dir_lbl, np.where(best_aa_lbl >= 0, best_aa_lbl, la_b))
                L[by, bx] = rescued

            # Phase 36: Local non-collinear 3-way gap rescue for narrow gaps whose chord
            # [A, B] passes near a 3rd adjacent region C (e.g., eye-cheek body gap on spider).
            res_g = ((ip_u - pal_f[L[ys_u, xs_u]]) ** 2).sum(axis=1)
            gap_bad = res_g > np.float32(70.0 ** 2)
            if gap_bad.any():
                gy = ys_u[gap_bad]
                gx = xs_u[gap_bad]
                ip_g = ip_u[gap_bad]
                la_g = L[gy, gx]
                res_g_bad = res_g[gap_bad]
                D_gap = {}
                for k in range(K):
                    seed_k = clean_seed == k
                    if seed_k.any():
                        D_gap[k] = _edt(~seed_k)[gy, gx]
                best_gap_k = np.full(len(gy), -1, dtype=np.int32)
                best_gap_d2 = np.minimum(res_g_bad * np.float32(0.38), np.float32(62.0 ** 2))
                for k, dk in D_gap.items():
                    idx_n = np.where((dk <= 6.0) & (la_g != k))[0]
                    if not len(idx_n):
                        continue
                    d2_k = ((ip_g[idx_n] - pal_f[k]) ** 2).sum(axis=1)
                    hit = d2_k < best_gap_d2[idx_n]
                    if hit.any():
                        upd = idx_n[hit]
                        best_gap_k[upd] = k
                        best_gap_d2[upd] = d2_k[hit]
                ok = best_gap_k >= 0
                if ok.any():
                    idx_hit = np.where(ok)[0]
                    for m, dm in D_gap.items():
                        cand_p = idx_hit[(la_g[idx_hit] != m) & (best_gap_k[idx_hit] != m) & (dm[idx_hit] <= 6.0)]
                        if not len(cand_p):
                            continue
                        a_col = pal_f[la_g[cand_p]]
                        v_am = pal_f[m][None, :] - a_col
                        vv_am = (v_am * v_am).sum(axis=1) + np.float32(1e-6)
                        ip_c = ip_g[cand_p]
                        al_am = np.clip(((ip_c - a_col) * v_am).sum(axis=1) / vv_am, 0.0, 1.0)
                        perp2 = ((ip_c - (a_col + al_am[:, None] * v_am)) ** 2).sum(axis=1)
                        blocked = (al_am > 0.08) & (al_am < 0.92) & (perp2 < np.float32(16.0 ** 2))
                        if blocked.any():
                            ok[cand_p[blocked]] = False
                    if ok.any():
                        L[gy[ok], gx[ok]] = best_gap_k[ok]

        # Dark-outline pinch rescue: keep thin dark-ink gaps between non-ink fills on the dark outline
        pal_f_dk = pal_bgr.astype(np.float32)
        PY_dk = 0.114 * pal_f_dk[:, 0] + 0.587 * pal_f_dk[:, 1] + 0.299 * pal_f_dk[:, 2]
        ink_k = int(np.argmin(PY_dk))
        if PY_dk[ink_k] < 26.0 and (clean_seed == ink_k).any():
            unk_dk = mask & (clean_seed < 0) & (L >= 0) & (L != ink_k)
            if unk_dk.any():
                dy, dx = np.where(unk_dk)
                ip_dk = den[dy, dx].astype(np.float32)
                y_dk = 0.114 * ip_dk[:, 0] + 0.587 * ip_dk[:, 1] + 0.299 * ip_dk[:, 2]
                la_dk = L[dy, dx]
                d2_ink = ((ip_dk - pal_f_dk[ink_k]) ** 2).sum(axis=1)
                d2_cur = ((ip_dk - pal_f_dk[la_dk]) ** 2).sum(axis=1)
                cand_dk = (PY_dk[la_dk] > PY_dk[ink_k] + 18.0) & (y_dk < PY_dk[ink_k] + 16.0) & (d2_ink < 0.72 * d2_cur)
                if cand_dk.any():
                    dist_ink = _edt(~(clean_seed == ink_k))[dy[cand_dk], dx[cand_dk]]
                    hit_dk = dist_ink <= 14.0
                    if hit_dk.any():
                        L[dy[cand_dk][hit_dk], dx[cand_dk][hit_dk]] = ink_k

        # 3-tone optical corridor rescue & false midtone AA bridge removal:
        # When midtone `lm` sits collinearly between bright `kb` and dark `kd` in BGR/luma space,
        # unmixing/AI-darkened seeds can trap bright-dark corridors in `lm` or leave false `lm` bridges.
        pal_f = pal_bgr.astype(np.float32)
        PY = 0.114 * pal_f[:, 0] + 0.587 * pal_f[:, 1] + 0.299 * pal_f[:, 2]
        active_k = [k for k in range(K) if (clean_seed == k).any()]
        triples = []
        for kb in active_k:
            for lm in active_k:
                if lm == kb or PY[kb] - PY[lm] < 14.0:
                    continue
                for kd in active_k:
                    if kd == kb or kd == lm or PY[lm] - PY[kd] < 18.0:
                        continue
                    v_bd = pal_f[kb] - pal_f[kd]
                    vv_bd = float((v_bd * v_bd).sum())
                    if vv_bd <= 1e-6:
                        continue
                    t_proj = float(np.clip(float(((pal_f[lm] - pal_f[kd]) * v_bd).sum()) / vv_bd, 0.0, 1.0))
                    perp_d = float(np.linalg.norm(pal_f[lm] - (pal_f[kd] + t_proj * v_bd)))
                    if perp_d <= 10.0:
                        triples.append((kb, lm, kd, t_proj))
        if triples:
            D_seed = {}
            for kb, lm, kd, _ in triples:
                for kk in (kb, lm, kd):
                    if kk not in D_seed:
                        D_seed[kk] = _edt(~(clean_seed == kk))
            den_f = den.astype(np.float32)
            Y_den = 0.114 * den_f[:, :, 0] + 0.587 * den_f[:, :, 1] + 0.299 * den_f[:, :, 2]
            for kb, lm, kd, t_proj in triples:
                cand_m = mask & (L == lm) & (D_seed[kd] <= 13.0) & (D_seed[kb] <= 28.0)
                if not cand_m.any():
                    continue
                cy, cx = np.where(cand_m)
                ip = den_f[cy, cx]
                res_lm = ((ip - pal_f[lm]) ** 2).sum(axis=1)
                v_bd = pal_f[kb] - pal_f[kd]
                vv_bd = float((v_bd * v_bd).sum()) + 1e-6
                al_kb = np.clip(((ip - pal_f[kd]) * v_bd[None, :]).sum(axis=1) / vv_bd, 0.0, 1.0)
                res_bd = ((ip - (pal_f[kd] + al_kb[:, None] * v_bd[None, :])) ** 2).sum(axis=1)
                al_min = max(0.50, 0.45 * t_proj + 0.50)
                m_corr = (
                    (Y_den[cy, cx] > PY[lm] + 10.0)
                    & (res_lm > np.float32(18.5 ** 2))
                    & (al_kb >= al_min)
                    & (res_bd < np.minimum(np.float32(2.8 ** 2), np.float32(0.12) * res_lm))
                )
                d_kb = D_seed[kb][cy, cx]
                d_kd = D_seed[kd][cy, cx]
                d_lm = D_seed[lm][cy, cx]
                m_br = (
                    (clean_seed[cy, cx] < 0)
                    & (d_kb <= 10.0)
                    & (d_kd <= 10.0)
                    & (d_lm > np.maximum(d_kb, d_kd) + 0.5)
                    & (res_bd < np.float32(12.5 ** 2))
                )
                if m_corr.any() or m_br.any():
                    br_lbl = np.where(al_kb >= 0.50, kb, kd)
                    L[cy, cx] = np.where(m_corr, kb, np.where(m_br, br_lbl, lm))

            # Phase 15: Palette-aware narrow ridge-gap rescue for attenuated midtone gaps
            # sandwiched between a darker midtone bevel (lm) and a dark outline (kd).
            _ridge_axes = ((1, 0), (0, 1), (1, 1), (1, -1))
            _fringe_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            for kb, lm, kd, _ in triples:
                if PY[kd] >= 60.0:
                    continue
                r_cand = mask & (L == lm) & (D_seed[kd] <= 13.0) & (D_seed[kb] <= 36.0)
                if not r_cand.any():
                    continue
                ry0, rx0 = np.where(r_cand)
                ip_r = den_f[ry0, rx0]
                v_mb = pal_f[kb] - pal_f[lm]
                vv_mb = float((v_mb * v_mb).sum()) + 1e-6
                al_mb = np.clip(((ip_r - pal_f[lm]) * v_mb[None, :]).sum(axis=1) / vv_mb, 0.0, 1.0)
                res_mb = ((ip_r - (pal_f[lm] + al_mb[:, None] * v_mb[None, :])) ** 2).sum(axis=1)
                bright_ok = (Y_den[ry0, rx0] > PY[lm] + 6.0) & (al_mb >= 0.30) & (res_mb < np.float32(10.0 ** 2))
                if not bright_ok.any():
                    continue
                ry, rx = ry0[bright_ok], rx0[bright_ok]
                y_p = Y_den[ry, rx]
                is_ridge = np.zeros(len(ry), dtype=bool)
                for dy, dx in _ridge_axes:
                    for sgn in (1, -1):
                        has_kd = np.zeros(len(ry), dtype=bool)
                        for r_step in (4, 7, 10, 13):
                            ny = np.clip(ry + sgn * dy * r_step, 0, H - 1)
                            nx = np.clip(rx + sgn * dx * r_step, 0, W - 1)
                            has_kd |= (L[ny, nx] == kd)
                        has_dark_lm = np.zeros(len(ry), dtype=bool)
                        for r_step in (6, 9, 12, 15):
                            ny = np.clip(ry - sgn * dy * r_step, 0, H - 1)
                            nx = np.clip(rx - sgn * dx * r_step, 0, W - 1)
                            has_dark_lm |= ((L[ny, nx] == lm) & (Y_den[ny, nx] <= y_p - 6.5))
                        is_ridge |= (has_kd & has_dark_lm)
                if not is_ridge.any():
                    continue
                hit_m = np.zeros((H, W), dtype=np.uint8)
                hit_m[ry[is_ridge], rx[is_ridge]] = 1
                _, cc_h, st_h, _ = cv2.connectedComponentsWithStats(hit_m, connectivity=8)
                lut_h = st_h[:, 4] >= 16
                lut_h[0] = False
                hit_keep = lut_h[cc_h]
                if hit_keep.any():
                    L[hit_keep] = kb
                    fringe = (cv2.dilate(hit_keep.astype(np.uint8), _fringe_el) > 0) & mask & (clean_seed < 0) & (L == lm)
                    if fringe.any():
                        fy, fx = np.where(fringe)
                        v_fk = pal_f[kb] - pal_f[kd]
                        vv_fk = float((v_fk * v_fk).sum()) + 1e-6
                        al_fk = np.clip(((den_f[fy, fx] - pal_f[kd]) * v_fk[None, :]).sum(axis=1) / vv_fk, 0.0, 1.0)
                        L[fy, fx] = np.where(al_fk >= 0.50, kb, kd)

        # Complementary-hue neutral AA ghost suppressor:
        # Removes low-chroma grey intermediate blobs (<= 80 4x-px) or unseeded AA strips caught strictly
        # between two high-chroma opposing-hue regions (e.g. red & teal party-hat stripes).
        pal_f_g = pal_bgr.astype(np.float32)
        den_f_g = den.astype(np.float32)
        active_g = [k for k in range(K) if (clean_seed == k).any()]
        if len(active_g) >= 3:
            hsv_p = cv2.cvtColor(np.clip(np.round(pal_f_g), 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            H_deg = hsv_p[:, 0].astype(np.float32) * 2.0
            S_val = hsv_p[:, 1].astype(np.float32)
            hue_triples = []
            for ii, ka in enumerate(active_g):
                if S_val[ka] < 65.0:
                    continue
                for kb in active_g[ii + 1:]:
                    if S_val[kb] < 65.0:
                        continue
                    dh_ab = min(abs(float(H_deg[ka] - H_deg[kb])), 360.0 - abs(float(H_deg[ka] - H_deg[kb])))
                    if dh_ab < 50.0:
                        continue
                    s_lim = min(float(S_val[ka]), float(S_val[kb])) - 28.0
                    v_ab = pal_f_g[kb] - pal_f_g[ka]
                    vv_ab = float((v_ab * v_ab).sum())
                    if vv_ab <= 1e-6:
                        continue
                    for lm in active_g:
                        if lm == ka or lm == kb or S_val[lm] >= 45.0 or S_val[lm] >= s_lim:
                            continue
                        t_p = float(((pal_f_g[lm] - pal_f_g[ka]) * v_ab).sum()) / vv_ab
                        if 0.15 <= t_p <= 0.85:
                            perp_g = float(np.linalg.norm(pal_f_g[lm] - (pal_f_g[ka] + t_p * v_ab)))
                            if perp_g <= 24.0:
                                hue_triples.append((ka, lm, kb))
            if hue_triples:
                D_hue = {}
                tiny_cache = {}
                for ka, lm, kb in hue_triples:
                    for kk in (ka, kb):
                        if kk not in D_hue:
                            D_hue[kk] = _edt(~(clean_seed == kk))
                    if lm not in tiny_cache:
                        lm_m = (L == lm) & mask
                        if lm_m.any():
                            _, cc_lm, st_lm, _ = cv2.connectedComponentsWithStats(lm_m.astype(np.uint8), connectivity=8)
                            lut_lm = st_lm[:, 4] <= 80
                            lut_lm[0] = False
                            tiny_cache[lm] = lut_lm[cc_lm]
                        else:
                            tiny_cache[lm] = np.zeros((H, W), dtype=bool)
                    cand_g = mask & (L == lm) & ((clean_seed < 0) | tiny_cache[lm]) & (D_hue[ka] <= 10.0) & (D_hue[kb] <= 10.0)
                    if cand_g.any():
                        gy, gx = np.where(cand_g)
                        ip_g = den_f_g[gy, gx]
                        v_ab = pal_f_g[kb] - pal_f_g[ka]
                        vv_ab = float((v_ab * v_ab).sum()) + 1e-6
                        al_b = np.clip(((ip_g - pal_f_g[ka]) * v_ab[None, :]).sum(axis=1) / vv_ab, 0.0, 1.0)
                        res_ab = ((ip_g - (pal_f_g[ka] + al_b[:, None] * v_ab[None, :])) ** 2).sum(axis=1)
                        hit_g = res_ab < np.float32(18.0 ** 2)
                        if hit_g.any():
                            L[gy[hit_g], gx[hit_g]] = np.where(al_b[hit_g] >= 0.50, kb, ka)

    # Ultra-gentle boundary polish (removes 4x pixel staircasing WITHOUT shrinking thin lines or needing dark_bias!)
    if smooth_sigma > 0 and K > 0:
        best_p = cv2.GaussianBlur(((L == 0) & mask).astype(np.float32), (0, 0), smooth_sigma)
        best_l = np.zeros((H, W), dtype=np.int32)
        for l in range(1, K):
            p = cv2.GaussianBlur(((L == l) & mask).astype(np.float32), (0, 0), smooth_sigma)
            better = p > best_p
            if better.any():
                best_p[better] = p[better]
                best_l[better] = l
        L = best_l
    L[~mask] = -1
    return L
