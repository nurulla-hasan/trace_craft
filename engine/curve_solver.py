"""Precision vector curve solver: Exact corner sharpening, Global MDL Dynamic Programming (L/A/C),
Vector-Space G2 Curvature-Energy Polishing, and Auto Geometric Critic.

Designed to work at ANY coordinate scale `S` (S=1.0 for 1x sub-pixel Marching Squares contours,
S=4.0 for 4x planar partition chains) with strict orientation-canonicalization so shared boundaries
are bit-identical in both traversal directions.
"""
import numpy as np
from scipy.optimize import least_squares
from . import bezier_fit as BF
from . import _jit_kernels as JK
from . import global_optimizer as GO

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)


def _line_intersect(p1, d1, p2, d2):
    """Intersect lines p1 + t*d1 and p2 + u*d2. Returns point or None if near-parallel."""
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-6:
        return None
    dp = p2 - p1
    t = (dp[0] * d2[1] - dp[1] * d2[0]) / cross
    return p1 + t * d1


def _fit_line_tls(pts):
    """Exact total-least-squares (PCA) line fit. Returns (centroid, unit_dir, max_perp_err)."""
    c = pts.mean(axis=0)
    d = pts - c
    # Direct closed-form 2x2 covariance eigenvector (faster & cleaner than SVD)
    sxx = float((d[:, 0] * d[:, 0]).sum())
    syy = float((d[:, 1] * d[:, 1]).sum())
    sxy = float((d[:, 0] * d[:, 1]).sum())
    ang = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    u = np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
    # Orient u along pts[0] -> pts[-1]
    if float((pts[-1] - pts[0]) @ u) < 0:
        u = -u
    n = np.array([-u[1], u[0]], dtype=np.float64)
    err = float(np.abs(d @ n).max())
    return c, u, err


def sharpen_subpixel_corners(P, closed=True, S=1.0, line_tol=0.11, min_run_len=3.2, max_bevel=1.7, corner_deg=38.0):
    """Recover razor-sharp corners from Marching Squares / sub-pixel bevels via Dual-Contouring
    line intersection (`L1 ∩ L2`).

    For example, a 90-deg corner on letter 'T', 'E', 'A', or Sydney Bridge has a 0.7px 45-deg
    Marching Squares bevel; extending the two flanking straight runs recovers the exact mathematical vertex.

    Returns: `(P_sharp, locked_indices)` where `locked_indices` are guaranteed hard corner indices in `P_sharp`.
    """
    P = np.asarray(P, dtype=np.float64)
    n = len(P)
    if n < 6:
        return P, set()

    # Step 1: Identify maximal straight runs along P
    lt = line_tol * S
    min_len = min_run_len * S

    def _arclen(arr):
        return float(np.hypot(*np.diff(arr, axis=0).T).sum())

    if closed:
        # Unwrap slightly so a straight run straddling index 0 is detected intact
        # Start at the point with largest local turning angle so we never cut inside a straight run
        v_prev = P - np.roll(P, 1, axis=0)
        v_next = np.roll(P, -1, axis=0) - P
        cross = v_prev[:, 0] * v_next[:, 1] - v_prev[:, 1] * v_next[:, 0]
        dot = (v_prev * v_next).sum(axis=1)
        angs = np.abs(np.degrees(np.arctan2(cross, dot)))
        shift = int(np.argmax(angs))
        Pw = np.roll(P, -shift, axis=0)
        # Close loop with Pw[0] at end for run scanning
        Pw_ext = np.vstack([Pw, Pw[:1]])
    else:
        shift = 0
        Pw_ext = P

    m = len(Pw_ext)
    if JK.HAS_NUMBA:
        i0_arr, i1_arr, c_arr, u_arr = JK.jit_scan_straight_runs(Pw_ext, lt, min_len)
        runs = [(int(i0_arr[r]), int(i1_arr[r]), c_arr[r], u_arr[r]) for r in range(len(i0_arr))]
    else:
        runs = []  # list of (i0, i1, centroid, unit_dir)
        i = 0
        while i < m - 2:
            best = None
            # Expand j while TLS line error stays within lt
            j = i + 2
            while j < m:
                sub = Pw_ext[i:j + 1]
                c, u, err = _fit_line_tls(sub)
                if err <= lt:
                    if _arclen(sub) >= min_len:
                        best = (i, j, c, u)
                    j += 1
                else:
                    break
            if best is not None:
                runs.append(best)
                i = best[1]
            else:
                i += 1

    def _max_chord_dev(pts_seg):
        if len(pts_seg) < 3:
            return 0.0
        ch = pts_seg[-1] - pts_seg[0]
        L_c = float(np.hypot(ch[0], ch[1]))
        if L_c < 1e-6:
            return 0.0
        nn = np.array([-ch[1], ch[0]], dtype=np.float64) / L_c
        return float(np.abs((pts_seg - pts_seg[0]) @ nn).max())

    def _oriented_dir(r):
        i0_r, i1_r, _, u_r = r
        chord = Pw_ext[i1_r] - Pw_ext[i0_r]
        return -u_r if float(chord @ u_r) < 0.0 else u_r

    if len(runs) >= 3 and max_bevel > 2.5:
        # Filter out short FLAT diagonal bevel-bridge runs (<= max_bevel * S) between two long walls
        # (>= 4.5 * S each, never circular arc chords) whose forward projections meet at a single corner.
        drop_bevel = set()
        n_r = len(runs)
        for k in range(n_r):
            if not closed and (k == 0 or k == n_r - 1):
                continue
            r_prev = runs[(k - 1) % n_r]
            r_cur = runs[k]
            r_nxt = runs[(k + 1) % n_r]
            if r_cur[1] > r_cur[0] and (closed or (r_prev[1] <= r_cur[0] and r_cur[1] <= r_nxt[0])):
                len_cur = _arclen(Pw_ext[r_cur[0]:r_cur[1] + 1])
                len_prev = _arclen(Pw_ext[r_prev[0]:r_prev[1] + 1])
                len_nxt = _arclen(Pw_ext[r_nxt[0]:r_nxt[1] + 1])
                if len_cur <= max_bevel * S and len_prev >= 4.5 * S and len_nxt >= 4.5 * S:
                    if closed and r_nxt[0] < r_prev[1]:
                        span_pts = np.vstack([Pw_ext[r_prev[1]:m - 1], Pw_ext[:r_nxt[0] + 1]])
                    else:
                        span_pts = Pw_ext[r_prev[1]:r_nxt[0] + 1]
                    if _arclen(span_pts) <= max_bevel * S and _max_chord_dev(span_pts) <= 0.24 * S:
                        u1, u2 = _oriented_dir(r_prev), _oriented_dir(r_nxt)
                        turn_pn = abs(float(np.degrees(np.arctan2(u1[0] * u2[1] - u1[1] * u2[0], float(u1 @ u2)))))
                        if corner_deg <= turn_pn <= 140.0:
                            ix_pn = _line_intersect(r_prev[2], u1, r_nxt[2], u2)
                            if ix_pn is not None:
                                fwd1 = float((ix_pn - Pw_ext[r_prev[1]]) @ u1)
                                fwd2 = float((Pw_ext[r_nxt[0]] - ix_pn) @ u2)
                                mid_pn = 0.5 * (Pw_ext[r_prev[1]] + Pw_ext[r_nxt[0]])
                                if fwd1 >= -0.25 * S and fwd2 >= -0.25 * S and float(np.hypot(*(ix_pn - mid_pn))) <= 1.95 * S:
                                    drop_bevel.add(k)
        if drop_bevel:
            runs = [r for k, r in enumerate(runs) if k not in drop_bevel]

    if len(runs) < 2:
        return P, set()

    # Step 2: Check consecutive runs (including wrap-around if closed) for beveled sharp corners
    n_runs = len(runs)
    pair_count = n_runs if closed else (n_runs - 1)
    # Build replacement map: list of (gap_start_idx, gap_end_idx, corner_pt)
    replacements = []
    for k in range(pair_count):
        r1 = runs[k]
        r2 = runs[(k + 1) % n_runs]
        i1_end = r1[1]
        i2_start = r2[0]
        # Compute gap vertices between r1 end and r2 start
        if k + 1 < n_runs:
            if i2_start < i1_end:
                continue
            gap_pts = Pw_ext[i1_end:i2_start + 1]
        else:
            # Wrap-around gap from last run end -> m-1 (==0) -> first run start
            gap_pts = np.vstack([Pw_ext[i1_end:m - 1], Pw_ext[:i2_start + 1]])
        gap_len = _arclen(gap_pts) if len(gap_pts) >= 2 else 0.0
        if gap_len > max_bevel * S:
            continue
        if gap_len > 0.9 * S and len(gap_pts) >= 4 and _max_chord_dev(gap_pts) > max(0.06 * S, 0.045 * gap_len):
            continue
        u1, u2 = _oriented_dir(r1), _oriented_dir(r2)
        turn = abs(float(np.degrees(np.arctan2(u1[0] * u2[1] - u1[1] * u2[0], float(u1 @ u2)))))
        if corner_deg <= turn <= 162.0:
            ix = _line_intersect(r1[2], u1, r2[2], u2)
            if ix is not None:
                fwd1 = float((ix - Pw_ext[i1_end]) @ u1)
                fwd2 = float((Pw_ext[i2_start] - ix) @ u2)
                mid = 0.5 * (Pw_ext[i1_end] + Pw_ext[i2_start])
                if fwd1 >= -0.25 * S and fwd2 >= -0.25 * S and float(np.hypot(*(ix - mid))) <= (1.95 if max_bevel > 2.5 else 1.25) * S:
                    replacements.append((k, i1_end, i2_start, ix))

    if not replacements:
        return P, set()

    # Step 3: Reconstruct sharpened polyline cleanly while tracking exact locked corner indices
    # Map each run k to optional sharpened start/end vertex
    start_override = {}
    end_override = {}
    for k, i1_end, i2_start, ix in replacements:
        end_override[k] = ix
        start_override[(k + 1) % n_runs] = ix

    # Build output vertices walking around Pw_ext (deduplicating adjacent identical points)
    out_pts = []
    locked = set()

    def _push(pt, is_lock=False):
        if out_pts and float(np.hypot(*(out_pts[-1] - pt))) <= 1e-4:
            if is_lock:
                locked.add(len(out_pts) - 1)
            return
        if is_lock:
            locked.add(len(out_pts))
        out_pts.append(pt)

    consumed_until = 0
    if closed and (n_runs - 1) in end_override:
        consumed_until = runs[0][0]
    for k, (i0, i1, c, u) in enumerate(runs):
        if i0 > consumed_until:
            for idx in range(consumed_until, i0):
                _push(Pw_ext[idx])
        if k in start_override:
            _push(start_override[k], is_lock=True)
        else:
            _push(Pw_ext[i0])
        n_vec = np.array([-u[1], u[0]], dtype=np.float64)
        flanks_corner = (k in start_override) or (k in end_override)
        for idx in range(i0 + 1, i1):
            pt_raw = Pw_ext[idx]
            if flanks_corner:
                _push(pt_raw - float((pt_raw - c) @ n_vec) * n_vec)
            else:
                _push(pt_raw)
        if k in end_override:
            _push(end_override[k], is_lock=True)
            consumed_until = runs[(k + 1) % n_runs][0] if (k + 1 < n_runs) else m
        else:
            _push(Pw_ext[i1])
            consumed_until = i1 + 1

    if not closed and consumed_until < m:
        for idx in range(consumed_until, m):
            _push(Pw_ext[idx])
    elif closed and (n_runs - 1) not in end_override and consumed_until < m - 1:
        for idx in range(consumed_until, m - 1):
            _push(Pw_ext[idx])
    if closed and len(out_pts) >= 2 and float(np.hypot(*(out_pts[-1] - out_pts[0]))) <= 1e-4:
        if (len(out_pts) - 1) in locked:
            locked.discard(len(out_pts) - 1)
            locked.add(0)
        out_pts.pop()

    if len(out_pts) < 4:
        return P, set()
    return np.array(out_pts, dtype=np.float64), locked


def _fit_arc_endpoints(sub):
    """Exact closed-form circular arc passing strictly through `sub[0]` and `sub[-1]`.
    Returns `(center, radius, max_err, sse, t_start_unit, t_end_unit, sweep_sign, span_rad)` or None."""
    p0, p3 = sub[0], sub[-1]
    ch = p3 - p0
    L = float(np.hypot(ch[0], ch[1]))
    if L < 1e-6 or len(sub) < 3:
        return None
    M = 0.5 * (p0 + p3)
    N = np.array([-ch[1], ch[0]], dtype=np.float64) / L
    Q = sub[1:-1] - M
    qN = Q @ N
    denom = float(2.0 * (qN * qN).sum())
    if denom < 1e-9:
        return None
    q2 = (Q * Q).sum(axis=1)
    s = float(((q2 - 0.25 * L * L) * qN).sum() / denom)
    cen = M + s * N
    r = float(np.hypot(0.5 * L, s))
    if not np.isfinite(r) or r < 1e-3:
        return None
    # Check all points lie on the same arc (not the complementary >180 deg side)
    rad_vecs = sub - cen
    dists = np.hypot(rad_vecs[:, 0], rad_vecs[:, 1])
    errs = np.abs(dists - r)
    max_err = float(errs.max())
    sse = float((errs * errs).sum())

    # Determine consistent angular progression along sub
    angs = np.arctan2(rad_vecs[:, 1], rad_vecs[:, 0])
    da = np.diff(angs)
    da = (da + np.pi) % (2.0 * np.pi) - np.pi
    tot_ang = float(da.sum())
    if abs(tot_ang) < 0.04 or abs(tot_ang) > 1.75 * np.pi:
        return None
    # Reject arcs where points backtrack significantly
    sgn = 1.0 if tot_ang > 0 else -1.0
    if (da * sgn < -0.15).any():
        return None

    # Exact unit tangents along the arc at p0 and p3 (pointing forward along sub!)
    r0 = (p0 - cen) / r
    r1 = (p3 - cen) / r
    t0 = np.array([-sgn * r0[1], sgn * r0[0]], dtype=np.float64)
    t1 = np.array([-sgn * r1[1], sgn * r1[0]], dtype=np.float64)
    return cen, r, max_err, sse, t0, t1, sgn, abs(tot_ang)


def _arc_to_cubic(p0, p3, cen, r, sgn, span):
    """Convert a circular arc (span <= pi/2..pi) to an exact tangent-matched cubic Bezier representation
    so downstream `seg_rel` recognizes it as an exact circular arc 'a' with zero tangent error."""
    # Exact optimal cubic approximation handle length for circular arc of angle `span`:
    # k = (4/3) * tan(span / 4) * r
    r0 = (p0 - cen) / r
    r1 = (p3 - cen) / r
    t0 = np.array([-sgn * r0[1], sgn * r0[0]], dtype=np.float64)
    t1 = np.array([-sgn * r1[1], sgn * r1[0]], dtype=np.float64)
    k = (4.0 / 3.0) * np.tan(span / 4.0) * r
    return np.array([p0, p0 + k * t0, p3 - k * t1, p3], dtype=np.float64)


def _cubic_curv_roughness(c, S=1.0):
    """Scale-invariant curvature variation energy along cubic Bezier `c` (penalizes ripples/S-wiggles)."""
    ts = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)
    d1 = BF._bez_d1(c, ts)
    d2 = BF._bez_d2(c, ts)
    sp2 = (d1 * d1).sum(axis=1)
    sp = np.sqrt(np.maximum(sp2, 1e-12))
    cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    kappa = cross / np.maximum(sp * sp2, 1e-12)
    # Multiply by chord length to make dimensionless; penalize curvature derivative
    chL = float(np.hypot(*(c[3] - c[0])))
    kn = kappa * max(chL, S)
    dk = np.diff(kn)
    return float((dk * dk).sum())


def _end_curvatures(c):
    """Exact signed curvature (kappa_0, kappa_1) at t=0 and t=1 of cubic Bezier `c`."""
    v0 = c[1] - c[0]
    v1 = c[2] - c[1]
    v2 = c[3] - c[2]
    n0 = float(np.hypot(v0[0], v0[1]))
    n2 = float(np.hypot(v2[0], v2[1]))
    if n0 < 1e-9 or n2 < 1e-9:
        return 0.0, 0.0
    k0 = (2.0 / 3.0) * (v0[0] * v1[1] - v0[1] * v1[0]) / (n0 ** 3)
    k1 = (2.0 / 3.0) * (v1[0] * v2[1] - v1[1] * v2[0]) / (n2 ** 3)
    return float(k0), float(k1)


def _estimate_smooth_tangents(Q, ta, tb):
    """Symmetric smooth unit forward tangents at every vertex of open polyline Q."""
    m = len(Q)
    T = np.zeros((m, 2), dtype=np.float64)
    T[0] = _unit(ta)
    T[-1] = _unit(-tb)
    for k in range(1, m - 1):
        r = min(3, k, m - 1 - k)
        # Symmetric weighted chord tangent (identical forward & reversed)
        v = Q[k + r] - Q[k - r]
        if r >= 2:
            v1 = Q[k + 1] - Q[k - 1]
            v = 0.65 * _unit(v) + 0.35 * _unit(v1)
        T[k] = _unit(v)
    return T


def _fit_quad_span(sub, t_start, t_end_fwd):
    """Fit a degree-elevated quadratic Bezier matching endpoint forward tangents; returns (ctrl, max_err, sse) or None."""
    n = len(sub)
    if n < 3:
        return None
    p0, p3 = sub[0], sub[-1]
    ch = p3 - p0
    chL = float(np.hypot(ch[0], ch[1]))
    det = float(t_start[0] * t_end_fwd[1] - t_start[1] * t_end_fwd[0])
    if abs(det) < 1e-4 or chL < 1e-7:
        return None
    s = float((ch[0] * t_end_fwd[1] - ch[1] * t_end_fwd[0]) / det)
    r = float((t_start[0] * ch[1] - t_start[1] * ch[0]) / det)
    if not (0.06 * chL < s < 1.15 * chL and 0.06 * chL < r < 1.15 * chL):
        return None
    q1 = 0.5 * ((p0 + s * t_start) + (p3 - r * t_end_fwd))
    ctrl = np.array([p0, (p0 + 2.0 * q1) / 3.0, (p3 + 2.0 * q1) / 3.0, p3], dtype=np.float64)
    u = BF._chord_param(sub)
    u = BF._reparam(sub, ctrl, u)
    u = BF._reparam(sub, ctrl, u)
    d2 = np.sum((BF._bez(ctrl, u) - sub) ** 2, axis=1)
    return ctrl, float(np.sqrt(d2.max())), float(d2.sum())


def _fit_cubic_span(sub, t_start, t_end_in, err):
    """Fit a single Schneider cubic with Newton reparam only when needed; returns (ctrl, max_err, sse)."""
    n = len(sub)
    if n == 2:
        d = float(np.hypot(*(sub[1] - sub[0]))) / 3.0
        c = np.array([sub[0], sub[0] + t_start * d, sub[1] + t_end_in * d, sub[1]], dtype=np.float64)
        return c, 0.0, 0.0
    u = BF._chord_param(sub)
    c = BF._gen_bezier(sub, u, t_start, t_end_in)
    e2, _ = BF._max_err(sub, c, u)
    # Only run Newton reparameterization when in the convergence band [0.85*err .. 3.8*err]
    if (0.85 * err) ** 2 < e2 < (3.8 * err) ** 2:
        for _ in range(4):
            u = BF._reparam(sub, c, u)
            c2 = BF._gen_bezier(sub, u, t_start, t_end_in)
            e2_new, _ = BF._max_err(sub, c2, u)
            if e2_new <= e2:
                c, e2 = c2, e2_new
                if e2 <= (0.85 * err) ** 2:
                    break
            else:
                break
    d2 = np.sum((BF._bez(c, u) - sub) ** 2, axis=1)
    return c, float(np.sqrt(d2.max())), float(d2.sum())


def fit_mdl_dp(Q, ta, tb, err=0.95, S=4.0, allow_arcs=True, line_tol=0.13, arc_tol=0.18):
    """Global Minimum-Description-Length Dynamic Programming curve fitter over L / A / C.

    Finds the globally optimal (minimum node count + lowest error + smoothest curvature) partition
    of a corner-free smooth polyline `Q` into straight lines ('L'), circular arcs ('A'), and
    G1-tangent-locked cubic Beziers ('C').

    Returns: list of `('L'|'A'|'C', ctrl_4x2_array)` tuples.
    """
    Q = np.asarray(Q, dtype=np.float64)
    m = len(Q)
    if m < 3:
        d = Q[-1] - Q[0]
        return [('L', np.array([Q[0], Q[0] + d / 3.0, Q[0] + 2.0 * d / 3.0, Q[-1]], dtype=np.float64))]

    T = _estimate_smooth_tangents(Q, ta, tb)

    # Select candidate DP breakpoints (symmetric: includes 0, m-1, curvature extrema, & stride)
    if m <= 36:
        nodes = list(range(m))
    else:
        stride = max(2, m // 36)
        cand = {0, m - 1}
        k = stride
        while k < m - 1 - k:
            cand.add(k)
            cand.add(m - 1 - k)
            k += stride
        cand.add(m // 2)
        if m >= 10:
            v1 = Q[2:] - Q[1:-1]
            v2 = Q[1:-1] - Q[:-2]
            cr = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
            dn = np.maximum(np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]), 1e-9)
            curv = cr / dn
            top_k = np.argsort(-curv)[:10] + 1
            for idx in top_k:
                cand.add(int(idx))
            if S >= 2.0 and len(curv) >= 2:
                d_curv = np.abs(np.diff(curv))
                top_tr = np.argsort(-d_curv)[:6]
                for idx_t in top_tr:
                    cand.add(int(idx_t) + 1)
                    cand.add(int(idx_t) + 2)
        nodes = sorted(cand)

    K = len(nodes)
    if JK.HAS_NUMBA:
        nodes_arr = np.asarray(nodes, dtype=np.int32)
        dp, prev_a, prev_kind, prev_ctrl = JK.jit_fit_mdl_dp(
            Q, T, nodes_arr, float(err), float(S), bool(allow_arcs), float(line_tol), float(arc_tol)
        )
        out = []
        cur = K - 1
        while cur > 0 and prev_kind[cur] != 0:
            a = int(prev_a[cur])
            kind_code = int(prev_kind[cur])
            if kind_code == 4:
                ia = int(nodes_arr[a])
                ib = int(nodes_arr[cur])
                fb = BF.fit_cubic(Q[ia:ib + 1], T[ia], -T[ib], err)
                for seg in reversed(fb):
                    out.append(('C', seg))
            else:
                kind = 'L' if kind_code == 1 else ('A' if kind_code == 2 else ('Q' if kind_code == 5 else 'C'))
                out.append((kind, prev_ctrl[cur].copy()))
            cur = a
        out.reverse()
        if not out:
            fb = BF.fit_cubic(Q, ta, tb, err)
            return [('C', s) for s in fb]
        return out

    # Pure-Python fallback when Numba is unavailable
    if S >= 2.0:
        sigma2 = max((0.56 * err) ** 2, 1e-6)
        BIC_L, BIC_A, BIC_Q, BIC_C = 5.8, 6.8, 7.6, 10.4
    else:
        sigma2 = max((0.41 * err) ** 2, 1e-6)
        BIC_L, BIC_A, BIC_Q, BIC_C = 2.9, 3.4, 3.8, 4.6
    lt_short = line_tol * S
    lt_long = max(line_tol * 1.45, 0.19) * S
    at = arc_tol * S

    dp = np.full(K, np.inf, dtype=np.float64)
    dp[0] = 0.0
    prev = [None] * K  # (a_idx, kind, ctrl)

    # Precompute cumulative arc length & cumulative absolute turning angle for exact branch-and-bound pruning
    diffs = np.diff(Q, axis=0)
    segl = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(segl)])
    cum_turn = np.zeros(m, dtype=np.float64)
    if m >= 3:
        v1 = diffs[:-1]; v2 = diffs[1:]
        cr = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        dt_ = (v1 * v2).sum(axis=1)
        ta_step = np.abs(np.arctan2(cr, dt_))
        cum_turn[1:-1] = np.cumsum(ta_step)
        cum_turn[-1] = cum_turn[-2]

    for a in range(K - 1):
        if not np.isfinite(dp[a]):
            continue
        ia = nodes[a]
        consec_fail = 0
        for b in range(a + 1, K):
            ib = nodes[b]
            # Exact geometric pruning: a single L/A/C cannot cleanly span >225 deg of turning
            if cum_turn[ib] - cum_turn[ia] > 3.95:
                break
            sub = Q[ia:ib + 1]
            ch = sub[-1] - sub[0]
            chL = float(np.hypot(ch[0], ch[1]))
            if chL < 1e-7:
                continue
            arc_l = cum_len[ib] - cum_len[ia]
            if arc_l > 2.6 * chL and b > a + 2:
                break

            best_seg = None  # (cost, kind, ctrl)

            # 1) Test Straight Line 'L'
            u_ch = ch / chL
            n_ch = np.array([-u_ch[1], u_ch[0]], dtype=np.float64)
            perp = np.abs((sub - sub[0]) @ n_ch)
            max_eL = float(perp.max())
            lt = lt_long if chL >= 5.0 * S else lt_short
            if max_eL <= lt:
                # Tangent check at interior joins: allow clean straight runs without creating sharp kinks
                tan_ok = True
                if ia > 0 and float(u_ch @ T[ia]) < 0.988:
                    tan_ok = False
                if ib < m - 1 and float(u_ch @ T[ib]) < 0.988:
                    tan_ok = False
                if tan_ok:
                    sse_L = float((perp * perp).sum())
                    # Gentle axis-alignment reward for true horizontal/vertical lines
                    ang_hv = min(abs(u_ch[0]), abs(u_ch[1]))
                    hv_bonus = -0.35 if (ang_hv < 0.03 and chL >= 2.5 * S) else 0.0
                    cost_L = BIC_L + sse_L / sigma2 + hv_bonus
                    ctrl_L = np.array([sub[0], sub[0] + ch / 3.0, sub[0] + 2.0 * ch / 3.0, sub[-1]], dtype=np.float64)
                    best_seg = (cost_L, 'L', ctrl_L)

            # 2) Test Circular Arc 'A' (when span isn't already ruler-straight)
            if allow_arcs and len(sub) >= 4 and (best_seg is None or max_eL > 0.06 * S):
                arc = _fit_arc_endpoints(sub)
                if arc is not None:
                    cen, r, max_eA, sse_A, t0_a, t1_a, sgn, span = arc
                    if 0.45 * S < r < 350.0 * S and max_eA <= at and span <= 0.92 * np.pi:
                        # Strict G1 tangent check with smooth boundary tangents (~4.5 deg)
                        if float(t0_a @ T[ia]) > 0.9965 and float(t1_a @ T[ib]) > 0.9965:
                            cost_A = BIC_A + sse_A / sigma2
                            if best_seg is None or cost_A < best_seg[0]:
                                ctrl_A = _arc_to_cubic(sub[0], sub[-1], cen, r, sgn, span)
                                best_seg = (cost_A, 'A', ctrl_A)

            # 2b) Test Native Quadratic Bezier 'Q'
            if len(sub) >= 3 and (best_seg is None or best_seg[1] != 'L' or max_eL > 0.04 * S):
                qfit = _fit_quad_span(sub, T[ia], T[ib])
                if qfit is not None:
                    q_ctrl, max_eQ, sse_Q = qfit
                    if max_eQ <= err:
                        cost_Q = BIC_Q + sse_Q / sigma2
                        if best_seg is None or cost_Q < best_seg[0]:
                            best_seg = (cost_Q, 'Q', q_ctrl)

            # 3) Test Tangent-Locked Cubic Bezier 'C'
            # Skip cubic test if straight line already fits to sub-pixel perfection
            if best_seg is None or best_seg[1] != 'L' or max_eL > 0.05 * S:
                c_ctrl, max_eC, sse_C = _fit_cubic_span(sub, T[ia], -T[ib], err)
                if max_eC <= err:
                    # Reject extreme handles or nasty curvature loops
                    h1 = float(np.hypot(*(c_ctrl[1] - c_ctrl[0])))
                    h2 = float(np.hypot(*(c_ctrl[3] - c_ctrl[2])))
                    if h1 <= 1.05 * chL + 1e-6 and h2 <= 1.05 * chL + 1e-6:
                        rough = _cubic_curv_roughness(c_ctrl, S=S)
                        cost_C = BIC_C + sse_C / sigma2 + 0.15 * rough
                        if best_seg is None or cost_C < best_seg[0]:
                            best_seg = (cost_C, 'C', c_ctrl)

            if best_seg is not None:
                consec_fail = 0
                cand_cost = dp[a] + best_seg[0]
                if cand_cost < dp[b]:
                    dp[b] = cand_cost
                    prev[b] = (a, best_seg[1], best_seg[2])
            else:
                consec_fail += 1
                if consec_fail >= 4 and b > a + 4:
                    break

        # Safety fallback: guarantee step a -> a+1 is always reachable via Schneider recursive split
        if not np.isfinite(dp[a + 1]):
            ib = nodes[a + 1]
            sub = Q[ia:ib + 1]
            fb = BF.fit_cubic(sub, T[ia], -T[ib], err)
            dp[a + 1] = dp[a] + BIC_C * len(fb) + 50.0
            prev[a + 1] = (a, 'FB', fb)

    # Backtrack optimal path
    out = []
    cur = K - 1
    while cur > 0 and prev[cur] is not None:
        a, kind, payload = prev[cur]
        if kind == 'FB':
            for seg in reversed(payload):
                out.append(('C', seg))
        else:
            out.append((kind, payload))
        cur = a
    out.reverse()
    if not out:
        fb = BF.fit_cubic(Q, ta, tb, err)
        return [('C', s) for s in fb]
    return out


def polish_g2_cubics(segs, Q, S=1.0, max_node_shift=0.28, lam_g2=0.32, lam_fair=0.06, max_nfev=20):
    """Vector-space G2 Curvature-Energy Polishing over a sequence of tangent-locked cubic segments.

    Parameterizes every interior smooth node with a single shared tangent angle (exact G1 by
    construction!) plus normal offset (clamped <= max_node_shift * S) and handle lengths, then runs
    bounded Trust-Region Reflective Gauss-Newton (`scipy.optimize.least_squares`) minimizing:
        data_fidelity + lam_g2 * (kappa_left - kappa_right)^2 + lam_fair * int(kappa'^2 ds)

    First & last endpoints and start/end tangents are strictly fixed -> 100% watertight at junctions!
    """
    M = len(segs)
    if M < 2 or M > 14:
        return segs

    # Map each dense point in Q to its owning segment [0..M-1] by cumulative chord projection
    nodes = [segs[0][0].copy()] + [c[3].copy() for c in segs]
    # Find nearest sample index in Q for each node (monotonic)
    node_idx = [0]
    for k in range(1, M):
        lo = node_idx[-1] + 1
        hi = len(Q) - (M - k)
        if lo >= hi:
            return segs
        d2 = np.sum((Q[lo:hi + 1] - nodes[k]) ** 2, axis=1)
        node_idx.append(lo + int(np.argmin(d2)))
    node_idx.append(len(Q) - 1)

    # Extract fixed endpoint tangents & initial interior parameters
    t_start = _unit(segs[0][1] - segs[0][0])
    t_end = _unit(segs[-1][3] - segs[-1][2])  # forward tangent at last node

    # Per-segment dense slices & initial u parameters
    sub_list = []
    u_list = []
    for k in range(M):
        sub = Q[node_idx[k]:node_idx[k + 1] + 1]
        if len(sub) < 2:
            return segs
        # Downsample very dense slices to <= 16 samples so least_squares stays crisp & fast
        if len(sub) > 16:
            idx_s = np.linspace(0, len(sub) - 1, 16).round().astype(int)
            sub = sub[idx_s]
        u = BF._chord_param(sub)
        sub_list.append(sub)
        u_list.append(u)

    # Initial node tangents, normals, and handle lengths
    # Layout of x:
    #   [dn_1..dn_{M-1}, dth_1..dth_{M-1}, a_0^+, a_1^-, a_1^+, ..., a_{M-1}^-, a_{M-1}^+, a_M^-]
    # Total vars: 2*(M-1) + 2*M = 4*M - 2
    base_pts = [nodes[k].copy() for k in range(1, M)]
    base_th = []
    base_n = []
    a_init = [max(0.08 * S, float(np.hypot(*(segs[0][1] - segs[0][0]))))]
    a_hi = [max(0.5 * S, 1.8 * float(np.hypot(*(segs[0][3] - segs[0][0]))))]

    for k in range(1, M):
        v_l = segs[k - 1][3] - segs[k - 1][2]
        v_r = segs[k][1] - segs[k][0]
        tl = _unit(v_l)
        tr = _unit(v_r)
        # Only polish genuinely smooth G1 joins; if there's an intentional >25 deg corner, bail out
        if float(tl @ tr) < 0.90:
            return segs
        tm = _unit(tl + tr)
        base_th.append(float(np.arctan2(tm[1], tm[0])))
        base_n.append(np.array([-tm[1], tm[0]], dtype=np.float64))
        ch_prev = float(np.hypot(*(segs[k - 1][3] - segs[k - 1][0])))
        ch_next = float(np.hypot(*(segs[k][3] - segs[k][0])))
        a_init.append(max(0.08 * S, float(np.hypot(*v_l))))
        a_hi.append(max(0.5 * S, 1.8 * ch_prev))
        a_init.append(max(0.08 * S, float(np.hypot(*v_r))))
        a_hi.append(max(0.5 * S, 1.8 * ch_next))

    a_init.append(max(0.08 * S, float(np.hypot(*(segs[-1][3] - segs[-1][2])))))
    a_hi.append(max(0.5 * S, 1.8 * float(np.hypot(*(segs[-1][3] - segs[-1][0])))))

    x0 = np.concatenate([np.zeros(M - 1), np.zeros(M - 1), np.array(a_init, dtype=np.float64)])
    shift_lim = max_node_shift * S
    lb = np.concatenate([np.full(M - 1, -shift_lim), np.full(M - 1, -0.35), np.full(2 * M, 0.04 * S)])
    ub = np.concatenate([np.full(M - 1, shift_lim), np.full(M - 1, 0.35), np.array(a_hi, dtype=np.float64)])
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    def _unpack(x):
        dns = x[:M - 1]
        dths = x[M - 1:2 * (M - 1)]
        aa = x[2 * (M - 1):]
        P_list = [nodes[0]]
        T_list = [t_start]
        for k in range(M - 1):
            P_list.append(base_pts[k] + dns[k] * base_n[k])
            th = base_th[k] + dths[k]
            T_list.append(np.array([np.cos(th), np.sin(th)], dtype=np.float64))
        P_list.append(nodes[-1])
        T_list.append(t_end)
        ctrls = []
        for k in range(M):
            p0 = P_list[k]
            p3 = P_list[k + 1]
            p1 = p0 + aa[2 * k] * T_list[k]
            p2 = p3 - aa[2 * k + 1] * T_list[k + 1]
            ctrls.append(np.array([p0, p1, p2, p3], dtype=np.float64))
        return ctrls

    w_g2 = np.sqrt(lam_g2) * (S * 3.0)
    w_fair = np.sqrt(lam_fair) * (S * 1.5)
    ts_f = np.array([0.1, 0.3, 0.5, 0.7, 0.9], dtype=np.float64)

    if JK.HAS_NUMBA:
        node0 = np.ascontiguousarray(nodes[0], dtype=np.float64)
        node_last = np.ascontiguousarray(nodes[-1], dtype=np.float64)
        base_pts_arr = np.ascontiguousarray(base_pts, dtype=np.float64)
        base_th_arr = np.ascontiguousarray(base_th, dtype=np.float64)
        base_n_arr = np.ascontiguousarray(base_n, dtype=np.float64)
        flat_subs = np.ascontiguousarray(np.vstack(sub_list), dtype=np.float64)
        flat_us = np.ascontiguousarray(np.concatenate(u_list), dtype=np.float64)
        sub_offsets = np.zeros(M + 1, dtype=np.int32)
        for k in range(M):
            sub_offsets[k + 1] = sub_offsets[k] + len(sub_list[k])

        def _residuals(x):
            return JK.jit_g2_residuals(
                x, M, node0, node_last, t_start, t_end,
                base_pts_arr, base_th_arr, base_n_arr,
                flat_subs, flat_us, sub_offsets,
                float(S), float(w_g2), float(w_fair),
            )
    else:
        def _residuals(x):
            ctrls = _unpack(x)
            res = []
            curvs = []
            for k in range(M):
                c = ctrls[k]
                diff = (BF._bez(c, u_list[k]) - sub_list[k]) / S
                res.append(diff.ravel())
                curvs.append(_end_curvatures(c))
                # Fairness: smooth curvature derivative inside each cubic
                d1 = BF._bez_d1(c, ts_f)
                d2 = BF._bez_d2(c, ts_f)
                sp2 = (d1 * d1).sum(axis=1)
                sp = np.sqrt(np.maximum(sp2, 1e-9))
                kap = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(sp * sp2, 1e-9)
                res.append(w_fair * np.diff(kap))
            # G2 curvature continuity across every interior smooth join
            g2_r = np.array([w_g2 * (curvs[k - 1][1] - curvs[k][0]) for k in range(1, M)], dtype=np.float64)
            res.append(g2_r)
            return np.concatenate(res)

    # Measure baseline data error
    def _max_data_err(ctrls):
        me = 0.0
        for k in range(M):
            d = np.hypot(*(BF._bez(ctrls[k], u_list[k]) - sub_list[k]).T)
            me = max(me, float(d.max()))
        return me

    err_before = _max_data_err(segs)
    try:
        sol = least_squares(_residuals, x0, bounds=(lb, ub), method='trf', max_nfev=max_nfev, ftol=1e-4, xtol=1e-4)
        cand = _unpack(sol.x)
        err_after = _max_data_err(cand)
        # Accept strictly if data fidelity stays tight
        if err_after <= max(err_before * 1.18, 0.45 * S):
            return cand
    except Exception:
        pass
    return segs


def coalesce_smooth_segs(segs, S=4.0, err=0.95, line_tol=0.16, arc_tol=0.20):
    """Drift-free post-polish segment coalescing: merges adjacent G1-smooth `(c1, c2)` pairs
    while checking error strictly against the original pre-coalesced reference geometry."""
    if len(segs) < 2:
        return segs
    if _TC is not None:
        arr = np.ascontiguousarray(np.asarray(segs, dtype=np.float64))
        res = _TC.coalesce_smooth_segs_rs(arr, float(S), float(err), float(line_tol), float(arc_tol))
        return [res[i] for i in range(len(res))]
    out = [c.copy() for c in segs]
    ts = np.linspace(0.0, 1.0, 9)[:, None]
    mt = 1.0 - ts
    lt = max(line_tol, 0.14 if S >= 2.0 else 0.11) * S
    at = (arc_tol if S >= 2.0 else min(arc_tol, 0.16)) * S
    err_lim = (0.62 if S >= 2.0 else 0.52) * err

    def _eval_pts(c):
        return (mt ** 3) * c[0] + 3.0 * (mt ** 2) * ts * c[1] + 3.0 * mt * (ts ** 2) * c[2] + (ts ** 3) * c[3]

    refs = [_eval_pts(c) for c in out]

    for _ in range(2):
        merged_any = False
        nxt_c = []
        nxt_r = []
        i = 0
        n = len(out)
        while i < n:
            if i == n - 1:
                nxt_c.append(out[i])
                nxt_r.append(refs[i])
                break
            c1, c2 = out[i], out[i + 1]
            t1_e = _unit(c1[3] - c1[2])
            t2_s = _unit(c2[1] - c2[0])
            if float(t1_e @ t2_s) < 0.990:
                nxt_c.append(c1)
                nxt_r.append(refs[i])
                i += 1
                continue

            t_s = _unit(c1[1] - c1[0])
            t_e = _unit(c2[3] - c2[2])
            if float(t_s @ t_e) <= -0.50:
                nxt_c.append(c1)
                nxt_r.append(refs[i])
                i += 1
                continue

            ch = c2[3] - c1[0]
            chL = float(np.hypot(ch[0], ch[1]))
            if chL < 1e-6:
                nxt_c.append(c1)
                nxt_r.append(refs[i])
                i += 1
                continue

            pts_ref = np.vstack([refs[i], refs[i + 1][1:]])
            if len(pts_ref) > 33:
                pts_ref = pts_ref[np.linspace(0, len(pts_ref) - 1, 33).round().astype(int)]
            arc_l = float(np.hypot(*np.diff(pts_ref, axis=0).T).sum())
            if arc_l > 2.0 * chL:
                nxt_c.append(c1)
                nxt_r.append(refs[i])
                i += 1
                continue

            u_ch = ch / chL
            n_ch = np.array([-u_ch[1], u_ch[0]], dtype=np.float64)
            max_perp = float(np.abs((pts_ref - c1[0]) @ n_ch).max())
            cand = None
            if max_perp <= lt and float(t_s @ u_ch) >= 0.98 and float(t_e @ u_ch) >= 0.98:
                cand = np.array([c1[0], c1[0] + ch / 3.0, c1[0] + 2.0 * ch / 3.0, c2[3]], dtype=np.float64)

            if cand is None:
                arc = _fit_arc_endpoints(pts_ref)
                if arc is not None:
                    cen, r, max_eA, _, t0_a, t1_a, sgn, span = arc
                    if 0.45 * S < r < 350.0 * S and max_eA <= at and span <= 0.85 * np.pi:
                        if float(t0_a @ t_s) > 0.997 and float(t1_a @ t_e) > 0.997:
                            cand = _arc_to_cubic(c1[0], c2[3], cen, r, sgn, span)

            if cand is None:
                c_m, max_eC, _ = _fit_cubic_span(pts_ref, t_s, -t_e, err_lim)
                if max_eC <= err_lim:
                    h1 = float(np.hypot(*(c_m[1] - c_m[0])))
                    h2 = float(np.hypot(*(c_m[3] - c_m[2])))
                    if h1 <= 1.55 * chL and h2 <= 1.55 * chL:
                        r1 = _cubic_curv_roughness(c1, S=S)
                        r2 = _cubic_curv_roughness(c2, S=S)
                        if _cubic_curv_roughness(c_m, S=S) <= 1.15 * (r1 + r2 + 0.30):
                            cand = c_m

            if cand is not None:
                nxt_c.append(cand)
                nxt_r.append(pts_ref)
                i += 2
                merged_any = True
            else:
                nxt_c.append(c1)
                nxt_r.append(refs[i])
                i += 1
        out = nxt_c
        refs = nxt_r
        if not merged_any or len(out) < 2:
            break
    return out


def _critic_repair(
    typed_segs, Q, S=1.0, err=0.95, fair_weight=0.06, max_node_shift=0.28, line_tol=0.14, arc_tol=0.18,
    closed=False, lock_start_tan=True, lock_end_tan=True,
):
    """Auto Geometric Critic delegating global G2 fairing and knot reduction to `global_optimizer`."""
    return GO.optimize_smooth_run(
        typed_segs, Q, S=S, err=err, closed=closed, fair_weight=fair_weight,
        max_node_shift=max_node_shift, line_tol=line_tol, arc_tol=arc_tol,
        lock_start_tan=lock_start_tan, lock_end_tan=lock_end_tan,
    )


def solve_smooth_span(
    Q, ta, tb, err=0.95, S=4.0, allow_arcs=True, line_tol=0.14, arc_tol=0.18, polish_g2=True,
    fair_weight=0.06, max_node_shift=0.28, closed=False, lock_start_tan=True, lock_end_tan=True,
):
    """Canonical-orientation Global MDL DP + G2 Curvature-Energy Polishing for a corner-free smooth span.

    Canonicalizes `Q` lexicographically before solving so forward and reverse traversals of any shared
    boundary chain produce 100.0% bit-identical Bezier geometry!
    """
    Q = np.asarray(Q, dtype=np.float64)
    if len(Q) < 3:
        d = Q[-1] - Q[0]
        return [np.array([Q[0], Q[0] + d / 3.0, Q[0] + 2.0 * d / 3.0, Q[-1]], dtype=np.float64)]

    # Deterministic orientation canonicalization (ensures bit-identical reversal!)
    flip = False
    if not closed:
        p_start = (round(float(Q[0, 0]), 5), round(float(Q[0, 1]), 5))
        p_end = (round(float(Q[-1, 0]), 5), round(float(Q[-1, 1]), 5))
        flip = p_end < p_start
        if p_end == p_start and len(Q) >= 3:
            p_a = (round(float(Q[1, 0]), 5), round(float(Q[1, 1]), 5))
            p_b = (round(float(Q[-2, 0]), 5), round(float(Q[-2, 1]), 5))
            flip = p_b < p_a

    if flip:
        Qc = Q[::-1].copy()
        tac, tbc = tb, ta
        lock_s, lock_e = lock_end_tan, lock_start_tan
    else:
        Qc = Q
        tac, tbc = ta, tb
        lock_s, lock_e = lock_start_tan, lock_end_tan

    typed = fit_mdl_dp(Qc, tac, tbc, err=err, S=S, allow_arcs=allow_arcs, line_tol=line_tol, arc_tol=arc_tol)
    if polish_g2:
        segs = _critic_repair(
            typed, Qc, S=S, err=err, fair_weight=fair_weight, max_node_shift=max_node_shift,
            line_tol=line_tol, arc_tol=arc_tol, closed=closed, lock_start_tan=lock_s, lock_end_tan=lock_e,
        )
    else:
        segs = [c for _, c in typed]

    if flip:
        segs = [c[::-1].copy() for c in segs[::-1]]
    return segs


def _scan_locked_straight_runs(Q_scan, S=4.0, closed_loop=False):
    """Detect maximal straight wall runs on lightly denoised polyline `Q_scan` BEFORE long-range Taubin.

    Uses strict RMS, sagitta & estimated-radius guards (`R_est >= 40*S`, `|mid_sag| <= 0.085*S`) so smooth
    circles and ovals are NEVER flattened, while genuine straight borders with small pixel jitter lock crisp.
    Returns list of `(i0_trimmed, i1_trimmed, centroid, unit_dir)` ordered along `Q_scan`."""
    m = len(Q_scan)
    if m < 10:
        return []
    max_err = 0.17 * S
    max_rms = 0.095 * S
    max_mid_sag = 0.075 * S
    min_radius = 45.0 * S
    sin_2deg = float(np.sin(np.radians(2.0)))
    runs = []
    i = 0
    while i <= m - 5:
        best = None
        j = i + 4
        while j < m:
            sub = Q_scan[i:j + 1]
            ch = sub[-1] - sub[0]
            chL = float(np.hypot(ch[0], ch[1]))
            if chL < 1e-6:
                j += 1
                continue
            c_tls, u_tls, err_tls = _fit_line_tls(sub)
            if err_tls > max_err:
                break
            sin_hv = min(abs(float(u_tls[0])), abs(float(u_tls[1])))
            min_len = (7.5 * S) if sin_hv < sin_2deg else (8.5 * S)
            if chL >= min_len:
                n_tls = np.array([-u_tls[1], u_tls[0]], dtype=np.float64)
                d_perp = (sub - c_tls) @ n_tls
                rms_tls = float(np.sqrt(np.mean(d_perp * d_perp)))
                q_mid = len(sub) // 2
                lo_m = max(1, q_mid - max(1, len(sub) // 6))
                hi_m = min(len(sub) - 1, q_mid + max(1, len(sub) // 6) + 1)
                mid_sag = abs(float(np.median(d_perp[lo_m:hi_m]) - 0.5 * (d_perp[0] + d_perp[-1])))
                r_est = (chL * chL) / max(8.0 * max(mid_sag, 1e-6), 1e-6)
                if rms_tls <= max_rms and mid_sag <= max_mid_sag and r_est >= min_radius:
                    best = (i, j, c_tls, u_tls)
            j += 1
        if best is not None:
            bi0, bi1, _, _ = best
            t0 = bi0 + (1 if (closed_loop or bi0 > 0) else 0)
            t1 = bi1 - (1 if (closed_loop or bi1 < m - 1) else 0)
            if t1 - t0 >= 3:
                sub_t = Q_scan[t0:t1 + 1]
                ch_t = sub_t[-1] - sub_t[0]
                chL_t = float(np.hypot(ch_t[0], ch_t[1]))
                c_t, u_t, err_t = _fit_line_tls(sub_t)
                n_t = np.array([-u_t[1], u_t[0]], dtype=np.float64)
                dp_t = (sub_t - c_t) @ n_t
                rms_t = float(np.sqrt(np.mean(dp_t * dp_t)))
                sin_hv_t = min(abs(float(u_t[0])), abs(float(u_t[1])))
                min_trim = (6.5 * S) if sin_hv_t < sin_2deg else (7.5 * S)
                if chL_t >= min_trim and err_t <= max_err and rms_t <= max_rms:
                    # Smooth-curve continuity guard: skip locking short straight chords inside gentle arcs/quads
                    ext = max(8, int(round(4.0 * S)))
                    ext_windows = []
                    if t0 >= 4:
                        ext_windows.append((max(0, t0 - ext), t1))
                    if m - 1 - t1 >= 4:
                        ext_windows.append((t0, min(m - 1, t1 + ext)))
                    if t0 >= 3 and m - 1 - t1 >= 3:
                        ext_windows.append((max(0, t0 - ext), min(m - 1, t1 + ext)))
                    is_smooth_curve = False
                    for e0, e1 in ext_windows:
                        if e1 - e0 < 8:
                            continue
                        sub_e = Q_scan[e0:e1 + 1]
                        if float(np.abs((sub_e - c_t) @ n_t).max()) < 0.40 * S:
                            continue
                        arc_e = _fit_arc_endpoints(sub_e)
                        if arc_e is not None and arc_e[2] <= 0.16 * S and arc_e[7] <= 0.85 * np.pi:
                            is_smooth_curve = True
                            break
                        k_t = max(1, min(4, len(sub_e) // 4))
                        ta = _unit(sub_e[k_t] - sub_e[0])
                        tb = _unit(sub_e[-1] - sub_e[-1 - k_t])
                        qf = _fit_quad_span(sub_e, ta, tb)
                        if qf is not None and qf[1] <= 0.16 * S:
                            is_smooth_curve = True
                            break
                        if (
                            S >= 2.0
                            and chL_t <= 14.0 * S
                            and arc_e is not None
                            and arc_e[1] >= 18.0 * S
                            and arc_e[2] <= 0.36 * S
                            and arc_e[7] <= 0.65 * np.pi
                        ):
                            _, ce_e, _ = _fit_cubic_span(sub_e, ta, -tb, 0.28 * S)
                            if ce_e <= 0.28 * S:
                                is_smooth_curve = True
                                break
                    if not is_smooth_curve:
                        runs.append((t0, t1, c_t, u_t))
                        i = t1 + 1
                        continue
        i += 1
    return runs


def _snap_run_axis_and_endpoints(runs, Q_raw, closed_loop=False, S=4.0, max_shift=0.30):
    """Snap near-H/V runs within 2 deg (capped by max_shift) and compute exact endpoints keeping open ends FIXED."""
    sin_2deg = float(np.sin(np.radians(2.0)))
    m = len(Q_raw)
    max_s = max_shift * S
    snapped = []
    for i0, i1, c_tls, u_tls in runs:
        fixed_start = (not closed_loop) and (i0 == 0)
        fixed_end = (not closed_loop) and (i1 == m - 1)
        u_eff = u_tls.copy()
        c_eff = c_tls.copy()
        L_run = float(np.hypot(*(Q_raw[i1] - Q_raw[i0])))
        disp_mult = 1.0 if (fixed_start ^ fixed_end) else 0.5
        if abs(float(u_eff[1])) < sin_2deg and disp_mult * L_run * abs(float(u_eff[1])) <= max_s:
            u_eff = np.array([1.0 if u_eff[0] >= 0.0 else -1.0, 0.0], dtype=np.float64)
        elif abs(float(u_eff[0])) < sin_2deg and disp_mult * L_run * abs(float(u_eff[0])) <= max_s:
            u_eff = np.array([0.0, 1.0 if u_eff[1] >= 0.0 else -1.0], dtype=np.float64)
        if fixed_start and not fixed_end:
            c_eff = Q_raw[0].copy()
        elif fixed_end and not fixed_start:
            c_eff = Q_raw[-1].copy()
        p_s = Q_raw[0].copy() if fixed_start else (c_eff + float((Q_raw[i0] - c_eff) @ u_eff) * u_eff)
        p_e = Q_raw[-1].copy() if fixed_end else (c_eff + float((Q_raw[i1] - c_eff) @ u_eff) * u_eff)
        u_final = _unit(p_e - p_s) if float(np.hypot(*(p_e - p_s))) > 1e-6 else u_eff
        snapped.append((i0, i1, p_s, p_e, u_final))
    return snapped


def _fit_curved_gap(G_raw, p_start, p_end, u_prev, u_next, sm_c, md_c, err_c, S, lt_eff, at_eff, fw, mns):
    """Smooth and fit an un-straight gap with optional G1 tangent alignment onto flanking straight runs."""
    G = G_raw.copy()
    G[0] = p_start
    G[-1] = p_end
    if len(G) < 3:
        d = G[-1] - G[0]
        return [np.array([G[0], G[0] + d / 3.0, G[0] + 2.0 * d / 3.0, G[-1]], dtype=np.float64)]
    if len(G) >= 5 and sm_c > 0:
        sm_g = min(sm_c, max(4, int(len(G) * 1.25)))
        G = BF.taubin(G, sm_g, False, max_dev=md_c)
        G[0] = p_start
        G[-1] = p_end
    ch_g = G[-1] - G[0]
    chL_g = float(np.hypot(ch_g[0], ch_g[1]))
    if len(G) < 8 and chL_g > 1e-6:
        nn_g = np.array([-ch_g[1], ch_g[0]], dtype=np.float64) / chL_g
        max_perp_g = float(np.abs((G - G[0]) @ nn_g).max())
        if chL_g <= 1.6 * S and max_perp_g <= 0.12 * S:
            return [np.array([G[0], G[0] + ch_g / 3.0, G[0] + 2.0 * ch_g / 3.0, G[-1]], dtype=np.float64)]
    k_t = min(3, len(G) - 1)
    ta_nat = _unit(G[k_t] - G[0])
    tb_nat = _unit(G[-1 - k_t] - G[-1])
    lock_s = u_prev is not None and float(u_prev @ ta_nat) > 0.80
    lock_e = u_next is not None and float((-u_next) @ tb_nat) > 0.80
    ta = u_prev if lock_s else ta_nat
    tb = (-u_next) if lock_e else tb_nat
    if len(G) >= 8:
        return solve_smooth_span(
            G, ta, tb, err=err_c, S=S, allow_arcs=True,
            line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20),
            polish_g2=True, fair_weight=fw, max_node_shift=mns,
            closed=False, lock_start_tan=lock_s, lock_end_tan=lock_e,
        )
    segs = BF.fit_cubic(G, ta, tb, err_c)
    out_segs = []
    for c in segs:
        dc = c[3] - c[0]
        Lc = float(np.hypot(dc[0], dc[1]))
        if 1e-6 < Lc < 2.5 * S:
            uc = dc / Lc
            p1_proj = float((c[1] - c[0]) @ uc)
            p2_proj = float((c[3] - c[2]) @ uc)
            if p1_proj < -0.05 * Lc or p2_proj < -0.05 * Lc:
                out_segs.append(np.array([c[0], c[0] + dc / 3.0, c[0] + 2.0 * dc / 3.0, c[3]], dtype=np.float64))
                continue
            if p1_proj + p2_proj > 1.05 * Lc:
                h1 = float(np.hypot(*(c[1] - c[0])))
                h2 = float(np.hypot(*(c[3] - c[2])))
                max_h = max(h1, h2)
                if max_h > 0.45 * Lc:
                    sc = (0.45 * Lc) / max_h
                    c = np.array([
                        c[0],
                        c[0] + sc * (c[1] - c[0]),
                        c[3] + sc * (c[2] - c[3]),
                        c[3],
                    ], dtype=np.float64)
        out_segs.append(c)
    return out_segs


def _fallback_smooth_fit(Q_w, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift, closed_loop):
    """Shared fallback curve fit when no locked straight wall runs exist or polyline is short."""
    Q_s = BF.taubin(Q_w, sm_c, closed_loop, max_dev=md_c)
    if len(Q_w) < 10 and not closed_loop:
        k_t = min(3, len(Q_s) - 1)
        return BF.fit_cubic(Q_s, _unit(Q_s[k_t] - Q_s[0]), _unit(Q_s[-1 - k_t] - Q_s[-1]), err_c)
    if closed_loop:
        Qc = np.vstack([Q_s, Q_s[:1]])
        t = _unit(Q_s[2 % len(Q_s)] - Q_s[-2])
        ta, tb = t, -t
    else:
        Qc = Q_s
        k_t = min(4, len(Q_s) - 1)
        ta = _unit(Q_s[k_t] - Q_s[0])
        tb = _unit(Q_s[-1 - k_t] - Q_s[-1])
    return solve_smooth_span(
        Qc, ta, tb, err=err_c, S=S, allow_arcs=True,
        line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20),
        polish_g2=True, fair_weight=fair_weight, max_node_shift=max_node_shift,
        closed=closed_loop,
    )


def fit_span_locking_straight_runs(
    Q_raw, sm_c, md_c, err_c, S=4.0, lt_eff=0.18, at_eff=0.20, fair_weight=0.12, max_node_shift=0.30, closed_loop=False
):
    """Fit a smooth polyline (or cornerless closed loop) while locking maximal straight walls BEFORE Taubin blurring."""
    Q = np.asarray(Q_raw, dtype=np.float64)
    m = len(Q)
    if m < 10:
        return _fallback_smooth_fit(Q, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift, closed_loop)

    if not closed_loop:
        p_s = (round(float(Q[0, 0]), 5), round(float(Q[0, 1]), 5))
        p_e = (round(float(Q[-1, 0]), 5), round(float(Q[-1, 1]), 5))
        flip = p_e < p_s
        if p_e == p_s and m >= 3:
            p_a = (round(float(Q[1, 0]), 5), round(float(Q[1, 1]), 5))
            p_b = (round(float(Q[-2, 0]), 5), round(float(Q[-2, 1]), 5))
            flip = p_b < p_a
        Qw = Q[::-1].copy() if flip else Q.copy()
    else:
        flip = False
        Qw = Q.copy()

    Q_scan = BF.taubin(Qw, 3, closed_loop, max_dev=0.65)
    runs = _scan_locked_straight_runs(Q_scan, S=S, closed_loop=closed_loop)

    if not runs:
        segs = _fallback_smooth_fit(Qw, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift, closed_loop)
        return [c[::-1].copy() for c in segs[::-1]] if flip else segs

    if closed_loop and runs[0][0] > 0:
        shift_r = runs[0][0]
        Qw = np.roll(Qw, -shift_r, axis=0)
        Q_scan = np.roll(Q_scan, -shift_r, axis=0)
        runs = [((i0 - shift_r) % m, (i1 - shift_r) % m, c, u) for i0, i1, c, u in runs]
        runs = [(i0, i1, c, u) for i0, i1, c, u in runs if i1 >= i0]
        if not runs:
            return _fallback_smooth_fit(Qw, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift, True)

    locked = _snap_run_axis_and_endpoints(runs, Qw, closed_loop=closed_loop, S=S)
    out = []
    if closed_loop:
        n_l = len(locked)
        for k in range(n_l):
            i0, i1, p_s, p_e, u_k = locked[k]
            d = p_e - p_s
            out.append(np.array([p_s, p_s + d / 3.0, p_s + 2.0 * d / 3.0, p_e], dtype=np.float64))
            nxt_i0, _, nxt_ps, _, u_nxt = locked[(k + 1) % n_l]
            if k + 1 < n_l:
                gap = Qw[i1:nxt_i0 + 1]
            else:
                gap = np.vstack([Qw[i1:], Qw[:nxt_i0 + 1]])
            out.extend(_fit_curved_gap(gap, p_e, nxt_ps, u_k, u_nxt, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift))
        return out

    cur_idx = 0
    cur_pt = Qw[0].copy()
    u_prev = None
    for i0, i1, p_s, p_e, u_k in locked:
        if i0 > cur_idx:
            out.extend(_fit_curved_gap(Qw[cur_idx:i0 + 1], cur_pt, p_s, u_prev, u_k, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift))
        elif float(np.hypot(*(p_s - cur_pt))) > 1e-6:
            d_b = p_s - cur_pt
            out.append(np.array([cur_pt, cur_pt + d_b / 3.0, cur_pt + 2.0 * d_b / 3.0, p_s], dtype=np.float64))
        d = p_e - p_s
        out.append(np.array([p_s, p_s + d / 3.0, p_s + 2.0 * d / 3.0, p_e], dtype=np.float64))
        cur_idx = i1
        cur_pt = p_e
        u_prev = u_k
    if cur_idx < m - 1:
        out.extend(_fit_curved_gap(Qw[cur_idx:], cur_pt, Qw[-1].copy(), u_prev, None, sm_c, md_c, err_c, S, lt_eff, at_eff, fair_weight, max_node_shift))
    elif float(np.hypot(*(Qw[-1] - cur_pt))) > 1e-6:
        d_e = Qw[-1] - cur_pt
        out.append(np.array([cur_pt, cur_pt + d_e / 3.0, cur_pt + 2.0 * d_e / 3.0, Qw[-1]], dtype=np.float64))

    return [c[::-1].copy() for c in out[::-1]] if flip else out


def snap_bilateral_symmetry(pts, S=4.0, p95_tol=0.35, max_tol=0.70, blend=0.35):
    """Detect clean vertical/horizontal bilateral symmetry on an isolated closed loop and
    gently blend matching mirror pairs toward exact bilateral symmetry."""
    P = np.asarray(pts, dtype=np.float64)
    closed = len(P) >= 3 and float(np.hypot(*(P[-1] - P[0]))) < 1e-6
    Q = P[:-1].copy() if closed else P.copy()
    N = len(Q)
    if N < 16 or N > 512:
        return pts
    cx, cy = float(Q[:, 0].mean()), float(Q[:, 1].mean())

    for axis in (0, 1):
        if axis == 0:
            P_mir = np.column_stack([2.0 * cx - Q[:, 0], Q[:, 1]])
        else:
            P_mir = np.column_stack([Q[:, 0], 2.0 * cy - Q[:, 1]])
        dx = Q[:, 0:1] - P_mir[:, 0][None, :]
        dy = Q[:, 1:2] - P_mir[:, 1][None, :]
        d2 = dx * dx + dy * dy
        nn_idx = d2.argmin(axis=1)
        d_min = np.sqrt(d2[np.arange(N), nn_idx])
        if float(np.percentile(d_min, 95)) <= p95_tol * S and float(d_min.max()) <= max_tol * S:
            eff_blend = max(blend, 0.85) if (S >= 2.0 and float(np.percentile(d_min, 95)) <= 0.20 * S and float(d_min.max()) <= 0.42 * S) else blend
            Q_sym = (1.0 - eff_blend) * Q + eff_blend * P_mir[nn_idx]
            return np.vstack([Q_sym, Q_sym[:1]]) if closed else Q_sym
    return pts


def snap_hv_open_segs(segs, S=4.0, angle_deg=1.3, min_len=4.0, line_tol=0.14, max_shift=0.30):
    """Snap interior near-horizontal / near-vertical straight segments on an open chain to
    exact H/V while keeping chain start/end vertices (`segs[0][0]`, `segs[-1][3]`) 100% FIXED."""
    n = len(segs)
    if n < 3:
        return segs
    out = [c.copy() for c in segs]
    sin_thr = np.sin(np.radians(angle_deg))
    lt = line_tol * S
    ml = min_len * S
    max_disp = 2.0 * max_shift * S

    for k in range(1, n - 1):
        c = out[k]
        ch = c[3] - c[0]
        L = float(np.hypot(ch[0], ch[1]))
        if L < ml:
            continue
        nn = np.array([-ch[1], ch[0]], dtype=np.float64) / L
        if max(abs(float((c[1] - c[0]) @ nn)), abs(float((c[2] - c[0]) @ nn))) > lt:
            continue
        if abs(ch[1]) <= max_disp and abs(ch[1]) / L < sin_thr:
            ym = 0.5 * (c[0, 1] + c[3, 1])
            d0 = ym - c[0, 1]; d3 = ym - c[3, 1]
            c[0, 1] = ym; c[3, 1] = ym
            c[1] = c[0] + (c[3] - c[0]) / 3.0
            c[2] = c[0] + 2.0 * (c[3] - c[0]) / 3.0
            prev = out[k - 1]
            nxt = out[k + 1]
            prev[3, 1] = ym; prev[2, 1] += d0
            nxt[0, 1] = ym; nxt[1, 1] += d3
        elif abs(ch[0]) <= max_disp and abs(ch[0]) / L < sin_thr:
            xm = 0.5 * (c[0, 0] + c[3, 0])
            d0 = xm - c[0, 0]; d3 = xm - c[3, 0]
            c[0, 0] = xm; c[3, 0] = xm
            c[1] = c[0] + (c[3] - c[0]) / 3.0
            c[2] = c[0] + 2.0 * (c[3] - c[0]) / 3.0
            prev = out[k - 1]
            nxt = out[k + 1]
            prev[3, 0] = xm; prev[2, 0] += d0
            nxt[0, 0] = xm; nxt[1, 0] += d3
    return out


def snap_hv_closed_segs(segs, S=1.0, angle_deg=1.5, min_len=2.2, line_tol=0.14, max_shift=0.30):
    """Snap near-horizontal / near-vertical straight segments inside a closed loop to exact H/V
    while updating the adjacent segment endpoint identically so the loop remains 100% closed."""
    n = len(segs)
    if n < 2:
        return segs
    out = [c.copy() for c in segs]
    sin_thr = np.sin(np.radians(angle_deg))
    lt = line_tol * S
    ml = min_len * S
    max_disp = 2.0 * max_shift * S

    for k in range(n):
        c = out[k]
        ch = c[3] - c[0]
        L = float(np.hypot(ch[0], ch[1]))
        if L < ml:
            continue
        nn = np.array([-ch[1], ch[0]], dtype=np.float64) / L
        if max(abs(float((c[1] - c[0]) @ nn)), abs(float((c[2] - c[0]) @ nn))) > lt:
            continue
        # Straight segment! Check horizontal or vertical
        if abs(ch[1]) <= max_disp and abs(ch[1]) / L < sin_thr:
            ym = 0.5 * (c[0, 1] + c[3, 1])
            d0 = ym - c[0, 1]; d3 = ym - c[3, 1]
            c[0, 1] = ym; c[3, 1] = ym
            c[1] = c[0] + (c[3] - c[0]) / 3.0
            c[2] = c[0] + 2.0 * (c[3] - c[0]) / 3.0
            # Keep previous & next endpoints glued cleanly
            prev = out[(k - 1) % n]
            nxt = out[(k + 1) % n]
            prev[3, 1] = ym; prev[2, 1] += d0
            nxt[0, 1] = ym; nxt[1, 1] += d3
        elif abs(ch[0]) <= max_disp and abs(ch[0]) / L < sin_thr:
            xm = 0.5 * (c[0, 0] + c[3, 0])
            d0 = xm - c[0, 0]; d3 = xm - c[3, 0]
            c[0, 0] = xm; c[3, 0] = xm
            c[1] = c[0] + (c[3] - c[0]) / 3.0
            c[2] = c[0] + 2.0 * (c[3] - c[0]) / 3.0
            prev = out[(k - 1) % n]
            nxt = out[(k + 1) % n]
            prev[3, 0] = xm; prev[2, 0] += d0
            nxt[0, 0] = xm; nxt[1, 0] += d3
    return out
