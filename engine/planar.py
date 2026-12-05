"""Planar partition vectorisation orchestrator.

Label map (HxW ints, -1 = transparent) -> watertight regions via modular stages:
  - region_cleanup: halo/speck removal, sharpness MDL merging, self-critic repair
  - topology: crack-graph chain extraction, subpixel/1x-coverage refinement, T-junction alignment
  - primitives: <circle>, <ellipse>, rounded <rect rx> fitting & 1x de-hallucination
  - svg_emit: compact relative SVG path/primitive serialization
"""
import math
import os
import numpy as np
from collections import defaultdict
from . import bezier_fit as BF
from . import curve_solver as CS
from .region_cleanup import (
    _edt, clean_labels, relabel_components, region_colors,
    absorb_halos, unify_thin_appendages, merge_similar,
    _compute_crack_sharpness, merge_blur_transitions_mdl,
    simplify_regions, self_critic_repair,
)
from .topology import (
    extract_chains, _bilerp_rgb, _chain_tangents_normals,
    refine_chains_1x_coverage, smooth_parallel_ribbon_chains,
    straighten_collinear_tjunctions, subpixel_refine_chains,
    inset_ink_chains, snap_icon_bilateral_symmetry,
    align_cocircular_tjunctions, split_partial_circular_arc_loop,
    split_partial_circular_arc_open,
)
from .primitives import (
    _signed_area, fit_primitive, prim_loop_d, prim_element,
    dehallucinate_rect_radius_1x,
)
from .svg_emit import (
    _fmt, fnum, _join, LINE_TOL, ARC_TOL, QUAD_TOL,
    _ARC_BASIS, seg_rel, chain_d, _rev, _rgb_hex,
)

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None

# Sub-pixel ink calibration: apply gentle interior ink/fill calibration while keeping
# exterior silhouettes pinned to 1x raw alpha coverage. Override with TRACECRAFT_INK_INSET=0.
INK_INSET_1X = float(os.environ.get("TRACECRAFT_INK_INSET", "0.06"))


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
    return max(abs(float((s[1] - s[0]) @ nn)), abs(float((s[2] - s[0]) @ nn))) <= 0.080 * S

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
        d_first = run[0][3] - run[0][0]
        d_last = run[-1][3] - run[-1][0]
        l_first = float(np.hypot(d_first[0], d_first[1]))
        l_last = float(np.hypot(d_last[0], d_last[1]))
        both_parallel_hv = (
            l_first >= 6.0 * S
            and l_last >= 6.0 * S
            and (
                (abs(float(d_first[1])) < 1e-4 and abs(float(d_last[1])) < 1e-4 and abs(float(p1[1] - p0[1])) <= 0.22 * S)
                or (abs(float(d_first[0])) < 1e-4 and abs(float(d_last[0])) < 1e-4 and abs(float(p1[0] - p0[0])) <= 0.22 * S)
            )
        )
        cos_3_5 = math.cos(math.radians(3.5))
        n_long6 = sum(1 for sk in run if float(np.hypot(*(sk[3] - sk[0]))) >= 6.0 * S)
        all_aligned_3_5 = (15.0 * S <= L_tot < 45.0 * S) and (n_long6 >= 2)
        for sk in run:
            dk = sk[3] - sk[0]
            Lk = float(np.hypot(dk[0], dk[1]))
            if Lk > 1e-6 and float(dk @ u) <= 0.0:
                return False
            if Lk >= 2.0 * S:
                dot_u = float((dk / Lk) @ u)
                if dot_u < cos_lim:
                    return False
                if all_aligned_3_5 and dot_u < cos_3_5:
                    all_aligned_3_5 = False
            if 1.0 * S <= Lk < 2.0 * S and float((dk / Lk) @ u) < math.cos(math.radians(10.0)):
                return False
            if Lk >= 8.0 * S and not both_parallel_hv:
                if abs(float(dk[1])) < 1e-4 and (abs(float(p0[1] - sk[0, 1])) > 0.08 * S or abs(float(p1[1] - sk[0, 1])) > 0.08 * S):
                    return False
                if abs(float(dk[0])) < 1e-4 and (abs(float(p0[0] - sk[0, 0])) > 0.08 * S or abs(float(p1[0] - sk[0, 0])) > 0.08 * S):
                    return False
        if all_aligned_3_5:
            dev_lim = max(dev_lim, 0.265 * S)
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


def _try_absorb_end_notch(stub, long_seg, stub_first, S=4):
    """Absorb a tiny T-junction end notch into an adjacent long straight segment keeping endpoints exact."""
    d_stub = stub[3] - stub[0]
    d_long = long_seg[3] - long_seg[0]
    L_stub = float(np.hypot(d_stub[0], d_stub[1]))
    L_long = float(np.hypot(d_long[0], d_long[1]))
    if not (1e-6 < L_stub <= 2.5 * S and L_long >= 6.0 * S and L_stub < 0.25 * L_long):
        return None
    if not _is_line_seg(long_seg, S):
        return None
    u_long = d_long / L_long
    if float(d_stub @ u_long) < 0.85 * L_stub:
        return None
    if L_long >= 8.0 * S:
        p_outer = stub[0] if stub_first else stub[3]
        if abs(float(d_long[1])) < 1e-4 and abs(float(p_outer[1] - long_seg[0, 1])) > 0.08 * S:
            return None
        if abs(float(d_long[0])) < 1e-4 and abs(float(p_outer[0] - long_seg[0, 0])) > 0.08 * S:
            return None
    p0 = stub[0] if stub_first else long_seg[0]
    p1 = long_seg[3] if stub_first else stub[3]
    p_mid = stub[3] if stub_first else long_seg[3]
    d_c = p1 - p0
    Lc = float(np.hypot(d_c[0], d_c[1]))
    if Lc < 1e-6:
        return None
    n_c = np.array([-d_c[1], d_c[0]], dtype=np.float64) / Lc
    if abs(float((p_mid - p0) @ n_c)) > 0.25 * S:
        return None
    pts_s = BF._bez(stub, np.array([0.25, 0.5, 0.75], dtype=np.float64))
    if float(np.abs((pts_s - p0) @ n_c).max()) > 0.35 * S:
        return None
    return np.array([p0, p0 + d_c / 3.0, p0 + 2.0 * d_c / 3.0, p1], dtype=np.float64)


def _cleanup_open_end_notches(segs, S=4):
    """Collapse short end micro-notches onto flanking long straight segments on open T-junction chains."""
    if not segs or len(segs) < 2:
        return segs
    out = list(segs)
    if len(out) == 2:
        l0 = float(np.hypot(*(out[0][3] - out[0][0])))
        l1 = float(np.hypot(*(out[1][3] - out[1][0])))
        if l0 < l1:
            merged = _try_absorb_end_notch(out[0], out[1], True, S=S)
            return [merged] if merged is not None else out
        if l1 < l0:
            merged = _try_absorb_end_notch(out[1], out[0], False, S=S)
            return [merged] if merged is not None else out
        return out
    while len(out) >= 2:
        merged = _try_absorb_end_notch(out[0], out[1], True, S=S)
        if merged is None:
            break
        out[:2] = [merged]
    while len(out) >= 2:
        merged = _try_absorb_end_notch(out[-1], out[-2], False, S=S)
        if merged is None:
            break
        out[-2:] = [merged]
    return out

def _select_corners(n, ang, ang_m, lk_set, corner_deg, win=3, closed=False, min_sep=None, ang_m_thr=26.0):
    """Pick crisp corner indices while excluding double-cuts near sharpened corners or wide bevels."""
    raw = {
        int(i)
        for i in np.where(((ang > corner_deg) & (ang_m > ang_m_thr)) | ((ang > 38.0) & (ang_m > 56.0)))[0]
    }
    if lk_set:
        if closed:
            raw = {i for i in raw if all(min((i - l) % n, (l - i) % n) > 7 for l in lk_set)}
        else:
            raw = {i for i in raw if all(abs(i - l) > 7 for l in lk_set)}
    cand = raw | set(lk_set)
    score = ang_m + 0.35 * ang
    min_sep = max(6, win * 2) if min_sep is None else min_sep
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

def fit_chain(pts, err=0.6, smooth=14, step=2.0, corner_deg=54.0, win=3, max_dev=None, S=4, fair=False, mdl_solver=False, line_tol=None, arc_tol=None, _allow_open_circ=True):
    lt_eff = LINE_TOL if line_tol is None else line_tol
    at_eff = ARC_TOL if arc_tol is None else arc_tol
    P = np.asarray(pts, float)
    R, tot = _resample_open(P, step)
    if len(R) < 4 or tot < 6:
        d = P[-1] - P[0]
        return [np.array([P[0], P[0] + d / 3, P[0] + 2 * d / 3, P[-1]])]
    if _allow_open_circ and mdl_solver and fair and S >= 2.0 and tot >= 55.0 * S and len(R) >= 30:
        ps_c = (round(float(R[0, 0]), 5), round(float(R[0, 1]), 5))
        pe_c = (round(float(R[-1, 0]), 5), round(float(R[-1, 1]), 5))
        flip_c = pe_c < ps_c
        R_circ = R[::-1].copy() if flip_c else R
        split_o = split_partial_circular_arc_open(R_circ, S=S)
        if split_o is not None:
            pref, arc_segs, suff = split_o
            segs_o = []
            if pref is not None:
                segs_o.extend(fit_chain(
                    pref, err=err, smooth=smooth, step=step, corner_deg=corner_deg,
                    win=win, max_dev=max_dev, S=S, fair=True, mdl_solver=True,
                    line_tol=line_tol, arc_tol=arc_tol, _allow_open_circ=False,
                ))
            segs_o.extend(arc_segs)
            if suff is not None:
                segs_o.extend(fit_chain(
                    suff, err=err, smooth=smooth, step=step, corner_deg=corner_deg,
                    win=win, max_dev=max_dev, S=S, fair=True, mdl_solver=True,
                    line_tol=line_tol, arc_tol=arc_tol, _allow_open_circ=False,
                ))
            if flip_c:
                segs_o = [c[::-1].copy() for c in segs_o[::-1]]
            if len(segs_o) >= 2:
                segs_o = CS.GO.polish_chain_g1_and_coalesce(segs_o, S=S, closed=False, err=err)
            return segs_o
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
            R_in, closed=False, S=S, line_tol=0.14, min_run_len=4.2, max_bevel=3.6, corner_deg=56.0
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
            proj = (Q - Q[0]) @ nn
            mdev = float(np.abs(proj).max())
            # Snap straight walls, diagonal stripes, and geometric edges cleanly to exact straight lines
            lt = (0.22 if chL >= 5.0 * S else max(lt_eff, 0.16)) * S
            if mdev < lt:
                if chL >= 5.0 * S:
                    segs.append(np.array([Q[0], Q[0] + ch / 3, Q[0] + 2 * ch / 3, Q[-1]])); continue
                q_mid = len(Q) // 2
                lo_m = max(1, q_mid - max(1, len(Q) // 6))
                hi_m = min(len(Q) - 1, q_mid + max(1, len(Q) // 6) + 1)
                mid_sag = abs(float(np.median(proj[lo_m:hi_m])))
                if mid_sag <= 0.065 * S or (chL < 2.2 * S and mdev < 0.11 * S):
                    segs.append(np.array([Q[0], Q[0] + ch / 3, Q[0] + 2 * ch / 3, Q[-1]])); continue
            if (not fair) and chL >= 12.0 * S and mdev < 0.30 * S:
                rms = float(np.sqrt(np.mean(proj * proj)))
                q_mid = len(Q) // 2
                lo_m = max(1, q_mid - max(1, len(Q) // 6))
                hi_m = min(len(Q) - 1, q_mid + max(1, len(Q) // 6) + 1)
                mid_sag = abs(float(np.median(proj[lo_m:hi_m])))
                r_est = (chL * chL) / max(8.0 * max(mid_sag, 1e-6), 1e-6)
                if rms <= 0.13 * S and mid_sag <= 0.09 * S and r_est >= 50.0 * S:
                    segs.append(np.array([Q[0], Q[0] + ch / 3, Q[0] + 2 * ch / 3, Q[-1]])); continue
        m_q = len(Q)
        if fair:
            sm_q = min(36, max(smooth, int(m_q * 1.2))) if (smooth > 0 and m_q >= 12) else smooth
            md_q = min(max_dev, 1.35) if max_dev is not None else 1.35
            err_q = max(err, 1.18) if m_q >= 14 else err
        else:
            # Interior color boundaries (`S >= 2.0`): tame 0.2px AI ripples while preserving corners
            if S >= 2.0:
                sm_q = min(22, max(min(smooth, 18), int(m_q * 0.75))) if (smooth > 0 and m_q >= 14) else min(smooth, 12)
                md_q = min(max_dev, 1.10) if max_dev is not None else 1.10
                err_q = max(err, 1.08) if m_q >= 18 else err
            else:
                sm_q = min(smooth, 12) if (smooth > 0 and m_q >= 12) else smooth
                md_q = min(max_dev, 0.85) if max_dev is not None else 0.85
                err_q = err
        if mdl_solver and m_q >= 14:
            fw = 0.16 if fair else (0.13 if S >= 2.0 else 0.08)
            mns = 0.36 if fair else (0.30 if S >= 2.0 else 0.24)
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
    if mdl_solver and len(segs) >= 2:
        segs = _cleanup_open_end_notches(segs, S=S)
        segs = _merge_collinear_line_segs(segs, S=S, closed=False)
    if mdl_solver and len(segs) >= 3:
        segs = CS.snap_hv_open_segs(segs, S=S, angle_deg=1.8, min_len=4.0, line_tol=max(lt_eff, 0.16))
    if mdl_solver and S >= 2.0 and len(segs) >= 2:
        segs = CS.GO.polish_chain_g1_and_coalesce(segs, S=S, closed=False, err=err)
    return segs

def fit_loop(pts, err, smooth, max_dev=None, fair=False, S=4, mdl_solver=False, line_tol=None, arc_tol=None):
    lt_eff = LINE_TOL if line_tol is None else line_tol
    at_eff = ARC_TOL if arc_tol is None else arc_tol
    pts_arr = np.asarray(pts, float)
    per = float(np.hypot(*np.diff(pts_arr, axis=0).T).sum())
    loop_area = abs(_signed_area(pts_arr[:-1])) if len(pts_arr) >= 4 else 0.0
    thin_stroke = (not fair) and (per >= 24.0) and (
        (loop_area / max(per, 1.0) < 0.85 * S)
        or (per < 75.0 * S and (per * per) / max(loop_area, 1.0) >= 38.0)
    )
    # Small closed loops (eye highlights, blushes, teardrops): finer resampling (step=1.0) & high corner_deg=65
    # so ovals NEVER get chopped into pointy lemons and tiny dots NEVER become pentagons!
    small = per < 90.0 and (not thin_stroke)
    step = 1.0 if (small or thin_stroke) else 2.0
    cdeg = 42.0 if thin_stroke else (65.0 if small else 54.0)
    if thin_stroke:
        sm_eff = min(smooth, 4)
        err_fit = min(err, 0.45)
        md_fit = min(max_dev, 0.55) if max_dev is not None else 0.55
    else:
        sm_eff = int(max(8, min(smooth, (per / step / 5.0) ** 2))) if small else int(min(smooth, (per / 2.0 / 6.0) ** 2))
        err_fit = err
        md_fit = max_dev
    if mdl_solver:
        P = BF.resample_closed(np.asarray(pts[:-1], float), step)
        if P is not None and len(P) >= 10:
            use_fair = (not small) and (not thin_stroke)
            if fair and S >= 2.0 and use_fair and per >= 55.0 * S:
                split_res = split_partial_circular_arc_loop(P, S=S)
                if split_res is not None:
                    arc_segs, q_rem = split_res
                    rem_segs = fit_chain(
                        q_rem, err=err_fit, smooth=smooth, step=step, corner_deg=cdeg,
                        max_dev=md_fit, S=S, fair=True, mdl_solver=True,
                        line_tol=line_tol, arc_tol=arc_tol,
                    )
                    out = arc_segs + rem_segs
                    if out:
                        out = CS.snap_hv_closed_segs(out, S=S, angle_deg=1.8, min_len=3.5, line_tol=max(lt_eff, 0.16))
                        if len(out) >= 2:
                            out = CS.GO.polish_chain_g1_and_coalesce(out, S=S, closed=True, err=err)
                        return out
            if use_fair and sm_eff > 0:
                P = BF.de_notch(P, closed=True, iters=2 if fair else 1)
            lk_loop = set()
            if use_fair and per >= 16.0 * S:
                P_sh, lk_raw = CS.sharpen_subpixel_corners(
                    P, closed=True, S=S, line_tol=0.14, min_run_len=4.2, max_bevel=3.6, corner_deg=56.0
                )
                if lk_raw and len(P_sh) >= 8:
                    P = P_sh
                    lk_loop = lk_raw
            n = len(P)
            Ps = BF.taubin(P, 2 if thin_stroke else 3, True, max_dev=md_fit)
            win_c = 2 if thin_stroke else 3
            ang = BF.turning_angles(Ps, win_c)
            win_m = min(4 if thin_stroke else 6, max(win_c, n // (6 if thin_stroke else 5)))
            ang_m = BF.turning_angles(Ps, win_m) if win_m > win_c else ang
            corners = _select_corners(
                n, ang, ang_m, lk_loop, cdeg, win=win_c, closed=True,
                min_sep=(4 if thin_stroke else None),
                ang_m_thr=(18.0 if thin_stroke else 26.0),
            )
            out = []
            if len(corners) == 0:
                s = int(np.argmax(ang))
                if use_fair and fair:
                    sm_c = min(36, max(sm_eff, int(n * 1.2))) if (n >= 12 and sm_eff > 0) else sm_eff
                    md_c = min(md_fit, 1.35) if (n >= 16 and md_fit is not None) else 1.35
                    err_c = max(err_fit, 1.18) if n >= 14 else err_fit
                elif thin_stroke:
                    sm_c = min(sm_eff, 4)
                    md_c = md_fit
                    err_c = err_fit
                elif use_fair and S >= 2.0:
                    sm_c = min(22, max(min(sm_eff, 18), int(n * 0.75))) if (n >= 14 and sm_eff > 0) else min(sm_eff, 14)
                    md_c = min(md_fit, 1.10) if md_fit is not None else 1.10
                    err_c = max(err_fit, 1.08) if n >= 18 else err_fit
                else:
                    sm_c = min(sm_eff, 14) if (use_fair and n >= 12 and sm_eff > 0) else sm_eff
                    md_c = min(md_fit, 0.90) if md_fit is not None else 0.90
                    err_c = err_fit
                Pr_raw = np.roll(P, -s, axis=0)
                fw = 0.16 if (use_fair and fair) else (0.04 if thin_stroke else (0.13 if (use_fair and S >= 2.0) else 0.08))
                mns = 0.36 if (use_fair and fair) else (0.14 if thin_stroke else (0.30 if (use_fair and S >= 2.0) else 0.24))
                if use_fair and n >= 14:
                    out = CS.fit_span_locking_straight_runs(
                        Pr_raw, sm_c, md_c, err_c, S=S, lt_eff=lt_eff, at_eff=at_eff,
                        fair_weight=fw, max_node_shift=mns, closed_loop=True,
                    )
                else:
                    Pr = BF.taubin(Pr_raw, sm_c, True, max_dev=md_c)
                    Q = np.vstack([Pr, Pr[:1]])
                    t = BF._unit(Pr[2 % len(Pr)] - Pr[-2])
                    out = CS.solve_smooth_span(Q, t, -t, err=err_c, S=S, allow_arcs=True, line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20), polish_g2=True, fair_weight=fw, max_node_shift=mns, closed=True)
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
                        proj_l = (Q_raw - Q_raw[0]) @ nn
                        mdev_l = float(np.abs(proj_l).max())
                        lt = (0.22 if chL >= 5.0 * S else max(lt_eff, 0.16)) * S
                        if mdev_l < lt:
                            snap_l = (chL >= 5.0 * S)
                            if not snap_l:
                                q_mid = len(Q_raw) // 2
                                lo_m = max(1, q_mid - max(1, len(Q_raw) // 6))
                                hi_m = min(len(Q_raw) - 1, q_mid + max(1, len(Q_raw) // 6) + 1)
                                mid_sag = abs(float(np.median(proj_l[lo_m:hi_m])))
                                snap_l = (mid_sag <= 0.065 * S) or (chL < 2.2 * S and mdev_l < 0.11 * S)
                            if snap_l:
                                out.append(np.array([Q_raw[0], Q_raw[0] + ch / 3, Q_raw[0] + 2 * ch / 3, Q_raw[-1]]))
                                continue
                    if use_fair and fair:
                        sm_c = min(36, max(sm_eff, int(m * 1.2))) if (m >= 12 and sm_eff > 0) else sm_eff
                        md_c = min(md_fit, 1.35) if (m >= 16 and md_fit is not None) else 1.35
                        err_c = max(err_fit, 1.18) if m >= 14 else err_fit
                    elif thin_stroke:
                        sm_c = min(sm_eff, 4)
                        md_c = md_fit
                        err_c = err_fit
                    elif use_fair and S >= 2.0:
                        sm_c = min(22, max(min(sm_eff, 18), int(m * 0.75))) if (m >= 14 and sm_eff > 0) else min(sm_eff, 14)
                        md_c = min(md_fit, 1.10) if md_fit is not None else 1.10
                        err_c = max(err_fit, 1.08) if m >= 18 else err_fit
                    else:
                        sm_c = min(sm_eff, 14) if (use_fair and m >= 12 and sm_eff > 0) else sm_eff
                        md_c = min(md_fit, 0.90) if md_fit is not None else 0.90
                        err_c = err_fit
                    if use_fair and m >= 14:
                        fw = 0.16 if fair else (0.13 if S >= 2.0 else 0.08)
                        mns = 0.36 if fair else (0.30 if S >= 2.0 else 0.24)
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
                            fw = 0.16 if (use_fair and fair) else (0.04 if thin_stroke else (0.13 if (use_fair and S >= 2.0) else 0.08))
                            mns = 0.36 if (use_fair and fair) else (0.14 if thin_stroke else (0.30 if (use_fair and S >= 2.0) else 0.24))
                            out += CS.solve_smooth_span(Q, ta, tb, err=err_c, S=S, allow_arcs=True, line_tol=max(lt_eff, 0.18), arc_tol=max(at_eff, 0.20), polish_g2=True, fair_weight=fw, max_node_shift=mns)
                        else:
                            out += BF.fit_cubic(Q, ta, tb, err_c)
            if out:
                out = _merge_collinear_line_segs(out, S=S, closed=True)
                out = CS.snap_hv_closed_segs(out, S=S, angle_deg=1.8, min_len=3.5, line_tol=max(lt_eff, 0.16))
                if S >= 2.0 and len(out) >= 2:
                    out = CS.GO.polish_chain_g1_and_coalesce(out, S=S, closed=True, err=err)
                return out
    fit = BF.fit_contour(np.asarray(pts[:-1], float), err, step, cdeg, win=3, smooth=sm_eff, max_dev=max_dev, fair=(fair and not small), S=S)
    if fit is None:                                     # tiny island: keep as a polygon of straight cubics
        P = np.asarray(pts, float)
        return [np.array([P[i], P[i] + (P[i + 1] - P[i]) / 3, P[i] + 2 * (P[i + 1] - P[i]) / 3, P[i + 1]]) for i in range(len(P) - 1)]
    return fit

def planar_group(L, pal_rgb, ox=0.0, oy=0.0, S=4, err=0.6, smooth=14, min_area=14, seams=True, den=None, snap_tol=0.0, thin_mean=False, return_regions=False, merge_tol=0.0, simplify=0.0, max_dev=None, max_dc=75.0, prim_tol=0.0, halo_clean=False, seam_tokens=False, clip_id=None, subpixel=True, mdl_solver=False, raw_crop=None, pad=8, critic_stats_out=None, line_tol=None, arc_tol=None, quad_tol=None, sil_ox=None, sil_oy=None, return_layers=False):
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
        inset_ink_chains(chains, pal_rgb, S=S, amount_1x=INK_INSET_1X)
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
            is_ext = (c['left'] < 0 or c['right'] < 0)
            is_island = (c['left'] >= 0 and chain_count[c['left']] == 1) or (c['right'] >= 0 and chain_count[c['right']] == 1)
            per = float(np.hypot(*np.diff(np.asarray(c['pts'], float), axis=0).T).sum())
            if (is_ext and per >= 40.0 * S) or ((not is_island) and per >= 140.0 * S):
                eff_tol = min(prim_tol, 0.20)
                allow_cap = False
            else:
                eff_tol = max(prim_tol, 0.38) if is_island else max(prim_tol, 0.42)
                allow_cap = is_island
            pr = fit_primitive(c['pts'], S=S, tol=eff_tol, allow_capsule=allow_cap)
            if pr is not None:
                if raw_crop is not None and den is not None:
                    pr = dehallucinate_rect_radius_1x(pr, L, pal_rgb, raw_crop, pad=pad, S=S)
                if pr is not None:
                    prims[ci] = pr
    if subpixel and den is not None:
        saved_prim_pts = {ci: chains[ci]['pts'].copy() for ci in prims}
        smooth_parallel_ribbon_chains(chains, L, S=S, max_shift=0.14)
        for ci, p_orig in saved_prim_pts.items():
            chains[ci]['pts'] = p_orig
    circ_overrides = {}
    if subpixel:
        straighten_collinear_tjunctions(chains, S=S, skip_chains=set(prims))
        if S >= 2.0 and pal_rgb is not None:
            snap_icon_bilateral_symmetry(chains, pal_rgb, S=S)
        circ_overrides = align_cocircular_tjunctions(
            chains, starts, bg_starts, ends, S=S, skip_chains=set(prims)
        )
    fits = []
    for ci, c in enumerate(chains):
        if ci in prims:
            fits.append(None)
        elif ci in circ_overrides:
            fits.append(circ_overrides[ci])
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

    def _loops_to_d(loops, l_ox=None, l_oy=None):
        ux = ox if l_ox is None else l_ox
        uy = oy if l_oy is None else l_oy
        d = []
        for loop in loops:
            if len(loop) == 1 and loop[0][0] in prims:
                ci, rev = loop[0]
                d.append(prim_loop_d(prims[ci], S, ux, uy, rev=rev))
                continue
            parts = []; cur = None
            for (ci, rev) in loop:
                segs = _rev(fits[ci]) if rev else fits[ci]
                txt, cur = chain_d(segs, S, ux, uy, move=(len(parts) == 0), cur=cur, line_tol=line_tol, arc_tol=arc_tol, quad_tol=quad_tol)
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
    seams_inner = ''.join(strokes)
    fills_inner = ''.join(fills)
    if return_layers:
        sil_d = _loops_to_d(_walk_loops(bg_starts), l_ox=sil_ox, l_oy=sil_oy) if any(bg_starts.values()) else ''
        res = (seams_inner, sil_d, fills_inner)
        if return_regions:
            return res, len(chains), [(_rgb_hex(pal_rgb[l]), areas[l]) for l in sorted(starts, key=lambda k: -areas[k])]
        return res, len(chains)
    g = ''
    if strokes:
        clip_attr = ''
        if clip_id and any(bg_starts.values()):
            sil_d = _loops_to_d(_walk_loops(bg_starts))
            if sil_d:
                g += f'<defs><clipPath id="{clip_id}"><path clip-rule="evenodd" d="{sil_d}"/></clipPath></defs>'
                clip_attr = f' clip-path="url(#{clip_id})"'
        g += f'<g{clip_attr} stroke-width="2.00" fill="none" stroke-linecap="butt">' + seams_inner + '</g>'
    out = g + fills_inner
    if return_regions:
        return out, len(chains), [(_rgb_hex(pal_rgb[l]), areas[l]) for l in sorted(starts, key=lambda k: -areas[k])]
    return out, len(chains)
