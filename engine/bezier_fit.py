"""Turn dense polygon contours (vtracer polygon mode) into smooth, compact cubic Bezier paths.

Pipeline per closed contour:  uniform arc-length resampling -> corner detection (turning angle over a window)
-> split at corners -> Schneider least-squares cubic fit with Newton re-parameterisation and recursive splitting.
"""
import re
import numpy as np

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None

_num = re.compile(r'-?\d+(?:\.\d+)?')


def parse_subpaths(d):
    subs = []
    for chunk in d.split('M')[1:]:
        nums = [float(x) for x in _num.findall(chunk)]
        if len(nums) >= 6:
            subs.append(np.array(nums[: len(nums) // 2 * 2], float).reshape(-1, 2))
    return subs


def resample_closed(pts, step):
    p = np.vstack([pts, pts[:1]])
    seg = np.hypot(*(p[1:] - p[:-1]).T)
    L = np.concatenate([[0], np.cumsum(seg)])
    total = L[-1]
    if total < step * 4:
        return None
    n = max(8, int(total / step))
    s = np.linspace(0, total, n, endpoint=False)
    x = np.interp(s, L, p[:, 0]); y = np.interp(s, L, p[:, 1])
    return np.stack([x, y], 1)


def turning_angles(P, win):
    n = len(P)
    idx = np.arange(n)
    a = P[(idx - win) % n]; b = P[idx]; c = P[(idx + win) % n]
    v1 = b - a; v2 = c - b
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = (v1 * v2).sum(1)
    return np.abs(np.degrees(np.arctan2(cross, dot)))


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _bez(ctrl, t):
    t = np.asarray(t)[:, None]
    mt = 1 - t
    return mt ** 3 * ctrl[0] + 3 * mt ** 2 * t * ctrl[1] + 3 * mt * t ** 2 * ctrl[2] + t ** 3 * ctrl[3]


def _bez_d1(c, t):
    t = np.asarray(t)[:, None]; mt = 1 - t
    return 3 * mt ** 2 * (c[1] - c[0]) + 6 * mt * t * (c[2] - c[1]) + 3 * t ** 2 * (c[3] - c[2])


def _bez_d2(c, t):
    t = np.asarray(t)[:, None]; mt = 1 - t
    return 6 * mt * (c[2] - 2 * c[1] + c[0]) + 6 * t * (c[3] - 2 * c[2] + c[1])


def _chord_param(pts):
    d = np.concatenate([[0], np.cumsum(np.hypot(*(pts[1:] - pts[:-1]).T))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _gen_bezier(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    t = u[:, None]; mt = 1 - t
    b0 = mt ** 3; b1 = 3 * mt ** 2 * t; b2 = 3 * mt * t ** 2; b3 = t ** 3
    A1 = b1 * t1; A2 = b2 * t2
    C00 = (A1 * A1).sum(); C01 = (A1 * A2).sum(); C11 = (A2 * A2).sum()
    tmp = pts - (p0 * (b0 + b1) + p3 * (b2 + b3))
    X0 = (A1 * tmp).sum(); X1 = (A2 * tmp).sum()
    det = C00 * C11 - C01 * C01
    seg = np.linalg.norm(p3 - p0)
    if abs(det) > 1e-12:
        a1 = (X0 * C11 - X1 * C01) / det; a2 = (C00 * X1 - C01 * X0) / det
    else:
        a1 = a2 = 0.0
    if a1 < 1e-6 * seg or a2 < 1e-6 * seg:
        a1 = a2 = seg / 3.0
    else:
        if a1 > 1.05 * seg:
            a1 = seg
        if a2 > 1.05 * seg:
            a2 = seg
        if 1e-9 < seg < 12.0:
            u_ch = (p3 - p0) / seg
            if float(t1 @ u_ch) < -0.15:
                a1 = min(a1, 0.35 * seg)
            if float((-t2) @ u_ch) < -0.15:
                a2 = min(a2, 0.35 * seg)
    return np.array([p0, p0 + t1 * a1, p3 + t2 * a2, p3])


def _max_err(pts, c, u):
    d = np.sum((_bez(c, u) - pts) ** 2, 1)
    i = int(np.argmax(d))
    return d[i], i


def _reparam(pts, c, u):
    q = _bez(c, u) - pts
    d1 = _bez_d1(c, u); d2 = _bez_d2(c, u)
    num = (q * d1).sum(1); den = (d1 * d1).sum(1) + (q * d2).sum(1)
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    return np.clip(u - num / den, 0, 1)


def fit_cubic(pts, t1, t2, err, depth=0):
    n = len(pts)
    if n == 2:
        dist = np.linalg.norm(pts[1] - pts[0]) / 3.0
        return [np.array([pts[0], pts[0] + t1 * dist, pts[1] + t2 * dist, pts[1]])]
    u = _chord_param(pts)
    c = _gen_bezier(pts, u, t1, t2)
    e, split = _max_err(pts, c, u)
    if e < err * err:
        return [c]
    if e < (err * 4) ** 2:
        for _ in range(6):
            u = _reparam(pts, c, u)
            c = _gen_bezier(pts, u, t1, t2)
            e, split = _max_err(pts, c, u)
            if e < err * err:
                return [c]
    split = min(max(split, 1), n - 2)
    k_s = min(3, split, n - 1 - split)
    ct = _unit(pts[split - k_s] - pts[split + k_s])
    if depth > 24 or n < 4:
        return [c]
    return fit_cubic(pts[: split + 1], t1, ct, err, depth + 1) + fit_cubic(pts[split:], -ct, t2, err, depth + 1)


def de_notch(P, closed=True, iters=2):
    """Remove isolated 1-2px concave/convex micro-notches strictly on macro-smooth curves (ang_m < 24 deg),
    without shrinking circles or touching real corners."""
    n = len(P)
    if n < 14:
        return P
    Q = P.copy()
    for _ in range(iters):
        if closed:
            ang_m = turning_angles(Q, 6)
            mid = 0.5 * (np.roll(Q, 2, 0) + np.roll(Q, -2, 0))
            dev = np.hypot(*(Q - mid).T)
            mask = (ang_m < 24.0) & (dev > 0.50) & (dev <= 2.2)
            if mask.any():
                Q[mask] = 0.35 * Q[mask] + 0.65 * mid[mask]
        else:
            idx = np.arange(6, n - 6)
            if not len(idx):
                break
            v1 = Q[idx] - Q[idx - 6]; v2 = Q[idx + 6] - Q[idx]
            ang_m = np.abs(np.degrees(np.arctan2(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0], (v1 * v2).sum(1))))
            mid = 0.5 * (Q[idx - 2] + Q[idx + 2])
            dev = np.hypot(*(Q[idx] - mid).T)
            m = (ang_m < 24.0) & (dev > 0.50) & (dev <= 2.2)
            if m.any():
                ii = idx[m]
                Q[ii] = 0.35 * Q[ii] + 0.65 * mid[m]
    return Q


def fit_hybrid(Q, ta, tb, err, S=4, min_len=6.5, line_tol=0.20):
    """Fit a smooth corner-free polyline as a G1-continuous mix of maximal ruler-straight line runs
    and smooth Schneider cubics whose endpoint tangents lock onto adjacent straight runs."""
    n = len(Q)
    if n < 14:
        return fit_cubic(Q, ta, tb, err)
    min_ch = min_len * S
    lt = line_tol * S
    # Greedily find maximal straight runs inside Q
    runs = []
    i = 0
    while i <= n - 10:
        best_j = -1
        # Expand end index j as far as the chord Q[i]->Q[j] stays within lt of all intermediate points
        j = i + 8
        while j < n:
            ch = Q[j] - Q[i]
            chL = float(np.hypot(*ch))
            if chL > 1e-6:
                nn = np.array([-ch[1], ch[0]]) / chL
                dev = float(np.abs((Q[i:j + 1] - Q[i]) @ nn).max())
                if dev <= lt:
                    if chL >= min_ch:
                        best_j = j
                    j += 1
                    continue
            break
        if best_j >= 0:
            # Trim 1 sample off ends that connect to curves so tangent transition stays silky
            s0 = i + (1 if i > 0 else 0)
            s1 = best_j - (1 if best_j < n - 1 else 0)
            if s1 - s0 >= 6 and float(np.hypot(*(Q[s1] - Q[s0]))) >= min_ch * 0.85:
                runs.append((s0, s1))
                i = s1
                continue
        i += 2
    if not runs:
        return fit_cubic(Q, ta, tb, err)
    out = []
    cur = 0
    cur_ta = ta
    for s0, s1 in runs:
        line_dir = _unit(Q[s1] - Q[s0])
        if s0 > cur:
            sub = Q[cur:s0 + 1]
            out += fit_cubic(sub, cur_ta, -line_dir, err)
        d = Q[s1] - Q[s0]
        out.append(np.array([Q[s0], Q[s0] + d / 3.0, Q[s0] + 2.0 * d / 3.0, Q[s1]]))
        cur = s1
        cur_ta = line_dir
    if cur < n - 1:
        out += fit_cubic(Q[cur:], cur_ta, tb, err)
    return out


def taubin(Q, iters, closed, lam=0.5, mu=-0.53, max_dev=None):
    """Shrink-free low-pass filter along a uniformly resampled polyline.
    When max_dev is set, every vertex is clamped within max_dev of its original position so high-frequency
    staircasing/noise is removed without drifting boundaries or introducing Gibbs wobble on straight walls."""
    if iters <= 0 or len(Q) < 5:
        return Q
    if _TC is not None:
        return _TC.taubin_rs(
            np.ascontiguousarray(Q, dtype=np.float64),
            int(iters),
            bool(closed),
            float(lam),
            float(mu),
            -1.0 if max_dev is None else float(max_dev),
        )
    Q0 = Q.copy()
    Q = Q.copy()
    for _ in range(iters):
        for f in (lam, mu):
            if closed:
                L = 0.5 * (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)) - Q
                Q = Q + f * L
            else:
                L = np.zeros_like(Q); L[1:-1] = 0.5 * (Q[:-2] + Q[2:]) - Q[1:-1]
                Q = Q + f * L                      # end points (corners) stay fixed
        if max_dev is not None:
            d = Q - Q0
            dist = np.hypot(d[:, 0], d[:, 1])
            over = dist > max_dev
            if over.any():
                Q[over] = Q0[over] + d[over] * (max_dev / dist[over, None])
    return Q


def fit_contour(pts, err=1.3, step=2.0, corner_deg=48.0, win=3, smooth=0, max_dev=None, fair=False, S=4):
    P = resample_closed(pts, step)
    if P is None or len(P) < 10:
        return None
    if fair and smooth > 0:
        P = de_notch(P, closed=True, iters=2)
    n = len(P)
    Ps = taubin(P, 3, True, max_dev=max_dev)
    ang = turning_angles(Ps, win)
    # Multi-scale validation: reject 1-2px sawtooth noise spikes where the wider macro window is smooth (<26 deg)
    win_m = min(win * 2, max(win, n // 5))
    ang_m = turning_angles(Ps, win_m) if win_m > win else ang
    cand = np.where((ang > corner_deg) & (ang_m > 26.0))[0]
    corners = []
    for i in cand:                                  # non-maximum suppression: one corner per cluster
        lo = [(i + k) % n for k in range(-win, win + 1)]
        if ang[i] >= ang[lo].max():
            if not corners or ((i - corners[-1]) % n > win and (corners[0] - i) % n > win):
                corners.append(int(i))
    segs = []
    if len(corners) == 0:
        s = int(np.argmax(ang))                    # no true corner: cut where curvature is highest, keep tangent continuity
        use_f = fair and n >= 28 and smooth > 0
        sm_c = max(smooth, min(72, int(n * 1.2))) if use_f else smooth
        md_c = max(max_dev, 2.1) if (use_f and max_dev is not None) else max_dev
        err_c = max(err, 1.35) if use_f else err
        Pr = taubin(np.roll(P, -s, axis=0), sm_c, True, max_dev=md_c)
        Q = np.vstack([Pr, Pr[:1]])
        t = _unit(Pr[2 % len(Pr)] - Pr[-2])
        segs.append((Q, t, -t, err_c))
    else:
        for a, b in zip(corners, corners[1:] + [corners[0]]):
            idx = [(a + k) % n for k in range(((b - a) % n or n) + 1)]
            m = len(idx)
            use_f = fair and m >= 22 and smooth > 0
            sm_c = max(smooth, min(72, int(m * 1.4))) if use_f else smooth
            md_c = max(max_dev, 2.1) if (use_f and max_dev is not None) else max_dev
            err_c = max(err, 1.35) if use_f else err
            Q = taubin(P[idx], sm_c, False, max_dev=md_c)
            if len(Q) < 3:
                continue
            ta = _unit(Q[min(2, len(Q) - 1)] - Q[0]); tb = _unit(Q[max(-3, -len(Q))] - Q[-1])
            segs.append((Q, ta, tb, err_c))
    out = []
    for Q, ta, tb, e_c in segs:
        out += fit_hybrid(Q, ta, tb, e_c, S=S) if (step >= 1.8 and len(Q) >= 16) else fit_cubic(Q, ta, tb, e_c)
    return out


def contour_d(beziers, dec=1):
    f = lambda v: f'{v:.{dec}f}'.rstrip('0').rstrip('.') if dec else f'{v:.0f}'
    p0 = beziers[0][0]
    s = [f'M{f(p0[0])} {f(p0[1])}']
    for c in beziers:
        s.append(f'C{f(c[1][0])} {f(c[1][1])} {f(c[2][0])} {f(c[2][1])} {f(c[3][0])} {f(c[3][1])}')
    s.append('Z')
    return ''.join(s)


def polygon_d(pts):
    return 'M' + 'L'.join(f'{x:.0f} {y:.0f}' for x, y in pts) + 'Z'


_path_re = re.compile(r'<path d="([^"]*)"')


def smooth_svg(svg, err=1.3, step=2.0, corner_deg=48.0, dec=1, smooth=0):
    """Replace every polygon path in a vtracer(polygon-mode) SVG by fitted cubic Beziers."""
    def repl(m):
        subs = parse_subpaths(m.group(1)); out = []
        for sp in subs:
            fit = fit_contour(sp, err, step, corner_deg, smooth=smooth)
            out.append(contour_d(fit, dec) if fit else polygon_d(sp))
        return '<path d="' + ''.join(out) + '"'
    return _path_re.sub(repl, svg)
