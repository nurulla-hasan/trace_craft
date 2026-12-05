//! Exact IEEE-754 float64 geometry kernels matching `engine/_jit_kernels.py`.

#[inline]
fn hypot2(dx: f64, dy: f64) -> f64 {
    dx.hypot(dy)
}

pub fn scan_straight_runs(
    pw_ext: &[f64],
    m: usize,
    lt: f64,
    min_len: f64,
) -> (Vec<i32>, Vec<i32>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let mut cum = vec![0.0f64; m];
    for k in 1..m {
        let dx = pw_ext[k * 2] - pw_ext[(k - 1) * 2];
        let dy = pw_ext[k * 2 + 1] - pw_ext[(k - 1) * 2 + 1];
        cum[k] = cum[k - 1] + hypot2(dx, dy);
    }

    let mut out_i0 = Vec::new();
    let mut out_i1 = Vec::new();
    let mut out_c = Vec::new();
    let mut out_u = Vec::new();

    let mut i = 0usize;
    while i + 2 < m {
        let mut has_best = false;
        let mut best_j = 0usize;
        let mut best_cx = 0.0;
        let mut best_cy = 0.0;
        let mut best_ux = 1.0;
        let mut best_uy = 0.0;

        let mut j = i + 2;
        while j < m {
            let cnt = (j - i + 1) as f64;
            let mut sx = 0.0;
            let mut sy = 0.0;
            for k in i..=j {
                sx += pw_ext[k * 2];
                sy += pw_ext[k * 2 + 1];
            }
            let cx = sx / cnt;
            let cy = sy / cnt;

            let mut sxx = 0.0;
            let mut syy = 0.0;
            let mut sxy = 0.0;
            for k in i..=j {
                let dx = pw_ext[k * 2] - cx;
                let dy = pw_ext[k * 2 + 1] - cy;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }

            let ang = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            let mut ux = ang.cos();
            let mut uy = ang.sin();
            if (pw_ext[j * 2] - pw_ext[i * 2]) * ux + (pw_ext[j * 2 + 1] - pw_ext[i * 2 + 1]) * uy < 0.0 {
                ux = -ux;
                uy = -uy;
            }

            let nx = -uy;
            let ny = ux;
            let mut max_e = 0.0f64;
            for k in i..=j {
                let pe = ((pw_ext[k * 2] - cx) * nx + (pw_ext[k * 2 + 1] - cy) * ny).abs();
                if !pe.is_finite() {
                    max_e = f64::INFINITY;
                    break;
                }
                if pe > max_e {
                    max_e = pe;
                }
            }

            if max_e <= lt {
                if cum[j] - cum[i] >= min_len {
                    has_best = true;
                    best_j = j;
                    best_cx = cx;
                    best_cy = cy;
                    best_ux = ux;
                    best_uy = uy;
                }
                j += 1;
            } else {
                break;
            }
        }

        if has_best {
            out_i0.push(i as i32);
            out_i1.push(best_j as i32);
            out_c.push([best_cx, best_cy]);
            out_u.push([best_ux, best_uy]);
            i = best_j;
        } else {
            i += 1;
        }
    }

    (out_i0, out_i1, out_c, out_u)
}

#[inline]
fn chord_param_slice(q: &[f64], ia: usize, ib: usize, u_out: &mut [f64]) {
    let n = ib - ia + 1;
    u_out[0] = 0.0;
    let mut total = 0.0;
    for k in 1..n {
        let p = ia + k;
        let dx = q[p * 2] - q[(p - 1) * 2];
        let dy = q[p * 2 + 1] - q[(p - 1) * 2 + 1];
        total += hypot2(dx, dy);
        u_out[k] = total;
    }
    if total > 0.0 {
        let inv = 1.0 / total;
        for v in u_out[1..n].iter_mut() {
            *v *= inv;
        }
    } else {
        let inv = 1.0 / ((n - 1) as f64);
        for (k, v) in u_out[1..n].iter_mut().enumerate() {
            *v = ((k + 1) as f64) * inv;
        }
    }
}

#[inline]
fn gen_bezier_slice(
    q: &[f64],
    ia: usize,
    ib: usize,
    u: &[f64],
    t1x: f64,
    t1y: f64,
    t2x: f64,
    t2y: f64,
    ctrl_out: &mut [[f64; 2]; 4],
) {
    let n = ib - ia + 1;
    let p0x = q[ia * 2];
    let p0y = q[ia * 2 + 1];
    let p3x = q[ib * 2];
    let p3y = q[ib * 2 + 1];

    let mut c00 = 0.0;
    let mut c01 = 0.0;
    let mut c11 = 0.0;
    let mut x0 = 0.0;
    let mut x1 = 0.0;
    let t12 = t1x * t2x + t1y * t2y;
    let t1_2 = t1x * t1x + t1y * t1y;
    let t2_2 = t2x * t2x + t2y * t2y;

    for k in 0..n {
        let t = u[k];
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let b0 = mt2 * mt;
        let b1 = 3.0 * mt2 * t;
        let b2 = 3.0 * mt * t2;
        let b3 = t2 * t;

        c00 += b1 * b1 * t1_2;
        c01 += b1 * b2 * t12;
        c11 += b2 * b2 * t2_2;

        let b01 = b0 + b1;
        let b23 = b2 + b3;
        let tmpx = q[(ia + k) * 2] - (p0x * b01 + p3x * b23);
        let tmpy = q[(ia + k) * 2 + 1] - (p0y * b01 + p3y * b23);
        x0 += b1 * (t1x * tmpx + t1y * tmpy);
        x1 += b2 * (t2x * tmpx + t2y * tmpy);
    }

    let det = c00 * c11 - c01 * c01;
    let seg = hypot2(p3x - p0x, p3y - p0y);
    let (mut a1, mut a2) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };
    if a1 < 1e-6 * seg || a2 < 1e-6 * seg {
        a1 = seg / 3.0;
        a2 = a1;
    } else {
        if a1 > 1.05 * seg {
            a1 = seg;
        }
        if a2 > 1.05 * seg {
            a2 = seg;
        }
        if seg > 1e-9 && seg < 12.0 {
            let ux = (p3x - p0x) / seg;
            let uy = (p3y - p0y) / seg;
            if (t1x * ux + t1y * uy) < -0.15 && a1 > 0.35 * seg {
                a1 = 0.35 * seg;
            }
            if ((-t2x) * ux + (-t2y) * uy) < -0.15 && a2 > 0.35 * seg {
                a2 = 0.35 * seg;
            }
        }
    }

    ctrl_out[0] = [p0x, p0y];
    ctrl_out[1] = [p0x + t1x * a1, p0y + t1y * a1];
    ctrl_out[2] = [p3x + t2x * a2, p3y + t2y * a2];
    ctrl_out[3] = [p3x, p3y];
}

#[inline]
fn max_err_sse_slice(
    q: &[f64],
    ia: usize,
    ib: usize,
    ctrl: &[[f64; 2]; 4],
    u: &[f64],
) -> (f64, usize, f64) {
    let n = ib - ia + 1;
    let (p0x, p0y) = (ctrl[0][0], ctrl[0][1]);
    let (p1x, p1y) = (ctrl[1][0], ctrl[1][1]);
    let (p2x, p2y) = (ctrl[2][0], ctrl[2][1]);
    let (p3x, p3y) = (ctrl[3][0], ctrl[3][1]);

    let mut max_e2 = -1.0;
    let mut best_idx = 0usize;
    let mut sse = 0.0;
    for k in 0..n {
        let t = u[k];
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let b0 = mt2 * mt;
        let b1 = 3.0 * mt2 * t;
        let b2 = 3.0 * mt * t2;
        let b3 = t2 * t;
        let dx = (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x) - q[(ia + k) * 2];
        let dy = (b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y) - q[(ia + k) * 2 + 1];
        let d2 = dx * dx + dy * dy;
        sse += d2;
        if d2 > max_e2 {
            max_e2 = d2;
            best_idx = k;
        }
    }
    (max_e2, best_idx, sse)
}

#[inline]
fn reparam_slice(q: &[f64], ia: usize, ib: usize, ctrl: &[[f64; 2]; 4], u: &mut [f64]) {
    let n = ib - ia + 1;
    let (p0x, p0y) = (ctrl[0][0], ctrl[0][1]);
    let (p1x, p1y) = (ctrl[1][0], ctrl[1][1]);
    let (p2x, p2y) = (ctrl[2][0], ctrl[2][1]);
    let (p3x, p3y) = (ctrl[3][0], ctrl[3][1]);

    let (v01x, v01y) = (p1x - p0x, p1y - p0y);
    let (v12x, v12y) = (p2x - p1x, p2y - p1y);
    let (v23x, v23y) = (p3x - p2x, p3y - p2y);
    let (a2x, a2y) = (p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y);
    let (b2x, b2y) = (p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y);

    for k in 0..n {
        let t = u[k];
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let b0 = mt2 * mt;
        let b1 = 3.0 * mt2 * t;
        let b2 = 3.0 * mt * t2;
        let b3 = t2 * t;

        let qx = (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x) - q[(ia + k) * 2];
        let qy = (b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y) - q[(ia + k) * 2 + 1];

        let d1x = 3.0 * mt2 * v01x + 6.0 * mt * t * v12x + 3.0 * t2 * v23x;
        let d1y = 3.0 * mt2 * v01y + 6.0 * mt * t * v12y + 3.0 * t2 * v23y;
        let d2x = 6.0 * mt * a2x + 6.0 * t * b2x;
        let d2y = 6.0 * mt * a2y + 6.0 * t * b2y;

        let num = qx * d1x + qy * d1y;
        let mut den = (d1x * d1x + d1y * d1y) + (qx * d2x + qy * d2y);
        if den.abs() < 1e-9 {
            den = 1e-9;
        }
        u[k] = (t - num / den).clamp(0.0, 1.0);
    }
}

#[inline]
fn fit_cubic_span_slice(
    q: &[f64],
    ia: usize,
    ib: usize,
    t0x: f64,
    t0y: f64,
    t1x: f64,
    t1y: f64,
    err: f64,
    u_buf: &mut [f64],
    ctrl_out: &mut [[f64; 2]; 4],
    ctrl_tmp: &mut [[f64; 2]; 4],
) -> (f64, f64) {
    let n = ib - ia + 1;
    if n == 2 {
        let (p0x, p0y) = (q[ia * 2], q[ia * 2 + 1]);
        let (p1x, p1y) = (q[ib * 2], q[ib * 2 + 1]);
        let d = hypot2(p1x - p0x, p1y - p0y) / 3.0;
        ctrl_out[0] = [p0x, p0y];
        ctrl_out[1] = [p0x + t0x * d, p0y + t0y * d];
        ctrl_out[2] = [p1x + t1x * d, p1y + t1y * d];
        ctrl_out[3] = [p1x, p1y];
        return (0.0, 0.0);
    }

    let u = &mut u_buf[..n];
    chord_param_slice(q, ia, ib, u);
    gen_bezier_slice(q, ia, ib, u, t0x, t0y, t1x, t1y, ctrl_out);
    let (mut e2, _, mut sse) = max_err_sse_slice(q, ia, ib, ctrl_out, u);

    let lo_e2 = (0.85 * err) * (0.85 * err);
    let hi_e2 = (3.8 * err) * (3.8 * err);
    if lo_e2 < e2 && e2 < hi_e2 {
        for _ in 0..4 {
            reparam_slice(q, ia, ib, ctrl_out, u);
            gen_bezier_slice(q, ia, ib, u, t0x, t0y, t1x, t1y, ctrl_tmp);
            let (e2_new, _, sse_new) = max_err_sse_slice(q, ia, ib, ctrl_tmp, u);
            if e2_new <= e2 {
                *ctrl_out = *ctrl_tmp;
                e2 = e2_new;
                sse = sse_new;
                if e2 <= lo_e2 {
                    break;
                }
            } else {
                let res = max_err_sse_slice(q, ia, ib, ctrl_out, u);
                e2 = res.0;
                sse = res.2;
                break;
            }
        }
    }
    (e2.sqrt(), sse)
}

#[inline]
fn count_cubic_recursive(
    q: &[f64],
    ia0: usize,
    ib0: usize,
    t1x0: f64,
    t1y0: f64,
    t2x0: f64,
    t2y0: f64,
    err: f64,
    u_buf: &mut [f64],
    ctrl_a: &mut [[f64; 2]; 4],
) -> i32 {
    let mut stack_ia = [0usize; 128];
    let mut stack_ib = [0usize; 128];
    let mut stack_t1x = [0.0f64; 128];
    let mut stack_t1y = [0.0f64; 128];
    let mut stack_t2x = [0.0f64; 128];
    let mut stack_t2y = [0.0f64; 128];
    let mut stack_d = [0i32; 128];

    let mut sp = 0usize;
    stack_ia[sp] = ia0;
    stack_ib[sp] = ib0;
    stack_t1x[sp] = t1x0;
    stack_t1y[sp] = t1y0;
    stack_t2x[sp] = t2x0;
    stack_t2y[sp] = t2y0;
    stack_d[sp] = 0;
    sp += 1;

    let err2 = err * err;
    let hi_err2 = (err * 4.0) * (err * 4.0);
    let mut total_segs = 0;

    while sp > 0 {
        sp -= 1;
        let ia = stack_ia[sp];
        let ib = stack_ib[sp];
        let t1x = stack_t1x[sp];
        let t1y = stack_t1y[sp];
        let t2x = stack_t2x[sp];
        let t2y = stack_t2y[sp];
        let depth = stack_d[sp];

        let n = ib - ia + 1;
        if n <= 2 {
            total_segs += 1;
            continue;
        }
        let u = &mut u_buf[..n];
        chord_param_slice(q, ia, ib, u);
        gen_bezier_slice(q, ia, ib, u, t1x, t1y, t2x, t2y, ctrl_a);
        let (mut e, mut split, _) = max_err_sse_slice(q, ia, ib, ctrl_a, u);
        if e < err2 {
            total_segs += 1;
            continue;
        }

        let mut accepted = false;
        if e < hi_err2 {
            for _ in 0..6 {
                reparam_slice(q, ia, ib, ctrl_a, u);
                gen_bezier_slice(q, ia, ib, u, t1x, t1y, t2x, t2y, ctrl_a);
                let res = max_err_sse_slice(q, ia, ib, ctrl_a, u);
                e = res.0;
                split = res.1;
                if e < err2 {
                    total_segs += 1;
                    accepted = true;
                    break;
                }
            }
        }
        if accepted {
            continue;
        }
        if depth > 24 || n < 4 || sp + 2 >= 128 {
            total_segs += 1;
            continue;
        }

        if split < 1 {
            split = 1;
        } else if split > n - 2 {
            split = n - 2;
        }

        let mut k_s = 3usize;
        if split < k_s {
            k_s = split;
        }
        if n - 1 - split < k_s {
            k_s = n - 1 - split;
        }

        let vx = q[(ia + split - k_s) * 2] - q[(ia + split + k_s) * 2];
        let vy = q[(ia + split - k_s) * 2 + 1] - q[(ia + split + k_s) * 2 + 1];
        let vn = hypot2(vx, vy);
        let (ctx, cty) = if vn > 1e-9 { (vx / vn, vy / vn) } else { (1.0, 0.0) };

        stack_ia[sp] = ia + split;
        stack_ib[sp] = ib;
        stack_t1x[sp] = -ctx;
        stack_t1y[sp] = -cty;
        stack_t2x[sp] = t2x;
        stack_t2y[sp] = t2y;
        stack_d[sp] = depth + 1;
        sp += 1;

        stack_ia[sp] = ia;
        stack_ib[sp] = ia + split;
        stack_t1x[sp] = t1x;
        stack_t1y[sp] = t1y;
        stack_t2x[sp] = ctx;
        stack_t2y[sp] = cty;
        stack_d[sp] = depth + 1;
        sp += 1;
    }

    total_segs
}

#[inline]
fn fit_arc_endpoints_slice(q: &[f64], ia: usize, ib: usize) -> Option<(f64, f64, f64, f64, f64, f64, f64, f64, f64, f64, f64)> {
    let n = ib - ia + 1;
    let (p0x, p0y) = (q[ia * 2], q[ia * 2 + 1]);
    let (p3x, p3y) = (q[ib * 2], q[ib * 2 + 1]);
    let chx = p3x - p0x;
    let chy = p3y - p0y;
    let l = hypot2(chx, chy);
    if l < 1e-6 || n < 3 {
        return None;
    }

    let mx = 0.5 * (p0x + p3x);
    let my = 0.5 * (p0y + p3y);
    let nx = -chy / l;
    let ny = chx / l;

    let mut denom = 0.0;
    let mut num = 0.0;
    let l2_q = 0.25 * l * l;
    for k in 1..(n - 1) {
        let qx = q[(ia + k) * 2] - mx;
        let qy = q[(ia + k) * 2 + 1] - my;
        let qn = qx * nx + qy * ny;
        denom += 2.0 * qn * qn;
        num += ((qx * qx + qy * qy) - l2_q) * qn;
    }
    if denom < 1e-9 {
        return None;
    }

    let s = num / denom;
    let cen_x = mx + s * nx;
    let cen_y = my + s * ny;
    let r = hypot2(0.5 * l, s);
    if !r.is_finite() || r < 1e-3 {
        return None;
    }

    let mut max_err = 0.0f64;
    let mut sse = 0.0;
    let mut tot_ang = 0.0;
    let mut min_da = 1e9f64;
    let mut max_da = -1e9f64;
    let mut prev_ang = 0.0;

    for k in 0..n {
        let rx = q[(ia + k) * 2] - cen_x;
        let ry = q[(ia + k) * 2 + 1] - cen_y;
        let dist = hypot2(rx, ry);
        let e = (dist - r).abs();
        if e > max_err {
            max_err = e;
        }
        sse += e * e;

        let ang = ry.atan2(rx);
        if k > 0 {
            let da = (ang - prev_ang + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI) - std::f64::consts::PI;
            tot_ang += da;
            if da < min_da { min_da = da; }
            if da > max_da { max_da = da; }
        }
        prev_ang = ang;
    }

    if tot_ang.abs() < 0.04 || tot_ang.abs() > 1.75 * std::f64::consts::PI {
        return None;
    }
    let sgn = if tot_ang > 0.0 { 1.0 } else { -1.0 };
    if (sgn > 0.0 && min_da < -0.15) || (sgn < 0.0 && max_da > 0.15) {
        return None;
    }

    let inv_r = 1.0 / r;
    let r0x = (p0x - cen_x) * inv_r;
    let r0y = (p0y - cen_y) * inv_r;
    let r1x = (p3x - cen_x) * inv_r;
    let r1y = (p3y - cen_y) * inv_r;
    Some((cen_x, cen_y, r, max_err, sse, -sgn * r0y, sgn * r0x, -sgn * r1y, sgn * r1x, sgn, tot_ang.abs()))
}

#[inline]
fn cubic_curv_roughness(ctrl: &[[f64; 2]; 4], s: f64) -> f64 {
    let (p0x, p0y) = (ctrl[0][0], ctrl[0][1]);
    let (p1x, p1y) = (ctrl[1][0], ctrl[1][1]);
    let (p2x, p2y) = (ctrl[2][0], ctrl[2][1]);
    let (p3x, p3y) = (ctrl[3][0], ctrl[3][1]);

    let (v01x, v01y) = (p1x - p0x, p1y - p0y);
    let (v12x, v12y) = (p2x - p1x, p2y - p1y);
    let (v23x, v23y) = (p3x - p2x, p3y - p2y);
    let (a2x, a2y) = (p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y);
    let (b2x, b2y) = (p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y);

    let ch_l = hypot2(p3x - p0x, p3y - p0y);
    let scale = if ch_l > s { ch_l } else { s };

    let mut prev_kn = 0.0;
    let mut rough = 0.0;
    for idx in 0..5 {
        let t = 0.1 + 0.2 * (idx as f64);
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let d1x = 3.0 * mt2 * v01x + 6.0 * mt * t * v12x + 3.0 * t2 * v23x;
        let d1y = 3.0 * mt2 * v01y + 6.0 * mt * t * v12y + 3.0 * t2 * v23y;
        let d2x = 6.0 * mt * a2x + 6.0 * t * b2x;
        let d2y = 6.0 * mt * a2y + 6.0 * t * b2y;
        let sp2 = d1x * d1x + d1y * d1y;
        let sp = (sp2.max(1e-12)).sqrt();
        let den = (sp * sp2).max(1e-12);
        let kn = ((d1x * d2y - d1y * d2x) / den) * scale;
        if idx > 0 {
            let dk = kn - prev_kn;
            rough += dk * dk;
        }
        prev_kn = kn;
    }
    rough
}

#[inline]
fn fit_quad_span_slice(
    q: &[f64],
    ia: usize,
    ib: usize,
    t0x: f64,
    t0y: f64,
    t1x: f64,
    t1y: f64,
    u_buf: &mut [f64],
    ctrl_out: &mut [[f64; 2]; 4],
) -> (bool, f64, f64) {
    let n = ib - ia + 1;
    if n < 3 {
        return (false, 1e9, 1e9);
    }
    let (p0x, p0y) = (q[ia * 2], q[ia * 2 + 1]);
    let (p3x, p3y) = (q[ib * 2], q[ib * 2 + 1]);
    let chx = p3x - p0x;
    let chy = p3y - p0y;
    let ch_l = hypot2(chx, chy);
    let det = t0x * t1y - t0y * t1x;
    if det.abs() < 1e-4 || ch_l < 1e-7 {
        return (false, 1e9, 1e9);
    }
    let s = (chx * t1y - chy * t1x) / det;
    let r = (t0x * chy - t0y * chx) / det;
    if !(0.06 * ch_l < s && s < 1.15 * ch_l && 0.06 * ch_l < r && r < 1.15 * ch_l) {
        return (false, 1e9, 1e9);
    }
    let q1x = 0.5 * ((p0x + s * t0x) + (p3x - r * t1x));
    let q1y = 0.5 * ((p0y + s * t0y) + (p3y - r * t1y));

    ctrl_out[0] = [p0x, p0y];
    ctrl_out[1] = [(p0x + 2.0 * q1x) / 3.0, (p0y + 2.0 * q1y) / 3.0];
    ctrl_out[2] = [(p3x + 2.0 * q1x) / 3.0, (p3y + 2.0 * q1y) / 3.0];
    ctrl_out[3] = [p3x, p3y];

    let u = &mut u_buf[..n];
    chord_param_slice(q, ia, ib, u);
    reparam_slice(q, ia, ib, ctrl_out, u);
    reparam_slice(q, ia, ib, ctrl_out, u);
    let (e2, _, sse) = max_err_sse_slice(q, ia, ib, ctrl_out, u);
    (true, e2.sqrt(), sse)
}

pub fn fit_mdl_dp(
    q: &[f64],
    t_arr: &[f64],
    m: usize,
    nodes: &[i32],
    err: f64,
    s: f64,
    allow_arcs: bool,
    line_tol: f64,
    arc_tol: f64,
) -> (Vec<f64>, Vec<i32>, Vec<i8>, Vec<f64>) {
    let k_nodes = nodes.len();
    let (sigma2, bic_l, bic_a, bic_q, bic_c) = if s >= 2.0 {
        ((0.56 * err).powi(2).max(1e-6), 5.8, 6.8, 7.6, 10.4)
    } else {
        ((0.41 * err).powi(2).max(1e-6), 2.9, 3.4, 3.8, 4.6)
    };

    let lt_short = line_tol * s;
    let lt_long = (line_tol * 1.45).max(0.19) * s;
    let at = arc_tol * s;

    let mut dp = vec![f64::INFINITY; k_nodes];
    dp[0] = 0.0;
    let mut prev_a = vec![-1i32; k_nodes];
    let mut prev_kind = vec![0i8; k_nodes];
    let mut prev_ctrl = vec![0.0f64; k_nodes * 8];

    let mut cum_len = vec![0.0f64; m];
    for k in 1..m {
        let dx = q[k * 2] - q[(k - 1) * 2];
        let dy = q[k * 2 + 1] - q[(k - 1) * 2 + 1];
        cum_len[k] = cum_len[k - 1] + hypot2(dx, dy);
    }

    let mut cum_turn = vec![0.0f64; m];
    if m >= 3 {
        let mut acc = 0.0;
        for k in 1..(m - 1) {
            let v1x = q[k * 2] - q[(k - 1) * 2];
            let v1y = q[k * 2 + 1] - q[(k - 1) * 2 + 1];
            let v2x = q[(k + 1) * 2] - q[k * 2];
            let v2y = q[(k + 1) * 2 + 1] - q[k * 2 + 1];
            let cr = v1x * v2y - v1y * v2x;
            let dt = v1x * v2x + v1y * v2y;
            acc += cr.atan2(dt).abs();
            cum_turn[k] = acc;
        }
        cum_turn[m - 1] = acc;
    }

    let mut u_buf = vec![0.0f64; m];
    let mut ctrl_c = [[0.0f64; 2]; 4];
    let mut ctrl_tmp = [[0.0f64; 2]; 4];
    let mut best_ctrl = [[0.0f64; 2]; 4];

    for a in 0..(k_nodes - 1) {
        if !dp[a].is_finite() {
            continue;
        }
        let ia = nodes[a] as usize;
        let mut consec_fail = 0;

        for b in (a + 1)..k_nodes {
            let ib = nodes[b] as usize;
            if cum_turn[ib] - cum_turn[ia] > 3.95 {
                break;
            }
            let (p0x, p0y) = (q[ia * 2], q[ia * 2 + 1]);
            let (p3x, p3y) = (q[ib * 2], q[ib * 2 + 1]);
            let chx = p3x - p0x;
            let chy = p3y - p0y;
            let ch_l = hypot2(chx, chy);
            if ch_l < 1e-7 {
                continue;
            }
            let arc_l = cum_len[ib] - cum_len[ia];
            if arc_l > 2.6 * ch_l && b > a + 2 {
                break;
            }

            let mut has_best = false;
            let mut best_cost = 1e300f64;
            let mut best_kind = 0i8;

            // 1) Straight Line 'L'
            let ux = chx / ch_l;
            let uy = chy / ch_l;
            let nx = -uy;
            let ny = ux;
            let mut max_e_l = 0.0f64;
            let mut sse_l = 0.0;
            for k in ia..=ib {
                let pe = ((q[k * 2] - p0x) * nx + (q[k * 2 + 1] - p0y) * ny).abs();
                if pe > max_e_l {
                    max_e_l = pe;
                }
                sse_l += pe * pe;
            }

            let lt = if ch_l >= 5.0 * s { lt_long } else { lt_short };
            if max_e_l <= lt {
                let mut tan_ok = true;
                let tan_thr = if s >= 2.0 {
                    if ch_l >= 3.5 * s { 0.996 } else { 0.992 }
                } else {
                    0.988
                };
                if ia > 0 && (ux * t_arr[ia * 2] + uy * t_arr[ia * 2 + 1]) < tan_thr {
                    tan_ok = false;
                }
                if ib + 1 < m && (ux * t_arr[ib * 2] + uy * t_arr[ib * 2 + 1]) < tan_thr {
                    tan_ok = false;
                }
                if s >= 2.0 && tan_ok && ch_l >= 5.0 * s && (ib - ia) >= 4 {
                    let mid = (ia + ib) / 2;
                    let s_mid = if ib - ia >= 6 {
                        let d0 = (q[(mid - 1) * 2] - p0x) * nx + (q[(mid - 1) * 2 + 1] - p0y) * ny;
                        let d1 = (q[mid * 2] - p0x) * nx + (q[mid * 2 + 1] - p0y) * ny;
                        let d2 = (q[(mid + 1) * 2] - p0x) * nx + (q[(mid + 1) * 2 + 1] - p0y) * ny;
                        (d0 + d1 + d2) / 3.0
                    } else {
                        (q[mid * 2] - p0x) * nx + (q[mid * 2 + 1] - p0y) * ny
                    };
                    if s_mid.abs() > 0.085 * s {
                        let mut same_sign = 0usize;
                        for k in (ia + 1)..ib {
                            let pe = (q[k * 2] - p0x) * nx + (q[k * 2 + 1] - p0y) * ny;
                            if pe * s_mid > 0.0 {
                                same_sign += 1;
                            }
                        }
                        if same_sign * 4 >= 3 * (ib - ia - 1) {
                            tan_ok = false;
                        }
                    }
                }
                if tan_ok {
                    let ang_hv = ux.abs().min(uy.abs());
                    let hv_bonus = if ang_hv < 0.03 && ch_l >= 2.5 * s { -0.35 } else { 0.0 };
                    has_best = true;
                    best_cost = bic_l + sse_l / sigma2 + hv_bonus;
                    best_kind = 1;
                    best_ctrl[0] = [p0x, p0y];
                    best_ctrl[1] = [p0x + chx / 3.0, p0y + chy / 3.0];
                    best_ctrl[2] = [p0x + 2.0 * chx / 3.0, p0y + 2.0 * chy / 3.0];
                    best_ctrl[3] = [p3x, p3y];
                }
            }

            let short_pen = if s >= 2.0 {
                if ch_l < 1.2 * s {
                    5.5
                } else if ch_l < 2.0 * s {
                    2.8
                } else {
                    0.0
                }
            } else {
                0.0
            };

            // 2) Circular Arc 'A'
            let n_sub = ib - ia + 1;
            if allow_arcs && n_sub >= 4 && (!has_best || max_e_l > 0.06 * s) {
                if let Some((_cx, _cy, r, max_e_a, sse_a, t0x, t0y, t1x, t1y, _sgn, span)) =
                    fit_arc_endpoints_slice(q, ia, ib)
                {
                    if 0.45 * s < r && r < 350.0 * s && max_e_a <= at && span <= 0.92 * std::f64::consts::PI {
                        if (t0x * t_arr[ia * 2] + t0y * t_arr[ia * 2 + 1]) > 0.9965
                            && (t1x * t_arr[ib * 2] + t1y * t_arr[ib * 2 + 1]) > 0.9965
                        {
                            let cost_a = bic_a + sse_a / sigma2;
                            if !has_best || cost_a < best_cost {
                                let k_h = (4.0 / 3.0) * (span / 4.0).tan() * r;
                                has_best = true;
                                best_cost = cost_a;
                                best_kind = 2;
                                best_ctrl[0] = [p0x, p0y];
                                best_ctrl[1] = [p0x + k_h * t0x, p0y + k_h * t0y];
                                best_ctrl[2] = [p3x - k_h * t1x, p3y - k_h * t1y];
                                best_ctrl[3] = [p3x, p3y];
                            }
                        }
                    }
                }
            }

            // 2b) Native Quadratic Bezier 'Q'
            if n_sub >= 3 && (!has_best || best_kind != 1 || max_e_l > 0.04 * s) {
                let (ok_q, max_e_q, sse_q) = fit_quad_span_slice(
                    q, ia, ib,
                    t_arr[ia * 2], t_arr[ia * 2 + 1],
                    t_arr[ib * 2], t_arr[ib * 2 + 1],
                    &mut u_buf, &mut ctrl_c,
                );
                if ok_q && max_e_q <= err {
                    let cost_q = bic_q + sse_q / sigma2 + short_pen;
                    if !has_best || cost_q < best_cost {
                        has_best = true;
                        best_cost = cost_q;
                        best_kind = 5;
                        best_ctrl = ctrl_c;
                    }
                }
            }

            // 3) Tangent-Locked Cubic Bezier 'C'
            if !has_best || best_kind != 1 || max_e_l > 0.05 * s {
                let (max_e_c, sse_c) = fit_cubic_span_slice(
                    q, ia, ib,
                    t_arr[ia * 2], t_arr[ia * 2 + 1],
                    -t_arr[ib * 2], -t_arr[ib * 2 + 1],
                    err, &mut u_buf, &mut ctrl_c, &mut ctrl_tmp,
                );
                if max_e_c <= err {
                    let h1 = hypot2(ctrl_c[1][0] - ctrl_c[0][0], ctrl_c[1][1] - ctrl_c[0][1]);
                    let h2 = hypot2(ctrl_c[3][0] - ctrl_c[2][0], ctrl_c[3][1] - ctrl_c[2][1]);
                    if h1 <= 1.05 * ch_l + 1e-6 && h2 <= 1.05 * ch_l + 1e-6 {
                        let rough = cubic_curv_roughness(&ctrl_c, s);
                        let cost_c = bic_c + sse_c / sigma2 + 0.15 * rough + short_pen;
                        if !has_best || cost_c < best_cost {
                            has_best = true;
                            best_cost = cost_c;
                            best_kind = 3;
                            best_ctrl = ctrl_c;
                        }
                    }
                }
            }

            if has_best {
                consec_fail = 0;
                let cand_cost = dp[a] + best_cost;
                if cand_cost < dp[b] {
                    dp[b] = cand_cost;
                    prev_a[b] = a as i32;
                    prev_kind[b] = best_kind;
                    let base = b * 8;
                    for ri in 0..4 {
                        prev_ctrl[base + ri * 2] = best_ctrl[ri][0];
                        prev_ctrl[base + ri * 2 + 1] = best_ctrl[ri][1];
                    }
                }
            } else {
                consec_fail += 1;
                if consec_fail >= 4 && b > a + 4 {
                    break;
                }
            }
        }

        if !dp[a + 1].is_finite() {
            let ib1 = nodes[a + 1] as usize;
            let n_fb = count_cubic_recursive(
                q, ia, ib1,
                t_arr[ia * 2], t_arr[ia * 2 + 1],
                -t_arr[ib1 * 2], -t_arr[ib1 * 2 + 1],
                err, &mut u_buf, &mut ctrl_c,
            );
            dp[a + 1] = dp[a] + bic_c * (n_fb as f64) + 50.0;
            prev_a[a + 1] = a as i32;
            prev_kind[a + 1] = 4;
        }
    }

    (dp, prev_a, prev_kind, prev_ctrl)
}

pub fn g2_residuals(
    x: &[f64],
    m: usize,
    node0: &[f64; 2],
    node_last: &[f64; 2],
    t_start: &[f64; 2],
    t_end: &[f64; 2],
    base_pts: &[f64],
    base_th: &[f64],
    base_n: &[f64],
    flat_subs: &[f64],
    flat_us: &[f64],
    sub_offsets: &[i32],
    s: f64,
    w_g2: f64,
    w_fair: f64,
) -> Vec<f64> {
    let n_pts = flat_subs.len() / 2;
    let mut res_out = vec![0.0f64; 2 * n_pts + 5 * m - 1];
    let inv_s = 1.0 / s;

    let mut px = vec![0.0f64; m + 1];
    let mut py = vec![0.0f64; m + 1];
    let mut tx = vec![0.0f64; m + 1];
    let mut ty = vec![0.0f64; m + 1];

    px[0] = node0[0];
    py[0] = node0[1];
    tx[0] = t_start[0];
    ty[0] = t_start[1];

    for k in 0..(m - 1) {
        let dn = x[k];
        px[k + 1] = base_pts[k * 2] + dn * base_n[k * 2];
        py[k + 1] = base_pts[k * 2 + 1] + dn * base_n[k * 2 + 1];
        let th = base_th[k] + x[(m - 1) + k];
        tx[k + 1] = th.cos();
        ty[k + 1] = th.sin();
    }

    px[m] = node_last[0];
    py[m] = node_last[1];
    tx[m] = t_end[0];
    ty[m] = t_end[1];

    let aa_off = 2 * (m - 1);
    let mut k0_arr = vec![0.0f64; m];
    let mut k1_arr = vec![0.0f64; m];
    let mut pos = 0usize;

    for k in 0..m {
        let (p0x, p0y) = (px[k], py[k]);
        let (p3x, p3y) = (px[k + 1], py[k + 1]);
        let a_l = x[aa_off + 2 * k];
        let a_r = x[aa_off + 2 * k + 1];
        let p1x = p0x + a_l * tx[k];
        let p1y = p0y + a_l * ty[k];
        let p2x = p3x - a_r * tx[k + 1];
        let p2y = p3y - a_r * ty[k + 1];

        let s0 = sub_offsets[k] as usize;
        let s1 = sub_offsets[k + 1] as usize;
        for j in s0..s1 {
            let t = flat_us[j];
            let mt = 1.0 - t;
            let mt2 = mt * mt;
            let t2 = t * t;
            let b0 = mt2 * mt;
            let b1 = 3.0 * mt2 * t;
            let b2 = 3.0 * mt * t2;
            let b3 = t2 * t;
            res_out[pos] = (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x - flat_subs[j * 2]) * inv_s;
            res_out[pos + 1] = (b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y - flat_subs[j * 2 + 1]) * inv_s;
            pos += 2;
        }

        let (v0x, v0y) = (p1x - p0x, p1y - p0y);
        let (v1x, v1y) = (p2x - p1x, p2y - p1y);
        let (v2x, v2y) = (p3x - p2x, p3y - p2y);
        let n0 = hypot2(v0x, v0y);
        let n2 = hypot2(v2x, v2y);
        if n0 < 1e-9 || n2 < 1e-9 {
            k0_arr[k] = 0.0;
            k1_arr[k] = 0.0;
        } else {
            k0_arr[k] = (2.0 / 3.0) * (v0x * v1y - v0y * v1x) / (n0 * n0 * n0);
            k1_arr[k] = (2.0 / 3.0) * (v1x * v2y - v1y * v2x) / (n2 * n2 * n2);
        }

        let (a2x, a2y) = (p2x - 2.0 * p1x + p0x, p2y - 2.0 * p1y + p0y);
        let (b2x, b2y) = (p3x - 2.0 * p2x + p1x, p3y - 2.0 * p2y + p1y);
        let mut prev_kap = 0.0;
        for idx in 0..5 {
            let t = 0.1 + 0.2 * (idx as f64);
            let mt = 1.0 - t;
            let mt2 = mt * mt;
            let t2 = t * t;
            let d1x = 3.0 * mt2 * v0x + 6.0 * mt * t * v1x + 3.0 * t2 * v2x;
            let d1y = 3.0 * mt2 * v0y + 6.0 * mt * t * v1y + 3.0 * t2 * v2y;
            let d2x = 6.0 * mt * a2x + 6.0 * t * b2x;
            let d2y = 6.0 * mt * a2y + 6.0 * t * b2y;
            let sp2 = d1x * d1x + d1y * d1y;
            let sp = (sp2.max(1e-9)).sqrt();
            let den = (sp * sp2).max(1e-9);
            let kap = (d1x * d2y - d1y * d2x) / den;
            if idx > 0 {
                res_out[pos] = w_fair * (kap - prev_kap);
                pos += 1;
            }
            prev_kap = kap;
        }
    }

    for k in 1..m {
        res_out[pos] = w_g2 * (k1_arr[k - 1] - k0_arr[k]);
        pos += 1;
    }

    res_out
}

pub fn arc_turning_angles(
    ps: &[f64],
    n: usize,
    cum: &[f64],
    seg_lens: &[f64],
    per: f64,
    d_fine: f64,
    d_macro: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut ang_fine = vec![0.0f64; n];
    let mut ang_macro = vec![0.0f64; n];

    for i in 0..n {
        let si = cum[i];
        let p_ix = ps[i * 2];
        let p_iy = ps[i * 2 + 1];
        for which in 0..2 {
            let d = if which == 0 { d_fine } else { d_macro };
            let mut px_in = 0.0;
            let mut py_in = 0.0;
            let mut px_out = 0.0;
            let mut py_out = 0.0;

            for side in 0..2 {
                let s_mod = (if side == 0 { si - d } else { si + d }).rem_euclid(per);
                let mut lo = 0usize;
                let mut hi = cum.len();
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    if s_mod < cum[mid] {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                let mut idx = lo.saturating_sub(1);
                if idx > n - 1 {
                    idx = n - 1;
                }
                let l_e = seg_lens[idx];
                let (px, py) = if l_e < 1e-9 {
                    (ps[idx * 2], ps[idx * 2 + 1])
                } else {
                    let f = (s_mod - cum[idx]) / l_e;
                    let nxt = if idx + 1 < n { idx + 1 } else { 0 };
                    (
                        ps[idx * 2] + f * (ps[nxt * 2] - ps[idx * 2]),
                        ps[idx * 2 + 1] + f * (ps[nxt * 2 + 1] - ps[idx * 2 + 1]),
                    )
                };
                if side == 0 {
                    px_in = px;
                    py_in = py;
                } else {
                    px_out = px;
                    py_out = py;
                }
            }

            let v1x = p_ix - px_in;
            let v1y = p_iy - py_in;
            let v2x = px_out - p_ix;
            let v2y = py_out - p_iy;
            let ang = (v1x * v2y - v1y * v2x).atan2(v1x * v2x + v1y * v2y).to_degrees().abs();
            if which == 0 {
                ang_fine[i] = ang;
            } else {
                ang_macro[i] = ang;
            }
        }
    }

    (ang_fine, ang_macro)
}

/// Exact float64 Taubin shrink-free polyline smoothing matching `bezier_fit.py:taubin`.
/// Pass `max_dev < 0.0` to disable displacement clamping.
pub fn taubin(
    q_in: &[f64],
    n: usize,
    iters: usize,
    closed: bool,
    lam: f64,
    mu: f64,
    max_dev: f64,
) -> Vec<f64> {
    let mut q = q_in.to_vec();
    if iters == 0 || n < 5 {
        return q;
    }
    let clamp_dev = max_dev >= 0.0;
    let mut nxt = vec![0.0f64; n * 2];

    for _ in 0..iters {
        for &f in &[lam, mu] {
            if closed {
                for i in 0..n {
                    let prev = if i == 0 { n - 1 } else { i - 1 };
                    let next = if i + 1 == n { 0 } else { i + 1 };
                    let lx = 0.5 * (q[prev * 2] + q[next * 2]) - q[i * 2];
                    let ly = 0.5 * (q[prev * 2 + 1] + q[next * 2 + 1]) - q[i * 2 + 1];
                    nxt[i * 2] = q[i * 2] + f * lx;
                    nxt[i * 2 + 1] = q[i * 2 + 1] + f * ly;
                }
            } else {
                nxt[0] = q[0];
                nxt[1] = q[1];
                nxt[(n - 1) * 2] = q[(n - 1) * 2];
                nxt[(n - 1) * 2 + 1] = q[(n - 1) * 2 + 1];
                for i in 1..(n - 1) {
                    let lx = 0.5 * (q[(i - 1) * 2] + q[(i + 1) * 2]) - q[i * 2];
                    let ly = 0.5 * (q[(i - 1) * 2 + 1] + q[(i + 1) * 2 + 1]) - q[i * 2 + 1];
                    nxt[i * 2] = q[i * 2] + f * lx;
                    nxt[i * 2 + 1] = q[i * 2 + 1] + f * ly;
                }
            }
            std::mem::swap(&mut q, &mut nxt);
        }
        if clamp_dev {
            for i in 0..n {
                let dx = q[i * 2] - q_in[i * 2];
                let dy = q[i * 2 + 1] - q_in[i * 2 + 1];
                let dist = dx.hypot(dy);
                if dist > max_dev {
                    let scale = max_dev / dist;
                    q[i * 2] = q_in[i * 2] + dx * scale;
                    q[i * 2 + 1] = q_in[i * 2 + 1] + dy * scale;
                }
            }
        }
    }

    q
}

#[inline]
fn unit2(dx: f64, dy: f64) -> [f64; 2] {
    let n = hypot2(dx, dy);
    if n > 1e-12 {
        [dx / n, dy / n]
    } else {
        [1.0, 0.0]
    }
}

#[inline]
fn eval_cubic_9(c: &[[f64; 2]; 4]) -> Vec<f64> {
    let mut out = Vec::with_capacity(18);
    for k in 0..9 {
        let t = (k as f64) * 0.125;
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let b0 = mt2 * mt;
        let b1 = 3.0 * mt2 * t;
        let b2 = 3.0 * mt * t2;
        let b3 = t2 * t;
        out.push(b0 * c[0][0] + b1 * c[1][0] + b2 * c[2][0] + b3 * c[3][0]);
        out.push(b0 * c[0][1] + b1 * c[1][1] + b2 * c[2][1] + b3 * c[3][1]);
    }
    out
}

#[inline]
fn arc_to_cubic_ctrl(
    p0: [f64; 2],
    p3: [f64; 2],
    cen_x: f64,
    cen_y: f64,
    r: f64,
    sgn: f64,
    span: f64,
) -> [[f64; 2]; 4] {
    let r0x = (p0[0] - cen_x) / r;
    let r0y = (p0[1] - cen_y) / r;
    let r1x = (p3[0] - cen_x) / r;
    let r1y = (p3[1] - cen_y) / r;
    let t0x = -sgn * r0y;
    let t0y = sgn * r0x;
    let t1x = -sgn * r1y;
    let t1y = sgn * r1x;
    let k = (4.0 / 3.0) * (span * 0.25).tan() * r;
    [
        p0,
        [p0[0] + k * t0x, p0[1] + k * t0y],
        [p3[0] - k * t1x, p3[1] - k * t1y],
        p3,
    ]
}

/// Exact float64 drift-free post-polish segment coalescing matching `curve_solver.py:coalesce_smooth_segs`.
pub fn coalesce_smooth_segs(
    segs_flat: &[f64],
    n_segs: usize,
    s: f64,
    err: f64,
    line_tol: f64,
    arc_tol: f64,
) -> Vec<f64> {
    if n_segs < 2 {
        return segs_flat.to_vec();
    }

    let mut out: Vec<[[f64; 2]; 4]> = Vec::with_capacity(n_segs);
    for i in 0..n_segs {
        let base = i * 8;
        out.push([
            [segs_flat[base], segs_flat[base + 1]],
            [segs_flat[base + 2], segs_flat[base + 3]],
            [segs_flat[base + 4], segs_flat[base + 5]],
            [segs_flat[base + 6], segs_flat[base + 7]],
        ]);
    }

    let lt = line_tol.max(if s >= 2.0 { 0.14 } else { 0.11 }) * s;
    let at = (if s >= 2.0 { arc_tol } else { arc_tol.min(0.16) }) * s;
    let err_lim = (if s >= 2.0 { 0.62 } else { 0.52 }) * err;

    let mut refs: Vec<Vec<f64>> = out.iter().map(eval_cubic_9).collect();
    let mut u_buf = vec![0.0f64; 64];
    let mut ctrl_m = [[0.0f64; 2]; 4];
    let mut ctrl_tmp = [[0.0f64; 2]; 4];

    for _pass in 0..2 {
        let mut merged_any = false;
        let n = out.len();
        let mut nxt_c: Vec<[[f64; 2]; 4]> = Vec::with_capacity(n);
        let mut nxt_r: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut i = 0usize;

        while i < n {
            if i == n - 1 {
                nxt_c.push(out[i]);
                nxt_r.push(std::mem::take(&mut refs[i]));
                break;
            }
            let c1 = out[i];
            let c2 = out[i + 1];
            let t1_e = unit2(c1[3][0] - c1[2][0], c1[3][1] - c1[2][1]);
            let t2_s = unit2(c2[1][0] - c2[0][0], c2[1][1] - c2[0][1]);
            if t1_e[0] * t2_s[0] + t1_e[1] * t2_s[1] < 0.990 {
                nxt_c.push(c1);
                nxt_r.push(std::mem::take(&mut refs[i]));
                i += 1;
                continue;
            }

            let t_s = unit2(c1[1][0] - c1[0][0], c1[1][1] - c1[0][1]);
            let t_e = unit2(c2[3][0] - c2[2][0], c2[3][1] - c2[2][1]);
            if t_s[0] * t_e[0] + t_s[1] * t_e[1] <= -0.50 {
                nxt_c.push(c1);
                nxt_r.push(std::mem::take(&mut refs[i]));
                i += 1;
                continue;
            }

            let chx = c2[3][0] - c1[0][0];
            let chy = c2[3][1] - c1[0][1];
            let ch_l = hypot2(chx, chy);
            if ch_l < 1e-6 {
                nxt_c.push(c1);
                nxt_r.push(std::mem::take(&mut refs[i]));
                i += 1;
                continue;
            }

            let r1 = &refs[i];
            let r2 = &refs[i + 1];
            let m1 = r1.len() / 2;
            let m2 = r2.len() / 2;
            let m_tot = m1 + m2 - 1;

            let mut pts_ref: Vec<f64> = if m_tot <= 33 {
                let mut v = Vec::with_capacity(m_tot * 2);
                v.extend_from_slice(r1);
                v.extend_from_slice(&r2[2..]);
                v
            } else {
                let mut full = Vec::with_capacity(m_tot * 2);
                full.extend_from_slice(r1);
                full.extend_from_slice(&r2[2..]);
                let mut sub = Vec::with_capacity(66);
                for k in 0..33 {
                    let idx = (((k as f64) * ((m_tot - 1) as f64)) / 32.0).round() as usize;
                    sub.push(full[idx * 2]);
                    sub.push(full[idx * 2 + 1]);
                }
                sub
            };
            let pr_n = pts_ref.len() / 2;

            let mut arc_l = 0.0;
            for k in 1..pr_n {
                arc_l += hypot2(
                    pts_ref[k * 2] - pts_ref[(k - 1) * 2],
                    pts_ref[k * 2 + 1] - pts_ref[(k - 1) * 2 + 1],
                );
            }
            if arc_l > 2.0 * ch_l {
                nxt_c.push(c1);
                nxt_r.push(std::mem::take(&mut refs[i]));
                i += 1;
                continue;
            }

            let ux = chx / ch_l;
            let uy = chy / ch_l;
            let nx = -uy;
            let ny = ux;
            let mut max_perp = 0.0f64;
            for k in 0..pr_n {
                let pe = ((pts_ref[k * 2] - c1[0][0]) * nx + (pts_ref[k * 2 + 1] - c1[0][1]) * ny).abs();
                if pe > max_perp {
                    max_perp = pe;
                }
            }

            let mut cand: Option<[[f64; 2]; 4]> = None;
            if max_perp <= lt
                && (t_s[0] * ux + t_s[1] * uy) >= 0.98
                && (t_e[0] * ux + t_e[1] * uy) >= 0.98
            {
                cand = Some([
                    c1[0],
                    [c1[0][0] + chx / 3.0, c1[0][1] + chy / 3.0],
                    [c1[0][0] + 2.0 * chx / 3.0, c1[0][1] + 2.0 * chy / 3.0],
                    c2[3],
                ]);
            }

            if cand.is_none() {
                if let Some((cen_x, cen_y, r, max_ea, _, t0x, t0y, t1x, t1y, sgn, span)) =
                    fit_arc_endpoints_slice(&pts_ref, 0, pr_n - 1)
                {
                    if 0.45 * s < r
                        && r < 350.0 * s
                        && max_ea <= at
                        && span <= 0.85 * std::f64::consts::PI
                        && (t0x * t_s[0] + t0y * t_s[1]) > 0.997
                        && (t1x * t_e[0] + t1y * t_e[1]) > 0.997
                    {
                        cand = Some(arc_to_cubic_ctrl(c1[0], c2[3], cen_x, cen_y, r, sgn, span));
                    }
                }
            }

            if cand.is_none() {
                if u_buf.len() < pr_n {
                    u_buf.resize(pr_n, 0.0);
                }
                let (max_ec, _) = fit_cubic_span_slice(
                    &pts_ref,
                    0,
                    pr_n - 1,
                    t_s[0],
                    t_s[1],
                    -t_e[0],
                    -t_e[1],
                    err_lim,
                    &mut u_buf,
                    &mut ctrl_m,
                    &mut ctrl_tmp,
                );
                if max_ec <= err_lim {
                    let h1 = hypot2(ctrl_m[1][0] - ctrl_m[0][0], ctrl_m[1][1] - ctrl_m[0][1]);
                    let h2 = hypot2(ctrl_m[3][0] - ctrl_m[2][0], ctrl_m[3][1] - ctrl_m[2][1]);
                    if h1 <= 1.55 * ch_l && h2 <= 1.55 * ch_l {
                        let cr1 = cubic_curv_roughness(&c1, s);
                        let cr2 = cubic_curv_roughness(&c2, s);
                        if cubic_curv_roughness(&ctrl_m, s) <= 1.15 * (cr1 + cr2 + 0.30) {
                            cand = Some(ctrl_m);
                        }
                    }
                }
            }

            if let Some(m_ctrl) = cand {
                nxt_c.push(m_ctrl);
                nxt_r.push(std::mem::take(&mut pts_ref));
                i += 2;
                merged_any = true;
            } else {
                nxt_c.push(c1);
                nxt_r.push(std::mem::take(&mut refs[i]));
                i += 1;
            }
        }

        out = nxt_c;
        refs = nxt_r;
        if !merged_any || out.len() < 2 {
            break;
        }
    }

    let mut res = Vec::with_capacity(out.len() * 8);
    for c in out {
        for p in c {
            res.push(p[0]);
            res.push(p[1]);
        }
    }
    res
}
