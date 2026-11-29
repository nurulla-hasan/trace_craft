//! Single-pass directional AA-edge and 1D-ridge crest detector (matching `segment.py:detect_flat_and_ridges`).

#[inline]
fn seg_eval_rgb(
    c0: f32, c1: f32, c2: f32,
    a0: f32, a1: f32, a2: f32,
    b0: f32, b1: f32, b2: f32,
) -> (f32, f32, f32) {
    let ab0 = b0 - a0;
    let ab1 = b1 - a1;
    let ab2 = b2 - a2;
    let ab2_sum = ab0 * ab0 + ab1 * ab1 + ab2 * ab2;
    let ab_len = ab2_sum.sqrt();
    let dot = (c0 - a0) * ab0 + (c1 - a1) * ab1 + (c2 - a2) * ab2;
    let t = (dot / (ab2_sum + 1e-6)).clamp(0.0, 1.0);
    let d0 = c0 - (a0 + t * ab0);
    let d1 = c1 - (a1 + t * ab1);
    let d2 = c2 - (a2 + t * ab2);
    let dist = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
    (dist, t, ab_len)
}

pub fn detect_aa_and_ridges(
    den_bgr: &[u8],
    mask: &[u8],
    inner_mask: &[u8],
    h: usize,
    w: usize,
    is_ai: bool,
    ridge_rgb: f32,
) -> (Vec<u8>, Vec<u8>) {
    let n = h * w;
    let mut is_aa = vec![0u8; n];
    let mut best_crest = vec![0u8; n];
    let mut sd_full = vec![0.0f32; n];

    let d_list: &[isize] = if is_ai { &[3, 6] } else { &[5, 8] };

    for &d in d_list {
        let check_aa = !is_ai;
        let dirs = [(0isize, d), (d, 0), (d, d), (d, -d)];
        for &(dy, dx) in &dirs {
            let ady = dy.unsigned_abs();
            let adx = dx.unsigned_abs();
            if h <= 2 * ady || w <= 2 * adx {
                continue;
            }
            sd_full.fill(0.0);
            let ys_hi = h - ady;
            let xs_hi = w - adx;

            for y in ady..ys_hi {
                let y1 = (y as isize - dy) as usize;
                let y2 = (y as isize + dy) as usize;
                let row_off = y * w;
                let row1 = y1 * w;
                let row2 = y2 * w;
                for x in adx..xs_hi {
                    let x1 = (x as isize - dx) as usize;
                    let x2 = (x as isize + dx) as usize;
                    let idx = row_off + x;
                    let idx1 = row1 + x1;
                    let idx2 = row2 + x2;

                    let m_ok = inner_mask[idx] != 0 && (mask[idx1] != 0 || mask[idx2] != 0);
                    if !check_aa && !m_ok {
                        continue;
                    }

                    let c0 = den_bgr[idx * 3] as f32;
                    let c1 = den_bgr[idx * 3 + 1] as f32;
                    let c2 = den_bgr[idx * 3 + 2] as f32;
                    let a0 = den_bgr[idx1 * 3] as f32;
                    let a1 = den_bgr[idx1 * 3 + 1] as f32;
                    let a2 = den_bgr[idx1 * 3 + 2] as f32;
                    let b0 = den_bgr[idx2 * 3] as f32;
                    let b1 = den_bgr[idx2 * 3 + 1] as f32;
                    let b2 = den_bgr[idx2 * 3 + 2] as f32;

                    let (sd, al, ab_len) = seg_eval_rgb(c0, c1, c2, a0, a1, a2, b0, b1, b2);
                    if check_aa && ab_len > 42.0 && al > 0.12 && al < 0.88 && sd < 22.0 {
                        is_aa[idx] = 1;
                    }
                    if m_ok {
                        sd_full[idx] = sd;
                    }
                }
            }

            let sdy = dy.signum();
            let sdx = dx.signum();
            let hi = h as isize;
            let wi = w as isize;
            for y in ady..ys_hi {
                let row_off = y * w;
                let yi = y as isize;
                let y_m1 = (yi - sdy).clamp(0, hi - 1) as usize;
                let y_p1 = (yi + sdy).clamp(0, hi - 1) as usize;
                let y_m2 = (yi - 2 * sdy).clamp(0, hi - 1) as usize;
                let y_p2 = (yi + 2 * sdy).clamp(0, hi - 1) as usize;
                for x in adx..xs_hi {
                    let idx = row_off + x;
                    let sv = sd_full[idx];
                    if sv <= ridge_rgb {
                        continue;
                    }
                    let xi = x as isize;
                    let x_m1 = (xi - sdx).clamp(0, wi - 1) as usize;
                    let x_p1 = (xi + sdx).clamp(0, wi - 1) as usize;
                    let x_m2 = (xi - 2 * sdx).clamp(0, wi - 1) as usize;
                    let x_p2 = (xi + 2 * sdx).clamp(0, wi - 1) as usize;
                    let mut lm = sv;
                    let v1 = sd_full[y_m1 * w + x_m1];
                    let v2 = sd_full[y_p1 * w + x_p1];
                    let v3 = sd_full[y_m2 * w + x_m2];
                    let v4 = sd_full[y_p2 * w + x_p2];
                    if v1 > lm { lm = v1; }
                    if v2 > lm { lm = v2; }
                    if v3 > lm { lm = v3; }
                    if v4 > lm { lm = v4; }
                    if sv >= 0.85 * lm {
                        best_crest[idx] = 1;
                    }
                }
            }
        }
    }

    if is_ai {
        let d = 2isize;
        let dirs = [(0isize, d), (d, 0), (d, d), (d, -d)];
        for &(dy, dx) in &dirs {
            let ady = dy.unsigned_abs();
            let adx = dx.unsigned_abs();
            if h <= 2 * ady || w <= 2 * adx {
                continue;
            }
            for y in ady..(h - ady) {
                let y1 = (y as isize - dy) as usize;
                let y2 = (y as isize + dy) as usize;
                let row_off = y * w;
                let row1 = y1 * w;
                let row2 = y2 * w;
                for x in adx..(w - adx) {
                    let x1 = (x as isize - dx) as usize;
                    let x2 = (x as isize + dx) as usize;
                    let idx = row_off + x;
                    if is_aa[idx] != 0 {
                        continue;
                    }
                    let idx1 = row1 + x1;
                    let idx2 = row2 + x2;
                    let (sd, al, ab_len) = seg_eval_rgb(
                        den_bgr[idx * 3] as f32,
                        den_bgr[idx * 3 + 1] as f32,
                        den_bgr[idx * 3 + 2] as f32,
                        den_bgr[idx1 * 3] as f32,
                        den_bgr[idx1 * 3 + 1] as f32,
                        den_bgr[idx1 * 3 + 2] as f32,
                        den_bgr[idx2 * 3] as f32,
                        den_bgr[idx2 * 3 + 1] as f32,
                        den_bgr[idx2 * 3 + 2] as f32,
                    );
                    if ab_len > 42.0 && al > 0.12 && al < 0.88 && sd < 22.0 {
                        is_aa[idx] = 1;
                    }
                }
            }
        }
    }

    (is_aa, best_crest)
}
