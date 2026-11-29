//! Fused single-pass mask, luma, and sub-pixel coverage kernels (matching `segment.py:upscale_and_mask`).

/// Exact BGR -> ITU-R BT.601 luma (`0.114*B + 0.587*G + 0.299*R`) matching numpy float32 arithmetic.
pub fn bgr_luma_u8(bgr: &[u8], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let base = i * 3;
        out[i] = 0.114f32 * (bgr[base] as f32)
            + 0.587f32 * (bgr[base + 1] as f32)
            + 0.299f32 * (bgr[base + 2] as f32);
    }
    out
}

/// Fused float32 `(max(|raw_cub - 255|), Y_raw)` over (H, W, 3) raw bicubic image.
pub fn raw_diff_and_luma_f32(raw_cub: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut raw_diff = vec![0.0f32; n];
    let mut y_raw = vec![0.0f32; n];
    for i in 0..n {
        let base = i * 3;
        let b = raw_cub[base];
        let g = raw_cub[base + 1];
        let r = raw_cub[base + 2];
        let db = (b - 255.0f32).abs();
        let dg = (g - 255.0f32).abs();
        let dr = (r - 255.0f32).abs();
        raw_diff[i] = db.max(dg).max(dr);
        y_raw[i] = 0.114f32 * b + 0.587f32 * g + 0.299f32 * r;
    }
    (raw_diff, y_raw)
}

/// Fused nearest-reference pastel alpha coverage (eliminates full-frame `cref_p`, `u_p`, `v_r`, `uu_p`).
pub fn compute_pastel_alpha(
    den_bgr: &[u8],
    raw_cub: &[f32],
    iy: &[i32],
    ix: &[i32],
    h: usize,
    w: usize,
    min_uu: f32,
) -> Vec<f32> {
    let n = h * w;
    let mut alpha = vec![0.0f32; n];
    for i in 0..n {
        let src = (iy[i] as usize) * w + (ix[i] as usize);
        let sb = src * 3;
        let ib = i * 3;
        let ub = 255.0f32 - (den_bgr[sb] as f32);
        let ug = 255.0f32 - (den_bgr[sb + 1] as f32);
        let ur = 255.0f32 - (den_bgr[sb + 2] as f32);
        let uu = ub * ub + ug * ug + ur * ur;
        if uu < min_uu {
            continue;
        }
        let vb = 255.0f32 - raw_cub[ib];
        let vg = 255.0f32 - raw_cub[ib + 1];
        let vr = 255.0f32 - raw_cub[ib + 2];
        alpha[i] = ((vb * ub + vg * ug + vr * ur) / (uu + 1e-6f32)).clamp(0.0f32, 1.0f32);
    }
    alpha
}

#[inline]
fn median3(a: f32, b: f32, c: f32) -> f32 {
    if a <= b {
        if b <= c { b } else if a <= c { c } else { a }
    } else if a <= c {
        a
    } else if b <= c {
        c
    } else {
        b
    }
}

/// Fused soft-alpha coverage + raw-1x disagreement + cleft-bleed clamp + pastel-rim guard.
pub fn compute_soft_alpha(
    den_bgr: &[u8],
    raw_cub: Option<&[f32]>,
    core_fg: &[u8],
    fg0: &[u8],
    iy: &[i32],
    ix: &[i32],
    h: usize,
    w: usize,
    med: f32,
) -> (Vec<f32>, Vec<u8>) {
    let n = h * w;
    let mut alpha = vec![0.0f32; n];
    let mut uu_ok = vec![0u8; n];

    for i in 0..n {
        let src = (iy[i] as usize) * w + (ix[i] as usize);
        let sb = src * 3;
        let ib = i * 3;
        let cb = den_bgr[sb] as f32;
        let cg = den_bgr[sb + 1] as f32;
        let cr = den_bgr[sb + 2] as f32;
        let ub = 255.0f32 - cb;
        let ug = 255.0f32 - cg;
        let ur = 255.0f32 - cr;
        let uu = ub * ub + ug * ug + ur * ur;
        let valid_uu = uu >= 900.0f32;
        if valid_uu {
            uu_ok[i] = 1;
        }

        let db = den_bgr[ib] as f32;
        let dg = den_bgr[ib + 1] as f32;
        let dr = den_bgr[ib + 2] as f32;

        let mut a = if fg0[i] == 0 {
            0.0f32
        } else if core_fg[i] != 0 || !valid_uu {
            1.0f32
        } else {
            let vb = 255.0f32 - db;
            let vg = 255.0f32 - dg;
            let vr = 255.0f32 - dr;
            ((vb * ub + vg * ug + vr * ur) / (uu + 1e-6f32)).clamp(0.0f32, 1.0f32)
        };

        if let Some(rc) = raw_cub {
            let rb = rc[ib];
            let rg = rc[ib + 1];
            let rr = rc[ib + 2];
            let a_raw = if !valid_uu {
                1.0f32
            } else {
                let vrb = 255.0f32 - rb;
                let vrg = 255.0f32 - rg;
                let vrr = 255.0f32 - rr;
                ((vrb * ub + vrg * ug + vrr * ur) / (uu + 1e-6f32)).clamp(0.0f32, 1.0f32)
            };
            if (a - a_raw).abs() > 0.42f32 {
                a = 0.40f32 * a + 0.60f32 * a_raw;
            }
            if core_fg[i] == 0 {
                let y_cref = 0.114f32 * cb + 0.587f32 * cg + 0.299f32 * cr;
                let y_raw = 0.114f32 * rb + 0.587f32 * rg + 0.299f32 * rr;
                let mid_raw = median3(rb, rg, rr);
                if (255.0f32 - y_cref) > 75.0f32 && mid_raw >= 238.0f32 && y_raw >= 208.0f32 {
                    let y_den = 0.114f32 * db + 0.587f32 * dg + 0.299f32 * dr;
                    let lum_alpha =
                        ((255.0f32 - 0.4f32 * y_den - 0.6f32 * y_raw) / (255.0f32 - y_cref + 1e-6f32))
                            .clamp(0.0f32, 1.0f32);
                    if lum_alpha < a {
                        a = lum_alpha;
                    }
                }
            }
            if med < 65.0f32 && fg0[i] != 0 && a_raw >= 0.54f32 && a_raw > a {
                a = a_raw;
            }
        }

        alpha[i] = a;
    }

    (alpha, uu_ok)
}
