//! Local-neighbor sub-pixel AA unmixing (exact Rust equivalent of `segment.py:unmix_edges`).

use crate::edt::edt_2d_f64;

#[inline]
fn pair_eval(
    i0: f32,
    i1: f32,
    i2: f32,
    u_idx: usize,
    w_idx: usize,
    pal_bgr: &[f32],
    pal_y: &[f32],
) -> (usize, f32) {
    let pu0 = pal_bgr[u_idx * 3];
    let pu1 = pal_bgr[u_idx * 3 + 1];
    let pu2 = pal_bgr[u_idx * 3 + 2];
    let pw0 = pal_bgr[w_idx * 3];
    let pw1 = pal_bgr[w_idx * 3 + 1];
    let pw2 = pal_bgr[w_idx * 3 + 2];

    let v0 = pu0 - pw0;
    let v1 = pu1 - pw1;
    let v2 = pu2 - pw2;
    let vv = v0 * v0 + v1 * v1 + v2 * v2 + 1e-6;
    let al = (((i0 - pw0) * v0 + (i1 - pw1) * v1 + (i2 - pw2) * v2) / vv).clamp(0.0, 1.0);
    let pr0 = i0 - (pw0 + al * v0);
    let pr1 = i1 - (pw1 + al * v1);
    let pr2 = i2 - (pw2 + al * v2);
    let res2 = pr0 * pr0 + pr1 * pr1 + pr2 * pr2;

    let yu = pal_y[u_idx];
    let yw = pal_y[w_idx];
    let u_is_dark = yu < 58.0 && (yw - yu) > 55.0;
    let w_is_dark = yw < 58.0 && (yu - yw) > 55.0;
    let thr = if u_is_dark {
        0.52
    } else if w_is_dark {
        0.48
    } else {
        0.50
    };
    let pick = if al >= thr { u_idx } else { w_idx };
    (pick, res2)
}

pub fn unmix_edges(
    den_bgr: &[u8],
    mask: &[u8],
    seed_lbl: &[i32],
    pal_bgr: &[f32],
    h: usize,
    w: usize,
    max_pair_dist: f32,
) -> Vec<i32> {
    let n = h * w;
    let k = pal_bgr.len() / 3;
    let mut out = seed_lbl.to_vec();
    if k == 0 {
        out.fill(-1);
        return out;
    }
    if k == 1 {
        for i in 0..n {
            out[i] = if mask[i] != 0 { 0 } else { -1 };
        }
        return out;
    }

    let ambig_indices: Vec<usize> = (0..n)
        .filter(|&i| mask[i] != 0 && seed_lbl[i] < 0)
        .collect();
    let n_amb = ambig_indices.len();
    if n_amb == 0 {
        for i in 0..n {
            if mask[i] == 0 {
                out[i] = -1;
            }
        }
        return out;
    }

    // Track top-3 closest seed labels per ambiguous pixel using O(H*W + |ambig|) memory
    let mut d0 = vec![f32::INFINITY; n_amb];
    let mut d1 = vec![f32::INFINITY; n_amb];
    let mut d2 = vec![f32::INFINITY; n_amb];
    let mut l0 = vec![0usize; n_amb];
    let mut l1 = vec![0usize; n_amb];
    let mut l2 = vec![0usize; n_amb];
    let mut m_u8 = vec![1u8; n];

    for lbl in 0..k {
        let l_i32 = lbl as i32;
        let mut any_seed = false;
        for i in 0..n {
            if seed_lbl[i] == l_i32 {
                m_u8[i] = 0;
                any_seed = true;
            } else {
                m_u8[i] = 1;
            }
        }
        if !any_seed {
            let d = 1e9f32;
            for ai in 0..n_amb {
                if d < d0[ai] {
                    d2[ai] = d1[ai]; l2[ai] = l1[ai];
                    d1[ai] = d0[ai]; l1[ai] = l0[ai];
                    d0[ai] = d;      l0[ai] = lbl;
                } else if d < d1[ai] {
                    d2[ai] = d1[ai]; l2[ai] = l1[ai];
                    d1[ai] = d;      l1[ai] = lbl;
                } else if d < d2[ai] {
                    d2[ai] = d;      l2[ai] = lbl;
                }
            }
            continue;
        }
        let dists = edt_2d_f64(&m_u8, h, w);
        for (ai, &idx) in ambig_indices.iter().enumerate() {
            let d = dists[idx] as f32;
            if d < d0[ai] {
                d2[ai] = d1[ai]; l2[ai] = l1[ai];
                d1[ai] = d0[ai]; l1[ai] = l0[ai];
                d0[ai] = d;      l0[ai] = lbl;
            } else if d < d1[ai] {
                d2[ai] = d1[ai]; l2[ai] = l1[ai];
                d1[ai] = d;      l1[ai] = lbl;
            } else if d < d2[ai] {
                d2[ai] = d;      l2[ai] = lbl;
            }
        }
    }

    let pal_y: Vec<f32> = (0..k)
        .map(|l| 0.114 * pal_bgr[l * 3] + 0.587 * pal_bgr[l * 3 + 1] + 0.299 * pal_bgr[l * 3 + 2])
        .collect();

    for (ai, &idx) in ambig_indices.iter().enumerate() {
        let a = l0[ai];
        let b = l1[ai];
        if d1[ai] > max_pair_dist {
            out[idx] = a as i32;
            continue;
        }

        let i0 = den_bgr[idx * 3] as f32;
        let i1 = den_bgr[idx * 3 + 1] as f32;
        let i2 = den_bgr[idx * 3 + 2] as f32;

        let (pick_ab, res_ab) = pair_eval(i0, i1, i2, a, b, pal_bgr, &pal_y);
        let mut chosen = pick_ab;

        let c = l2[ai];
        if k >= 3 && d2[ai] <= max_pair_dist && d2[ai] <= d1[ai] + 5.0 {
            let (pick_ac, res_ac) = pair_eval(i0, i1, i2, a, c, pal_bgr, &pal_y);
            let (pick_bc, res_bc) = pair_eval(i0, i1, i2, b, c, pal_bgr, &pal_y);
            let mut best_res = res_ab;
            if res_ac < best_res {
                best_res = res_ac;
                chosen = pick_ac;
            }
            if res_bc < best_res {
                chosen = pick_bc;
            }
        }
        out[idx] = chosen as i32;
    }

    for i in 0..n {
        if mask[i] == 0 {
            out[i] = -1;
        }
    }
    out
}
