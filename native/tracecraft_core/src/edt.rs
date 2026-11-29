//! Exact linear-time O(H * W) 2D Euclidean Distance Transform
//! (Felzenszwalb & Huttenlocher), matching `scipy.ndimage.distance_transform_edt`.

const INF: f64 = 1e20;

#[inline]
fn edt_1d_parabola_dist(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: isize = -1;
    for (q, &fq) in f.iter().enumerate() {
        if fq >= INF * 0.5 {
            continue;
        }
        let qf = q as f64;
        if k < 0 {
            k = 0;
            v[0] = q;
            z[0] = -INF;
            z[1] = INF;
            continue;
        }
        loop {
            let ku = k as usize;
            let vk = v[ku];
            let vkf = vk as f64;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[ku] {
                if k == 0 {
                    // Replace the stack base parabola cleanly
                    v[0] = q;
                    z[0] = -INF;
                    z[1] = INF;
                    break;
                }
                k -= 1;
            } else {
                let next = ku + 1;
                v[next] = q;
                z[next] = s;
                z[next + 1] = INF;
                k = next as isize;
                break;
            }
        }
    }

    if k < 0 {
        for val in d.iter_mut() {
            *val = INF;
        }
        return;
    }

    let mut cur = 0usize;
    let max_k = k as usize;
    for (q, out) in d.iter_mut().enumerate() {
        let qf = q as f64;
        while cur < max_k && z[cur + 1] < qf {
            cur += 1;
        }
        let vx = v[cur];
        let dx = qf - (vx as f64);
        *out = dx * dx + f[vx];
    }
}

#[inline]
fn edt_1d_parabola_idx(
    f: &[f64],
    in_row: &[i32],
    d: &mut [f64],
    out_row: &mut [i32],
    out_col: &mut [i32],
    v: &mut [usize],
    z: &mut [f64],
) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: isize = -1;
    for (q, &fq) in f.iter().enumerate() {
        if fq >= INF * 0.5 {
            continue;
        }
        let qf = q as f64;
        if k < 0 {
            k = 0;
            v[0] = q;
            z[0] = -INF;
            z[1] = INF;
            continue;
        }
        loop {
            let ku = k as usize;
            let vk = v[ku];
            let vkf = vk as f64;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[ku] {
                if k == 0 {
                    v[0] = q;
                    z[0] = -INF;
                    z[1] = INF;
                    break;
                }
                k -= 1;
            } else {
                let next = ku + 1;
                v[next] = q;
                z[next] = s;
                z[next + 1] = INF;
                k = next as isize;
                break;
            }
        }
    }

    if k < 0 {
        for q in 0..n {
            d[q] = INF;
            out_row[q] = 0;
            out_col[q] = 0;
        }
        return;
    }

    let mut cur = 0usize;
    let max_k = k as usize;
    for q in 0..n {
        let qf = q as f64;
        while cur < max_k && z[cur + 1] < qf {
            cur += 1;
        }
        let vx = v[cur];
        let dx = qf - (vx as f64);
        d[q] = dx * dx + f[vx];
        out_row[q] = in_row[vx];
        out_col[q] = vx as i32;
    }
}

/// Exact 2D Euclidean distance transform (`mask != 0` -> distance to nearest `mask == 0`).
pub fn edt_2d_f64(mask: &[u8], h: usize, w: usize) -> Vec<f64> {
    let n = h * w;
    let mut g = vec![INF; n];
    if h == 0 || w == 0 {
        return g;
    }

    // Pass 1: row-major cache-friendly 1D distance transform along columns
    let mut last_zero = vec![-1i32; w];
    for y in 0..h {
        let row_off = y * w;
        let yi = y as i32;
        for x in 0..w {
            let idx = row_off + x;
            if mask[idx] == 0 {
                last_zero[x] = yi;
                g[idx] = 0.0;
            } else if last_zero[x] >= 0 {
                let dy = (yi - last_zero[x]) as f64;
                g[idx] = dy * dy;
            }
        }
    }
    let mut next_zero = vec![-1i32; w];
    for y in (0..h).rev() {
        let row_off = y * w;
        let yi = y as i32;
        for x in 0..w {
            let idx = row_off + x;
            if mask[idx] == 0 {
                next_zero[x] = yi;
            } else if next_zero[x] >= 0 {
                let dy = (next_zero[x] - yi) as f64;
                let d2 = dy * dy;
                if d2 < g[idx] {
                    g[idx] = d2;
                }
            }
        }
    }

    // Pass 2: 1D parabola envelope along rows
    let mut out = vec![0.0f64; n];
    let mut v = vec![0usize; w];
    let mut z = vec![0.0f64; w + 1];
    for y in 0..h {
        let row_in = &g[y * w..(y + 1) * w];
        let row_out = &mut out[y * w..(y + 1) * w];
        edt_1d_parabola_dist(row_in, row_out, &mut v, &mut z);
        for val in row_out.iter_mut() {
            *val = val.sqrt();
        }
    }
    out
}

/// Exact 2D EDT returning `(distances, iy, ix)` nearest-zero coordinates.
pub fn edt_2d_with_indices_f64(mask: &[u8], h: usize, w: usize) -> (Vec<f64>, Vec<i32>, Vec<i32>) {
    let n = h * w;
    let mut g = vec![INF; n];
    let mut best_y = vec![0i32; n];
    let mut dist = vec![0.0f64; n];
    let mut iy = vec![0i32; n];
    let mut ix = vec![0i32; n];
    if h == 0 || w == 0 {
        return (dist, iy, ix);
    }

    // Pass 1: row-major cache-friendly column scan storing squared dy and nearest-zero row index
    let mut last_zero = vec![-1i32; w];
    for y in 0..h {
        let row_off = y * w;
        let yi = y as i32;
        for x in 0..w {
            let idx = row_off + x;
            if mask[idx] == 0 {
                last_zero[x] = yi;
                g[idx] = 0.0;
                best_y[idx] = yi;
            } else if last_zero[x] >= 0 {
                let dy = (yi - last_zero[x]) as f64;
                g[idx] = dy * dy;
                best_y[idx] = last_zero[x];
            }
        }
    }
    let mut next_zero = vec![-1i32; w];
    for y in (0..h).rev() {
        let row_off = y * w;
        let yi = y as i32;
        for x in 0..w {
            let idx = row_off + x;
            if mask[idx] == 0 {
                next_zero[x] = yi;
            } else if next_zero[x] >= 0 {
                let dy = (next_zero[x] - yi) as f64;
                let d2 = dy * dy;
                if d2 < g[idx] {
                    g[idx] = d2;
                    best_y[idx] = next_zero[x];
                }
            }
        }
    }

    // Pass 2: row parabola envelope resolving exact nearest (row, col)
    let mut v = vec![0usize; w];
    let mut z = vec![0.0f64; w + 1];
    for y in 0..h {
        let s = y * w;
        let e = s + w;
        edt_1d_parabola_idx(
            &g[s..e],
            &best_y[s..e],
            &mut dist[s..e],
            &mut iy[s..e],
            &mut ix[s..e],
            &mut v,
            &mut z,
        );
        for d in dist[s..e].iter_mut() {
            *d = d.sqrt();
        }
    }
    (dist, iy, ix)
}
