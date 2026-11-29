//! Deterministic Lab k-means++ clustering and exact CIE94 distance matrix minimum.

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn rand_f64(state: &mut u64) -> f64 {
    let u = splitmix64(state) >> 11;
    (u as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn sq_dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

/// Deterministic multi-attempt k-means++ + Lloyd's algorithm on (N, 3) float32 Lab points.
/// Returns `(labels: Vec<i32> len N, centers_flat: Vec<f32> len k*3)`.
pub fn kmeans_lab(
    samp: &[f32],
    n: usize,
    k: usize,
    max_iter: usize,
    attempts: usize,
    eps: f32,
    seed: u64,
) -> (Vec<i32>, Vec<f32>) {
    if n == 0 || k == 0 {
        return (Vec::new(), Vec::new());
    }
    let k_eff = k.min(n);
    let mut pts: Vec<[f32; 3]> = Vec::with_capacity(n);
    for i in 0..n {
        pts.push([samp[i * 3], samp[i * 3 + 1], samp[i * 3 + 2]]);
    }

    let eps_c = eps.max(0.0);
    let eps2 = eps_c * eps_c;
    let mut rng = seed ^ 0x243f6a8885a308d3;
    let mut best_found = false;
    let mut best_sse = f64::INFINITY;
    let mut best_labels = vec![0i32; n];
    let mut best_centers = vec![[0.0f32; 3]; k_eff];

    let mut d2_min = vec![0.0f64; n];
    let mut cur_labels = vec![0i32; n];
    let mut sum_pts = vec![[0.0f64; 3]; k_eff];
    let mut cnts = vec![0usize; k_eff];
    let mut cx = vec![0.0f32; k_eff];
    let mut cy = vec![0.0f32; k_eff];
    let mut cz = vec![0.0f32; k_eff];

    for _att in 0..attempts.max(1) {
        // K-means++ initialization
        let mut centers = Vec::with_capacity(k_eff);
        let first_idx = (splitmix64(&mut rng) % (n as u64)) as usize;
        centers.push(pts[first_idx]);

        for i in 0..n {
            d2_min[i] = sq_dist3(pts[i], centers[0]) as f64;
        }

        for _c in 1..k_eff {
            let total: f64 = d2_min.iter().filter(|v| v.is_finite()).sum();
            let chosen = if total <= 1e-12 {
                (splitmix64(&mut rng) % (n as u64)) as usize
            } else {
                let target = rand_f64(&mut rng) * total;
                let mut acc = 0.0f64;
                let mut pick = n - 1;
                for (i, &w) in d2_min.iter().enumerate() {
                    if w.is_finite() {
                        acc += w;
                    }
                    if acc >= target {
                        pick = i;
                        break;
                    }
                }
                pick
            };
            let nc = pts[chosen];
            centers.push(nc);
            for i in 0..n {
                let d2 = sq_dist3(pts[i], nc) as f64;
                if d2 < d2_min[i] {
                    d2_min[i] = d2;
                }
            }
        }

        for c in 0..k_eff {
            cx[c] = centers[c][0];
            cy[c] = centers[c][1];
            cz[c] = centers[c][2];
        }

        // Unified SoA Lloyd loop with zero-change early exit & synchronized final assignment
        cur_labels.fill(-1);
        let mut last_sse = 0.0f64;
        let mut needs_final_assign = true;

        for _it in 0..max_iter.max(1) {
            for s in sum_pts.iter_mut() {
                *s = [0.0, 0.0, 0.0];
            }
            cnts.fill(0);
            let mut sse = 0.0f64;
            let mut changed = 0usize;
            let mut worst_idx = 0usize;
            let mut worst_d2 = -1.0f32;

            for i in 0..n {
                let p0 = pts[i][0];
                let p1 = pts[i][1];
                let p2 = pts[i][2];
                let mut best_c = 0usize;
                let d0 = p0 - cx[0];
                let d1 = p1 - cy[0];
                let d2 = p2 - cz[0];
                let mut best_d = d0 * d0 + d1 * d1 + d2 * d2;
                for c in 1..k_eff {
                    let e0 = p0 - cx[c];
                    let e1 = p1 - cy[c];
                    let e2 = p2 - cz[c];
                    let d = e0 * e0 + e1 * e1 + e2 * e2;
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                let bc_i32 = best_c as i32;
                if cur_labels[i] != bc_i32 {
                    cur_labels[i] = bc_i32;
                    changed += 1;
                }
                sse += best_d as f64;
                sum_pts[best_c][0] += p0 as f64;
                sum_pts[best_c][1] += p1 as f64;
                sum_pts[best_c][2] += p2 as f64;
                cnts[best_c] += 1;
                if best_d > worst_d2 {
                    worst_d2 = best_d;
                    worst_idx = i;
                }
            }
            last_sse = sse;
            if changed == 0 {
                needs_final_assign = false;
                break;
            }

            let mut max_shift2 = 0.0f32;
            let mut empty_off = 0usize;
            for c in 0..k_eff {
                let (nx, ny, nz) = if cnts[c] > 0 {
                    let inv = 1.0 / (cnts[c] as f64);
                    (
                        (sum_pts[c][0] * inv) as f32,
                        (sum_pts[c][1] * inv) as f32,
                        (sum_pts[c][2] * inv) as f32,
                    )
                } else {
                    let pick = (worst_idx + empty_off) % n;
                    empty_off += 1;
                    (pts[pick][0], pts[pick][1], pts[pick][2])
                };
                let dx = nx - cx[c];
                let dy = ny - cy[c];
                let dz = nz - cz[c];
                let sh2 = dx * dx + dy * dy + dz * dz;
                if sh2 > max_shift2 {
                    max_shift2 = sh2;
                }
                cx[c] = nx;
                cy[c] = ny;
                cz[c] = nz;
                centers[c] = [nx, ny, nz];
            }
            if max_shift2 <= eps2 {
                break;
            }
        }

        if needs_final_assign {
            last_sse = 0.0;
            for i in 0..n {
                let p0 = pts[i][0];
                let p1 = pts[i][1];
                let p2 = pts[i][2];
                let mut best_c = 0usize;
                let d0 = p0 - cx[0];
                let d1 = p1 - cy[0];
                let d2 = p2 - cz[0];
                let mut best_d = d0 * d0 + d1 * d1 + d2 * d2;
                for c in 1..k_eff {
                    let e0 = p0 - cx[c];
                    let e1 = p1 - cy[c];
                    let e2 = p2 - cz[c];
                    let d = e0 * e0 + e1 * e1 + e2 * e2;
                    if d < best_d {
                        best_d = d;
                        best_c = c;
                    }
                }
                cur_labels[i] = best_c as i32;
                last_sse += best_d as f64;
            }
        }

        if !best_found || last_sse < best_sse {
            best_found = true;
            best_sse = last_sse;
            best_labels.copy_from_slice(&cur_labels);
            best_centers.copy_from_slice(&centers);
        }
    }

    let mut centers_flat = Vec::with_capacity(k_eff * 3);
    for c in best_centers {
        centers_flat.push(c[0]);
        centers_flat.push(c[1]);
        centers_flat.push(c[2]);
    }
    (best_labels, centers_flat)
}

/// Exact CIE94 minimum distance from each point in `pts_lab` (N*3) to any center in `centers_lab` (K*3).
pub fn min_delta_e94(pts_lab: &[f32], n: usize, centers_lab: &[f32], k: usize) -> Vec<f32> {
    let mut out = vec![f32::INFINITY; n];
    if n == 0 || k == 0 {
        return out;
    }

    let mut cen_c = Vec::with_capacity(k);
    for j in 0..k {
        let a = centers_lab[j * 3 + 1];
        let b = centers_lab[j * 3 + 2];
        cen_c.push(a.hypot(b));
    }

    for i in 0..n {
        let l1 = pts_lab[i * 3];
        let a1 = pts_lab[i * 3 + 1];
        let b1 = pts_lab[i * 3 + 2];
        let c1 = a1.hypot(b1);

        let mut best = f32::INFINITY;
        for j in 0..k {
            let l2 = centers_lab[j * 3];
            let a2 = centers_lab[j * 3 + 1];
            let b2 = centers_lab[j * 3 + 2];
            let c2 = cen_c[j];

            let dl = l1 - l2;
            let da = a1 - a2;
            let db = b1 - b2;
            let dc = c1 - c2;
            let dh2 = (da * da + db * db - dc * dc).max(0.0);
            let cm = (c1 * c2).sqrt();
            let sc = 1.0 + 0.045 * cm;
            let sh = 1.0 + 0.015 * cm;
            let de2 = dl * dl + (dc / sc) * (dc / sc) + dh2 / (sh * sh);
            let de = de2.sqrt();
            if de < best {
                best = de;
            }
        }
        out[i] = best;
    }

    out
}
