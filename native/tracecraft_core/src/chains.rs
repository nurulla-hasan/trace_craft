//! Fast topological crack-chain extraction and O(N) spatial-hash ribbon uniformity smoother.

use std::collections::HashMap;

pub struct ChainData {
    pub v: Vec<i64>,
    pub left: i32,
    pub right: i32,
    pub closed: bool,
    pub pts: Vec<f64>, // flattened (N * 2): [x0, y0, x1, y1, ...]
}

pub fn extract_chains(l_map: &[i32], h: usize, w: usize) -> Vec<ChainData> {
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let hp = h + 2;
    let wp = w + 2;
    let v_stride = wp + 1;

    // Padded label map (-1 border)
    let mut p = vec![-1i32; hp * wp];
    for r in 0..h {
        let src = &l_map[r * w..(r + 1) * w];
        let dst = &mut p[(r + 1) * wp + 1..(r + 1) * wp + 1 + w];
        dst.copy_from_slice(src);
    }

    let max_verts = (hp + 1) * v_stride;
    // Pixel-grid corner has max degree 4
    let mut deg = vec![0u8; max_verts];
    let mut adj_e = vec![[0u32; 4]; max_verts];
    let mut adj_d = vec![[0u8; 4]; max_verts];

    let est_edges = ((h + w) * 8).min((h + 1) * (w + 1));
    let mut v1_vec: Vec<u32> = Vec::with_capacity(est_edges);
    let mut v2_vec: Vec<u32> = Vec::with_capacity(est_edges);
    let mut lf_vec: Vec<i32> = Vec::with_capacity(est_edges);
    let mut rt_vec: Vec<i32> = Vec::with_capacity(est_edges);

    // Vertical cracks: walking down keeps RIGHT pixel on left
    for r in 0..hp {
        let row = r * wp;
        for c in 0..(wp - 1) {
            let a = p[row + c];
            let b = p[row + c + 1];
            if a != b {
                let va = (r * v_stride + c + 1) as u32;
                let vb = ((r + 1) * v_stride + c + 1) as u32;
                let eid = v1_vec.len() as u32;
                v1_vec.push(va);
                v2_vec.push(vb);
                lf_vec.push(b);
                rt_vec.push(a);

                let d_a = deg[va as usize] as usize;
                adj_e[va as usize][d_a] = eid;
                adj_d[va as usize][d_a] = 0;
                deg[va as usize] += 1;

                let d_b = deg[vb as usize] as usize;
                adj_e[vb as usize][d_b] = eid;
                adj_d[vb as usize][d_b] = 1;
                deg[vb as usize] += 1;
            }
        }
    }

    // Horizontal cracks: walking right keeps TOP pixel on left
    for r in 0..(hp - 1) {
        let row_t = r * wp;
        let row_b = (r + 1) * wp;
        for c in 0..wp {
            let a2 = p[row_t + c];
            let b2 = p[row_b + c];
            if a2 != b2 {
                let va = ((r + 1) * v_stride + c) as u32;
                let vb = ((r + 1) * v_stride + c + 1) as u32;
                let eid = v1_vec.len() as u32;
                v1_vec.push(va);
                v2_vec.push(vb);
                lf_vec.push(a2);
                rt_vec.push(b2);

                let d_a = deg[va as usize] as usize;
                adj_e[va as usize][d_a] = eid;
                adj_d[va as usize][d_a] = 0;
                deg[va as usize] += 1;

                let d_b = deg[vb as usize] as usize;
                adj_e[vb as usize][d_b] = eid;
                adj_d[vb as usize][d_b] = 1;
                deg[vb as usize] += 1;
            }
        }
    }

    let n_edges = v1_vec.len();
    let mut used = vec![false; n_edges];
    let mut chains: Vec<ChainData> = Vec::new();
    let v_str_i = v_stride as i64;

    let walk = |mut e: usize,
                mut d: u8,
                start: u32,
                used: &mut [bool],
                v1_vec: &[u32],
                v2_vec: &[u32],
                lf_vec: &[i32],
                rt_vec: &[i32],
                deg: &[u8],
                adj_e: &[[u32; 4]],
                adj_d: &[[u8; 4]]| -> ChainData {
        let mut verts = Vec::with_capacity(32);
        verts.push(start as i64);
        let (left, right) = if d == 0 {
            (lf_vec[e], rt_vec[e])
        } else {
            (rt_vec[e], lf_vec[e])
        };
        let mut cur = if d == 0 { v2_vec[e] } else { v1_vec[e] };
        used[e] = true;
        verts.push(cur as i64);

        while deg[cur as usize] == 2 && cur != start {
            let cu = cur as usize;
            let e2 = adj_e[cu][0] as usize;
            let d2 = adj_d[cu][0];
            let e3 = adj_e[cu][1] as usize;
            let d3 = adj_d[cu][1];
            let (ne, nd) = if e2 == e { (e3, d3) } else { (e2, d2) };
            if used[ne] {
                break;
            }
            e = ne;
            d = nd;
            used[e] = true;
            cur = if d == 0 { v2_vec[e] } else { v1_vec[e] };
            verts.push(cur as i64);
        }

        let closed = verts.first() == verts.last();
        let mut pts = Vec::with_capacity(verts.len() * 2);
        for &vv in &verts {
            pts.push(((vv % v_str_i) - 1) as f64);
            pts.push(((vv / v_str_i) - 1) as f64);
        }
        ChainData { v: verts, left, right, closed, pts }
    };

    for v in 0..max_verts {
        let dv = deg[v] as usize;
        if dv >= 3 {
            for k in 0..dv {
                let e = adj_e[v][k] as usize;
                if !used[e] {
                    chains.push(walk(
                        e, adj_d[v][k], v as u32, &mut used,
                        &v1_vec, &v2_vec, &lf_vec, &rt_vec, &deg, &adj_e, &adj_d,
                    ));
                }
            }
        }
    }

    for e in 0..n_edges {
        if !used[e] {
            chains.push(walk(
                e, 0, v1_vec[e], &mut used,
                &v1_vec, &v2_vec, &lf_vec, &rt_vec, &deg, &adj_e, &adj_d,
            ));
        }
    }

    chains
}

#[inline]
fn tangents_and_n_left(q: &[f64], nv: usize, closed: bool) -> Vec<[f64; 2]> {
    let mut n_left = vec![[0.0f64; 2]; nv];
    for k in 0..nv {
        let (dx, dy) = if closed {
            let prev = if k == 0 { nv - 1 } else { k - 1 };
            let next = if k + 1 == nv { 0 } else { k + 1 };
            (q[next * 2] - q[prev * 2], q[next * 2 + 1] - q[prev * 2 + 1])
        } else if k == 0 {
            (q[2] - q[0], q[3] - q[1])
        } else if k + 1 == nv {
            (q[(nv - 1) * 2] - q[(nv - 2) * 2], q[(nv - 1) * 2 + 1] - q[(nv - 2) * 2 + 1])
        } else {
            (q[(k + 1) * 2] - q[(k - 1) * 2], q[(k + 1) * 2 + 1] - q[(k - 1) * 2 + 1])
        };
        let ln = dx.hypot(dy);
        let (tx, ty) = if ln > 1e-9 { (dx / ln, dy / ln) } else { (1.0, 0.0) };
        n_left[k] = [ty, -tx];
    }
    n_left
}

#[inline]
fn gaussian_1d_nearest(src: &[f64], sigma: f64) -> Vec<f64> {
    let n = src.len();
    if n == 0 || !sigma.is_finite() || sigma <= 0.0 {
        return src.to_vec();
    }
    let radius = ((4.0 * sigma + 0.5).floor() as isize).min((n as isize) * 4);
    if radius <= 0 {
        return src.to_vec();
    }
    let r = radius as usize;
    let mut kern = vec![0.0f64; 2 * r + 1];
    let s2 = 2.0 * sigma * sigma;
    let mut sum = 0.0;
    for k in 0..=2 * r {
        let d = (k as isize - radius) as f64;
        let w = (-d * d / s2).exp();
        kern[k] = w;
        sum += w;
    }
    for w in kern.iter_mut() {
        *w /= sum;
    }

    let mut out = vec![0.0f64; n];
    let hi = (n - 1) as isize;
    for i in 0..n {
        let mut acc = 0.0;
        for k in 0..=2 * r {
            let idx = (i as isize + (k as isize - radius)).clamp(0, hi) as usize;
            acc += src[idx] * kern[k];
        }
        out[i] = acc;
    }
    out
}

/// Fast O(N) spatial-grid ribbon thickness smoother matching `planar.py:smooth_parallel_ribbon_chains`.
pub fn smooth_parallel_ribbon_chains(
    pts_list: Vec<Vec<f64>>,
    lefts: &[i32],
    rights: &[i32],
    closed_flags: &[bool],
    l_map: &[i32],
    s: f64,
    max_shift: f64,
) -> Vec<Vec<f64>> {
    let mut out_pts = pts_list;
    let n_chains = out_pts.len();
    if n_chains == 0 || l_map.is_empty() {
        return out_pts;
    }

    let mut areas: HashMap<i32, i64> = HashMap::new();
    for &l in l_map {
        if l >= 0 {
            *areas.entry(l).or_insert(0) += 1;
        }
    }
    if areas.is_empty() {
        return out_pts;
    }

    let mut reg_chains: HashMap<i32, Vec<usize>> = HashMap::new();
    let mut reg_perim: HashMap<i32, f64> = HashMap::new();
    for ci in 0..n_chains {
        let p = &out_pts[ci];
        let np = p.len() / 2;
        if np < 3 {
            continue;
        }
        let mut plen = 0.0;
        for k in 1..np {
            plen += (p[k * 2] - p[(k - 1) * 2]).hypot(p[k * 2 + 1] - p[(k - 1) * 2 + 1]);
        }
        let lf = lefts[ci];
        let rt = rights[ci];
        if lf >= 0 {
            reg_chains.entry(lf).or_default().push(ci);
            *reg_perim.entry(lf).or_default() += plen;
        }
        if rt >= 0 && rt != lf {
            reg_chains.entry(rt).or_default().push(ci);
            *reg_perim.entry(rt).or_default() += plen;
        }
    }

    let mut reg_keys: Vec<i32> = reg_chains.keys().copied().collect();
    reg_keys.sort_unstable();

    let w_min = 0.9 * s;
    let w_max = 5.2 * s;
    let cell_sz = w_max.max(1.0);

    for r in reg_keys {
        let Some(&area) = areas.get(&r) else {
            continue;
        };
        let perim = reg_perim[&r];
        if !(120..=12000).contains(&area) {
            continue;
        }
        if (area as f64 / perim.max(1.0)) > 2.8 * s || (perim * perim / (area as f64).max(1.0)) < 34.0 {
            continue;
        }

        let c_idxs = &reg_chains[&r];
        let mut pts_all_x: Vec<f64> = Vec::new();
        let mut pts_all_y: Vec<f64> = Vec::new();
        let mut nrm_all: Vec<[f64; 2]> = Vec::new();
        let mut cid_all: Vec<usize> = Vec::new();
        let mut vid_all: Vec<i32> = Vec::new();
        let mut slices: Vec<(usize, bool, usize, usize)> = Vec::new();

        for &ci in c_idxs {
            let closed = closed_flags[ci];
            let p = &out_pts[ci];
            let np = p.len() / 2;
            let nv = if closed && np >= 1 { np - 1 } else { np };
            if nv < 6 {
                continue;
            }
            let q = &p[..nv * 2];
            let mut n_in = tangents_and_n_left(q, nv, closed);
            if lefts[ci] != r {
                for n_v in n_in.iter_mut() {
                    n_v[0] = -n_v[0];
                    n_v[1] = -n_v[1];
                }
            }
            let s0 = pts_all_x.len();
            for k in 0..nv {
                let px = q[k * 2];
                let py = q[k * 2 + 1];
                if !px.is_finite() || !py.is_finite() {
                    continue;
                }
                pts_all_x.push(px);
                pts_all_y.push(py);
                nrm_all.push(n_in[k]);
                cid_all.push(ci);
                vid_all.push(k as i32);
            }
            if pts_all_x.len() > s0 {
                slices.push((ci, closed, s0, pts_all_x.len()));
            }
        }

        let offset = pts_all_x.len();
        if !(16..=2000).contains(&offset) {
            continue;
        }

        // Uniform spatial hash grid O(N) lookup
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(offset);
        for i in 0..offset {
            let gx = (pts_all_x[i] / cell_sz).floor() as i32;
            let gy = (pts_all_y[i] / cell_sz).floor() as i32;
            grid.entry((gx, gy)).or_default().push(i);
        }

        let mut w_est = vec![0.0f64; offset];
        let mut has_match = vec![false; offset];

        for i in 0..offset {
            let xi = pts_all_x[i];
            let yi = pts_all_y[i];
            let ni = nrm_all[i];
            let ci_i = cid_all[i];
            let vi_i = vid_all[i];
            let gx = (xi / cell_sz).floor() as i32;
            let gy = (yi / cell_sz).floor() as i32;

            let mut best_d = f64::INFINITY;
            for oy in -1..=1 {
                let ny = gy.saturating_add(oy);
                for ox in -1..=1 {
                    let nx = gx.saturating_add(ox);
                    if let Some(bucket) = grid.get(&(nx, ny)) {
                        for &j in bucket {
                            if cid_all[j] == ci_i && (vid_all[j] - vi_i).abs() < 6 {
                                continue;
                            }
                            let d = (pts_all_x[j] - xi).hypot(pts_all_y[j] - yi);
                            if d >= w_min && d <= w_max && d < best_d {
                                let dot = nrm_all[j][0] * ni[0] + nrm_all[j][1] * ni[1];
                                if dot < -0.90 {
                                    best_d = d;
                                }
                            }
                        }
                    }
                }
            }
            if best_d.is_finite() {
                w_est[i] = best_d;
                has_match[i] = true;
            }
        }

        if !has_match.iter().any(|&b| b) {
            continue;
        }

        let lim = (max_shift * s).max(0.0);
        for (ci, closed, s0, s1) in slices {
            let nv = s1 - s0;
            let mut seg_lens = Vec::with_capacity(nv.saturating_sub(1));
            for k in 1..nv {
                let dx = pts_all_x[s0 + k] - pts_all_x[s0 + k - 1];
                let dy = pts_all_y[s0 + k] - pts_all_y[s0 + k - 1];
                seg_lens.push(dx.hypot(dy));
            }
            let step_est = if seg_lens.is_empty() {
                1.0
            } else {
                seg_lens.sort_by(|a, b| a.total_cmp(b));
                let mid = seg_lens.len() / 2;
                let med = if seg_lens.len() % 2 == 1 {
                    seg_lens[mid]
                } else {
                    0.5 * (seg_lens[mid - 1] + seg_lens[mid])
                };
                med.max(0.5)
            };
            let sigma_w = (3.0f64).max((5.5 * s) / step_est);

            let hm = &has_match[s0..s1];
            let wr = &w_est[s0..s1];
            let mut shift_in = vec![0.0f64; nv];

            let mut idx = 0usize;
            while idx < nv {
                if !hm[idx] {
                    idx += 1;
                    continue;
                }
                let mut end = idx + 1;
                while end < nv && hm[end] {
                    end += 1;
                }
                if end - idx >= 8 {
                    let w_sub = &wr[idx..end];
                    let w_smooth = gaussian_1d_nearest(w_sub, sigma_w);
                    for k in 1..(end - idx - 1) {
                        shift_in[idx + k] = (0.50 * (w_sub[k] - w_smooth[k])).clamp(-lim, lim);
                    }
                }
                idx = end;
            }

            if !closed {
                shift_in[0] = 0.0;
                shift_in[nv - 1] = 0.0;
            }

            if shift_in.iter().any(|&v| v != 0.0) {
                let p = &mut out_pts[ci];
                let end_k = if closed { nv } else { nv - 1 };
                let start_k = if closed { 0 } else { 1 };
                for k in start_k..end_k {
                    p[k * 2] += shift_in[k] * nrm_all[s0 + k][0];
                    p[k * 2 + 1] += shift_in[k] * nrm_all[s0 + k][1];
                }
                if closed && p.len() >= 2 {
                    let last = p.len() - 2;
                    p[last] = p[0];
                    p[last + 1] = p[1];
                }
            }
        }
    }

    out_pts
}
