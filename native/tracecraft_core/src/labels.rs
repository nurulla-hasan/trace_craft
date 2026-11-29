//! Fast connected-component label & seed speck cleanup (zero-overhead Flood-Fill + EDT).

use crate::edt::edt_2d_with_indices_f64;

/// Absorb tiny connected components (`< min_area` px) without tearing thin foreground filaments.
/// Exact equivalent of `planar.py:clean_labels`.
pub fn clean_labels(l_map: &[i32], h: usize, w: usize, min_area: usize) -> Vec<i32> {
    let n = h * w;
    let mut out = l_map.to_vec();
    if n == 0 || min_area <= 1 {
        return out;
    }

    if !out.iter().any(|&v| v >= 0) {
        return out;
    }

    // Step A: 8-connected foreground island removal (`size < min_area` -> -1)
    let mut visited = vec![0u8; n];
    let mut comp: Vec<usize> = Vec::with_capacity(256);
    let mut stack: Vec<usize> = Vec::with_capacity(256);

    for start in 0..n {
        if visited[start] != 0 || out[start] < 0 {
            continue;
        }
        visited[start] = 1;
        comp.clear();
        stack.clear();
        stack.push(start);
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let y = idx / w;
            let x = idx % w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nb = row + nx;
                    if visited[nb] == 0 && out[nb] >= 0 {
                        visited[nb] = 1;
                        stack.push(nb);
                    }
                }
            }
        }
        if comp.len() < min_area {
            for &idx in &comp {
                out[idx] = -1;
            }
        }
    }

    // Step B: Single-pass 4-connected flood-fill over all pixels (separating same-label islands)
    visited.fill(0);
    let mut small_bg = vec![false; n];
    let mut small_fg = vec![false; n];
    let mut any_small_bg = false;
    let mut all_small_bg = true;
    let mut any_small_fg = false;

    for start in 0..n {
        if visited[start] != 0 {
            continue;
        }
        let target = out[start];
        visited[start] = 1;
        comp.clear();
        stack.clear();
        stack.push(start);
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let y = idx / w;
            let x = idx % w;
            if y > 0 {
                let nb = idx - w;
                if visited[nb] == 0 && out[nb] == target {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if y + 1 < h {
                let nb = idx + w;
                if visited[nb] == 0 && out[nb] == target {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if x > 0 {
                let nb = idx - 1;
                if visited[nb] == 0 && out[nb] == target {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
            if x + 1 < w {
                let nb = idx + 1;
                if visited[nb] == 0 && out[nb] == target {
                    visited[nb] = 1;
                    stack.push(nb);
                }
            }
        }
        if comp.len() < min_area {
            if target < 0 {
                any_small_bg = true;
                for &idx in &comp {
                    small_bg[idx] = true;
                }
            } else {
                any_small_fg = true;
                all_small_bg = false;
                for &idx in &comp {
                    small_fg[idx] = true;
                }
            }
        } else {
            all_small_bg = false;
        }
    }

    // Check if any pixel is NOT small_bg accurately
    if any_small_bg && all_small_bg {
        all_small_bg = small_bg.iter().all(|&b| b);
    }

    // Step C: Fill small_bg holes from nearest valid foreground (or non-small_bg fallback)
    if any_small_bg && !all_small_bg {
        let mut edt_in = vec![1u8; n];
        let mut any_valid_bg = false;
        for i in 0..n {
            if out[i] >= 0 && !small_fg[i] {
                edt_in[i] = 0;
                any_valid_bg = true;
            }
        }
        if !any_valid_bg {
            for i in 0..n {
                if !small_bg[i] {
                    edt_in[i] = 0;
                }
            }
        }
        let (_, iy, ix) = edt_2d_with_indices_f64(&edt_in, h, w);
        let snap = out.clone();
        for i in 0..n {
            if small_bg[i] {
                let src = (iy[i] as usize) * w + (ix[i] as usize);
                out[i] = snap[src];
            }
        }
    }

    // Step D: Fill small_fg specks strictly from valid_fg neighbors
    if any_small_fg {
        let mut edt_in = vec![1u8; n];
        let mut any_valid_fg = false;
        for i in 0..n {
            if out[i] >= 0 && !small_fg[i] {
                edt_in[i] = 0;
                any_valid_fg = true;
            }
        }
        if any_valid_fg {
            let (_, iy, ix) = edt_2d_with_indices_f64(&edt_in, h, w);
            let snap = out.clone();
            for i in 0..n {
                if small_fg[i] {
                    let src = (iy[i] as usize) * w + (ix[i] as usize);
                    out[i] = snap[src];
                }
            }
        }
    }

    out
}

/// Remove tiny isolated 8-connected seed specks (`< min_area` px), restoring any label that vanished completely.
/// Exact equivalent of `segment.py:unmix_edges` seed cleanup.
pub fn clean_seed_specks(seed_lbl: &[i32], h: usize, w: usize, k: usize, min_area: usize) -> Vec<i32> {
    let n = h * w;
    let mut out = seed_lbl.to_vec();
    if n == 0 || k == 0 || min_area <= 1 {
        return out;
    }

    let k_i32 = i32::try_from(k).unwrap_or(i32::MAX);
    let use_vec = k <= n.saturating_mul(4).max(4096);
    let mut existed = if use_vec { vec![false; k] } else { Vec::new() };
    let mut remaining = if use_vec { vec![0usize; k] } else { Vec::new() };
    let mut counts_map: std::collections::HashMap<i32, usize> = if use_vec {
        std::collections::HashMap::new()
    } else {
        std::collections::HashMap::with_capacity(n.min(256))
    };

    for &v in seed_lbl {
        if v >= 0 && v < k_i32 {
            if use_vec {
                existed[v as usize] = true;
                remaining[v as usize] += 1;
            } else {
                *counts_map.entry(v).or_insert(0) += 1;
            }
        }
    }

    let mut visited = vec![0u8; n];
    let mut comp: Vec<usize> = Vec::with_capacity(128);
    let mut stack: Vec<usize> = Vec::with_capacity(128);

    for start in 0..n {
        if visited[start] != 0 {
            continue;
        }
        let target = seed_lbl[start];
        if target < 0 || target >= k_i32 {
            continue;
        }
        visited[start] = 1;
        comp.clear();
        stack.clear();
        stack.push(start);
        while let Some(idx) = stack.pop() {
            comp.push(idx);
            let y = idx / w;
            let x = idx % w;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nb = row + nx;
                    if visited[nb] == 0 && seed_lbl[nb] == target {
                        visited[nb] = 1;
                        stack.push(nb);
                    }
                }
            }
        }
        if comp.len() < min_area {
            for &idx in &comp {
                out[idx] = -1;
            }
            if use_vec {
                remaining[target as usize] = remaining[target as usize].saturating_sub(comp.len());
            } else if let Some(cnt) = counts_map.get_mut(&target) {
                *cnt = cnt.saturating_sub(comp.len());
            }
        }
    }

    if use_vec {
        let mut any_missing = false;
        for l in 0..k {
            if existed[l] && remaining[l] == 0 {
                any_missing = true;
                break;
            }
        }
        if any_missing {
            for i in 0..n {
                let v = seed_lbl[i];
                if v >= 0 && (v as usize) < k && existed[v as usize] && remaining[v as usize] == 0 {
                    out[i] = v;
                }
            }
        }
    } else if counts_map.values().any(|&c| c == 0) {
        for i in 0..n {
            let v = seed_lbl[i];
            if v >= 0 && counts_map.get(&v) == Some(&0) {
                out[i] = v;
            }
        }
    }

    out
}
