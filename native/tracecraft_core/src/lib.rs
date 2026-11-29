//! PyO3 bindings exposing TraceCraft's compiled Rust native core.

mod chains;
mod curve;
mod edt;
mod labels;
mod mask_ops;
mod palette;
mod ridges;
mod unmix;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[inline]
fn require_shape2(shape: &[usize], h: usize, w: usize, name: &str) -> PyResult<()> {
    if shape.len() != 2 || shape[0] != h || shape[1] != w {
        return Err(PyValueError::new_err(format!(
            "'{name}' expected shape ({h}, {w}), got {shape:?}"
        )));
    }
    Ok(())
}

#[inline]
fn require_shape3(shape: &[usize], h: usize, w: usize, c: usize, name: &str) -> PyResult<()> {
    if shape.len() != 3 || shape[0] != h || shape[1] != w || shape[2] != c {
        return Err(PyValueError::new_err(format!(
            "'{name}' expected shape ({h}, {w}, {c}), got {shape:?}"
        )));
    }
    Ok(())
}

#[inline]
fn require_cols(shape: &[usize], cols: usize, name: &str) -> PyResult<()> {
    if shape.len() != 2 || shape[1] != cols {
        return Err(PyValueError::new_err(format!(
            "'{name}' expected shape (N, {cols}), got {shape:?}"
        )));
    }
    Ok(())
}

#[inline]
fn require_len_ge(actual: usize, min_len: usize, name: &str) -> PyResult<()> {
    if actual < min_len {
        return Err(PyValueError::new_err(format!(
            "'{name}' expected length >= {min_len}, got {actual}"
        )));
    }
    Ok(())
}

#[inline]
fn require_finite_pos(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "'{name}' must be finite and > 0, got {val}"
        )));
    }
    Ok(())
}

#[inline]
fn validate_indices_hw(iy: &[i32], ix: &[i32], h: usize, w: usize) -> PyResult<()> {
    if iy.len() != ix.len() {
        return Err(PyValueError::new_err(
            "'iy' and 'ix' must have the same number of elements",
        ));
    }
    if iy.is_empty() {
        return Ok(());
    }
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err(
            "Index arrays cannot be non-empty when image height or width is 0",
        ));
    }
    let hi_y = h as i32;
    let hi_x = w as i32;
    for (&y, &x) in iy.iter().zip(ix.iter()) {
        if y < 0 || y >= hi_y || x < 0 || x >= hi_x {
            return Err(PyValueError::new_err(format!(
                "Index coordinate ({y}, {x}) out of bounds for shape ({h}, {w})"
            )));
        }
    }
    Ok(())
}

#[pyfunction]
fn edt_2d<'py>(py: Python<'py>, mask: PyReadonlyArray2<'py, u8>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = mask.shape();
    let (h, w) = (shape[0], shape[1]);
    let slice = mask.as_slice()?;
    let out = py.allow_threads(|| edt::edt_2d_f64(slice, h, w));
    let arr = PyArray1::from_vec(py, out);
    Ok(arr.reshape((h, w))?)
}

#[pyfunction]
fn edt_2d_with_indices<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, u8>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<i32>>)> {
    let shape = mask.shape();
    let (h, w) = (shape[0], shape[1]);
    let slice = mask.as_slice()?;
    let (dist, iy, ix) = py.allow_threads(|| edt::edt_2d_with_indices_f64(slice, h, w));
    Ok((
        PyArray1::from_vec(py, dist).reshape((h, w))?,
        PyArray1::from_vec(py, iy).reshape((h, w))?,
        PyArray1::from_vec(py, ix).reshape((h, w))?,
    ))
}

#[pyfunction]
fn detect_aa_and_ridges_rs<'py>(
    py: Python<'py>,
    den_bgr: PyReadonlyArray3<'py, u8>,
    mask: PyReadonlyArray2<'py, u8>,
    inner_mask: PyReadonlyArray2<'py, u8>,
    is_ai: bool,
    ridge_rgb: f32,
) -> PyResult<(Bound<'py, PyArray2<u8>>, Bound<'py, PyArray2<u8>>)> {
    let shape = mask.shape();
    let (h, w) = (shape[0], shape[1]);
    require_shape3(den_bgr.shape(), h, w, 3, "den_bgr")?;
    require_shape2(inner_mask.shape(), h, w, "inner_mask")?;
    if !ridge_rgb.is_finite() {
        return Err(PyValueError::new_err("'ridge_rgb' must be finite"));
    }
    let den_s = den_bgr.as_slice()?;
    let mask_s = mask.as_slice()?;
    let inner_s = inner_mask.as_slice()?;
    let (is_aa, crest) = py.allow_threads(|| {
        ridges::detect_aa_and_ridges(den_s, mask_s, inner_s, h, w, is_ai, ridge_rgb)
    });
    Ok((
        PyArray1::from_vec(py, is_aa).reshape((h, w))?,
        PyArray1::from_vec(py, crest).reshape((h, w))?,
    ))
}

#[pyfunction]
fn unmix_edges_rs<'py>(
    py: Python<'py>,
    den_bgr: PyReadonlyArray3<'py, u8>,
    mask: PyReadonlyArray2<'py, u8>,
    seed_lbl: PyReadonlyArray2<'py, i32>,
    pal_bgr: PyReadonlyArray2<'py, f32>,
    max_pair_dist: f32,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let shape = mask.shape();
    let (h, w) = (shape[0], shape[1]);
    require_shape3(den_bgr.shape(), h, w, 3, "den_bgr")?;
    require_shape2(seed_lbl.shape(), h, w, "seed_lbl")?;
    require_cols(pal_bgr.shape(), 3, "pal_bgr")?;
    let den_s = den_bgr.as_slice()?;
    let mask_s = mask.as_slice()?;
    let seed_s = seed_lbl.as_slice()?;
    let pal_s = pal_bgr.as_slice()?;
    let out = py.allow_threads(|| unmix::unmix_edges(den_s, mask_s, seed_s, pal_s, h, w, max_pair_dist));
    Ok(PyArray1::from_vec(py, out).reshape((h, w))?)
}

#[pyfunction]
fn extract_chains_rs<'py>(
    py: Python<'py>,
    l_map: PyReadonlyArray2<'py, i32>,
) -> PyResult<Bound<'py, PyList>> {
    let shape = l_map.shape();
    let (h, w) = (shape[0], shape[1]);
    let l_s = l_map.as_slice()?;
    let res = py.allow_threads(|| chains::extract_chains(l_s, h, w));
    let out_list = PyList::empty(py);
    for ch in res {
        let nv = ch.pts.len() / 2;
        let d = PyDict::new(py);
        d.set_item("v", ch.v)?;
        d.set_item("left", ch.left)?;
        d.set_item("right", ch.right)?;
        d.set_item("closed", ch.closed)?;
        d.set_item("pts", PyArray1::from_vec(py, ch.pts).reshape((nv, 2))?)?;
        out_list.append(d)?;
    }
    Ok(out_list)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn smooth_parallel_ribbon_rs<'py>(
    py: Python<'py>,
    pts_list: Vec<PyReadonlyArray2<'py, f64>>,
    lefts: Vec<i32>,
    rights: Vec<i32>,
    closed_flags: Vec<bool>,
    l_map: PyReadonlyArray2<'py, i32>,
    s: f64,
    max_shift: f64,
) -> PyResult<Bound<'py, PyList>> {
    let n_ch = pts_list.len();
    if lefts.len() != n_ch || rights.len() != n_ch || closed_flags.len() != n_ch {
        return Err(PyValueError::new_err(
            "'pts_list', 'lefts', 'rights', and 'closed_flags' must have identical lengths",
        ));
    }
    require_finite_pos(s, "s")?;
    if !max_shift.is_finite() || max_shift < 0.0 {
        return Err(PyValueError::new_err(
            "'max_shift' must be finite and >= 0",
        ));
    }
    let l_s = l_map.as_slice()?;
    let mut vecs: Vec<Vec<f64>> = Vec::with_capacity(n_ch);
    for (idx, arr) in pts_list.iter().enumerate() {
        require_cols(arr.shape(), 2, &format!("pts_list[{idx}]"))?;
        vecs.push(arr.as_slice()?.to_vec());
    }
    let updated = py.allow_threads(|| {
        chains::smooth_parallel_ribbon_chains(vecs, &lefts, &rights, &closed_flags, l_s, s, max_shift)
    });
    let out = PyList::empty(py);
    for v in updated {
        let nv = v.len() / 2;
        out.append(PyArray1::from_vec(py, v).reshape((nv, 2))?)?;
    }
    Ok(out)
}

#[pyfunction]
fn scan_straight_runs_rs<'py>(
    py: Python<'py>,
    pw_ext: PyReadonlyArray2<'py, f64>,
    lt: f64,
    min_len: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    require_cols(pw_ext.shape(), 2, "pw_ext")?;
    if !lt.is_finite() || !min_len.is_finite() {
        return Err(PyValueError::new_err("'lt' and 'min_len' must be finite"));
    }
    let m = pw_ext.shape()[0];
    let s_pw = pw_ext.as_slice()?;
    let (i0, i1, c, u) = py.allow_threads(|| curve::scan_straight_runs(s_pw, m, lt, min_len));
    let nr = i0.len();
    let mut c_flat = Vec::with_capacity(nr * 2);
    let mut u_flat = Vec::with_capacity(nr * 2);
    for r in 0..nr {
        c_flat.push(c[r][0]);
        c_flat.push(c[r][1]);
        u_flat.push(u[r][0]);
        u_flat.push(u[r][1]);
    }
    Ok((
        i0.into_pyarray(py),
        i1.into_pyarray(py),
        PyArray1::from_vec(py, c_flat).reshape((nr, 2))?,
        PyArray1::from_vec(py, u_flat).reshape((nr, 2))?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn fit_mdl_dp_rs<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
    nodes: PyReadonlyArray1<'py, i32>,
    err: f64,
    s: f64,
    allow_arcs: bool,
    line_tol: f64,
    arc_tol: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray3<f64>>,
)> {
    let m = q.shape()[0];
    if m == 0 {
        return Err(PyValueError::new_err("'q' must be non-empty"));
    }
    require_cols(q.shape(), 2, "q")?;
    require_shape2(t.shape(), m, 2, "t")?;
    require_finite_pos(s, "s")?;
    if !err.is_finite() || !line_tol.is_finite() || !arc_tol.is_finite() {
        return Err(PyValueError::new_err(
            "'err', 'line_tol', and 'arc_tol' must be finite",
        ));
    }
    let s_nodes = nodes.as_slice()?;
    let k = s_nodes.len();
    if k < 2 {
        return Err(PyValueError::new_err("'nodes' must contain at least 2 entries"));
    }
    let m_i32 = i32::try_from(m).unwrap_or(i32::MAX);
    let mut prev_nd = -1i32;
    for &nd in s_nodes {
        if nd < 0 || nd >= m_i32 || nd < prev_nd {
            return Err(PyValueError::new_err(format!(
                "'nodes' must be monotonic non-decreasing within [0, {m}), got {nd}"
            )));
        }
        prev_nd = nd;
    }
    let s_q = q.as_slice()?;
    let s_t = t.as_slice()?;
    let (dp, pa, pk, pc) = py.allow_threads(|| {
        curve::fit_mdl_dp(s_q, s_t, m, s_nodes, err, s, allow_arcs, line_tol, arc_tol)
    });
    Ok((
        dp.into_pyarray(py),
        pa.into_pyarray(py),
        pk.into_pyarray(py),
        PyArray1::from_vec(py, pc).reshape((k, 4, 2))?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn g2_residuals_rs<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    m: usize,
    node0: PyReadonlyArray1<'py, f64>,
    node_last: PyReadonlyArray1<'py, f64>,
    t_start: PyReadonlyArray1<'py, f64>,
    t_end: PyReadonlyArray1<'py, f64>,
    base_pts: PyReadonlyArray2<'py, f64>,
    base_th: PyReadonlyArray1<'py, f64>,
    base_n: PyReadonlyArray2<'py, f64>,
    flat_subs: PyReadonlyArray2<'py, f64>,
    flat_us: PyReadonlyArray1<'py, f64>,
    sub_offsets: PyReadonlyArray1<'py, i32>,
    s: f64,
    w_g2: f64,
    w_fair: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if m == 0 {
        return Err(PyValueError::new_err("'m' must be >= 1"));
    }
    require_finite_pos(s, "s")?;
    let sx = x.as_slice()?;
    require_len_ge(sx.len(), 4 * m - 2, "x")?;
    let sn0 = node0.as_slice()?;
    let snl = node_last.as_slice()?;
    let sts = t_start.as_slice()?;
    let ste = t_end.as_slice()?;
    require_len_ge(sn0.len(), 2, "node0")?;
    require_len_ge(snl.len(), 2, "node_last")?;
    require_len_ge(sts.len(), 2, "t_start")?;
    require_len_ge(ste.len(), 2, "t_end")?;

    require_shape2(base_pts.shape(), m - 1, 2, "base_pts")?;
    require_shape2(base_n.shape(), m - 1, 2, "base_n")?;
    let sbt = base_th.as_slice()?;
    if sbt.len() != m - 1 {
        return Err(PyValueError::new_err(format!(
            "'base_th' expected length {}, got {}",
            m - 1,
            sbt.len()
        )));
    }

    let n_pts = flat_subs.shape()[0];
    require_cols(flat_subs.shape(), 2, "flat_subs")?;
    let sfu = flat_us.as_slice()?;
    if sfu.len() != n_pts {
        return Err(PyValueError::new_err(format!(
            "'flat_us' expected length {n_pts}, got {}",
            sfu.len()
        )));
    }
    let sso = sub_offsets.as_slice()?;
    if sso.len() != m + 1 {
        return Err(PyValueError::new_err(format!(
            "'sub_offsets' expected length {}, got {}",
            m + 1,
            sso.len()
        )));
    }
    let n_pts_i32 = i32::try_from(n_pts).unwrap_or(i32::MAX);
    let mut total_span = 0usize;
    for k in 0..m {
        let a = sso[k];
        let b = sso[k + 1];
        if a < 0 || b < a || b > n_pts_i32 {
            return Err(PyValueError::new_err(format!(
                "Invalid sub_offsets[{k}..{}]=({a}, {b}) for n_pts={n_pts}",
                k + 1
            )));
        }
        total_span = total_span.saturating_add((b - a) as usize);
    }
    if total_span > n_pts {
        return Err(PyValueError::new_err(
            "'sub_offsets' total span exceeds n_pts",
        ));
    }

    let sbp = base_pts.as_slice()?;
    let sbn = base_n.as_slice()?;
    let sfs = flat_subs.as_slice()?;
    let n0 = [sn0[0], sn0[1]];
    let nl = [snl[0], snl[1]];
    let ts = [sts[0], sts[1]];
    let te = [ste[0], ste[1]];
    let out = py.allow_threads(|| {
        curve::g2_residuals(sx, m, &n0, &nl, &ts, &te, sbp, sbt, sbn, sfs, sfu, sso, s, w_g2, w_fair)
    });
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn arc_turning_angles_rs<'py>(
    py: Python<'py>,
    ps: PyReadonlyArray2<'py, f64>,
    cum: PyReadonlyArray1<'py, f64>,
    seg_lens: PyReadonlyArray1<'py, f64>,
    per: f64,
    d_fine: f64,
    d_macro: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    require_cols(ps.shape(), 2, "ps")?;
    require_finite_pos(per, "per")?;
    if !d_fine.is_finite() || !d_macro.is_finite() {
        return Err(PyValueError::new_err("'d_fine' and 'd_macro' must be finite"));
    }
    let n = ps.shape()[0];
    let s_cum = cum.as_slice()?;
    let s_seg = seg_lens.as_slice()?;
    require_len_ge(s_cum.len(), n, "cum")?;
    require_len_ge(s_seg.len(), n, "seg_lens")?;
    if n == 0 {
        return Ok((Vec::<f64>::new().into_pyarray(py), Vec::<f64>::new().into_pyarray(py)));
    }
    let s_ps = ps.as_slice()?;
    let (af, am) = py.allow_threads(|| curve::arc_turning_angles(s_ps, n, s_cum, s_seg, per, d_fine, d_macro));
    Ok((af.into_pyarray(py), am.into_pyarray(py)))
}

#[pyfunction]
fn clean_labels_rs<'py>(
    py: Python<'py>,
    l_map: PyReadonlyArray2<'py, i32>,
    min_area: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let shape = l_map.shape();
    let (h, w) = (shape[0], shape[1]);
    let s_l = l_map.as_slice()?;
    let out = py.allow_threads(|| labels::clean_labels(s_l, h, w, min_area));
    Ok(PyArray1::from_vec(py, out).reshape((h, w))?)
}

#[pyfunction]
fn clean_seed_specks_rs<'py>(
    py: Python<'py>,
    seed_lbl: PyReadonlyArray2<'py, i32>,
    k: usize,
    min_area: usize,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let shape = seed_lbl.shape();
    let (h, w) = (shape[0], shape[1]);
    let s_l = seed_lbl.as_slice()?;
    let out = py.allow_threads(|| labels::clean_seed_specks(s_l, h, w, k, min_area));
    Ok(PyArray1::from_vec(py, out).reshape((h, w))?)
}

#[pyfunction]
fn kmeans_lab_rs<'py>(
    py: Python<'py>,
    samp: PyReadonlyArray2<'py, f32>,
    k: usize,
    max_iter: usize,
    attempts: usize,
    eps: f32,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray2<f32>>)> {
    require_cols(samp.shape(), 3, "samp")?;
    let n = samp.shape()[0];
    if n > 0 && k == 0 {
        return Err(PyValueError::new_err("'k' must be >= 1 when 'samp' is non-empty"));
    }
    let k_eff = k.min(n);
    let s_samp = samp.as_slice()?;
    let (lbl, cen) = py.allow_threads(|| palette::kmeans_lab(s_samp, n, k, max_iter, attempts, eps, seed));
    Ok((
        lbl.into_pyarray(py),
        PyArray1::from_vec(py, cen).reshape((k_eff, 3))?,
    ))
}

#[pyfunction]
fn min_delta_e94_rs<'py>(
    py: Python<'py>,
    pts_lab: PyReadonlyArray2<'py, f32>,
    centers_lab: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    require_cols(pts_lab.shape(), 3, "pts_lab")?;
    require_cols(centers_lab.shape(), 3, "centers_lab")?;
    let n = pts_lab.shape()[0];
    let k = centers_lab.shape()[0];
    let s_pts = pts_lab.as_slice()?;
    let s_cen = centers_lab.as_slice()?;
    let out = py.allow_threads(|| palette::min_delta_e94(s_pts, n, s_cen, k));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn taubin_rs<'py>(
    py: Python<'py>,
    q: PyReadonlyArray2<'py, f64>,
    iters: usize,
    closed: bool,
    lam: f64,
    mu: f64,
    max_dev: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    require_cols(q.shape(), 2, "q")?;
    let n = q.shape()[0];
    let s_q = q.as_slice()?;
    let out = py.allow_threads(|| curve::taubin(s_q, n, iters, closed, lam, mu, max_dev));
    Ok(PyArray1::from_vec(py, out).reshape((n, 2))?)
}

#[pyfunction]
fn bgr_luma_u8_rs<'py>(
    py: Python<'py>,
    bgr: PyReadonlyArray3<'py, u8>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = bgr.shape();
    let (h, w) = (shape[0], shape[1]);
    require_shape3(shape, h, w, 3, "bgr")?;
    let s_bgr = bgr.as_slice()?;
    let out = py.allow_threads(|| mask_ops::bgr_luma_u8(s_bgr, h * w));
    Ok(PyArray1::from_vec(py, out).reshape((h, w))?)
}

#[pyfunction]
fn raw_diff_and_luma_rs<'py>(
    py: Python<'py>,
    raw_cub: PyReadonlyArray3<'py, f32>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let shape = raw_cub.shape();
    let (h, w) = (shape[0], shape[1]);
    require_shape3(shape, h, w, 3, "raw_cub")?;
    let s_raw = raw_cub.as_slice()?;
    let (rd, yr) = py.allow_threads(|| mask_ops::raw_diff_and_luma_f32(s_raw, h * w));
    Ok((
        PyArray1::from_vec(py, rd).reshape((h, w))?,
        PyArray1::from_vec(py, yr).reshape((h, w))?,
    ))
}

#[pyfunction]
fn compute_pastel_alpha_rs<'py>(
    py: Python<'py>,
    den_bgr: PyReadonlyArray3<'py, u8>,
    raw_cub: PyReadonlyArray3<'py, f32>,
    iy: PyReadonlyArray2<'py, i32>,
    ix: PyReadonlyArray2<'py, i32>,
    min_uu: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let shape = iy.shape();
    let (h, w) = (shape[0], shape[1]);
    require_shape3(den_bgr.shape(), h, w, 3, "den_bgr")?;
    require_shape3(raw_cub.shape(), h, w, 3, "raw_cub")?;
    require_shape2(ix.shape(), h, w, "ix")?;
    let s_den = den_bgr.as_slice()?;
    let s_raw = raw_cub.as_slice()?;
    let s_iy = iy.as_slice()?;
    let s_ix = ix.as_slice()?;
    validate_indices_hw(s_iy, s_ix, h, w)?;
    let out = py.allow_threads(|| mask_ops::compute_pastel_alpha(s_den, s_raw, s_iy, s_ix, h, w, min_uu));
    Ok(PyArray1::from_vec(py, out).reshape((h, w))?)
}

#[pyfunction]
#[pyo3(signature = (den_bgr, raw_cub, core_fg, fg0, iy, ix, med))]
#[allow(clippy::too_many_arguments)]
fn compute_soft_alpha_rs<'py>(
    py: Python<'py>,
    den_bgr: PyReadonlyArray3<'py, u8>,
    raw_cub: Option<PyReadonlyArray3<'py, f32>>,
    core_fg: PyReadonlyArray2<'py, u8>,
    fg0: PyReadonlyArray2<'py, u8>,
    iy: PyReadonlyArray2<'py, i32>,
    ix: PyReadonlyArray2<'py, i32>,
    med: f32,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u8>>)> {
    let shape = fg0.shape();
    let (h, w) = (shape[0], shape[1]);
    require_shape3(den_bgr.shape(), h, w, 3, "den_bgr")?;
    if let Some(ref rc) = raw_cub {
        require_shape3(rc.shape(), h, w, 3, "raw_cub")?;
    }
    require_shape2(core_fg.shape(), h, w, "core_fg")?;
    require_shape2(iy.shape(), h, w, "iy")?;
    require_shape2(ix.shape(), h, w, "ix")?;
    let s_den = den_bgr.as_slice()?;
    let s_raw = raw_cub.as_ref().map(|a| a.as_slice()).transpose()?;
    let s_core = core_fg.as_slice()?;
    let s_fg0 = fg0.as_slice()?;
    let s_iy = iy.as_slice()?;
    let s_ix = ix.as_slice()?;
    validate_indices_hw(s_iy, s_ix, h, w)?;
    let (alpha, uu_ok) = py.allow_threads(|| {
        mask_ops::compute_soft_alpha(s_den, s_raw, s_core, s_fg0, s_iy, s_ix, h, w, med)
    });
    Ok((
        PyArray1::from_vec(py, alpha).reshape((h, w))?,
        PyArray1::from_vec(py, uu_ok).reshape((h, w))?,
    ))
}

#[pyfunction]
fn coalesce_smooth_segs_rs<'py>(
    py: Python<'py>,
    segs: PyReadonlyArray3<'py, f64>,
    s: f64,
    err: f64,
    line_tol: f64,
    arc_tol: f64,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let shape = segs.shape();
    if shape.len() != 3 || shape[1] != 4 || shape[2] != 2 {
        return Err(PyValueError::new_err(format!(
            "'segs' expected shape (N, 4, 2), got {shape:?}"
        )));
    }
    require_finite_pos(s, "s")?;
    let n_segs = shape[0];
    let s_segs = segs.as_slice()?;
    let out = py.allow_threads(|| curve::coalesce_smooth_segs(s_segs, n_segs, s, err, line_tol, arc_tol));
    let n_out = out.len() / 8;
    Ok(PyArray1::from_vec(py, out).reshape((n_out, 4, 2))?)
}

#[pymodule]
fn tracecraft_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(edt_2d, m)?)?;
    m.add_function(wrap_pyfunction!(edt_2d_with_indices, m)?)?;
    m.add_function(wrap_pyfunction!(detect_aa_and_ridges_rs, m)?)?;
    m.add_function(wrap_pyfunction!(unmix_edges_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_chains_rs, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_parallel_ribbon_rs, m)?)?;
    m.add_function(wrap_pyfunction!(scan_straight_runs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(fit_mdl_dp_rs, m)?)?;
    m.add_function(wrap_pyfunction!(g2_residuals_rs, m)?)?;
    m.add_function(wrap_pyfunction!(arc_turning_angles_rs, m)?)?;
    m.add_function(wrap_pyfunction!(clean_labels_rs, m)?)?;
    m.add_function(wrap_pyfunction!(clean_seed_specks_rs, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans_lab_rs, m)?)?;
    m.add_function(wrap_pyfunction!(min_delta_e94_rs, m)?)?;
    m.add_function(wrap_pyfunction!(taubin_rs, m)?)?;
    m.add_function(wrap_pyfunction!(bgr_luma_u8_rs, m)?)?;
    m.add_function(wrap_pyfunction!(raw_diff_and_luma_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_pastel_alpha_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_soft_alpha_rs, m)?)?;
    m.add_function(wrap_pyfunction!(coalesce_smooth_segs_rs, m)?)?;
    Ok(())
}
