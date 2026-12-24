//! Robust fits, dense least squares and weighted sums.
//!
//! Every fit adds in a fixed order, because the decoder repeats it and needs the same bits.

use crate::maths::det_solve_small;
use crate::positions::to_i64;
use crate::support::{bad, blocks, Out};
use numpy::ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) enum Design<'a> {
    Constant,
    Slope(&'a [f64]),
    Rows(usize, &'a [f64]),
}

pub(crate) struct Block<'a> {
    pub(crate) group: &'a [i64],
    pub(crate) n_groups: usize,
    pub(crate) design: Design<'a>,
    pub(crate) ridge: &'a [f64],
}

impl Block<'_> {
    fn width(&self) -> usize {
        match self.design {
            Design::Rows(k, _) => k,
            _ => 1,
        }
    }
}

const FIT_CHUNK: usize = 512;

/// Adds (`SIGN` true) or subtracts one block's contribution on lo..hi.
#[inline(always)]
fn apply_block<const ADD: bool>(block: &Block, par: &[f64], lo: usize, err: &mut [f64]) {
    let hi = lo + err.len();
    let group = &block.group[lo..hi];
    #[inline(always)]
    fn put<const ADD: bool>(e: &mut f64, v: f64) {
        if ADD {
            *e += v
        } else {
            *e -= v
        }
    }
    match block.design {
        Design::Constant => {
            for (e, &g) in err.iter_mut().zip(group) {
                put::<ADD>(e, par[g as usize]);
            }
        }
        Design::Slope(x) => {
            for ((e, &g), &x) in err.iter_mut().zip(group).zip(&x[lo..hi]) {
                put::<ADD>(e, x * par[g as usize]);
            }
        }
        Design::Rows(5, x) => {
            for ((e, &g), row) in err.iter_mut().zip(group).zip(x[lo * 5..hi * 5].chunks_exact(5)) {
                let p = &par[g as usize * 5..][..5];
                let v = (((row[0] * p[0] + row[1] * p[1]) + row[2] * p[2]) + row[3] * p[3]) + row[4] * p[4];
                put::<ADD>(e, v);
            }
        }
        Design::Rows(k, x) => {
            for ((e, &g), row) in err.iter_mut().zip(group).zip(x[lo * k..hi * k].chunks_exact(k)) {
                let p = &par[g as usize * k..][..k];
                let mut v = row[0] * p[0];
                for c in 1..k {
                    v += row[c] * p[c];
                }
                put::<ADD>(e, v);
            }
        }
    }
}

/// Accumulates one block's normal equations. Row layout per group: the lower
/// triangle by rows, then the right-hand side.
#[inline(always)]
fn accumulate_rows<const K: usize>(sums: &mut [f64], group: &[i64], x: &[f64], w: &[f64], err: &[f64]) {
    let size = K * (K + 1) / 2 + K;
    for (((&g, row), &w), &e) in group.iter().zip(x.chunks_exact(K)).zip(w).zip(err) {
        let row: &[f64; K] = row.try_into().unwrap();
        let acc = &mut sums[g as usize * size..][..size];
        let mut at = 0;
        for col in 0..K {
            let cw = w * row[col];
            for b in 0..=col {
                acc[at + b] += cw * row[b];
            }
            at += col + 1;
            acc[size - K + col] += cw * e;
        }
    }
}

#[inline(always)]
fn robust_fit_inner(blocks: &[Block], y: &[f64], damp: &[f64], floors: &[f64]) -> Vec<Vec<f64>> {
    let n = y.len();
    let mut pars: Vec<Vec<f64>> = blocks.iter().map(|b| vec![0.0; b.n_groups * b.width()]).collect();
    let mut err = y.to_vec();
    let mut w = vec![0.0; n];
    for (it, &floor) in floors.iter().enumerate() {
        for j in 0..blocks.len() {
            let block = &blocks[j];
            let k = block.width();
            let size = if let Design::Rows(..) = block.design { k * (k + 1) / 2 + k } else { 2 };
            let mut sums = vec![0.0; block.n_groups * size];
            // The previous block's new contribution leaves `err` in the same
            // sweep that adds this block's old one back.
            let before = if j > 0 {
                Some(j - 1)
            } else if it > 0 {
                Some(blocks.len() - 1)
            } else {
                None
            };
            let mut lo = 0;
            while lo < n {
                let hi = (lo + FIT_CHUNK).min(n);
                let e = &mut err[lo..hi];
                if let Some(p) = before {
                    apply_block::<false>(&blocks[p], &pars[p], lo, e);
                }
                let w = &mut w[lo..hi];
                if j == 0 {
                    for ((w, &e), &d) in w.iter_mut().zip(e.iter()).zip(&damp[lo..hi]) {
                        let r = e / floor;
                        *w = 1.0 / (1.0 + r * r) * d;
                    }
                }
                apply_block::<true>(block, &pars[j], lo, e);
                let group = &block.group[lo..hi];
                match block.design {
                    Design::Constant => {
                        for ((&g, &w), &e) in group.iter().zip(w.iter()).zip(e.iter()) {
                            let acc = &mut sums[g as usize * 2..][..2];
                            acc[0] += w * e;
                            acc[1] += w;
                        }
                    }
                    Design::Slope(x) => {
                        for (((&g, &w), &e), &x) in group.iter().zip(w.iter()).zip(e.iter()).zip(&x[lo..hi]) {
                            let acc = &mut sums[g as usize * 2..][..2];
                            let wx = w * x;
                            acc[0] += wx * e;
                            acc[1] += wx * x;
                        }
                    }
                    Design::Rows(5, x) => accumulate_rows::<5>(&mut sums, group, &x[lo * 5..hi * 5], w, e),
                    Design::Rows(7, x) => accumulate_rows::<7>(&mut sums, group, &x[lo * 7..hi * 7], w, e),
                    Design::Rows(..) => unreachable!(),
                }
                lo = hi;
            }
            let par = &mut pars[j];
            if let Design::Rows(..) = block.design {
                let mut mat = vec![0.0; k * k];
                let mut rhs = vec![0.0; k];
                for g in 0..block.n_groups {
                    let acc = &sums[g * size..][..size];
                    let mut at = 0;
                    for col in 0..k {
                        for b in 0..=col {
                            let v = acc[at + b] + if b == col { block.ridge[col] } else { 0.0 };
                            mat[b * k + col] = v;
                            mat[col * k + b] = v;
                        }
                        at += col + 1;
                        rhs[col] = acc[size - k + col];
                    }
                    det_solve_small(&mut mat, &mut rhs, k, &mut par[g * k..][..k]);
                }
            } else {
                for (p, acc) in par.iter_mut().zip(sums.chunks_exact(2)) {
                    *p = acc[0] / (block.ridge[0] + acc[1]);
                }
            }
        }
    }
    pars
}

dispatch!(pub(crate) fn dispatch_robust_fit = robust_fit_inner(blocks: &[Block], y: &[f64], damp: &[f64], floors: &[f64]) -> Vec<Vec<f64>>);

#[inline(always)]
fn add_blocks_inner(blocks: &[Block], pars: &[&[f64]], pred: &mut [f64]) {
    let mut lo = 0;
    while lo < pred.len() {
        let hi = (lo + FIT_CHUNK).min(pred.len());
        for (block, par) in blocks.iter().zip(pars) {
            apply_block::<true>(block, par, lo, &mut pred[lo..hi]);
        }
        lo = hi;
    }
}

dispatch!(pub(crate) fn add_blocks = add_blocks_inner(blocks: &[Block], pars: &[&[f64]], pred: &mut [f64]));

type PyBlock<'py> =
    (PyReadonlyArray1<'py, i64>, usize, Option<PyReadonlyArrayDyn<'py, f64>>, PyReadonlyArray1<'py, f64>);

fn view_blocks<'a>(spec: &'a [PyBlock], n: usize) -> PyResult<Vec<Block<'a>>> {
    let mut blocks = Vec::with_capacity(spec.len());
    for (group, n_groups, design, ridge) in spec {
        let group = group.as_slice()?;
        let ridge = ridge.as_slice()?;
        let design = match design {
            None => Design::Constant,
            Some(x) => {
                let shape = x.shape().to_vec();
                if !x.is_c_contiguous() || shape[0] != n {
                    return Err(bad("group fit: design must be C-contiguous with one row per value"));
                }
                match shape.len() {
                    1 => Design::Slope(x.as_slice()?),
                    2 if shape[1] == 5 || shape[1] == 7 => Design::Rows(shape[1], x.as_slice()?),
                    _ => return Err(bad("group fit: unsupported design")),
                }
            }
        };
        let block = Block { group, n_groups: *n_groups, design, ridge };
        if group.len() != n || block.ridge.len() != block.width() {
            return Err(bad("group fit: lengths differ"));
        }
        if group.iter().any(|&g| g < 0 || g as usize >= *n_groups) {
            return Err(bad("group fit: group index out of range"));
        }
        blocks.push(block);
    }
    Ok(blocks)
}

/// Alternating ridge fits of additive group terms with Cauchy weights.
///
/// `blocks` holds (group index, group count, design, ridge) with the design
/// `None`, a slope per value, or a matrix with 5 or 7 columns. Returns one
/// coefficient array per block.
#[pyfunction]
fn robust_fit<'py>(
    py: Python<'py>,
    blocks: Vec<PyBlock<'py>>,
    y: PyReadonlyArray1<'py, f64>,
    damp: PyReadonlyArray1<'py, f64>,
    floors: Vec<f64>,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let (y, damp) = (y.as_slice()?, damp.as_slice()?);
    if damp.len() != y.len() {
        return Err(bad("group fit: lengths differ"));
    }
    let views = view_blocks(&blocks, y.len())?;
    let pars = py.allow_threads(|| dispatch_robust_fit(&views, y, damp, &floors));
    pars.into_iter()
        .zip(&views)
        .map(|(p, b)| {
            Array2::from_shape_vec((b.n_groups, b.width()), p)
                .map(|a| a.into_pyarray(py))
                .map_err(|e| bad(&e.to_string()))
        })
        .collect()
}

/// `start` plus the contribution of every block, added in order.
#[pyfunction]
fn group_predict<'py>(
    py: Python<'py>,
    blocks: Vec<PyBlock<'py>>,
    pars: Vec<PyReadonlyArray2<'py, f64>>,
    n: usize,
    start: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let views = view_blocks(&blocks, n)?;
    let pars = pars.iter().map(|p| Ok(p.as_slice()?)).collect::<PyResult<Vec<&[f64]>>>()?;
    if pars.len() != views.len() || pars.iter().zip(&views).any(|(p, b)| p.len() != b.n_groups * b.width()) {
        return Err(bad("group predict: coefficient shapes differ"));
    }
    let pred = py.allow_threads(|| {
        let mut pred = vec![start; n];
        add_blocks(&views, &pars, &mut pred);
        pred
    });
    Ok(Array1::from_vec(pred).into_pyarray(py))
}

/// Three rounds of a robust fit: a plane per group with weights from
/// the variance `s2` and the last residual. Returns intercepts and slopes.
#[inline(always)]
fn plane_inner(y: &[i64], x: &[f64], tm: &[f64], s2: &[f64], group: &[i64], m: usize) -> [Vec<f64>; 3] {
    let n = y.len();
    let mut wt: Vec<f64> = s2.iter().map(|&v| 1.0 / v).collect();
    let mut out = [vec![0.0; m], vec![0.0; m], vec![0.0; m]];
    for _ in 0..3 {
        let mut first = vec![[0.0_f64; 4]; m];
        for i in 0..n {
            let a = &mut first[group[i] as usize];
            let w = wt[i];
            a[0] += w;
            a[1] += x[i] * w;
            a[2] += tm[i] * w;
            a[3] += y[i] as f64 * w;
        }
        let means: Vec<[f64; 3]> = first
            .iter()
            .map(|a| {
                let den = a[0] + 1e-10;
                [a[1] / den, a[2] / den, a[3] / den]
            })
            .collect();
        let mut second = vec![[0.0_f64; 5]; m];
        for i in 0..n {
            let g = group[i] as usize;
            let [xm, tmean, ym] = means[g];
            let (u, v, z, w) = (x[i] - xm, tm[i] - tmean, y[i] as f64 - ym, wt[i]);
            let a = &mut second[g];
            a[0] += (u * u) * w;
            a[1] += (u * v) * w;
            a[2] += (v * v) * w;
            a[3] += (u * z) * w;
            a[4] += (v * z) * w;
        }
        for g in 0..m {
            let [a, b, c, d, e] = second[g];
            let (a, c) = (a + 1e-5, c + 1e-2);
            let det = a * c - b * b;
            let beta = (d * c - b * e) / det;
            let gamma = (a * e - d * b) / det;
            let [xm, tmean, ym] = means[g];
            out[0][g] = (ym - beta * xm) - gamma * tmean;
            out[1][g] = beta;
            out[2][g] = gamma;
        }
        for i in 0..n {
            let g = group[i] as usize;
            let [xm, tmean, ym] = means[g];
            let pred = (ym + out[1][g] * (x[i] - xm)) + out[2][g] * (tm[i] - tmean);
            let r = (y[i] as f64 - pred) / 4e4;
            wt[i] = 1.0 / (s2[i] + r * r);
        }
    }
    out
}

dispatch!(pub(crate) fn dispatch_plane_fit = plane_inner(y: &[i64], x: &[f64], tm: &[f64], s2: &[f64], group: &[i64], m: usize) -> [Vec<f64>; 3]);

#[pyfunction]
fn plane_fit<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, i64>,
    x: PyReadonlyArray1<'py, f64>,
    tm: PyReadonlyArray1<'py, f64>,
    s2: PyReadonlyArray1<'py, f64>,
    group: PyReadonlyArray1<'py, i64>,
    n_groups: usize,
) -> PyResult<[Bound<'py, PyArray1<f64>>; 3]> {
    let (y, x, tm, s2, group) = (y.as_slice()?, x.as_slice()?, tm.as_slice()?, s2.as_slice()?, group.as_slice()?);
    if [x.len(), tm.len(), s2.len(), group.len()].iter().any(|&l| l != y.len())
        || group.iter().any(|&g| g < 0 || g as usize >= n_groups)
    {
        return Err(bad("plane fit: lengths differ or a group is out of range"));
    }
    let out = py.allow_threads(|| dispatch_plane_fit(y, x, tm, s2, group, n_groups));
    Ok(out.map(|v| Array1::from_vec(v).into_pyarray(py)))
}

#[inline(always)]
fn time_step_inner(
    state: &mut [f64],
    last: Option<(&[f64], &[i64], &[i64], f64)>,
    plane: [&[f64]; 3],
    group: &[i64],
    x: &[f64],
    tm: &[f64],
    var: &[f64],
    good: &[bool],
    z: f64,
    ridge: f64,
) -> (Vec<i64>, Vec<i64>, Vec<i8>) {
    let n = group.len();
    let (mut geom, mut center, mut key) = (vec![0; n], vec![0; n], vec![0; n]);
    for i in 0..n {
        let st: &mut [f64; 5] = (&mut state[i * 5..i * 5 + 5]).try_into().unwrap();
        if let Some((var, d, geom, z)) = last {
            let wt = 1.0 / var[i];
            let y = d[i].wrapping_sub(geom[i]) as f64;
            st[0] += wt;
            st[1] += wt * z;
            st[2] += wt * (z * z);
            st[3] += wt * y;
            st[4] += wt * y * z;
        }
        let [sw, sx, sxx, sy, sxy] = *st;
        let g = group[i] as usize;
        let plane = (plane[0][g] + plane[1][g] * x[i]) + plane[2][g] * tm[i];
        geom[i] = to_i64(plane.round_ties_even());
        let (xm, ym) = (sx / sw, sy / sw);
        let den = (sxx - sx * xm) + ridge;
        let gain = (sxy - sx * ym) / if den > 1e-8 || den.is_nan() { den } else { 1e-8 };
        let pred = to_i64((ym + (z - xm) * gain).round_ties_even());
        center[i] = geom[i].wrapping_add(pred);
        key[i] = if good[i] { (0.5 * libm::log2(var[i] + 1.0 / sw)).floor().clamp(-2.0, 5.0) as i8 } else { 6 };
    }
    (geom, center, key)
}

dispatch!(pub(crate) fn dispatch_time_step = time_step_inner(
    state: &mut [f64], last: Option<(&[f64], &[i64], &[i64], f64)>, plane: [&[f64]; 3], group: &[i64],
    x: &[f64], tm: &[f64], var: &[f64], good: &[bool], z: f64, ridge: f64) -> (Vec<i64>, Vec<i64>, Vec<i8>));

#[pyfunction]
#[pyo3(signature = (state, last, plane, group, x, tm, var, good, z, ridge))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn time_step<'py>(
    py: Python<'py>,
    mut state: PyReadwriteArray2<'py, f64>,
    last: Option<(PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, i64>, f64)>,
    plane: (PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>, PyReadonlyArray1<'py, f64>),
    group: PyReadonlyArray1<'py, i64>,
    x: PyReadonlyArray1<'py, f64>,
    tm: PyReadonlyArray1<'py, f64>,
    var: PyReadonlyArray1<'py, f64>,
    good: PyReadonlyArray1<'py, bool>,
    z: f64,
    ridge: f64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i8>>)> {
    let state = state.as_slice_mut()?;
    let (group, x, tm, var, good) =
        (group.as_slice()?, x.as_slice()?, tm.as_slice()?, var.as_slice()?, good.as_slice()?);
    let plane = [plane.0.as_slice()?, plane.1.as_slice()?, plane.2.as_slice()?];
    let last = match &last {
        Some((v, d, g, z)) => Some((v.as_slice()?, d.as_slice()?, g.as_slice()?, *z)),
        None => None,
    };
    let n = group.len();
    let groups = plane[0].len();
    if state.len() != n * 5
        || [x.len(), tm.len(), var.len(), good.len()].iter().any(|&l| l != n)
        || last.is_some_and(|(v, d, g, _)| v.len() != n || d.len() != n || g.len() != n)
        || plane.iter().any(|p| p.len() != groups)
        || group.iter().any(|&g| g < 0 || g as usize >= groups)
    {
        return Err(bad("time step: lengths differ or a group is out of range"));
    }
    let (geom, center, key) =
        py.allow_threads(|| dispatch_time_step(state, last, plane, group, x, tm, var, good, z, ridge));
    Ok((
        Array1::from_vec(geom).into_pyarray(py),
        Array1::from_vec(center).into_pyarray(py),
        Array1::from_vec(key).into_pyarray(py),
    ))
}

/// `arithmetic.least_squares`: ``_rs.fit_linear`` on rows of ``m`` columns, without weights.
pub(crate) fn least_squares(rows: &[f64], m: usize, y: &[f64], ridge: f64) -> Result<Vec<f64>, String> {
    if !(1..=512).contains(&m) || rows.len() != m * y.len() {
        return Err("fit_linear: invalid design, weights or ridge".into());
    }
    let mut gram = vec![0.0; m * m];
    let mut rhs = vec![0.0; m];
    let mut sol = vec![0.0; m];
    normal_equations(rows, m, y, None, &mut gram, &mut rhs);
    for j in 0..m {
        for k in 0..j {
            gram[j * m + k] = gram[k * m + j];
        }
        gram[j * m + j] += ridge;
    }
    det_solve_small(&mut gram, &mut rhs, m, &mut sol);
    if sol.iter().any(|v| !v.is_finite()) {
        return Err("fit_linear: non-finite fit".into());
    }
    Ok(sol)
}

/// Upper triangle of X'WX and X'Wy, summed in row order.
///
/// Columns that are mostly zero (indicator columns) are added only where they
/// are not: a zero product leaves a running sum that starts at +0.0 unchanged.
#[inline(always)]
pub fn normal_equations_inner(rows: &[f64], m: usize, y: &[f64], w: Option<&[f64]>, gram: &mut [f64], rhs: &mut [f64]) {
    let n = y.len();
    let mut nonzero = vec![0_usize; m];
    let mut finite = true;
    for row in rows.chunks_exact(m) {
        for (c, &v) in nonzero.iter_mut().zip(row) {
            *c += (v != 0.0) as usize;
            finite &= v.is_finite();
        }
    }
    finite &= y.iter().all(|v| v.is_finite()) && w.is_none_or(|w| w.iter().all(|v| v.is_finite()));
    let is_sparse = |c: usize| finite && nonzero[c] * 2 < n;
    let dense: Vec<usize> = (0..m).filter(|&c| !is_sparse(c)).collect();
    let sparse: Vec<usize> = (0..m).filter(|&c| is_sparse(c)).collect();
    let d = dense.len();

    let mut head = vec![0.0; d * d];
    let mut head_rhs = vec![0.0; d];
    let mut hits: Vec<(usize, f64)> = Vec::with_capacity(sparse.len());
    let mut packed = vec![0.0; 4 * d];
    let mut lo = 0;
    while lo < n {
        let hi = (lo + 4).min(n);
        // four rows of the dense columns, packed together
        for (q, i) in (lo..hi).enumerate() {
            let row = &rows[i * m..i * m + m];
            for (slot, &c) in packed[q * d..q * d + d].iter_mut().zip(&dense) {
                *slot = row[c];
            }
        }
        if hi - lo == 4 {
            let (b0, rest) = packed.split_at(d);
            let (b1, rest) = rest.split_at(d);
            let (b2, b3) = rest.split_at(d);
            for j in 0..d {
                let v0 = weighted(b0[j], w, lo);
                let v1 = weighted(b1[j], w, lo + 1);
                let v2 = weighted(b2[j], w, lo + 2);
                let v3 = weighted(b3[j], w, lo + 3);
                head_rhs[j] = (((head_rhs[j] + v0 * y[lo]) + v1 * y[lo + 1]) + v2 * y[lo + 2]) + v3 * y[lo + 3];
                let line = &mut head[j * d + j..j * d + d];
                for ((((g, &c0), &c1), &c2), &c3) in
                    line.iter_mut().zip(&b0[j..]).zip(&b1[j..]).zip(&b2[j..]).zip(&b3[j..])
                {
                    *g = (((*g + v0 * c0) + v1 * c1) + v2 * c2) + v3 * c3;
                }
            }
        } else {
            for (q, i) in (lo..hi).enumerate() {
                let b = &packed[q * d..q * d + d];
                for j in 0..d {
                    let v = weighted(b[j], w, i);
                    head_rhs[j] += v * y[i];
                    for k in j..d {
                        head[j * d + k] += v * b[k];
                    }
                }
            }
        }
        if !sparse.is_empty() {
            for i in lo..hi {
                let row = &rows[i * m..i * m + m];
                hits.clear();
                hits.extend(sparse.iter().map(|&c| (c, row[c])).filter(|&(_, v)| v != 0.0));
                for (q, &(c, x)) in hits.iter().enumerate() {
                    let v = weighted(x, w, i);
                    rhs[c] += v * y[i];
                    for &(k, xk) in &hits[q..] {
                        gram[c * m + k] += v * xk;
                    }
                    for &j in &dense {
                        if j < c {
                            gram[j * m + c] += weighted(row[j], w, i) * x;
                        } else {
                            gram[c * m + j] += v * row[j];
                        }
                    }
                }
            }
        }
        lo = hi;
    }
    for (a, &j) in dense.iter().enumerate() {
        rhs[j] = head_rhs[a];
        for (b, &k) in dense.iter().enumerate().skip(a) {
            gram[j * m + k] = head[a * d + b];
        }
    }
}

#[inline(always)]
fn weighted(x: f64, w: Option<&[f64]>, i: usize) -> f64 {
    x * w.map_or(1.0, |w| w[i])
}

dispatch!(pub(crate) fn normal_equations = normal_equations_inner(
    rows: &[f64], m: usize, y: &[f64], w: Option<&[f64]>, gram: &mut [f64], rhs: &mut [f64]));

#[inline(always)]
pub fn predict_rows_inner(rows: &[f64], beta: &[f64], out: &mut [f64]) {
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(beta.len())) {
        let mut v = 0.0;
        for (&x, &b) in row.iter().zip(beta) {
            v += x * b;
        }
        *o = v;
    }
}

dispatch!(fn predict_rows = predict_rows_inner(rows: &[f64], beta: &[f64], out: &mut [f64]));

/// Sum of the values of each group, added in row order from zero.
#[pyfunction]
fn group_sum<'py>(
    py: Python<'py>,
    group: PyReadonlyArray1<'py, i64>,
    values: PyReadonlyArray1<'py, f64>,
    count: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (group, values) = (group.as_slice()?, values.as_slice()?);
    if group.len() != values.len() || group.iter().any(|&g| g < 0) {
        return Err(bad("group_sum: one group from zero on per value expected"));
    }
    let size = group.iter().max().map_or(0, |&g| g as usize + 1).max(count);
    let mut out = vec![0.0f64; size];
    for (&g, &v) in group.iter().zip(values) {
        out[g as usize] += v;
    }
    Ok(Array1::from_vec(out).into_pyarray(py))
}

/// Sum of the values from each start to the next, in the order of `npy::reduceat_segment`.
#[pyfunction]
fn segment_sum<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, f64>,
    starts: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (values, starts) = (values.as_slice()?, starts.as_slice()?);
    let ends = starts.iter().skip(1).copied().chain([values.len() as i64]);
    let mut out = Vec::with_capacity(starts.len());
    for (&start, end) in starts.iter().zip(ends) {
        if start < 0 || start >= end || end > values.len() as i64 {
            return Err(bad("segment_sum: increasing starts expected"));
        }
        out.push(crate::npy::reduceat_segment(start as usize, end as usize, &|i| values[i]));
    }
    Ok(Array1::from_vec(out).into_pyarray(py))
}

/// Sum of the columns of `x` times `beta`, added from the first column on.
#[pyfunction]
fn predict_linear<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    beta: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (n, m) = (x.shape()[0], x.shape()[1]);
    let (rows, beta) = (x.as_slice()?, beta.as_slice()?);
    if !x.is_c_contiguous() || beta.len() != m || m == 0 {
        return Err(bad("predict: one coefficient per column expected"));
    }
    let out = py.allow_threads(|| {
        let mut out = vec![0.0; n];
        predict_rows(rows, beta, &mut out);
        out
    });
    Ok(Array1::from_vec(out).into_pyarray(py))
}

/// Solves the normal equations of every group. `ridge` maps a group's matrix
/// to the value added to its diagonal.
fn solve_groups<const K: usize>(sums: &[f64], ridge: impl Fn(&[f64]) -> f64, out: &mut [[f64; K]]) {
    let size = K * (K + 1) / 2 + K;
    for (acc, sol) in sums.chunks_exact(size).zip(out) {
        let extra = ridge(&acc[..size - K]);
        let mut mat = [0.0; 64];
        let mut rhs = [0.0; K];
        let mut at = 0;
        for col in 0..K {
            for b in 0..=col {
                let v = acc[at + b] + if b == col { extra } else { 0.0 };
                mat[b * K + col] = v;
                mat[col * K + b] = v;
            }
            at += col + 1;
            rhs[col] = acc[size - K + col];
        }
        det_solve_small(&mut mat[..K * K], &mut rhs, K, sol);
    }
}

struct Crossed<'a> {
    y: &'a [f64],
    x: &'a [f64], // (n, 7)
    scan: &'a [i64],
    n_scans: usize,
    u: &'a [f64], // (n, 3)
    star: &'a [i64],
    count: &'a [i64],
}

#[inline(always)]
fn crossed_inner(p: &Crossed, floors: &[f64], first: usize) -> (Vec<[f64; 7]>, Vec<[f64; 3]>) {
    let n = p.y.len();
    let mut a = vec![[0.0; 7]; p.n_scans];
    let mut b = vec![[0.0; 3]; p.count.len()];
    let mut base = vec![0.0; n];
    let mut weight = vec![1.0; n];
    let mut shift = vec![0.0; n];
    let dot3 = |u: &[f64], c: &[f64; 3]| (u[0] * c[0] + u[1] * c[1]) + u[2] * c[2];
    for (it, &floor) in floors.iter().enumerate() {
        let mut sums = vec![0.0; p.n_scans * 35];
        let mut target = [0.0; FIT_CHUNK];
        let mut lo = 0;
        while lo < n {
            let hi = (lo + FIT_CHUNK).min(n);
            if it > first {
                // finish the previous round
                let floor = floors[it - 1];
                for i in lo..hi {
                    shift[i] = dot3(&p.u[i * 3..i * 3 + 3], &b[p.star[i] as usize]);
                    let r = ((p.y[i] - base[i]) - shift[i]) / floor;
                    weight[i] = 1.0 / (1.0 + r * r);
                }
            }
            for i in lo..hi {
                target[i - lo] = p.y[i] - shift[i];
            }
            accumulate_rows::<7>(&mut sums, &p.scan[lo..hi], &p.x[lo * 7..hi * 7], &weight[lo..hi], &target[..hi - lo]);
            lo = hi;
        }
        solve_groups::<7>(&sums, |_| 1.0e-8, &mut a);
        let second = it >= first;
        let mut sums = vec![0.0; if second { p.count.len() * 9 } else { 0 }];
        let mut lo = 0;
        while lo < n {
            let hi = (lo + FIT_CHUNK).min(n);
            for i in lo..hi {
                let x = &p.x[i * 7..i * 7 + 7];
                let c = &a[p.scan[i] as usize];
                let mut v = x[0] * c[0];
                for k in 1..7 {
                    v += x[k] * c[k];
                }
                base[i] = v;
                let r = ((p.y[i] - v) - shift[i]) / floor;
                weight[i] = 1.0 / (1.0 + r * r);
                target[i - lo] = p.y[i] - v;
            }
            if second {
                accumulate_rows::<3>(
                    &mut sums,
                    &p.star[lo..hi],
                    &p.u[lo * 3..hi * 3],
                    &weight[lo..hi],
                    &target[..hi - lo],
                );
            }
            lo = hi;
        }
        if second {
            solve_groups::<3>(&sums, |_| 1.0e-8, &mut b);
            for (b, &count) in b.iter_mut().zip(p.count) {
                for v in b.iter_mut() {
                    *v = if count < 5 { 0.0 } else { v.clamp(-500.0, 500.0) };
                }
            }
        }
    }
    (a, b)
}

dispatch!(fn dispatch_crossed_fit = crossed_inner(p: &Crossed, floors: &[f64], first: usize) -> (Vec<[f64; 7]>, Vec<[f64; 3]>));

/// Alternates a robust fit of 7 terms per scan with one of 3 terms per star.
/// The star fit starts at round `first`; stars seen under 5 times stay zero.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn crossed_fit<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    scan: PyReadonlyArray1<'py, i64>,
    n_scans: usize,
    u: PyReadonlyArray2<'py, f64>,
    star: PyReadonlyArray1<'py, i64>,
    count: PyReadonlyArray1<'py, i64>,
    floors: Vec<f64>,
    first: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let p = Crossed {
        y: y.as_slice()?,
        x: x.as_slice()?,
        scan: scan.as_slice()?,
        n_scans,
        u: u.as_slice()?,
        star: star.as_slice()?,
        count: count.as_slice()?,
    };
    let n = p.y.len();
    if x.shape() != [n, 7]
        || u.shape() != [n, 3]
        || !x.is_c_contiguous()
        || !u.is_c_contiguous()
        || p.scan.len() != n
        || p.star.len() != n
        || p.scan.iter().any(|&g| g < 0 || g as usize >= n_scans)
        || p.star.iter().any(|&g| g < 0 || g as usize >= p.count.len())
    {
        return Err(bad("crossed fit: shapes differ or a group is out of range"));
    }
    let (a, b) = py.allow_threads(|| dispatch_crossed_fit(&p, &floors, first));
    let shaped = |e: numpy::ndarray::ShapeError| bad(&e.to_string());
    Ok((
        Array2::from_shape_vec((a.len(), 7), a.concat()).map_err(shaped)?.into_pyarray(py),
        Array2::from_shape_vec((b.len(), 3), b.concat()).map_err(shaped)?.into_pyarray(py),
    ))
}

/// `start + sum(f * w)`, adding the features in order. Without `start` the sum
/// begins at zero and non-finite entries count as zero, as after `nan_to_num`.
/// Features are f64, f32 or bool.
#[pyfunction]
#[pyo3(signature = (features, weights, start = None, threads = 0))]
pub fn weighted_sum<'py>(
    py: Python<'py>,
    features: Vec<Bound<'py, PyAny>>,
    weights: Vec<f64>,
    start: Option<PyReadonlyArray1<'py, f64>>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    enum Hold<'py> {
        D(PyReadonlyArray1<'py, f64>),
        S(PyReadonlyArray1<'py, f32>),
        B(PyReadonlyArray1<'py, bool>),
    }
    enum Col<'a> {
        D(&'a [f64]),
        S(&'a [f32]),
        B(&'a [bool]),
    }
    let held: Vec<Hold> = features
        .iter()
        .map(|f| {
            if let Ok(a) = f.extract() {
                return Ok(Hold::D(a));
            }
            if let Ok(a) = f.extract() {
                return Ok(Hold::B(a));
            }
            f.extract().map(Hold::S)
        })
        .collect::<PyResult<_>>()?;
    let cols: Vec<Col> = held
        .iter()
        .map(|h| {
            Ok(match h {
                Hold::D(a) => Col::D(a.as_slice()?),
                Hold::S(a) => Col::S(a.as_slice()?),
                Hold::B(a) => Col::B(a.as_slice()?),
            })
        })
        .collect::<PyResult<_>>()?;
    let size = |c: &Col| match c {
        Col::D(a) => a.len(),
        Col::S(a) => a.len(),
        Col::B(a) => a.len(),
    };
    let n = cols.first().map(size).unwrap_or(0);
    if cols.len() != weights.len() || cols.iter().any(|c| size(c) != n) {
        return Err(PyValueError::new_err("weighted_sum: feature and weight shapes differ"));
    }
    let raw = start.is_some();
    let mut out = match &start {
        Some(a) if a.len() == n => a.as_slice()?.to_vec(),
        Some(_) => return Err(PyValueError::new_err("weighted_sum: bad start length")),
        None => vec![0.0f64; n],
    };
    let o = Out(out.as_mut_ptr());
    py.allow_threads(|| {
        blocks(threads, n, 4096, |start, len| {
            // SAFETY: blocks are disjoint.
            let acc = unsafe { o.part(start, len) };
            let clean = |v: f64| if raw || v.abs() <= f64::MAX { v } else { 0.0 };
            for (c, &w) in cols.iter().zip(&weights) {
                match c {
                    Col::D(a) => acc.iter_mut().zip(&a[start..]).for_each(|(o, &v)| *o += clean(v) * w),
                    Col::S(a) => acc.iter_mut().zip(&a[start..]).for_each(|(o, &v)| *o += clean(v as f64) * w),
                    Col::B(a) => acc.iter_mut().zip(&a[start..]).for_each(|(o, &v)| *o += v as u8 as f64 * w),
                }
            }
        })
    });
    Ok(out.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(robust_fit, m)?)?;
    m.add_function(wrap_pyfunction!(group_predict, m)?)?;
    m.add_function(wrap_pyfunction!(plane_fit, m)?)?;
    m.add_function(wrap_pyfunction!(time_step, m)?)?;
    m.add_function(wrap_pyfunction!(predict_linear, m)?)?;
    m.add_function(wrap_pyfunction!(group_sum, m)?)?;
    m.add_function(wrap_pyfunction!(segment_sum, m)?)?;
    m.add_function(wrap_pyfunction!(crossed_fit, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_sum, m)?)?;
    Ok(())
}
