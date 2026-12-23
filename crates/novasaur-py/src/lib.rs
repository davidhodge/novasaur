//! Python bindings of the kernels behind the Gaia codecs, and of `novasaur-core`.

#[macro_use]
mod lanes;
mod adaptive_coder;
mod angle_lanes;
mod angles;
mod blobs;
mod colours;
mod directions;
mod fits;
mod householder;
mod image_errors;
mod maths;
mod npy;
mod numbers;
mod pages;
mod pixel_clock;
mod positions;
mod residual_net;
mod row_group;
mod scan_frames;
mod sorting;
mod standard_centroid;
mod standard_colours;
mod standard_errors;
mod standard_injection;
mod standard_positions;
mod standard_times;
mod standard_windows;
mod spin;
mod support;
mod transits;

use numpy::ndarray::{Array1, Array2, ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

#[pyfunction]
#[pyo3(signature = (x, threads = 0))]
fn det_sincos<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>)> {
    let shape: Vec<usize> = x.shape().to_vec();
    let owned;
    let slice = match x.as_slice() {
        Ok(s) => s,
        Err(_) => {
            owned = x.as_array().iter().copied().collect::<Vec<f64>>();
            &owned
        }
    };
    let (s, c) = py.allow_threads(|| maths::det_sincos_slice(slice, threads));
    let sa = ArrayD::from_shape_vec(IxDyn(&shape), s).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ca = ArrayD::from_shape_vec(IxDyn(&shape), c).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((sa.into_pyarray(py), ca.into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (y, x, threads = 0))]
fn det_atan2<'py>(
    py: Python<'py>,
    y: PyReadonlyArrayDyn<'py, f64>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if y.shape() != x.shape() {
        return Err(PyValueError::new_err("det_atan2: y and x shapes must match"));
    }
    let shape: Vec<usize> = y.shape().to_vec();
    let oy;
    let ys = match y.as_slice() {
        Ok(s) => s,
        Err(_) => {
            oy = y.as_array().iter().copied().collect::<Vec<f64>>();
            &oy
        }
    };
    let ox;
    let xs = match x.as_slice() {
        Ok(s) => s,
        Err(_) => {
            ox = x.as_array().iter().copied().collect::<Vec<f64>>();
            &ox
        }
    };
    let out = py.allow_threads(|| maths::det_atan2_slice(ys, xs, threads));
    let arr = ArrayD::from_shape_vec(IxDyn(&shape), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Accumulate each coefficient in source order, even on hosts with FMA or
/// different BLAS libraries. Vectorization across features is independent.
#[pyfunction]
#[pyo3(signature = (x, y, ridge, weights=None))]
fn fit_linear<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    ridge: f64,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (n, m) = (x.shape()[0], x.shape()[1]);
    if !(1..=512).contains(&m)
        || n != y.shape()[0]
        || weights.as_ref().is_some_and(|w| w.shape()[0] != n)
        || !ridge.is_finite()
        || ridge <= 0.0
        || !x.is_c_contiguous()
    {
        return Err(PyValueError::new_err("fit_linear: invalid design, weights or ridge"));
    }
    let rows = x.as_slice()?;
    let targets = y.as_slice()?;
    let w = weights.as_ref().map(|v| v.as_slice()).transpose()?;
    let result = py.allow_threads(|| {
        let mut gram = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        let mut sol = vec![0.0; m];
        fits::normal_equations(rows, m, targets, w, &mut gram, &mut rhs);
        for j in 0..m {
            for k in 0..j {
                gram[j * m + k] = gram[k * m + j];
            }
            gram[j * m + j] += ridge;
        }
        maths::det_solve_small(&mut gram, &mut rhs, m, &mut sol);
        sol
    });
    if result.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("fit_linear: non-finite fit"));
    }
    Ok(Array1::from_vec(result).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (a, b, threads = 0))]
fn det_solve<'py>(
    py: Python<'py>,
    a: PyReadonlyArray3<'py, f64>,
    b: PyReadonlyArray2<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let ash = a.shape();
    let bsh = b.shape();
    if ash[0] != bsh[0] || ash[1] != ash[2] || ash[1] != bsh[1] {
        return Err(PyValueError::new_err("det_solve: incompatible shapes"));
    }
    let n_rows = ash[0];
    let m = ash[1];
    let oa;
    let aslice = match a.as_slice() {
        Ok(s) => s,
        Err(_) => {
            oa = a.as_array().iter().copied().collect::<Vec<f64>>();
            &oa
        }
    };
    let ob;
    let bslice = match b.as_slice() {
        Ok(s) => s,
        Err(_) => {
            ob = b.as_array().iter().copied().collect::<Vec<f64>>();
            &ob
        }
    };
    let out = py.allow_threads(|| maths::det_solve_batch(aslice, bslice, n_rows, m, threads));
    let arr = Array2::from_shape_vec((n_rows, m), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (a, ang_v, x_arr, y_arr, den, al_v, ac_v, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn unrotate_search<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    ang_v: PyReadonlyArray1<'py, f64>,
    x_arr: PyReadonlyArray1<'py, f64>,
    y_arr: PyReadonlyArray1<'py, f64>,
    den: PyReadonlyArray1<'py, f64>,
    al_v: PyReadonlyArray1<'py, f64>,
    ac_v: PyReadonlyArray1<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let as_ = a.as_slice()?;
    let angs = ang_v.as_slice()?;
    let xs = x_arr.as_slice()?;
    let ys = y_arr.as_slice()?;
    let dens = den.as_slice()?;
    let als = al_v.as_slice()?;
    let acs = ac_v.as_slice()?;
    let out = py.allow_threads(|| positions::unrotate_search(as_, angs, xs, ys, dens, als, acs, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (data, level = 3))]
fn zstd_compress<'py>(py: Python<'py>, data: &[u8], level: i32) -> PyResult<Bound<'py, PyBytes>> {
    let out = py.allow_threads(|| pages::zstd_compress(data, level)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn zstd_decompress<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let out = py.allow_threads(|| pages::zstd_decompress(data)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
fn zstd_decompress_exact<'py>(py: Python<'py>, data: &[u8], expected_len: usize) -> PyResult<Bound<'py, PyBytes>> {
    let out = py.allow_threads(|| pages::zstd_decompress_exact(data, expected_len)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (seg, threads = 0))]
fn unpack_frames<'py>(
    py: Python<'py>,
    seg: &[u8],
    threads: usize,
) -> PyResult<Vec<(usize, usize, Bound<'py, PyBytes>)>> {
    let res = py.allow_threads(|| pages::unpack_frames(seg, threads)).map_err(PyValueError::new_err)?;
    Ok(res.into_iter().map(|(off, n, bytes)| (off, n, PyBytes::new(py, &bytes))).collect())
}

#[pyfunction]
fn decode_rle_bitpacked<'py>(py: Python<'py>, payload: &[u8], count: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
    let out = py.allow_threads(|| pages::decode_rle_bitpacked(payload, count)).map_err(PyValueError::new_err)?;
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[inline]
fn with_typed_slice_uencode<R>(
    raw: &[u8],
    dtype_code: &str,
    method: &str,
    threads: usize,
    f: impl FnOnce(Result<Vec<u8>, String>) -> R,
) -> R {
    macro_rules! run_t {
        ($t:ty, $from_le:expr) => {{
            let sz = std::mem::size_of::<$t>();
            if raw.len() % sz != 0 {
                return f(Err(format!("raw byte length {} not divisible by {}", raw.len(), sz)));
            }
            if raw.is_empty() {
                let empty: &[$t] = &[];
                return f(numbers::encode_numbers_typed(empty, raw, sz, method, threads));
            }
            if cfg!(target_endian = "little") && (raw.as_ptr() as usize) % std::mem::align_of::<$t>() == 0 {
                let s = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const $t, raw.len() / sz) };
                f(numbers::encode_numbers_typed(s, raw, sz, method, threads))
            } else {
                let owned: Vec<$t> = raw.chunks_exact(sz).map($from_le).collect();
                f(numbers::encode_numbers_typed(&owned, raw, sz, method, threads))
            }
        }};
    }
    match dtype_code {
        "f4" => run_t!(f32, |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "f8" => run_t!(f64, |c: &[u8]| f64::from_le_bytes(c.try_into().unwrap())),
        "i2" => run_t!(i16, |c: &[u8]| i16::from_le_bytes([c[0], c[1]])),
        "u2" => run_t!(u16, |c: &[u8]| u16::from_le_bytes([c[0], c[1]])),
        "i4" => run_t!(i32, |c: &[u8]| i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "u4" => run_t!(u32, |c: &[u8]| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "i8" => run_t!(i64, |c: &[u8]| i64::from_le_bytes(c.try_into().unwrap())),
        "u8" => run_t!(u64, |c: &[u8]| u64::from_le_bytes(c.try_into().unwrap())),
        _ => f(Err(format!("Unsupported dtype_code {dtype_code}"))),
    }
}

#[inline]
fn with_typed_slice_pco<R>(
    raw: &[u8],
    dtype_code: &str,
    level: usize,
    page_size: Option<usize>,
    f: impl FnOnce(Result<Vec<u8>, String>) -> R,
) -> R {
    macro_rules! run_t {
        ($t:ty, $from_le:expr) => {{
            let sz = std::mem::size_of::<$t>();
            if raw.len() % sz != 0 {
                return f(Err(format!("raw byte length {} not divisible by {}", raw.len(), sz)));
            }
            if raw.is_empty() {
                let empty: &[$t] = &[];
                return f(numbers::pco_compress_typed(empty, level, page_size));
            }
            if cfg!(target_endian = "little") && (raw.as_ptr() as usize) % std::mem::align_of::<$t>() == 0 {
                let s = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const $t, raw.len() / sz) };
                f(numbers::pco_compress_typed(s, level, page_size))
            } else {
                let owned: Vec<$t> = raw.chunks_exact(sz).map($from_le).collect();
                f(numbers::pco_compress_typed(&owned, level, page_size))
            }
        }};
    }
    match dtype_code {
        "f4" => run_t!(f32, |c: &[u8]| f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "f8" => run_t!(f64, |c: &[u8]| f64::from_le_bytes(c.try_into().unwrap())),
        "i2" => run_t!(i16, |c: &[u8]| i16::from_le_bytes([c[0], c[1]])),
        "u2" => run_t!(u16, |c: &[u8]| u16::from_le_bytes([c[0], c[1]])),
        "i4" => run_t!(i32, |c: &[u8]| i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "u4" => run_t!(u32, |c: &[u8]| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        "i8" => run_t!(i64, |c: &[u8]| i64::from_le_bytes(c.try_into().unwrap())),
        "u8" => run_t!(u64, |c: &[u8]| u64::from_le_bytes(c.try_into().unwrap())),
        _ => f(Err(format!("Unsupported dtype_code {dtype_code}"))),
    }
}

#[pyfunction]
#[pyo3(signature = (arr_u8, dtype_code, method = "auto", threads = 0))]
fn encode_numbers<'py>(
    py: Python<'py>,
    arr_u8: PyReadonlyArray1<'py, u8>,
    dtype_code: &str,
    method: &str,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let raw = arr_u8.as_slice()?;
    let out = py
        .allow_threads(|| with_typed_slice_uencode(raw, dtype_code, method, threads, |r| r))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

/// Online-trained coder for positive float32 words. See `residual_net.rs`.
#[pyclass]
struct ResidualNet {
    net: residual_net::Net,
    k: usize,
    m: usize,
    groups: Vec<usize>,
}

fn groups_ok(g: &[u32], n: usize, sizes: &[usize]) -> bool {
    let q = sizes.len();
    g.len() == n * q && (q == 0 || g.chunks_exact(q).all(|r| r.iter().zip(sizes).all(|(&a, &b)| (a as usize) < b)))
}

#[pymethods]
impl ResidualNet {
    #[new]
    #[pyo3(signature = (nets, features, sizes, groups, rate, hidden, scale))]
    fn new(
        nets: usize,
        features: usize,
        sizes: Vec<usize>,
        groups: Vec<usize>,
        rate: (f32, f32),
        hidden: (usize, usize),
        scale: f64,
    ) -> PyResult<Self> {
        if nets == 0 || features == 0 || hidden.0 == 0 || hidden.1 == 0 || sizes.is_empty() || sizes.len() > 16 {
            return Err(PyValueError::new_err("ResidualNet: bad shape"));
        }
        Ok(ResidualNet {
            net: residual_net::Net::new(nets, features, &sizes, &groups, rate.0, rate.1, hidden, scale),
            k: features,
            m: sizes.len(),
            groups,
        })
    }

    /// Returns the stream and the innovation of every value.
    fn encode<'py>(
        &mut self,
        py: Python<'py>,
        words: PyReadonlyArray1<'py, u32>,
        z: PyReadonlyArray1<'py, f64>,
        features: PyReadonlyArray2<'py, f32>,
        group: PyReadonlyArray2<'py, u32>,
        ctx: PyReadonlyArray2<'py, u16>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyArray1<f32>>)> {
        let (w, z, f) = (words.as_slice()?, z.as_slice()?, features.as_slice()?);
        let (g, c) = (group.as_slice()?, ctx.as_slice()?);
        let n = w.len();
        if z.len() != n || !groups_ok(g, n, &self.groups) || f.len() != n * self.k || c.len() != n * self.m {
            return Err(PyValueError::new_err("ResidualNet: shape mismatch"));
        }
        let net = &mut self.net;
        let (out, e) = py.allow_threads(|| net.encode(w, z, f, g, c));
        Ok((PyBytes::new(py, &out), e.into_pyarray(py)))
    }

    fn decode<'py>(
        &mut self,
        py: Python<'py>,
        buf: &[u8],
        z: PyReadonlyArray1<'py, f64>,
        features: PyReadonlyArray2<'py, f32>,
        group: PyReadonlyArray2<'py, u32>,
        ctx: PyReadonlyArray2<'py, u16>,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f32>>)> {
        let (z, f) = (z.as_slice()?, features.as_slice()?);
        let (g, c) = (group.as_slice()?, ctx.as_slice()?);
        let n = z.len();
        if !groups_ok(g, n, &self.groups) || f.len() != n * self.k || c.len() != n * self.m {
            return Err(PyValueError::new_err("ResidualNet: shape mismatch"));
        }
        let net = &mut self.net;
        let (out, e) = py.allow_threads(|| net.decode(buf, z, f, g, c));
        Ok((out.into_pyarray(py), e.into_pyarray(py)))
    }

    /// Integers around real-valued centres. `at` holds centre, unit and an unused column.
    fn encode_int<'py>(
        &mut self,
        py: Python<'py>,
        values: PyReadonlyArray1<'py, i64>,
        at: PyReadonlyArray2<'py, f64>,
        features: PyReadonlyArray2<'py, f32>,
        group: PyReadonlyArray2<'py, u32>,
        ctx: PyReadonlyArray2<'py, u16>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let (v, at, f) = (values.as_slice()?, triples(&at)?, features.as_slice()?);
        let (g, c) = (group.as_slice()?, ctx.as_slice()?);
        let n = v.len();
        if at.len() != n || !groups_ok(g, n, &self.groups) || f.len() != n * self.k || c.len() != n * self.m {
            return Err(PyValueError::new_err("ResidualNet: shape mismatch"));
        }
        let net = &mut self.net;
        let out = py.allow_threads(|| net.encode_int(v, at, f, g, c));
        Ok(PyBytes::new(py, &out))
    }

    fn decode_int<'py>(
        &mut self,
        py: Python<'py>,
        buf: &[u8],
        at: PyReadonlyArray2<'py, f64>,
        features: PyReadonlyArray2<'py, f32>,
        group: PyReadonlyArray2<'py, u32>,
        ctx: PyReadonlyArray2<'py, u16>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let (at, f) = (triples(&at)?, features.as_slice()?);
        let (g, c) = (group.as_slice()?, ctx.as_slice()?);
        let n = at.len();
        if !groups_ok(g, n, &self.groups) || f.len() != n * self.k || c.len() != n * self.m {
            return Err(PyValueError::new_err("ResidualNet: shape mismatch"));
        }
        let net = &mut self.net;
        let out = py.allow_threads(|| net.decode_int(buf, at, f, g, c));
        Ok(out.into_pyarray(py))
    }
}

fn triples<'a>(a: &'a PyReadonlyArray2<'_, f64>) -> PyResult<&'a [[f64; 3]]> {
    let (rows, rest) = a.as_slice()?.as_chunks::<3>();
    if a.shape()[1] != 3 || !rest.is_empty() {
        return Err(PyValueError::new_err("expected three columns"));
    }
    Ok(rows)
}

fn table<'py>(py: Python<'py>, v: Vec<[f64; 3]>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = v.len();
    let a = Array2::from_shape_vec((n, 3), v.into_flattened()).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(a.into_pyarray(py))
}

/// Coder for the direction vectors behind the positions. See `directions.rs`.
#[pyclass]
struct DirectionCoder {
    stars: Vec<directions::Star>,
    fine: directions::Fine,
    sets: (usize, usize, usize),
    coded: Vec<directions::Coded>,
}

impl DirectionCoder {
    fn batch<'a>(&'a self, ix: &'a [u32], th: &'a [f64], guess: &'a [f64], ctx: Option<&'a [u16]>) -> PyResult<()> {
        let n = ix.len();
        let (a, b, d) = self.sets;
        let ok = th.len() == n
            && guess.len() == 7 * n
            && ix.iter().all(|&i| (i as usize) < self.stars.len())
            && ctx.is_none_or(|c| {
                c.len() == 3 * n
                    && c.chunks_exact(3).all(|x| (x[0] as usize) < a && (x[1] as usize) < b && (x[2] as usize) < d)
            });
        if ok {
            Ok(())
        } else {
            Err(PyValueError::new_err("DirectionCoder: shape mismatch"))
        }
    }
}

#[pymethods]
impl DirectionCoder {
    /// `steps` corrects the last bits of the reference angles, in units in the last place.
    #[new]
    fn new(
        ra: PyReadonlyArray1<f64>,
        dec: PyReadonlyArray1<f64>,
        steps: PyReadonlyArray2<i8>,
        sets: (usize, usize, usize),
    ) -> PyResult<Self> {
        let (ra, dec, st) = (ra.as_slice()?, dec.as_slice()?, steps.as_slice()?);
        if dec.len() != ra.len() || st.len() != 2 * ra.len() {
            return Err(PyValueError::new_err("DirectionCoder: shape mismatch"));
        }
        let stars = (0..ra.len()).map(|i| directions::Star::new(ra[i], dec[i], (st[2 * i], st[2 * i + 1]))).collect();
        Ok(DirectionCoder { stars, fine: directions::Fine::new(sets.0, (sets.1, sets.2)), sets, coded: Vec::new() })
    }

    fn exists<'py>(
        &self,
        py: Python<'py>,
        ix: PyReadonlyArray1<u32>,
        th: PyReadonlyArray1<f64>,
        al: PyReadonlyArray1<f64>,
        ac: PyReadonlyArray1<f64>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let (ix, th, al, ac) = (ix.as_slice()?, th.as_slice()?, al.as_slice()?, ac.as_slice()?);
        if th.len() != ix.len()
            || al.len() != ix.len()
            || ac.len() != ix.len()
            || ix.iter().any(|&i| i as usize >= self.stars.len())
        {
            return Err(PyValueError::new_err("DirectionCoder: shape mismatch"));
        }
        let st = &self.stars;
        Ok(py.allow_threads(|| directions::exists(st, ix, al, ac, th, threads)).into_pyarray(py))
    }

    /// Centre of the first component and its change along and across the scan.
    fn first<'py>(
        &self,
        py: Python<'py>,
        ix: PyReadonlyArray1<u32>,
        th: PyReadonlyArray1<f64>,
        guess: PyReadonlyArray2<f64>,
        ctx: PyReadonlyArray2<u16>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (ix, th, g, x) = (ix.as_slice()?, th.as_slice()?, guess.as_slice()?, ctx.as_slice()?);
        self.batch(ix, th, g, Some(x))?;
        let st = &self.stars;
        let out = py.allow_threads(|| {
            support::run_with_threads(threads, || {
                (0..ix.len())
                    .into_par_iter()
                    .with_min_len(1024)
                    .map(|i| {
                        directions::first(
                            &st[ix[i] as usize],
                            th[i],
                            &directions::Guess::read(&g[7 * i..7 * i + 7]),
                            x[3 * i] > 0,
                        )
                    })
                    .collect::<Vec<_>>()
            })
        });
        table(py, out)
    }

    /// Centre and spread of the second component given the first.
    fn second<'py>(
        &self,
        py: Python<'py>,
        ix: PyReadonlyArray1<u32>,
        th: PyReadonlyArray1<f64>,
        guess: PyReadonlyArray2<f64>,
        n1: PyReadonlyArray1<i64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (ix, th, g, n1) = (ix.as_slice()?, th.as_slice()?, guess.as_slice()?, n1.as_slice()?);
        self.batch(ix, th, g, None)?;
        if n1.len() != ix.len() {
            return Err(PyValueError::new_err("DirectionCoder: shape mismatch"));
        }
        let st = &self.stars;
        let f = |i: usize| {
            directions::second(&st[ix[i] as usize], th[i], &directions::Guess::read(&g[7 * i..7 * i + 7]), n1[i]).1
        };
        let out = py.allow_threads(|| (0..ix.len()).map(f).collect::<Vec<_>>());
        table(py, out)
    }

    /// Choose a vector for every position and return what the networks code. Encoder only.
    #[allow(clippy::too_many_arguments)]
    fn pick<'py>(
        &mut self,
        py: Python<'py>,
        ix: PyReadonlyArray1<u32>,
        th: PyReadonlyArray1<f64>,
        guess: PyReadonlyArray2<f64>,
        ctx: PyReadonlyArray2<u16>,
        al: PyReadonlyArray1<f64>,
        ac: PyReadonlyArray1<f64>,
        threads: usize,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
        let (ix, th, g, al, ac) = (ix.as_slice()?, th.as_slice()?, guess.as_slice()?, al.as_slice()?, ac.as_slice()?);
        let x = ctx.as_slice()?;
        self.batch(ix, th, g, Some(x))?;
        if al.len() != ix.len() || ac.len() != ix.len() {
            return Err(PyValueError::new_err("DirectionCoder: shape mismatch"));
        }
        let st = &self.stars;
        let (coded, n): (Vec<_>, Vec<_>) = py.allow_threads(|| {
            support::run_with_threads(threads, || {
                (0..ix.len())
                    .into_par_iter()
                    .with_min_len(1024)
                    .map(|i| {
                        let (s, e) = (&st[ix[i] as usize], directions::Guess::read(&g[7 * i..7 * i + 7]));
                        let c = directions::pick(s, al[i], ac[i], th[i], &e);
                        (c, directions::leads(s, th[i], &e, x[3 * i] > 0, &c))
                    })
                    .unzip()
            })
        });
        self.coded = coded;
        let (n1, n2): (Vec<_>, Vec<_>) = n.into_iter().unzip();
        Ok((n1.into_pyarray(py), n2.into_pyarray(py)))
    }

    /// Code the rest of the vectors chosen by `pick`. Also returns their exact coordinates.
    #[allow(clippy::too_many_arguments)]
    fn encode<'py>(
        &mut self,
        py: Python<'py>,
        ix: PyReadonlyArray1<u32>,
        th: PyReadonlyArray1<f64>,
        guess: PyReadonlyArray2<f64>,
        ctx: PyReadonlyArray2<u16>,
        al: PyReadonlyArray1<f64>,
        ac: PyReadonlyArray1<f64>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyArray2<f64>>)> {
        let (ix, th, g, c) = (ix.as_slice()?, th.as_slice()?, guess.as_slice()?, ctx.as_slice()?);
        let (al, ac) = (al.as_slice()?, ac.as_slice()?);
        self.batch(ix, th, g, Some(c))?;
        if self.coded.len() != ix.len() || al.len() != ix.len() || ac.len() != ix.len() {
            return Err(PyValueError::new_err("DirectionCoder: shape mismatch"));
        }
        let b = directions::Batch { stars: &self.stars, ix, th, guess: g, ctx: c };
        let (fine, coded) = (&mut self.fine, &self.coded);
        let (out, x) = py.allow_threads(|| fine.encode(&b, coded, al, ac));
        Ok((PyBytes::new(py, &out), table(py, x)?))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn decode<'py>(
        &mut self,
        py: Python<'py>,
        buf: &[u8],
        ix: PyReadonlyArray1<u32>,
        th: PyReadonlyArray1<f64>,
        guess: PyReadonlyArray2<f64>,
        ctx: PyReadonlyArray2<u16>,
        n1: PyReadonlyArray1<i64>,
        n2: PyReadonlyArray1<i64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let (ix, th, g, c, n1) = (ix.as_slice()?, th.as_slice()?, guess.as_slice()?, ctx.as_slice()?, n1.as_slice()?);
        let n2 = n2.as_slice()?;
        self.batch(ix, th, g, Some(c))?;
        if n1.len() != ix.len() || n2.len() != ix.len() {
            return Err(PyValueError::new_err("DirectionCoder: shape mismatch"));
        }
        let b = directions::Batch { stars: &self.stars, ix, th, guess: g, ctx: c };
        let fine = &mut self.fine;
        let (al, ac, x) = py.allow_threads(|| fine.decode(&b, buf, n1, n2));
        Ok((al.into_pyarray(py), ac.into_pyarray(py), table(py, x)?))
    }
}

/// Least squares by Householder reflections. Row `k` of `columns` is column `k` of the system.
#[pyfunction]
fn det_qr<'py>(
    py: Python<'py>,
    columns: PyReadonlyArray2<'py, f64>,
    rhs: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (n, m) = (columns.shape()[0], columns.shape()[1]);
    if n == 0 || m < n || rhs.shape()[0] != m {
        return Err(PyValueError::new_err("det_qr: bad shape"));
    }
    let (mut a, mut b) = (columns.as_slice()?.to_vec(), rhs.as_slice()?.to_vec());
    let x = py.allow_threads(|| householder::solve(&mut a, &mut b, n, m));
    Ok(x.into_pyarray(py))
}

fn ctx_shape(n: usize, s: usize, c: &[usize]) -> PyResult<usize> {
    if s != n || c.len() != 2 || c[0] != n || c[1] == 0 || c[1] > 16 {
        return Err(PyValueError::new_err("context coder: shape mismatch"));
    }
    Ok(c[1])
}

#[pyfunction]
#[pyo3(signature = (values, scale, ctx, limit = 1000))]
fn adaptive_encode<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, i64>,
    scale: PyReadonlyArray1<'py, i32>,
    ctx: PyReadonlyArray2<'py, u16>,
    limit: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let (v, s, c) = (values.as_slice()?, scale.as_slice()?, ctx.as_slice()?);
    let m = ctx_shape(v.len(), s.len(), ctx.shape())?;
    let out = py.allow_threads(|| adaptive_coder::encode(v, s, c, m, limit)).map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (buf, scale, ctx, limit = 1000))]
fn adaptive_decode<'py>(
    py: Python<'py>,
    buf: &[u8],
    scale: PyReadonlyArray1<'py, i32>,
    ctx: PyReadonlyArray2<'py, u16>,
    limit: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (s, c) = (scale.as_slice()?, ctx.as_slice()?);
    let m = ctx_shape(s.len(), s.len(), ctx.shape())?;
    let out = py.allow_threads(|| adaptive_coder::decode(buf, s, c, m, limit));
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (arr_u8, dtype_code, level = 12, page_size = None))]
fn pco_compress<'py>(
    py: Python<'py>,
    arr_u8: PyReadonlyArray1<'py, u8>,
    dtype_code: &str,
    level: usize,
    page_size: Option<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    let raw = arr_u8.as_slice()?;
    let out = py
        .allow_threads(|| with_typed_slice_pco(raw, dtype_code, level, page_size, |r| r))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

enum PcoTypedVec {
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

fn pco_decompress_any_vec(buf: &[u8]) -> Result<PcoTypedVec, String> {
    if let Ok(v) = numbers::pco_decompress_typed::<i32>(buf) {
        return Ok(PcoTypedVec::I32(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<u32>(buf) {
        return Ok(PcoTypedVec::U32(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<f32>(buf) {
        return Ok(PcoTypedVec::F32(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<i64>(buf) {
        return Ok(PcoTypedVec::I64(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<u64>(buf) {
        return Ok(PcoTypedVec::U64(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<f64>(buf) {
        return Ok(PcoTypedVec::F64(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<i16>(buf) {
        return Ok(PcoTypedVec::I16(v));
    }
    if let Ok(v) = numbers::pco_decompress_typed::<u16>(buf) {
        return Ok(PcoTypedVec::U16(v));
    }
    Err("pco_decompress: failed to decompress buffer".to_string())
}

#[pyfunction]
#[pyo3(signature = (buf, dtype_code = "auto"))]
fn pco_decompress(py: Python<'_>, buf: &[u8], dtype_code: &str) -> PyResult<PyObject> {
    let tv = py
        .allow_threads(|| -> Result<PcoTypedVec, String> {
            match dtype_code {
                "i1" => numbers::pco_decompress_typed::<i16>(buf)
                    .map(|v| PcoTypedVec::I8(v.into_iter().map(|x| x as i8).collect())),
                "u1" => numbers::pco_decompress_typed::<u16>(buf)
                    .map(|v| PcoTypedVec::U8(v.into_iter().map(|x| x as u8).collect())),
                "i2" => numbers::pco_decompress_typed::<i16>(buf)
                    .map(PcoTypedVec::I16)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "u2" => numbers::pco_decompress_typed::<u16>(buf)
                    .map(PcoTypedVec::U16)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "i4" => numbers::pco_decompress_typed::<i32>(buf)
                    .map(PcoTypedVec::I32)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "u4" => numbers::pco_decompress_typed::<u32>(buf)
                    .map(PcoTypedVec::U32)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "i8" => numbers::pco_decompress_typed::<i64>(buf)
                    .map(PcoTypedVec::I64)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "u8" => numbers::pco_decompress_typed::<u64>(buf)
                    .map(PcoTypedVec::U64)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "f4" => numbers::pco_decompress_typed::<f32>(buf)
                    .map(PcoTypedVec::F32)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                "f8" => numbers::pco_decompress_typed::<f64>(buf)
                    .map(PcoTypedVec::F64)
                    .or_else(|_| pco_decompress_any_vec(buf)),
                _ => pco_decompress_any_vec(buf),
            }
        })
        .map_err(PyValueError::new_err)?;

    let obj = match tv {
        PcoTypedVec::I8(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::U8(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::I16(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::U16(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::I32(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::U32(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::I64(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::U64(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::F32(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
        PcoTypedVec::F64(v) => Array1::from_vec(v).into_pyarray(py).into_any().unbind(),
    };
    Ok(obj)
}

#[pyfunction]
#[pyo3(signature = (blobs, threads = 0))]
fn pco_decompress_batch<'py>(
    py: Python<'py>,
    blobs: Vec<Bound<'py, PyBytes>>,
    threads: usize,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let slices: Vec<&[u8]> = blobs.iter().map(|b| b.as_bytes()).collect();
    let res = py.allow_threads(|| numbers::pco_decompress_batch(&slices, threads)).map_err(PyValueError::new_err)?;
    Ok(res.into_iter().map(|b| PyBytes::new(py, &b)).collect())
}

#[pyfunction]
fn byte_unshuffle<'py>(py: Python<'py>, trans: &[u8], itemsize: usize) -> PyResult<Bound<'py, PyBytes>> {
    let out = py.allow_threads(|| numbers::byte_transpose_decode(trans, itemsize));
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (arr, cuts, threads = 0))]
fn segmented_median<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray1<'py, f64>,
    cuts: PyReadonlyArray1<'py, i64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a = arr.as_slice()?;
    let c = cuts.as_slice()?;
    let out = py.allow_threads(|| sorting::segmented_median(a, c, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (arr, threads = 0))]
fn argsort_f32<'py>(
    py: Python<'py>,
    arr: PyReadonlyArray1<'py, f32>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let owned;
    let s = match arr.as_slice() {
        Ok(sl) => sl,
        Err(_) => {
            owned = arr.as_array().iter().copied().collect::<Vec<f32>>();
            &owned
        }
    };
    let out = py.allow_threads(|| sorting::argsort_f32(s, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (k1, k2, threads = 0))]
fn lexsort_f32_u8<'py>(
    py: Python<'py>,
    k1: PyReadonlyArray1<'py, f32>,
    k2: PyReadonlyArray1<'py, u8>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let s1 = k1.as_slice()?;
    let s2 = k2.as_slice()?;
    if s1.len() != s2.len() {
        return Err(PyValueError::new_err("lexsort_f32_u8: length mismatch"));
    }
    let out = py.allow_threads(|| sorting::lexsort_f32_u8(s1, s2, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (t, ra, dec, mask, values, threads = 0))]
fn encode_angle_words<'py>(
    py: Python<'py>,
    t: PyReadonlyArrayDyn<'py, i64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    mask: PyReadonlyArrayDyn<'py, u8>,
    values: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    if t.shape() != mask.shape() || values.shape() != mask.shape() {
        return Err(PyValueError::new_err("encode_angle_words: t, mask, values shapes must match"));
    }
    let msh = mask.shape();
    let n_rows = msh[0];
    let n_cols = if msh.len() >= 2 { msh[1..].iter().product() } else { 1 };
    let ras = ra.as_slice()?;
    let decs = dec.as_slice()?;
    if ras.len() != n_rows || decs.len() != n_rows {
        return Err(PyValueError::new_err("encode_angle_words: ra/dec length must match mask.shape[0]"));
    }
    let ts = t.as_slice()?;
    let ms = mask.as_slice()?;
    let vs = values.as_slice()?;
    let out = py.allow_threads(|| angles::encode_angle_words(ts, ras, decs, ms, n_cols, vs, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (t, ra, dec, mask, values, threads = 0))]
fn decode_angle_words<'py>(
    py: Python<'py>,
    t: PyReadonlyArrayDyn<'py, i64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    mask: PyReadonlyArrayDyn<'py, u8>,
    values: PyReadonlyArray1<'py, u64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if t.shape() != mask.shape() {
        return Err(PyValueError::new_err("decode_angle_words: t and mask shapes must match"));
    }
    let shape = mask.shape().to_vec();
    let n_rows = shape[0];
    let n_cols = if shape.len() >= 2 { shape[1..].iter().product() } else { 1 };
    let ras = ra.as_slice()?;
    let decs = dec.as_slice()?;
    if ras.len() != n_rows || decs.len() != n_rows {
        return Err(PyValueError::new_err("decode_angle_words: ra/dec length must match mask.shape[0]"));
    }
    let ts = t.as_slice()?;
    let ms = mask.as_slice()?;
    let vs = values.as_slice()?;
    let out = py
        .allow_threads(|| angles::decode_angle_words(ts, ras, decs, ms, n_cols, vs, threads))
        .map_err(PyValueError::new_err)?;
    let arr = ArrayD::from_shape_vec(IxDyn(&shape), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (t, ra, dec, mask, values, pco_level = 12, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn encode_angles<'py>(
    py: Python<'py>,
    t: PyReadonlyArrayDyn<'py, i64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    mask: PyReadonlyArrayDyn<'py, u8>,
    values: PyReadonlyArrayDyn<'py, f64>,
    pco_level: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    if t.shape() != mask.shape() || values.shape() != mask.shape() {
        return Err(PyValueError::new_err("encode_angles: t, mask, values shapes must match"));
    }
    let msh = mask.shape();
    let n_rows = msh[0];
    let n_cols = if msh.len() >= 2 { msh[1..].iter().product() } else { 1 };
    let ras = ra.as_slice()?;
    let decs = dec.as_slice()?;
    if ras.len() != n_rows || decs.len() != n_rows {
        return Err(PyValueError::new_err("encode_angles: ra/dec length must match mask.shape[0]"));
    }
    let ts = t.as_slice()?;
    let ms = mask.as_slice()?;
    let vs = values.as_slice()?;
    let out = py
        .allow_threads(|| angles::encode_angles(ts, ras, decs, ms, n_cols, vs, pco_level, threads))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (c12, ok_all, m, g, tid, tm, zeta, ac_rate, mu, gclass, threads = 0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn encode_colour_along<'py>(
    py: Python<'py>,
    c12: PyReadonlyArray2<'py, f32>,
    ok_all: PyReadonlyArray2<'py, u8>,
    m: PyReadonlyArray2<'py, u8>,
    g: PyReadonlyArray2<'py, i32>,
    tid: PyReadonlyArray1<'py, i64>,
    tm: PyReadonlyArray2<'py, i64>,
    zeta: PyReadonlyArray1<'py, f32>,
    ac_rate: PyReadonlyArray1<'py, f32>,
    mu: PyReadonlyArray2<'py, f32>,
    gclass: PyReadonlyArray1<'py, i32>,
    threads: usize,
) -> PyResult<(
    Vec<Bound<'py, PyArray1<f32>>>,
    Vec<Bound<'py, PyArray1<f32>>>,
    Vec<Bound<'py, PyArray1<i32>>>,
    Vec<Bound<'py, PyArray1<u32>>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let n = tid.len();
    let c12s = c12.as_slice()?;
    let oks = ok_all.as_slice()?;
    let ms = m.as_slice()?;
    let gs = g.as_slice()?;
    let tids = tid.as_slice()?;
    let tms = tm.as_slice()?;
    let zetas = zeta.as_slice()?;
    let rates = ac_rate.as_slice()?;
    let mus = mu.as_slice()?;
    let gcs = gclass.as_slice()?;
    let (grps, cfgs, ds, raws, dx) = py
        .allow_threads(|| colours::encode_colour_along(c12s, oks, ms, gs, tids, tms, zetas, rates, mus, gcs, threads));
    let dx_arr = Array2::from_shape_vec((n, 10), dx).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((
        grps.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        cfgs.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        ds.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        raws.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        dx_arr.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (c13, ok_all, m, g, tid, tm, zeta, ac_rate, mu, gclass, dx_c12, threads = 0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn encode_colour_across<'py>(
    py: Python<'py>,
    c13: PyReadonlyArray2<'py, f32>,
    ok_all: PyReadonlyArray2<'py, u8>,
    m: PyReadonlyArray2<'py, u8>,
    g: PyReadonlyArray2<'py, i32>,
    tid: PyReadonlyArray1<'py, i64>,
    tm: PyReadonlyArray2<'py, i64>,
    zeta: PyReadonlyArray1<'py, f32>,
    ac_rate: PyReadonlyArray1<'py, f32>,
    mu: PyReadonlyArray2<'py, f32>,
    gclass: PyReadonlyArray1<'py, i32>,
    dx_c12: PyReadonlyArray2<'py, f64>,
    threads: usize,
) -> PyResult<(
    Vec<Bound<'py, PyArray1<f32>>>,
    Vec<Bound<'py, PyArray1<f32>>>,
    Vec<Bound<'py, PyArray1<i32>>>,
    Vec<Bound<'py, PyArray1<u32>>>,
)> {
    let c13s = c13.as_slice()?;
    let oks = ok_all.as_slice()?;
    let ms = m.as_slice()?;
    let gs = g.as_slice()?;
    let tids = tid.as_slice()?;
    let tms = tm.as_slice()?;
    let zetas = zeta.as_slice()?;
    let rates = ac_rate.as_slice()?;
    let mus = mu.as_slice()?;
    let gcs = gclass.as_slice()?;
    let dxs = dx_c12.as_slice()?;
    let (grps, cfgs, ds, raws) = py.allow_threads(|| {
        colours::encode_colour_across(c13s, oks, ms, gs, tids, tms, zetas, rates, mus, gcs, dxs, threads)
    });
    Ok((
        grps.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        cfgs.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        ds.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
        raws.into_iter().map(|v| Array1::from_vec(v).into_pyarray(py)).collect(),
    ))
}

#[pyfunction]
#[pyo3(signature = (seg, raw_u8, itemsize, ndim, dic = None, threads = 0))]
fn split_column<'py>(
    py: Python<'py>,
    seg: &[u8],
    raw_u8: PyReadonlyArray1<'py, u8>,
    itemsize: usize,
    ndim: usize,
    dic: Option<&[u8]>,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let raw_data = raw_u8.as_slice()?;
    let out = py
        .allow_threads(|| pages::split_column(seg, raw_data, itemsize, ndim, dic, threads))
        .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (t, s, g, id_, d, threads = 0))]
fn encode_injection<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    s: PyReadonlyArray2<'py, f32>,
    g: PyReadonlyArray2<'py, i32>,
    id_: PyReadonlyArray1<'py, i64>,
    d: PyReadonlyArray2<'py, f32>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let n = id_.len();
    if t.shape() != [n, 10] || s.shape() != [n, 10] || g.shape() != [n, 10] || d.shape() != [n, 10] {
        return Err(PyValueError::new_err("encode_injection: expected (n, 10) shapes"));
    }
    let ts = t.as_slice()?;
    let ss = s.as_slice()?;
    let gs = g.as_slice()?;
    let ids = id_.as_slice()?;
    let ds = d.as_slice()?;
    let out =
        py.allow_threads(|| transits::encode_injection(ts, ss, gs, ids, ds, threads)).map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((n, 10), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (t, s, g, id_, d, threads = 0))]
fn decode_injection<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    s: PyReadonlyArray2<'py, f32>,
    g: PyReadonlyArray2<'py, i32>,
    id_: PyReadonlyArray1<'py, i64>,
    d: PyReadonlyArray2<'py, u32>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let n = id_.len();
    if t.shape() != [n, 10] || s.shape() != [n, 10] || g.shape() != [n, 10] || d.shape() != [n, 10] {
        return Err(PyValueError::new_err("decode_injection: expected (n, 10) shapes"));
    }
    let ts = t.as_slice()?;
    let ss = s.as_slice()?;
    let gs = g.as_slice()?;
    let ids = id_.as_slice()?;
    let ds = d.as_slice()?;
    let out =
        py.allow_threads(|| transits::decode_injection(ts, ss, gs, ids, ds, threads)).map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((n, 10), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (t, mu, gates, z_full, x, threads = 0))]
fn encode_transit_ids<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    mu: PyReadonlyArray2<'py, f32>,
    gates: PyReadonlyArray2<'py, i32>,
    z_full: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, i64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let n = z_full.len();
    if t.shape() != [n, 10] || mu.shape() != [n, 10] || gates.shape() != [n, 10] || x.len() != n {
        return Err(PyValueError::new_err("encode_transit_ids: incompatible shapes"));
    }
    let ts = t.as_slice()?;
    let mus = mu.as_slice()?;
    let gs = gates.as_slice()?;
    let zs = z_full.as_slice()?;
    let xs = x.as_slice()?;
    let out = py
        .allow_threads(|| transits::encode_transit_ids(ts, mus, gs, zs, xs, threads))
        .map_err(PyValueError::new_err)?;
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (t, mu, gates, z_full, x, threads = 0))]
fn decode_transit_ids<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, i64>,
    mu: PyReadonlyArray2<'py, f32>,
    gates: PyReadonlyArray2<'py, i32>,
    z_full: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, u64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let n = z_full.len();
    if t.shape() != [n, 10] || mu.shape() != [n, 10] || gates.shape() != [n, 10] || x.len() != n {
        return Err(PyValueError::new_err("decode_transit_ids: incompatible shapes"));
    }
    let ts = t.as_slice()?;
    let mus = mu.as_slice()?;
    let gs = gates.as_slice()?;
    let zs = z_full.as_slice()?;
    let xs = x.as_slice()?;
    let out = py
        .allow_threads(|| transits::decode_transit_ids(ts, mus, gs, zs, xs, threads))
        .map_err(PyValueError::new_err)?;
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (c_u4, mu, t, ipdac, gate, tid, zeta, rate, ipdal, ac = false, rev = false, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn code_row_group_colour<'py>(
    py: Python<'py>,
    c_u4: PyReadonlyArray2<'py, u32>,
    mu: PyReadonlyArray2<'py, f32>,
    t: PyReadonlyArray2<'py, i64>,
    ipdac: PyReadonlyArray2<'py, f32>,
    gate: PyReadonlyArray2<'py, i32>,
    tid: PyReadonlyArray1<'py, i64>,
    zeta: PyReadonlyArray1<'py, f32>,
    rate: PyReadonlyArray1<'py, f32>,
    ipdal: PyReadonlyArray2<'py, f32>,
    ac: bool,
    rev: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<u32>>> {
    let n = tid.len();
    let cs = c_u4.as_slice()?;
    let mus = mu.as_slice()?;
    let ts = t.as_slice()?;
    let iacs = ipdac.as_slice()?;
    let gs = gate.as_slice()?;
    let tids = tid.as_slice()?;
    let zs = zeta.as_slice()?;
    let rts = rate.as_slice()?;
    let ials = ipdal.as_slice()?;
    let out = py
        .allow_threads(|| colours::code_row_group_colour(cs, mus, ts, iacs, gs, tids, zs, rts, ials, ac, rev, threads));
    let arr = Array2::from_shape_vec((n, 10), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (mat, threads = 0))]
fn row_nanmedian_f32<'py>(
    py: Python<'py>,
    mat: PyReadonlyArray2<'py, f32>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let sh = mat.shape();
    let n_cols = sh[1];
    let owned;
    let slice = match mat.as_slice() {
        Ok(s) => s,
        Err(_) => {
            owned = mat.as_array().iter().copied().collect::<Vec<f32>>();
            &owned
        }
    };
    let out = py.allow_threads(|| sorting::row_nanmedian_f32(slice, n_cols, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (l_mat, pos_fin, af_mean, fov_row, gate_clip, mb_c, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn error_offset_table<'py>(
    py: Python<'py>,
    l_mat: PyReadonlyArray2<'py, f64>,
    pos_fin: PyReadonlyArray2<'py, u8>,
    af_mean: PyReadonlyArray1<'py, f64>,
    fov_row: PyReadonlyArray1<'py, i64>,
    gate_clip: PyReadonlyArray2<'py, i64>,
    mb_c: PyReadonlyArray1<'py, i64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let ls = l_mat.as_slice()?;
    let pfs = pos_fin.as_slice()?;
    let afs = af_mean.as_slice()?;
    let frs = fov_row.as_slice()?;
    let gcs = gate_clip.as_slice()?;
    let mbs = mb_c.as_slice()?;
    let out = py.allow_threads(|| image_errors::error_offset_table(ls, pfs, afs, frs, gcs, mbs, threads));
    let arr = Array2::from_shape_vec((10, 1248), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (d_s, decoded_cols, f_s, target_c, threads = 0))]
fn predict_ccd_times<'py>(
    py: Python<'py>,
    d_s: PyReadonlyArray2<'py, i64>,
    decoded_cols: PyReadonlyArray1<'py, i64>,
    f_s: PyReadonlyArray1<'py, u8>,
    target_c: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let ds = d_s.as_slice()?;
    let dcs = decoded_cols.as_slice()?;
    let fs = f_s.as_slice()?;
    let out = py.allow_threads(|| row_group::predict_ccd_times(ds, dcs, fs, target_c, threads));
    Ok(Array1::from_vec(out).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (y, v, c, s, use_m, qx1, qy1, p_ac, p_al, t, use_tobs, row = None, bucket = None, t_corr = None, mu = None, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn encode_field_positions<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, i64>,
    v: PyReadonlyArray2<'py, u8>,
    c: PyReadonlyArray2<'py, f64>,
    s: PyReadonlyArray2<'py, f64>,
    use_m: PyReadonlyArray2<'py, u8>,
    qx1: PyReadonlyArray1<'py, f64>,
    qy1: PyReadonlyArray1<'py, f64>,
    p_ac: PyReadonlyArray2<'py, f64>,
    p_al: PyReadonlyArray2<'py, f64>,
    t: PyReadonlyArray2<'py, i64>,
    use_tobs: bool,
    row: Option<PyReadonlyArray1<'py, i64>>,
    bucket: Option<PyReadonlyArray1<'py, i64>>,
    t_corr: Option<PyReadonlyArray2<'py, i64>>,
    mu: Option<PyReadonlyArray2<'py, f32>>,
    threads: usize,
) -> PyResult<Vec<Bound<'py, PyArray1<u64>>>> {
    let ys = y.as_slice()?;
    let vs = v.as_slice()?;
    let cs = c.as_slice()?;
    let ss = s.as_slice()?;
    let us = use_m.as_slice()?;
    let qxs = qx1.as_slice()?;
    let qys = qy1.as_slice()?;
    let pacs = p_ac.as_slice()?;
    let pals = p_al.as_slice()?;
    let ts = t.as_slice()?;
    let rws = match &row {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let bks = match &bucket {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let tcs = match &t_corr {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let mus = match &mu {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let res = py.allow_threads(|| {
        row_group::encode_field_positions(
            ys, vs, cs, ss, us, qxs, qys, pacs, pals, ts, use_tobs, rws, bks, tcs, mus, threads,
        )
    });
    Ok(res.into_iter().map(|vec| Array1::from_vec(vec).into_pyarray(py)).collect())
}

#[pyfunction]
#[pyo3(signature = (yd_streams, v, c, s, use_m, qx1, qy1, p_ac, p_al, t, use_tobs, row = None, bucket = None, t_corr = None, mu = None, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn decode_field_positions<'py>(
    py: Python<'py>,
    yd_streams: Vec<PyReadonlyArray1<'py, u64>>,
    v: PyReadonlyArray2<'py, u8>,
    c: PyReadonlyArray2<'py, f64>,
    s: PyReadonlyArray2<'py, f64>,
    use_m: PyReadonlyArray2<'py, u8>,
    qx1: PyReadonlyArray1<'py, f64>,
    qy1: PyReadonlyArray1<'py, f64>,
    p_ac: PyReadonlyArray2<'py, f64>,
    p_al: PyReadonlyArray2<'py, f64>,
    t: PyReadonlyArray2<'py, i64>,
    use_tobs: bool,
    row: Option<PyReadonlyArray1<'py, i64>>,
    bucket: Option<PyReadonlyArray1<'py, i64>>,
    t_corr: Option<PyReadonlyArray2<'py, i64>>,
    mu: Option<PyReadonlyArray2<'py, f32>>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let n = qx1.len();
    let yds: Vec<Vec<u64>> = yd_streams.iter().map(|a| a.as_slice().map(|sl| sl.to_vec())).collect::<Result<_, _>>()?;
    let vs = v.as_slice()?;
    let cs = c.as_slice()?;
    let ss = s.as_slice()?;
    let us = use_m.as_slice()?;
    let qxs = qx1.as_slice()?;
    let qys = qy1.as_slice()?;
    let pacs = p_ac.as_slice()?;
    let pals = p_al.as_slice()?;
    let ts = t.as_slice()?;
    let rws = match &row {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let bks = match &bucket {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let tcs = match &t_corr {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let mus = match &mu {
        Some(a) => Some(a.as_slice()?),
        None => None,
    };
    let y_out = py
        .allow_threads(|| {
            row_group::decode_field_positions(
                &yds, vs, cs, ss, us, qxs, qys, pacs, pals, ts, use_tobs, rws, bks, tcs, mus, threads,
            )
        })
        .map_err(PyValueError::new_err)?;
    let arr = Array2::from_shape_vec((n, 10), y_out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (y, x, v, c, s, use_m, qx1, qy1, p_ac, p_al, k_anc, al_o, ac_o, row, bucket, t_corr, mu, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn encode_sky_mapper_positions<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, i64>,
    x: PyReadonlyArray2<'py, i64>,
    v: PyReadonlyArray2<'py, u8>,
    c: PyReadonlyArray2<'py, f64>,
    s: PyReadonlyArray2<'py, f64>,
    use_m: PyReadonlyArray2<'py, u8>,
    qx1: PyReadonlyArray1<'py, f64>,
    qy1: PyReadonlyArray1<'py, f64>,
    p_ac: PyReadonlyArray2<'py, f64>,
    p_al: PyReadonlyArray2<'py, f64>,
    k_anc: PyReadonlyArray1<'py, i64>,
    al_o: PyReadonlyArray2<'py, f64>,
    ac_o: PyReadonlyArray2<'py, f64>,
    row: PyReadonlyArray1<'py, i64>,
    bucket: PyReadonlyArray1<'py, i64>,
    t_corr: PyReadonlyArray2<'py, i64>,
    mu: PyReadonlyArray2<'py, f32>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let ys = y.as_slice()?;
    let xs = x.as_slice()?;
    let vs = v.as_slice()?;
    let cs = c.as_slice()?;
    let ss = s.as_slice()?;
    let us = use_m.as_slice()?;
    let qxs = qx1.as_slice()?;
    let qys = qy1.as_slice()?;
    let pacs = p_ac.as_slice()?;
    let pals = p_al.as_slice()?;
    let ks = k_anc.as_slice()?;
    let alos = al_o.as_slice()?;
    let acos = ac_o.as_slice()?;
    let rws = row.as_slice()?;
    let bks = bucket.as_slice()?;
    let tcs = t_corr.as_slice()?;
    let mus = mu.as_slice()?;
    let (yd0, ct0) = py.allow_threads(|| {
        row_group::encode_sky_mapper_positions(
            ys, xs, vs, cs, ss, us, qxs, qys, pacs, pals, ks, alos, acos, rws, bks, tcs, mus, threads,
        )
    });
    Ok((Array1::from_vec(yd0).into_pyarray(py), Array1::from_vec(ct0).into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (yd0, ct0, v, c, s, use_m, qx1, qy1, p_ac, p_al, k_anc, al_o, ac_o, row, bucket, t_corr, mu, threads = 0))]
#[allow(clippy::too_many_arguments)]
fn decode_sky_mapper_positions<'py>(
    py: Python<'py>,
    yd0: PyReadonlyArray1<'py, i64>,
    ct0: PyReadonlyArray1<'py, i64>,
    v: PyReadonlyArray2<'py, u8>,
    c: PyReadonlyArray2<'py, f64>,
    s: PyReadonlyArray2<'py, f64>,
    use_m: PyReadonlyArray2<'py, u8>,
    qx1: PyReadonlyArray1<'py, f64>,
    qy1: PyReadonlyArray1<'py, f64>,
    p_ac: PyReadonlyArray2<'py, f64>,
    p_al: PyReadonlyArray2<'py, f64>,
    k_anc: PyReadonlyArray1<'py, i64>,
    al_o: PyReadonlyArray2<'py, f64>,
    ac_o: PyReadonlyArray2<'py, f64>,
    row: PyReadonlyArray1<'py, i64>,
    bucket: PyReadonlyArray1<'py, i64>,
    t_corr: PyReadonlyArray2<'py, i64>,
    mu: PyReadonlyArray2<'py, f32>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let yd0s = yd0.as_slice()?;
    let ct0s = ct0.as_slice()?;
    let vs = v.as_slice()?;
    let cs = c.as_slice()?;
    let ss = s.as_slice()?;
    let us = use_m.as_slice()?;
    let qxs = qx1.as_slice()?;
    let qys = qy1.as_slice()?;
    let pacs = p_ac.as_slice()?;
    let pals = p_al.as_slice()?;
    let ks = k_anc.as_slice()?;
    let alos = al_o.as_slice()?;
    let acos = ac_o.as_slice()?;
    let rws = row.as_slice()?;
    let bks = bucket.as_slice()?;
    let tcs = t_corr.as_slice()?;
    let mus = mu.as_slice()?;
    let (y0, x0) = py.allow_threads(|| {
        row_group::decode_sky_mapper_positions(
            yd0s, ct0s, vs, cs, ss, us, qxs, qys, pacs, pals, ks, alos, acos, rws, bks, tcs, mus, threads,
        )
    });
    Ok((Array1::from_vec(y0).into_pyarray(py), Array1::from_vec(x0).into_pyarray(py)))
}

#[pyfunction]
#[pyo3(signature = (data, profile = "auto", threads = 0, time_col = None, entity_col = None, verify = true, level = "balanced"))]
fn pack_bytes<'py>(
    py: Python<'py>,
    data: &[u8],
    profile: &str,
    threads: usize,
    time_col: Option<String>,
    entity_col: Option<String>,
    verify: bool,
    level: &str,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let kind = match profile {
        "auto" => novasaur_core::ProfileKind::Auto,
        "generic" => novasaur_core::ProfileKind::Generic,
        "telemetry" => novasaur_core::ProfileKind::Telemetry,
        other => return Err(PyValueError::new_err(format!("Unsupported novasaur-core profile: {other}"))),
    };
    let lvl = match level {
        "fast" => novasaur_core::CompressionLevel::Fast,
        "balanced" => novasaur_core::CompressionLevel::Balanced,
        "max" => novasaur_core::CompressionLevel::Max,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unsupported compression level {other:?}; choose from 'fast', 'balanced', 'max'"
            )))
        }
    };
    let opts = novasaur_core::PackOptions { profile: kind, threads, time_col, entity_col, verify, level: lvl };
    let (pkt, receipt) = py
        .allow_threads(|| novasaur_core::pack_bytes(data, &opts))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let receipt_json = serde_json::to_string(&receipt).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((PyBytes::new(py, &pkt), receipt_json))
}

#[pyfunction]
#[pyo3(signature = (packet, threads = 0))]
fn unpack_bytes<'py>(py: Python<'py>, packet: &[u8], threads: usize) -> PyResult<Bound<'py, PyBytes>> {
    let restored = py
        .allow_threads(|| novasaur_core::unpack_bytes(packet, threads))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &restored))
}

/// Page type, sizes before and after compression, number of values, encoding, and the end of the header.
#[pyfunction]
#[pyo3(signature = (buf, offset = 0))]
fn parse_thrift_page_header(buf: &[u8], offset: usize) -> PyResult<(i32, i32, i32, i32, i32, usize)> {
    if offset > buf.len() {
        return Err(PyValueError::new_err("offset out of range"));
    }
    let (hdr, len) = novasaur_core::pages::parse_thrift_page_header(&buf[offset..])
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (count, encoding) = if let Some(h) = &hdr.data_page_header {
        (h.num_values, h.encoding)
    } else if let Some(h) = &hdr.dictionary_page_header {
        (h.num_values, h.encoding)
    } else if let Some(h) = &hdr.data_page_header_v2 {
        (h.num_values, h.encoding)
    } else {
        (0, 0)
    };
    Ok((hdr.page_type, hdr.uncompressed_page_size, hdr.compressed_page_size, count, encoding, offset + len))
}

fn det_unary_py<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
    f: fn(&[f64], usize) -> Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape: Vec<usize> = x.shape().to_vec();
    let owned;
    let slice = match x.as_slice() {
        Ok(s) => s,
        Err(_) => {
            owned = x.as_array().iter().copied().collect::<Vec<f64>>();
            &owned
        }
    };
    let out = py.allow_threads(|| f(slice, threads));
    let arr = ArrayD::from_shape_vec(IxDyn(&shape), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (x, threads = 0))]
fn det_exp2<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    det_unary_py(py, x, threads, maths::det_exp2_slice)
}

#[pyfunction]
#[pyo3(signature = (x, threads = 0))]
fn det_log2<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    det_unary_py(py, x, threads, maths::det_log2_slice)
}

#[pyfunction]
#[pyo3(signature = (x, threads = 0))]
fn det_pow10<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    det_unary_py(py, x, threads, maths::det_pow10_slice)
}

#[pyfunction]
#[pyo3(signature = (x, threads = 0))]
fn det_asin<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    det_unary_py(py, x, threads, maths::det_asin_slice)
}

#[pyfunction]
#[pyo3(signature = (x, y, threads = 0))]
fn det_hypot<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    y: PyReadonlyArrayDyn<'py, f64>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    if x.shape() != y.shape() {
        return Err(PyValueError::new_err("det_hypot: x and y shapes must match"));
    }
    let shape: Vec<usize> = x.shape().to_vec();
    let ox;
    let xs = match x.as_slice() {
        Ok(s) => s,
        Err(_) => {
            ox = x.as_array().iter().copied().collect::<Vec<f64>>();
            &ox
        }
    };
    let oy;
    let ys = match y.as_slice() {
        Ok(s) => s,
        Err(_) => {
            oy = y.as_array().iter().copied().collect::<Vec<f64>>();
            &oy
        }
    };
    let out = py.allow_threads(|| maths::det_hypot_slice(xs, ys, threads));
    let arr = ArrayD::from_shape_vec(IxDyn(&shape), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Encoder-only fit behind `max/spin_phase.py`.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn spin_fit<'py>(
    py: Python<'py>,
    ptr: PyReadonlyArray1<'py, i64>,
    y: PyReadonlyArray1<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
    knot: PyReadonlyArray1<'py, i32>,
    frac: PyReadonlyArray1<'py, f64>,
    cell: PyReadonlyArray1<'py, i32>,
    x: PyReadonlyArray1<'py, f64>,
    prior: PyReadonlyArray1<'py, f64>,
    row: PyReadonlyArray1<'py, i32>,
    smooth: PyReadonlyArray2<'py, f64>,
    side: PyReadonlyArray1<'py, u8>,
    nknot: PyReadonlyArray1<'py, i64>,
    ncell: PyReadonlyArray1<'py, i64>,
    its: usize,
    bend: f64,
    start: f64,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let d = spin::Data {
        ptr: ptr.as_slice()?,
        y: y.as_slice()?,
        base: base.as_slice()?,
        knot: knot.as_slice()?,
        frac: frac.as_slice()?,
        cell: cell.as_slice()?,
        x: x.as_slice()?,
        prior: prior.as_slice()?,
        row: row.as_slice()?,
        side: side.as_slice()?,
        m: smooth.shape()[1],
        smooth: smooth.as_slice()?,
        nknot: nknot.as_slice()?,
        ncell: ncell.as_slice()?,
    };
    let (a, b, c) = py.allow_threads(|| spin::fit(&d, its, bend, start, threads));
    Ok((a.into_pyarray(py), b.into_pyarray(py), c.into_pyarray(py)))
}

#[pymodule]
fn _novasaur_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", novasaur_core::version())?;
    m.add_function(wrap_pyfunction!(pack_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(parse_thrift_page_header, m)?)?;
    m.add_function(wrap_pyfunction!(det_sincos, m)?)?;
    m.add_function(wrap_pyfunction!(det_atan2, m)?)?;
    m.add_function(wrap_pyfunction!(fit_linear, m)?)?;
    m.add_function(wrap_pyfunction!(det_solve, m)?)?;
    m.add_function(wrap_pyfunction!(unrotate_search, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_compress, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_decompress, m)?)?;
    m.add_function(wrap_pyfunction!(zstd_decompress_exact, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_frames, m)?)?;
    m.add_function(wrap_pyfunction!(decode_rle_bitpacked, m)?)?;
    m.add_function(wrap_pyfunction!(encode_numbers, m)?)?;
    m.add_function(wrap_pyfunction!(pco_compress, m)?)?;
    m.add_function(wrap_pyfunction!(pco_decompress, m)?)?;
    m.add_function(wrap_pyfunction!(pco_decompress_batch, m)?)?;
    m.add_function(wrap_pyfunction!(byte_unshuffle, m)?)?;
    m.add_function(wrap_pyfunction!(segmented_median, m)?)?;
    m.add_function(wrap_pyfunction!(argsort_f32, m)?)?;
    m.add_function(wrap_pyfunction!(lexsort_f32_u8, m)?)?;
    m.add_function(wrap_pyfunction!(encode_angle_words, m)?)?;
    m.add_function(wrap_pyfunction!(decode_angle_words, m)?)?;
    m.add_function(wrap_pyfunction!(encode_angles, m)?)?;
    m.add_function(wrap_pyfunction!(encode_colour_along, m)?)?;
    m.add_function(wrap_pyfunction!(encode_colour_across, m)?)?;
    m.add_function(wrap_pyfunction!(split_column, m)?)?;
    m.add_function(wrap_pyfunction!(encode_injection, m)?)?;
    m.add_function(wrap_pyfunction!(decode_injection, m)?)?;
    m.add_function(wrap_pyfunction!(encode_transit_ids, m)?)?;
    m.add_function(wrap_pyfunction!(decode_transit_ids, m)?)?;
    m.add_function(wrap_pyfunction!(code_row_group_colour, m)?)?;
    m.add_function(wrap_pyfunction!(row_nanmedian_f32, m)?)?;
    m.add_function(wrap_pyfunction!(error_offset_table, m)?)?;
    m.add_function(wrap_pyfunction!(predict_ccd_times, m)?)?;
    m.add_function(wrap_pyfunction!(encode_field_positions, m)?)?;
    m.add_function(wrap_pyfunction!(decode_field_positions, m)?)?;
    m.add_function(wrap_pyfunction!(encode_sky_mapper_positions, m)?)?;
    m.add_function(wrap_pyfunction!(decode_sky_mapper_positions, m)?)?;
    m.add_function(wrap_pyfunction!(det_exp2, m)?)?;
    m.add_function(wrap_pyfunction!(det_log2, m)?)?;
    m.add_function(wrap_pyfunction!(det_pow10, m)?)?;
    m.add_function(wrap_pyfunction!(det_asin, m)?)?;
    m.add_function(wrap_pyfunction!(det_hypot, m)?)?;
    m.add_function(wrap_pyfunction!(det_qr, m)?)?;
    m.add_function(wrap_pyfunction!(adaptive_encode, m)?)?;
    m.add_function(wrap_pyfunction!(spin_fit, m)?)?;
    m.add_class::<ResidualNet>()?;
    m.add_class::<DirectionCoder>()?;
    m.add_function(wrap_pyfunction!(adaptive_decode, m)?)?;
    sorting::register(m)?;
    fits::register(m)?;
    pages::register(m)?;
    angles::register(m)?;
    positions::register(m)?;
    pixel_clock::register(m)?;
    image_errors::register(m)?;
    colours::register(m)?;
    scan_frames::register(m)?;
    standard_centroid::register(m)?;
    standard_colours::register(m)?;
    standard_errors::register(m)?;
    standard_injection::register(m)?;
    standard_positions::register(m)?;
    standard_times::register(m)?;
    standard_windows::register(m)?;
    Ok(())
}
