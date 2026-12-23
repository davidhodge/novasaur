//! Stable sorts, ranks, groups and medians.

use crate::support::run_with_threads;
use numpy::ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline]
pub fn median_f64_inplace(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    if buf.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mid = n / 2;
    buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        buf[mid]
    } else {
        let hi = buf[mid];
        let lo = buf[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    }
}

pub fn segmented_median(arr: &[f64], cuts: &[i64], threads: usize) -> Vec<f64> {
    let n_seg = cuts.len().saturating_sub(1);
    let mut out = vec![0.0f64; n_seg];
    let compute = |i: usize| -> f64 {
        let s = cuts[i] as usize;
        let e = cuts[i + 1] as usize;
        let mut buf = arr[s..e].to_vec();
        median_f64_inplace(&mut buf)
    };
    if threads == 1 || n_seg < 256 {
        for i in 0..n_seg {
            out[i] = compute(i);
        }
    } else {
        run_with_threads(threads, || {
            out.par_iter_mut().enumerate().for_each(|(i, o)| *o = compute(i));
        });
    }
    out
}

#[inline(always)]
pub fn f32_sort_key(x: f32) -> u32 {
    if x.is_nan() {
        u32::MAX
    } else if x == 0.0 {
        0x8000_0000u32
    } else {
        let b = x.to_bits();
        if (b >> 31) != 0 {
            !b
        } else {
            b ^ 0x8000_0000u32
        }
    }
}

#[inline(always)]
pub fn f64_sort_key(x: f64) -> u64 {
    if x.is_nan() {
        u64::MAX
    } else if x == 0.0 {
        0x8000_0000_0000_0000u64
    } else {
        let b = x.to_bits();
        if (b >> 63) != 0 {
            !b
        } else {
            b ^ 0x8000_0000_0000_0000u64
        }
    }
}

fn to_indices(order: Vec<u32>) -> Vec<i64> {
    order.into_iter().map(i64::from).collect()
}

pub fn i64_sort_key(x: i64) -> u64 {
    (x as u64) ^ (1 << 63)
}

pub fn par_argsort_i64(arr: &[i64], _threads: usize) -> Vec<i64> {
    let keys: Vec<u64> = arr.iter().map(|&v| i64_sort_key(v)).collect();
    to_indices(radix_argsort(&keys))
}

pub fn argsort_f32(arr: &[f32], _threads: usize) -> Vec<i64> {
    let keys: Vec<u64> = arr.iter().map(|&v| f32_sort_key(v) as u64).collect();
    to_indices(radix_argsort(&keys))
}

pub fn lexsort_f32_u8(k1: &[f32], k2: &[u8], _threads: usize) -> Vec<i64> {
    let keys: Vec<u64> = k1.iter().zip(k2).map(|(&a, &b)| ((b as u64) << 32) | f32_sort_key(a) as u64).collect();
    to_indices(radix_argsort(&keys))
}

pub fn row_nanmedian_f32(mat: &[f32], n_cols: usize, threads: usize) -> Vec<f32> {
    let n_rows = if n_cols == 0 { 0 } else { mat.len() / n_cols };
    let mut out = vec![f32::NAN; n_rows];
    let compute_row = |row: &[f32]| -> f32 {
        let mut buf = [0.0f32; 16];
        let mut k = 0usize;
        for &v in row {
            if !v.is_nan() {
                buf[k] = v;
                k += 1;
            }
        }
        if k == 0 {
            return f32::NAN;
        }
        for i in 1..k {
            let x = buf[i];
            let mut j = i;
            while j > 0 && buf[j - 1].total_cmp(&x).is_gt() {
                buf[j] = buf[j - 1];
                j -= 1;
            }
            buf[j] = x;
        }
        if k % 2 == 1 {
            buf[k / 2]
        } else {
            0.5f32 * (buf[k / 2 - 1] + buf[k / 2])
        }
    };

    if threads == 1 || n_rows < 4096 {
        for i in 0..n_rows {
            out[i] = compute_row(&mat[i * n_cols..(i + 1) * n_cols]);
        }
    } else {
        run_with_threads(threads, || {
            out.par_iter_mut().zip(mat.par_chunks_exact(n_cols)).for_each(|(dst, row)| {
                *dst = compute_row(row);
            });
        });
    }
    out
}

/// Stable order of `keys`, by a radix sort that skips constant digits.
pub fn radix_argsort(keys: &[u64]) -> Vec<u32> {
    let n = keys.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    let (mut any, mut all) = (0_u64, u64::MAX);
    for &k in keys {
        any |= k;
        all &= k;
    }
    let varying = any & !all;
    if n < 2 || varying == 0 {
        return order;
    }
    if n < 256 {
        order.sort_by_key(|&i| keys[i as usize]);
        return order;
    }
    let mut pairs: Vec<(u64, u32)> = keys.iter().zip(0_u32..).map(|(&k, i)| (k, i)).collect();
    let mut scratch: Vec<(u64, u32)> = vec![(0, 0); n];
    let mut shift = varying.trailing_zeros();
    while shift < 64 && (varying >> shift) != 0 {
        shift += (varying >> shift).trailing_zeros();
        let left = 64 - (varying >> shift).leading_zeros();
        let width = left.min(11);
        let mask = (1_u64 << width) - 1;
        let mut starts = vec![0_u32; 1 << width];
        for &(k, _) in &pairs {
            starts[((k >> shift) & mask) as usize] += 1;
        }
        let mut total = 0;
        for s in starts.iter_mut() {
            total += std::mem::replace(s, total);
        }
        for &(k, i) in &pairs {
            let s = &mut starts[((k >> shift) & mask) as usize];
            scratch[*s as usize] = (k, i);
            *s += 1;
        }
        std::mem::swap(&mut pairs, &mut scratch);
        shift += width;
    }
    for (o, &(_, i)) in order.iter_mut().zip(&pairs) {
        *o = i;
    }
    order
}

/// `np.unique(keys, return_inverse=True)[1]` and the number of distinct keys.
pub fn rank_keys(keys: &[i64]) -> (Vec<u32>, usize) {
    let n = keys.len();
    if n == 0 {
        return (vec![], 0);
    }
    let (mut lo, mut hi) = (i64::MAX, i64::MIN);
    for &k in keys {
        lo = lo.min(k);
        hi = hi.max(k);
    }
    let span = hi.wrapping_sub(lo) as u64;
    if span < 64 * (4 * n as u64 + 65536) {
        // bitmap of present keys with a running count per word
        let words = (span / 64 + 1) as usize;
        let mut bits = vec![0_u64; words];
        for &k in keys {
            let d = (k - lo) as u64;
            bits[(d / 64) as usize] |= 1 << (d % 64);
        }
        let mut before = vec![0_u32; words];
        let mut total = 0_u32;
        for (b, &w) in before.iter_mut().zip(&bits) {
            *b = total;
            total += w.count_ones();
        }
        let ranks = keys
            .iter()
            .map(|&k| {
                let d = (k - lo) as u64;
                let w = (d / 64) as usize;
                before[w] + (bits[w] & ((1_u64 << (d % 64)) - 1)).count_ones()
            })
            .collect();
        return (ranks, total as usize);
    }
    let sortable: Vec<u64> = keys.iter().map(|&k| (k as u64) ^ (1 << 63)).collect();
    let order = radix_argsort(&sortable);
    let mut ranks = vec![0_u32; n];
    let mut rank = 0_u32;
    for w in 0..n {
        let i = order[w] as usize;
        if w > 0 && keys[order[w - 1] as usize] != keys[i] {
            rank += 1;
        }
        ranks[i] = rank;
    }
    (ranks, rank as usize + 1)
}

#[pyfunction]
fn dense_rank<'py>(py: Python<'py>, keys: PyReadonlyArray1<'py, i64>) -> PyResult<(Bound<'py, PyArray1<i64>>, usize)> {
    let keys = keys.as_slice()?;
    let (ranks, count) = py.allow_threads(|| {
        let (ranks, count) = rank_keys(keys);
        (ranks.into_iter().map(i64::from).collect::<Vec<_>>(), count)
    });
    Ok((Array1::from_vec(ranks).into_pyarray(py), count))
}

/// Stable ascending order of `keys`, least significant digit first. Digits that
/// are the same in every key cost nothing.
pub fn radix_order(keys: &[u64]) -> Vec<u32> {
    let n = keys.len();
    assert!(n < u32::MAX as usize);
    if n < 512 {
        let mut o: Vec<u32> = (0..n as u32).collect();
        o.sort_by_key(|&i| keys[i as usize]);
        return o;
    }
    let (lo, hi) = keys.iter().fold((u64::MAX, 0), |(a, b), &k| (a.min(k), b.max(k)));
    let bits = 64 - (hi - lo).leading_zeros() as usize;
    if bits == 0 {
        return (0..n as u32).collect();
    }
    let passes = bits.div_ceil(11);
    let width = bits.div_ceil(passes);
    let size = 1usize << width;
    let mask = (size - 1) as u64;
    let mut hist = vec![0u32; size * passes];
    for &k in keys {
        let k = k - lo;
        for p in 0..passes {
            hist[p * size + ((k >> (p * width)) & mask) as usize] += 1;
        }
    }
    let mut a: Vec<(u64, u32)> = keys.iter().enumerate().map(|(i, &k)| (k - lo, i as u32)).collect();
    let mut b: Vec<(u64, u32)> = vec![(0, 0); n];
    for p in 0..passes {
        let h = &mut hist[p * size..(p + 1) * size];
        if h.iter().any(|&c| c as usize == n) {
            continue;
        }
        let mut at = 0u32;
        for c in h.iter_mut() {
            let k = *c;
            *c = at;
            at += k;
        }
        for &(k, i) in &a {
            let d = &mut h[((k >> (p * width)) & mask) as usize];
            // SAFETY: the histogram counts these same digits, so every slot is below n.
            unsafe { *b.get_unchecked_mut(*d as usize) = (k, i) };
            *d += 1;
        }
        std::mem::swap(&mut a, &mut b);
    }
    a.into_iter().map(|(_, i)| i).collect()
}

/// Map signed keys to unsigned keys in the same order.
#[inline(always)]
pub fn flip(x: i64) -> u64 {
    x as u64 ^ (1 << 63)
}

/// Unsigned keys that sort like a NumPy array: -0.0 equals 0.0 and NaN is last.
fn sort_keys(x: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(a) = x.extract::<PyReadonlyArray1<i64>>() {
        return Ok(a.as_slice()?.iter().map(|&v| flip(v)).collect());
    }
    if let Ok(a) = x.extract::<PyReadonlyArray1<i32>>() {
        return Ok(a.as_slice()?.iter().map(|&v| flip(v as i64)).collect());
    }
    let float = |v: f64| {
        let b = (v + 0.0).to_bits();
        if v.is_nan() {
            u64::MAX
        } else if b >> 63 != 0 {
            !b
        } else {
            b | 1 << 63
        }
    };
    if let Ok(a) = x.extract::<PyReadonlyArray1<f64>>() {
        return Ok(a.as_slice()?.iter().map(|&v| float(v)).collect());
    }
    let a = x.extract::<PyReadonlyArray1<f32>>()?;
    Ok(a.as_slice()?.iter().map(|&v| float(v as f64)).collect())
}

/// Equal to `numpy.argsort(keys, kind="stable")` for i32, i64, f32 and f64.
#[pyfunction]
pub fn argsort<'py>(py: Python<'py>, keys: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let k = sort_keys(keys)?;
    let o = py.allow_threads(|| radix_order(&k).into_iter().map(|i| i as i64).collect::<Vec<i64>>());
    Ok(o.into_pyarray(py))
}

/// Sorted distinct keys, first position, group number per element and group size.
pub fn group(keys: &[i64]) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let n = keys.len();
    let (mut values, mut first, mut count) = (Vec::new(), Vec::new(), Vec::new());
    if n == 0 {
        return (values, first, Vec::new(), count);
    }
    let (lo, hi) = keys.iter().fold((i64::MAX, i64::MIN), |(a, b), &k| (a.min(k), b.max(k)));
    let span = (hi as i128 - lo as i128) as u128;
    let mut inverse = vec![0i64; n];
    if span < 4 * n as u128 + 65536 {
        let mut table = vec![(0u32, 0u32); span as usize + 1];
        for (i, &k) in keys.iter().enumerate() {
            let t = &mut table[(k - lo) as usize];
            if t.1 == 0 {
                t.0 = i as u32;
            }
            t.1 += 1;
        }
        for (k, t) in table.iter_mut().enumerate() {
            if t.1 != 0 {
                let id = values.len() as u32;
                values.push(lo + k as i64);
                first.push(t.0 as i64);
                count.push(t.1 as i64);
                t.0 = id;
            }
        }
        for (g, &k) in inverse.iter_mut().zip(keys) {
            *g = table[(k - lo) as usize].0 as i64;
        }
    } else {
        let u: Vec<u64> = keys.iter().map(|&k| flip(k)).collect();
        for i in radix_order(&u) {
            let i = i as usize;
            if values.last() != Some(&keys[i]) {
                values.push(keys[i]);
                first.push(i as i64);
                count.push(0);
            }
            *count.last_mut().unwrap() += 1;
            inverse[i] = values.len() as i64 - 1;
        }
    }
    (values, first, inverse, count)
}

/// `numpy.unique` with index, inverse and counts for i64 keys.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn unique<'py>(
    py: Python<'py>,
    keys: PyReadonlyArray1<'py, i64>,
) -> PyResult<(
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
)> {
    let k = keys.as_slice()?;
    let (v, f, i, c) = py.allow_threads(|| group(k));
    Ok((v.into_pyarray(py), f.into_pyarray(py), i.into_pyarray(py), c.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dense_rank, m)?)?;
    m.add_function(wrap_pyfunction!(argsort, m)?)?;
    m.add_function(wrap_pyfunction!(unique, m)?)?;
    Ok(())
}
