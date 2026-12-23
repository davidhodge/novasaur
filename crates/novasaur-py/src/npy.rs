//! NumPy's own order of operations, for predictions that used to run in NumPy.
//!
//! The packets of the default level were defined by NumPy code. Elementwise operations
//! round the same in both, but reductions do not add in source order: a sum along a
//! contiguous axis is pairwise, `reduceat` keeps the first element apart, and
//! `maximum` and `clip` pass NaN on. These helpers repeat each of those rules.

/// `pairwise_sum` of NumPy's float loops: blocks of eight accumulators, halves above 128.
pub fn pairwise<I: Fn(usize) -> f64>(n: usize, at: &I, start: usize) -> f64 {
    if n < 8 {
        let mut res = -0.0;
        for i in 0..n {
            res += at(start + i);
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        for (k, v) in r.iter_mut().enumerate() {
            *v = at(start + k);
        }
        let mut i = 8;
        while i < n - (n % 8) {
            for (k, v) in r.iter_mut().enumerate() {
                *v += at(start + i + k);
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += at(start + i);
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(n2, at, start) + pairwise(n - n2, at, start + n2)
    }
}

/// `np.sum` of a slice, or of a contiguous row.
pub fn sum(x: &[f64]) -> f64 {
    0.0 + pairwise(x.len(), &|i| x[i], 0)
}

/// `np.mean` of a slice.
pub fn mean(x: &[f64]) -> f64 {
    sum(x) / x.len() as f64
}

/// One segment of `np.add.reduceat`: the first value, then the pairwise sum of the rest.
pub fn reduceat_segment<I: Fn(usize) -> f64>(start: usize, stop: usize, at: &I) -> f64 {
    let first = at(start);
    first + pairwise(stop - start - 1, at, start + 1)
}

/// `np.bincount(group, weights)`: a sum per group in row order, starting at zero.
pub fn bincount(group: &[usize], weights: impl Fn(usize) -> f64, count: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; count];
    for (i, &g) in group.iter().enumerate() {
        out[g] += weights(i);
    }
    out
}

/// `np.maximum`: NaN wins.
#[inline(always)]
pub fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() {
        b
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `np.minimum`: NaN wins.
#[inline(always)]
pub fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() {
        b
    } else if a <= b {
        a
    } else {
        b
    }
}

/// `np.clip` of floats: `minimum(maximum(x, lo), hi)`.
#[inline(always)]
pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    minimum(maximum(x, lo), hi)
}

/// `np.rint`: to the nearest integer, ties to even.
#[inline(always)]
pub fn rint(x: f64) -> f64 {
    x.round_ties_even()
}

/// `np.argsort(x, kind="stable")` of integers.
pub fn argsort_i64(x: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by_key(|&i| x[i]);
    order
}

/// `np.argmax` of booleans: the first true, or 0.
pub fn first_true(row: &[u8], order: &[usize]) -> usize {
    order.iter().position(|&k| row[k] != 0).unwrap_or(0)
}

/// `central_ccd`: the valid CCD nearest to the middle of the field.
pub const CENTRAL_ORDER: [usize; 10] = [4, 3, 5, 2, 6, 1, 7, 8, 9, 0];

pub fn central_ccd(row: &[u8]) -> usize {
    CENTRAL_ORDER[first_true(row, &CENTRAL_ORDER)]
}

/// The passes of `windows.halving`: every 128th row, then the rows halfway between known ones.
pub struct Pass {
    pub j: Vec<usize>,
    /// Known neighbours below and above, absent in the first pass.
    pub near: Option<(Vec<usize>, Vec<usize>)>,
}

pub fn halving(count: usize) -> Vec<Pass> {
    let mut out = vec![Pass { j: (0..count).step_by(128).collect(), near: None }];
    for gap in [64usize, 32, 16, 8, 4, 2, 1] {
        let j: Vec<usize> = (gap..count).step_by(2 * gap).collect();
        // ``(count - 1) // (2 * gap) * (2 * gap)``. Without rows there is no pass to bound.
        let top = if count == 0 { 0 } else { (count - 1) / (2 * gap) * (2 * gap) };
        let l = j.iter().map(|&x| x - gap).collect();
        let h = j.iter().map(|&x| (x + gap).min(top)).collect();
        out.push(Pass { j, near: Some((l, h)) });
    }
    out
}

/// Row-wise cross product of two 3-vectors, as `np.cross`.
#[inline(always)]
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Sum of three terms along an axis: ``x.sum(1)`` of a row of three.
#[inline(always)]
pub fn sum3(a: f64, b: f64, c: f64) -> f64 {
    0.0 + ((a + b) + c)
}

/// Sort key of a float as NumPy orders them: -0.0 equals 0.0 and NaN comes last.
#[inline(always)]
pub fn float_key(v: f64) -> u64 {
    let b = (v + 0.0).to_bits();
    if v.is_nan() {
        u64::MAX
    } else if b >> 63 != 0 {
        !b
    } else {
        b | 1 << 63
    }
}

/// `np.argsort(x, kind="stable")` of floats.
pub fn argsort_f64(x: &[f64]) -> Vec<usize> {
    let keys: Vec<u64> = x.iter().map(|&v| float_key(v)).collect();
    crate::sorting::radix_order(&keys).into_iter().map(|i| i as usize).collect()
}

/// `np.median`: NaN if any value is NaN, else the middle value or the mean of the two.
pub fn median(x: &[f64]) -> f64 {
    let n = x.len();
    if n == 0 || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let mut buf = x.to_vec();
    let mid = n / 2;
    buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        0.0 + buf[mid]
    } else {
        let lo = buf[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (0.0 + (lo + buf[mid])) / 2.0
    }
}

/// `np.floor_divide` of floats, NumPy's `npy_floor_divide`.
pub fn floor_divide(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 && ((b < 0.0) != (m < 0.0)) {
        div -= 1.0;
    }
    if div != 0.0 {
        let mut floordiv = div.floor();
        if div - floordiv > 0.5 {
            floordiv += 1.0;
        }
        floordiv
    } else {
        0.0f64.copysign(a / b)
    }
}

/// `x.astype("i4")` on x86-64: out of range and NaN give i32::MIN.
#[inline(always)]
pub fn to_i32(x: f64) -> i32 {
    if x > -2147483649.0 && x < 2147483648.0 {
        x as i32
    } else {
        i32::MIN
    }
}

/// `x.astype("i2")`: the 32-bit conversion, cut to 16 bits.
#[inline(always)]
pub fn to_i16(x: f64) -> i16 {
    to_i32(x) as i16
}

/// `np.nan_to_num` of a float32.
#[inline(always)]
pub fn nan_to_num_f32(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else if x == f32::INFINITY {
        f32::MAX
    } else if x == f32::NEG_INFINITY {
        f32::MIN
    } else {
        x
    }
}

/// `streams.zigzag64` and its inverse.
#[inline(always)]
pub fn zigzag64(x: i64) -> u64 {
    ((x as u64) << 1) ^ ((x >> 63) as u64)
}

#[inline(always)]
pub fn unzigzag64(u: u64) -> i64 {
    ((u >> 1) ^ (u & 1).wrapping_neg()) as i64
}

/// `streams.zigzag16` and its inverse.
#[inline(always)]
pub fn zigzag16(x: i16) -> u16 {
    ((x as u16) << 1) ^ ((x >> 15) as u16)
}

#[inline(always)]
pub fn unzigzag16(u: u16) -> i16 {
    ((u >> 1) ^ (u & 1).wrapping_neg()) as i16
}

/// `sky.runs`: first row of each run of equal keys, and the run of every row.
pub fn runs(key: &[i64]) -> (Vec<usize>, Vec<usize>) {
    let mut starts = vec![0];
    let mut run = Vec::with_capacity(key.len());
    for i in 0..key.len() {
        if i > 0 && key[i] != key[i - 1] {
            starts.push(i);
        }
        run.push(starts.len() - 1);
    }
    (starts, run)
}

/// Python's `math.fsum`: the correctly rounded sum (CPython's algorithm).
pub fn fsum(x: impl Iterator<Item = f64>) -> Result<f64, String> {
    let mut p: Vec<f64> = Vec::new();
    let (mut special, mut inf_sum) = (0.0f64, 0.0f64);
    for item in x {
        let (mut v, save) = (item, item);
        let mut i = 0;
        for j in 0..p.len() {
            let mut y = p[j];
            if v.abs() < y.abs() {
                std::mem::swap(&mut v, &mut y);
            }
            let hi = v + y;
            let lo = y - (hi - v);
            if lo != 0.0 {
                p[i] = lo;
                i += 1;
            }
            v = hi;
        }
        p.truncate(i);
        if v != 0.0 {
            if !v.is_finite() {
                if save.is_finite() {
                    return Err("intermediate overflow in fsum".into());
                }
                if save.is_infinite() {
                    inf_sum += save;
                }
                special += save;
                p.clear();
            } else {
                p.push(v);
            }
        }
    }
    if special != 0.0 {
        if inf_sum.is_nan() {
            return Err("-inf + inf in fsum".into());
        }
        return Ok(special);
    }
    let mut hi = 0.0f64;
    let mut n = p.len();
    if n > 0 {
        n -= 1;
        hi = p[n];
        let mut lo = 0.0f64;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = p[n];
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        if n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
            }
        }
    }
    Ok(hi)
}

/// `np.median` of integers: the middle value or the mean of the two, as a float.
pub fn median_i64(x: &[i64]) -> f64 {
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut buf = x.to_vec();
    let mid = n / 2;
    buf.select_nth_unstable(mid);
    if n % 2 == 1 {
        0.0 + buf[mid] as f64
    } else {
        let lo = *buf[..mid].iter().max().unwrap();
        (0.0 + (lo as f64 + buf[mid] as f64)) / 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_sums_keep_order() {
        assert_eq!(sum(&[1.0e16, 1.0, -1.0e16]), 0.0);
        assert_eq!(sum(&[-0.0]).to_bits(), 0.0f64.to_bits());
        assert!(sum(&[]) == 0.0);
    }

    #[test]
    fn halving_covers_every_row_once() {
        for count in [0usize, 1, 2, 3, 127, 128, 129, 1000] {
            let mut seen = vec![0; count];
            for p in halving(count) {
                for &j in &p.j {
                    seen[j] += 1;
                }
            }
            assert!(seen.iter().all(|&s| s == 1));
        }
    }
}
