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
