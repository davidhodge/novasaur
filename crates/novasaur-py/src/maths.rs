//! Elementary functions and small linear systems with the same bits on every processor.
//!
//! They use only +, -, *, / and `sqrt` in a fixed order, without fused multiply-add, or the
//! `libm` crate. System libraries differ in the last bit.

use crate::lanes::{atan2_into, log2_into, sincos_into};
use crate::support::run_with_threads;
use rayon::prelude::*;

#[allow(dead_code)]
pub const DEG2RAD: f64 = 0.017453292519943295;

pub const RAD2DEG: f64 = 57.29577951308232;

pub const CANON_NAN_F64: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

pub(crate) const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000); // 0x1.921fb54400000p+0

pub(crate) const PIO2_1T: f64 = f64::from_bits(0x3dd0_b461_1a62_6331); // 0x1.0b4611a626331p-34

pub(crate) const INV_PIO2: f64 = 0.6366197723675814;

pub(crate) const S1: f64 = -1.66666666666666324348e-01;

pub(crate) const S2: f64 = 8.33333333332248946124e-03;

pub(crate) const S3: f64 = -1.98412698298579493134e-04;

pub(crate) const S4: f64 = 2.75573137070700676789e-06;

pub(crate) const S5: f64 = -2.50507602534068634195e-08;

pub(crate) const S6: f64 = 1.58969099521155010221e-10;

pub(crate) const C1: f64 = 4.16666666666666019037e-02;

pub(crate) const C2: f64 = -1.38888888888741095749e-03;

pub(crate) const C3: f64 = 2.48015872894767294178e-05;

pub(crate) const C4: f64 = -2.75573143513906633035e-07;

pub(crate) const C5: f64 = 2.08757232129817482790e-09;

pub(crate) const C6: f64 = -1.13596475577881948265e-11;

pub(crate) const TAN_PI_8: f64 = 0.41421356237309503;

pub(crate) const PI_4: f64 = 0.7853981633974483;

pub(crate) const PI_2: f64 = 1.5707963267948966;

pub(crate) const PI: f64 = 3.141592653589793;

pub(crate) const ATAN_C: [f64; 21] = [
    1.0 / 1.0,
    -1.0 / 3.0,
    1.0 / 5.0,
    -1.0 / 7.0,
    1.0 / 9.0,
    -1.0 / 11.0,
    1.0 / 13.0,
    -1.0 / 15.0,
    1.0 / 17.0,
    -1.0 / 19.0,
    1.0 / 21.0,
    -1.0 / 23.0,
    1.0 / 25.0,
    -1.0 / 27.0,
    1.0 / 29.0,
    -1.0 / 31.0,
    1.0 / 33.0,
    -1.0 / 35.0,
    1.0 / 37.0,
    -1.0 / 39.0,
    1.0 / 41.0,
];

#[inline(always)]
pub fn det_sincos_scalar(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let k = (x * INV_PIO2).round_ties_even();
    let t = x - k * PIO2_1;
    let w = k * PIO2_1T;
    let y0 = t - w;
    let y1 = (t - y0) - w;
    let z = y0 * y0;
    let v = z * y0;
    let r_sin = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    let sr = y0 - ((z * (0.5 * y1 - v * r_sin) - y1) - v * S1);
    let r_cos = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    let hz = 0.5 * z;
    let w_cos = 1.0 - hz;
    let cr = w_cos + (((1.0 - w_cos) - hz) + (z * r_cos - y0 * y1));
    let q = (k as i64) & 3;
    match q {
        0 => (sr, cr),
        1 => (cr, -sr),
        2 => (-sr, -cr),
        _ => (-cr, sr),
    }
}

#[inline(always)]
pub fn det_atan2_scalar(y: f64, x: f64) -> f64 {
    if !(x.is_finite() && y.is_finite()) {
        return f64::NAN;
    }
    if x == 0.0 && y == 0.0 {
        return 0.0;
    }
    let ay = y.abs();
    let ax = x.abs();
    let swap = ay > ax;
    let (num, den) = if swap { (ax, ay) } else { (ay, ax) };
    let t = if den == 0.0 { 0.0 } else { num / den };
    let hi = t > TAN_PI_8;
    let u = if hi { (t - 1.0) / (t + 1.0) } else { t };
    let u2 = u * u;
    let mut p = ATAN_C[20];
    let mut i = 20usize;
    while i > 0 {
        i -= 1;
        p = ATAN_C[i] + u2 * p;
    }
    let mut r = if hi { PI_4 + u * p } else { u * p };
    if swap {
        r = PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        r = -r;
    }
    r
}

pub fn det_sincos_slice(xs: &[f64], threads: usize) -> (Vec<f64>, Vec<f64>) {
    let n = xs.len();
    let mut s = vec![0.0f64; n];
    let mut c = vec![0.0f64; n];
    if threads == 1 || n < 4096 {
        sincos_into(xs, &mut s, &mut c);
    } else {
        run_with_threads(threads, || {
            s.par_chunks_mut(4096)
                .zip(c.par_chunks_mut(4096))
                .zip(xs.par_chunks(4096))
                .for_each(|((s, c), x)| sincos_into(x, s, c));
        });
    }
    (s, c)
}

pub fn det_atan2_slice(ys: &[f64], xs: &[f64], threads: usize) -> Vec<f64> {
    let n = ys.len();
    let mut out = vec![0.0f64; n];
    if threads == 1 || n < 4096 {
        atan2_into(ys, xs, &mut out);
    } else {
        run_with_threads(threads, || {
            out.par_chunks_mut(4096)
                .zip(ys.par_chunks(4096))
                .zip(xs.par_chunks(4096))
                .for_each(|((o, y), x)| atan2_into(y, x, o));
        });
    }
    out
}

/// `det_solve_small` for a size known at compile time.
#[inline(always)]
pub fn det_solve_const<const M: usize, const MM: usize>(m_mat: &mut [f64; MM], rhs: &mut [f64; M], sol: &mut [f64; M]) {
    for col in 0..M {
        let mut piv = col;
        let mut best = m_mat[col * M + col].abs();
        for row in (col + 1)..M {
            let v = m_mat[row * M + col].abs();
            if v.is_nan() && !best.is_nan() {
                best = v;
                piv = row;
                break;
            }
            if v > best {
                best = v;
                piv = row;
            }
        }
        if piv != col {
            for k in col..M {
                m_mat.swap(col * M + k, piv * M + k);
            }
            rhs.swap(col, piv);
        }
        let diag = m_mat[col * M + col];
        for row in (col + 1)..M {
            let factor = m_mat[row * M + col] / diag;
            for k in (col + 1)..M {
                m_mat[row * M + k] = m_mat[row * M + k] - factor * m_mat[col * M + k];
            }
            rhs[row] = rhs[row] - factor * rhs[col];
        }
    }
    for row in (0..M).rev() {
        let mut s = rhs[row];
        for col in (row + 1)..M {
            s = s - m_mat[row * M + col] * sol[col];
        }
        sol[row] = s / m_mat[row * M + row];
    }
}

/// Gaussian elimination with partial pivoting. Zero pivots give zeros.
#[inline]
pub fn det_solve_small(m_mat: &mut [f64], rhs: &mut [f64], m: usize, sol: &mut [f64]) {
    for col in 0..m {
        let mut piv = col;
        let mut best = m_mat[col * m + col].abs();
        for row in (col + 1)..m {
            let v = m_mat[row * m + col].abs();
            // As numpy.argmax: the first NaN wins, otherwise the first largest value.
            if v.is_nan() && !best.is_nan() {
                best = v;
                piv = row;
                break;
            }
            if v > best {
                best = v;
                piv = row;
            }
        }
        if piv != col {
            for k in col..m {
                m_mat.swap(col * m + k, piv * m + k);
            }
            rhs.swap(col, piv);
        }
        let diag = m_mat[col * m + col];
        for row in (col + 1)..m {
            let factor = m_mat[row * m + col] / diag;
            for k in (col + 1)..m {
                m_mat[row * m + k] = m_mat[row * m + k] - factor * m_mat[col * m + k];
            }
            rhs[row] = rhs[row] - factor * rhs[col];
        }
    }
    for row in (0..m).rev() {
        let mut s = rhs[row];
        for col in (row + 1)..m {
            s = s - m_mat[row * m + col] * sol[col];
        }
        sol[row] = s / m_mat[row * m + row];
    }
}

pub fn det_solve_batch(a: &[f64], b: &[f64], n_rows: usize, m: usize, threads: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * m];
    let mm = m * m;
    let solve_row = |r: usize, sol: &mut [f64]| {
        let mut mat = a[r * mm..(r + 1) * mm].to_vec();
        let mut rhs = b[r * m..(r + 1) * m].to_vec();
        det_solve_small(&mut mat, &mut rhs, m, sol);
    };
    if threads == 1 || n_rows < 256 {
        for r in 0..n_rows {
            solve_row(r, &mut out[r * m..(r + 1) * m]);
        }
    } else {
        run_with_threads(threads, || {
            out.par_chunks_mut(m).enumerate().for_each(|(r, sol)| solve_row(r, sol));
        });
    }
    out
}

#[inline]
fn det_unary_slice(xs: &[f64], threads: usize, f: fn(f64) -> f64) -> Vec<f64> {
    let n = xs.len();
    let mut out = vec![0.0f64; n];
    if threads == 1 || n < 4096 {
        for i in 0..n {
            out[i] = f(xs[i]);
        }
    } else {
        run_with_threads(threads, || {
            out.par_iter_mut().zip(xs.par_iter()).for_each(|(o, &x)| *o = f(x));
        });
    }
    out
}

pub fn det_exp2_slice(xs: &[f64], threads: usize) -> Vec<f64> {
    det_unary_slice(xs, threads, libm::exp2)
}

pub fn det_log2_slice(xs: &[f64], threads: usize) -> Vec<f64> {
    let n = xs.len();
    let mut out = vec![0.0f64; n];
    if threads == 1 || n < 4096 {
        log2_into(xs, &mut out);
    } else {
        run_with_threads(threads, || {
            out.par_chunks_mut(4096).zip(xs.par_chunks(4096)).for_each(|(o, x)| log2_into(x, o));
        });
    }
    out
}

fn pow10_scalar(x: f64) -> f64 {
    libm::pow(10.0, x)
}

pub fn det_pow10_slice(xs: &[f64], threads: usize) -> Vec<f64> {
    det_unary_slice(xs, threads, pow10_scalar)
}

pub fn det_asin_slice(xs: &[f64], threads: usize) -> Vec<f64> {
    det_unary_slice(xs, threads, libm::asin)
}

pub fn det_hypot_slice(xs: &[f64], ys: &[f64], threads: usize) -> Vec<f64> {
    let n = xs.len();
    let mut out = vec![0.0f64; n];
    if threads == 1 || n < 4096 {
        for i in 0..n {
            out[i] = libm::hypot(xs[i], ys[i]);
        }
    } else {
        run_with_threads(threads, || {
            out.par_iter_mut().zip(xs.par_iter()).zip(ys.par_iter()).for_each(|((o, &x), &y)| *o = libm::hypot(x, y));
        });
    }
    out
}
