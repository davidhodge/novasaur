//! Several rows of the scan-angle prediction side by side.
//!
//! Every operation is the same IEEE-754 +, -, *, / in the same order as in the scalar
//! functions of `maths.rs`. The code is plain Rust over `[f64; N]`, so arm64 (NEON) and
//! x86-64 (SSE2) compile it as is, and x86-64 also gets an AVX2 copy chosen at run time.
//! Rust never fuses a multiply and an add.

use crate::angles;
use crate::maths::{det_sincos_scalar, DEG2RAD, RAD2DEG};

/// Compile `$name` once for the baseline target and once for AVX2, then dispatch.
macro_rules! multiversion {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:ident) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn wide($($arg: $ty),*) $(-> $ret)? { $body($($arg),*) }
                if avx2() {
                    // SAFETY: the feature was detected on this processor.
                    return unsafe { wide($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn avx2() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::env::var_os("NOVASAUR_NO_AVX2").is_none())
}

// Fastest of 8, 16 and 32 on an M5 Max. 32 won on x86 with AVX2.
const N: usize = if cfg!(target_arch = "aarch64") { 16 } else { 32 };

type F = [f64; N];

macro_rules! lanes {
    ($l:ident => $e:expr) => {{
        let mut o = [0.0f64; N];
        let mut $l = 0;
        while $l < N {
            o[$l] = $e;
            $l += 1;
        }
        o
    }};
}

#[inline(always)]
fn load(s: &[f64], i: usize) -> F {
    s[i..i + N].try_into().unwrap()
}

/// Gaussian elimination with partial pivoting on N independent 8x8 systems.
/// Matches `det_solve_const::<8, 64>` for systems without NaN. The caller
/// recomputes a lane with the scalar kernel if its result is not finite, which
/// covers every NaN because a NaN row always reaches back substitution.
#[inline(always)]
fn solve8(a: &mut [[F; 8]; 8], b: &mut [F; 8]) -> [F; 2] {
    for col in 0..8 {
        let mut best = lanes!(l => a[col][col][l].abs());
        for row in col + 1..8 {
            let v = lanes!(l => a[row][col][l].abs());
            let mut any = false;
            for l in 0..N {
                any |= v[l] > best[l];
            }
            if !any {
                continue;
            }
            // Swapping each new maximum into the pivot row as it is found would
            // reorder the other rows, so only remember the maximum here.
            best = lanes!(l => if v[l] > best[l] { v[l] } else { best[l] });
        }
        // First row that holds the maximum is the row the scalar search keeps.
        let mut open = [true; N];
        for l in 0..N {
            open[l] = a[col][col][l].abs() != best[l];
        }
        if open.iter().any(|&x| x) {
            for row in col + 1..8 {
                let mut hit = [false; N];
                let mut any = false;
                for l in 0..N {
                    hit[l] = open[l] && a[row][col][l].abs() == best[l];
                    any |= hit[l];
                }
                if !any {
                    continue;
                }
                for l in 0..N {
                    open[l] &= !hit[l];
                }
                let (top, bottom) = a.split_at_mut(row);
                for k in col..8 {
                    let (x, y) = (top[col][k], bottom[0][k]);
                    top[col][k] = lanes!(l => if hit[l] { y[l] } else { x[l] });
                    bottom[0][k] = lanes!(l => if hit[l] { x[l] } else { y[l] });
                }
                let (x, y) = (b[col], b[row]);
                b[col] = lanes!(l => if hit[l] { y[l] } else { x[l] });
                b[row] = lanes!(l => if hit[l] { x[l] } else { y[l] });
            }
        }
        let (top, bottom) = a.split_at_mut(col + 1);
        let pivot = &top[col];
        let rhs = b[col];
        for (d, line) in bottom.iter_mut().enumerate() {
            let factor = lanes!(l => line[col][l] / pivot[col][l]);
            for k in col + 1..8 {
                let (x, p) = (line[k], pivot[k]);
                line[k] = lanes!(l => x[l] - factor[l] * p[l]);
            }
            let x = b[col + 1 + d];
            b[col + 1 + d] = lanes!(l => x[l] - factor[l] * rhs[l]);
        }
    }
    let mut sol = [[0.0f64; N]; 8];
    for row in (0..8).rev() {
        let mut s = b[row];
        for col in row + 1..8 {
            s = lanes!(l => s[l] - a[row][col][l] * sol[col][l]);
        }
        sol[row] = lanes!(l => s[l] / a[row][row][l]);
    }
    [sol[0], sol[1]]
}

const TAN_PI_8: f64 = 0.41421356237309503;

const PI_4: f64 = 0.7853981633974483;

const PI_2: f64 = 1.5707963267948966;

const PI: f64 = 3.141592653589793;

/// `det_atan2_scalar` for finite arguments that are not both zero.
#[inline(always)]
pub fn atan2_lanes(y: &F, x: &F) -> F {
    let ay = lanes!(l => y[l].abs());
    let ax = lanes!(l => x[l].abs());
    let num = lanes!(l => if ay[l] > ax[l] { ax[l] } else { ay[l] });
    let den = lanes!(l => if ay[l] > ax[l] { ay[l] } else { ax[l] });
    let t = lanes!(l => num[l] / den[l]);
    let un = lanes!(l => if t[l] > TAN_PI_8 { t[l] - 1.0 } else { t[l] });
    let ud = lanes!(l => if t[l] > TAN_PI_8 { t[l] + 1.0 } else { 1.0 });
    let u = lanes!(l => un[l] / ud[l]);
    let u2 = lanes!(l => u[l] * u[l]);
    let mut p = [1.0 / 41.0; N];
    let mut i = 20i32;
    while i > 0 {
        i -= 1;
        let sign = if i & 1 == 0 { 1.0 } else { -1.0 };
        let c = sign / (2 * i + 1) as f64;
        p = lanes!(l => c + u2[l] * p[l]);
    }
    let up = lanes!(l => u[l] * p[l]);
    let r = lanes!(l => if t[l] > TAN_PI_8 { PI_4 + up[l] } else { up[l] });
    let r = lanes!(l => if ay[l] > ax[l] { PI_2 - r[l] } else { r[l] });
    let r = lanes!(l => if x[l] < 0.0 { PI - r[l] } else { r[l] });
    lanes!(l => if y[l] < 0.0 { -r[l] } else { r[l] })
}

const INV_PIO2: f64 = 0.6366197723675814;

const PIO2_1: f64 = f64::from_bits(0x3ff9_21fb_5440_0000);

const PIO2_1T: f64 = f64::from_bits(0x3dd0_b461_1a62_6331);

const S1: f64 = -1.66666666666666324348e-01;

const S2: f64 = 8.33333333332248946124e-03;

const S3: f64 = -1.98412698298579493134e-04;

const S4: f64 = 2.75573137070700676789e-06;

const S5: f64 = -2.50507602534068634195e-08;

const S6: f64 = 1.58969099521155010221e-10;

const C1: f64 = 4.16666666666666019037e-02;

const C2: f64 = -1.38888888888741095749e-03;

const C3: f64 = 2.48015872894767294178e-05;

const C4: f64 = -2.75573143513906633035e-07;

const C5: f64 = 2.08757232129817482790e-09;

const C6: f64 = -1.13596475577881948265e-11;

/// `det_sincos_scalar` for |x| < 2^50, where the quadrant fits the arithmetic below.
#[inline(always)]
pub fn sincos_lanes(x: &F) -> (F, F) {
    let k = lanes!(l => (x[l] * INV_PIO2).round_ties_even());
    let t = lanes!(l => x[l] - k[l] * PIO2_1);
    let w = lanes!(l => k[l] * PIO2_1T);
    let y0 = lanes!(l => t[l] - w[l]);
    let y1 = lanes!(l => (t[l] - y0[l]) - w[l]);
    let z = lanes!(l => y0[l] * y0[l]);
    let v = lanes!(l => z[l] * y0[l]);
    let rs = lanes!(l => S2 + z[l] * (S3 + z[l] * (S4 + z[l] * (S5 + z[l] * S6))));
    let sr = lanes!(l => y0[l] - ((z[l] * (0.5 * y1[l] - v[l] * rs[l]) - y1[l]) - v[l] * S1));
    let rc = lanes!(l => z[l] * (C1 + z[l] * (C2 + z[l] * (C3 + z[l] * (C4 + z[l] * (C5 + z[l] * C6))))));
    let hz = lanes!(l => 0.5 * z[l]);
    let wc = lanes!(l => 1.0 - hz[l]);
    let cr = lanes!(l => wc[l] + (((1.0 - wc[l]) - hz[l]) + (z[l] * rc[l] - y0[l] * y1[l])));
    // k is a whole number, so adding 2^52 + 2^51 leaves k mod 4 in the low bits.
    let q: [u64; N] = std::array::from_fn(|l| (k[l] + 6755399441055744.0).to_bits());
    let mut s = [0.0f64; N];
    let mut c = [0.0f64; N];
    for l in 0..N {
        let odd = 0u64.wrapping_sub(q[l] & 1);
        let (sb, cb) = (sr[l].to_bits(), cr[l].to_bits());
        let ss = (sb & !odd) | (cb & odd);
        let cc = (cb & !odd) | (sb & odd);
        s[l] = f64::from_bits(ss ^ ((q[l] & 2) << 62));
        c[l] = f64::from_bits(cc ^ (((q[l] ^ (q[l] << 1)) & 2) << 62));
    }
    (s, c)
}

const SINCOS_LIMIT: f64 = 1.0e9;

#[inline(always)]
fn sincos_body(xs: &[f64], s: &mut [f64], c: &mut [f64]) {
    let whole = xs.len() / N * N;
    let mut i = 0;
    while i < whole {
        let x = load(xs, i);
        let mut near = true;
        for l in 0..N {
            near &= x[l].abs() < SINCOS_LIMIT;
        }
        if near {
            let (a, b) = sincos_lanes(&x);
            s[i..i + N].copy_from_slice(&a);
            c[i..i + N].copy_from_slice(&b);
        } else {
            for l in i..i + N {
                (s[l], c[l]) = det_sincos_scalar(xs[l]);
            }
        }
        i += N;
    }
    for l in whole..xs.len() {
        (s[l], c[l]) = det_sincos_scalar(xs[l]);
    }
}

multiversion! {
    /// Bit-identical to calling `det_sincos_scalar` on each element.
    pub fn sincos_into(xs: &[f64], s: &mut [f64], c: &mut [f64]) = sincos_body
}

/// Everything one dyadic level needs, with the already decoded grid stored
/// contiguously: grid point `j` is observation `j * piece`.
pub struct Level<'a> {
    pub tm_grid: &'a [i64],
    pub wx: &'a [f64],
    pub wy: &'a [f64],
    pub wz: &'a [f64],
    /// Observation index of target r is `offset + r * piece`.
    pub offset: usize,
    pub piece: usize,
    pub j_max: usize,
    pub tm: &'a [i64],
    pub row: &'a [u32],
    pub p: &'a [f64],
    pub q: &'a [f64],
}

/// One block of N targets whose first support points are `jb[l]`.
#[inline(always)]
fn predict_block(v: &Level, first: usize, jb: &[usize; N]) -> (F, [[F; 3]; 2]) {
    let mut px = [[0.0f64; N]; 3];
    let mut qx = [[0.0f64; N]; 3];
    let mut tx = [0i64; N];
    for l in 0..N {
        let xr = v.offset + (first + l) * v.piece;
        tx[l] = v.tm[xr];
        let b = v.row[xr] as usize * 3;
        for a in 0..3 {
            px[a][l] = v.p[b + a];
            qx[a][l] = v.q[b + a];
        }
    }
    let run = jb[N - 1] == jb[0] + N - 1;
    let grid = |s: &[f64], k: usize| -> F {
        if run {
            load(s, jb[0] + k)
        } else {
            lanes!(l => s[jb[l] + k])
        }
    };
    let mut dy = [[0.0f64; N]; 12];
    let mut max_dy = [1.0e-6f64; N];
    for k in 0..12 {
        let near: [i64; N] = if run {
            v.tm_grid[jb[0] + k..jb[0] + k + N].try_into().unwrap()
        } else {
            std::array::from_fn(|l| v.tm_grid[jb[l] + k])
        };
        dy[k] = lanes!(l => (near[l] - tx[l]) as f64 * 1.0e-9);
        let av = lanes!(l => dy[k][l].abs());
        max_dy = lanes!(l => if av[l] > max_dy[l] { av[l] } else { max_dy[l] });
    }
    for d in dy.iter_mut() {
        *d = lanes!(l => d[l] / max_dy[l]);
    }
    let m = [grid(v.wx, 6), grid(v.wy, 6), grid(v.wz, 6)];
    let e0 = [
        lanes!(l => px[1][l] * qx[2][l] - px[2][l] * qx[1][l]),
        lanes!(l => px[2][l] * qx[0][l] - px[0][l] * qx[2][l]),
        lanes!(l => px[0][l] * qx[1][l] - px[1][l] * qx[0][l]),
    ];
    let e1 = [
        lanes!(l => e0[1][l] * m[2][l] - e0[2][l] * m[1][l]),
        lanes!(l => e0[2][l] * m[0][l] - e0[0][l] * m[2][l]),
        lanes!(l => e0[0][l] * m[1][l] - e0[1][l] * m[0][l]),
    ];
    let mut a = [[0.0f64; N]; 12];
    let mut b = [[0.0f64; N]; 12];
    let mut c = [[0.0f64; N]; 12];
    let mut scale = [1.0e-12f64; N];
    for k in 0..12 {
        let (x, y, z) = (grid(v.wx, k), grid(v.wy, k), grid(v.wz, k));
        b[k] = lanes!(l => (x[l] * e1[0][l] + y[l] * e1[1][l]) + z[l] * e1[2][l]);
        a[k] = lanes!(l => (x[l] * m[0][l] + y[l] * m[1][l]) + z[l] * m[2][l]);
        c[k] = lanes!(l => (x[l] * e0[0][l] + y[l] * e0[1][l]) + z[l] * e0[2][l]);
        let ac = lanes!(l => c[k][l].abs());
        scale = lanes!(l => if ac[l] > scale[l] { ac[l] } else { scale[l] });
    }
    for x in c.iter_mut() {
        *x = lanes!(l => x[l] / scale[l]);
    }
    let mut gram = [[[0.0f64; N]; 8]; 8];
    let mut rhs = [[0.0f64; N]; 8];
    for k in 0..12 {
        let d = &dy[k];
        let mut u = [1.0f64; N];
        let mut mk = [[0.0f64; N]; 8];
        for dp in 0..4 {
            mk[2 * dp] = lanes!(l => a[k][l] * u[l]);
            mk[2 * dp + 1] = lanes!(l => c[k][l] * u[l]);
            if dp < 3 {
                u = lanes!(l => u[l] * d[l]);
            }
        }
        for i in 0..8 {
            let mi = mk[i];
            for j in i..8 {
                let (g, mj) = (gram[i][j], mk[j]);
                gram[i][j] = lanes!(l => g[l] + mi[l] * mj[l]);
            }
            let r = rhs[i];
            rhs[i] = lanes!(l => r[l] - mi[l] * b[k][l]);
        }
    }
    for i in 0..8 {
        let g = gram[i][i];
        gram[i][i] = lanes!(l => g[l] + 1.0e-12);
        for j in i + 1..8 {
            gram[j][i] = gram[i][j];
        }
    }
    let [c0, c1] = solve8(&mut gram, &mut rhs);
    let c1 = lanes!(l => c1[l] / scale[l]);
    let z = [
        lanes!(l => (e1[0][l] + c0[l] * m[0][l]) + c1[l] * e0[0][l]),
        lanes!(l => (e1[1][l] + c0[l] * m[1][l]) + c1[l] * e0[1][l]),
        lanes!(l => (e1[2][l] + c0[l] * m[2][l]) + c1[l] * e0[2][l]),
    ];
    let zq = lanes!(l => (z[0][l] * qx[0][l] + z[1][l] * qx[1][l]) + z[2][l] * qx[2][l]);
    let zp = lanes!(l => (z[0][l] * px[0][l] + z[1][l] * px[1][l]) + z[2][l] * px[2][l]);
    let nzp = lanes!(l => -zp[l]);
    let ang = atan2_lanes(&zq, &nzp);
    (lanes!(l => ang[l] * RAD2DEG), [px, qx])
}

/// Decode targets `first..first + act.len()`, writing the angle and, if wanted,
/// the star direction in the scan frame that later levels interpolate.
#[inline(always)]
fn level_body(v: &Level, first: usize, err: &[i64], act: &mut [f64], w: Option<[&mut [f64]; 3]>) {
    let n = act.len();
    let mut w = w;
    let mut i = 0;
    while i + N <= n {
        let jb: [usize; N] = std::array::from_fn(|l| (first + i + l).saturating_sub(5).min(v.j_max));
        let (pred, [px, qx]) = predict_block(v, first + i, &jb);
        let mut good = true;
        for l in 0..N {
            good &= pred[l].abs() < f64::MAX;
        }
        let mut now = [0.0f64; N];
        if good {
            for l in 0..N {
                now[l] = f64::from_bits(pred[l].to_bits().wrapping_add(err[i + l] as u64));
            }
        } else {
            for l in 0..N {
                let p = predict_scalar(v, first + i + l, jb[l]);
                now[l] = f64::from_bits(p.to_bits().wrapping_add(err[i + l] as u64));
            }
        }
        act[i..i + N].copy_from_slice(&now);
        if let Some(w) = &mut w {
            let x = lanes!(l => now[l] * DEG2RAD);
            let mut near = true;
            for l in 0..N {
                near &= x[l].abs() < SINCOS_LIMIT;
            }
            let (s, c) = if near {
                sincos_lanes(&x)
            } else {
                let sc: [(f64, f64); N] = std::array::from_fn(|l| det_sincos_scalar(x[l]));
                (lanes!(l => sc[l].0), lanes!(l => sc[l].1))
            };
            for a in 0..3 {
                w[a][i..i + N].copy_from_slice(&lanes!(l => px[a][l] * s[l] + qx[a][l] * c[l]));
            }
        }
        i += N;
    }
    while i < n {
        let r = first + i;
        let p = predict_scalar(v, r, r.saturating_sub(5).min(v.j_max));
        act[i] = f64::from_bits(p.to_bits().wrapping_add(err[i] as u64));
        if let Some(w) = &mut w {
            let d = direction(act[i], v.row[v.offset + r * v.piece] as usize, v.p, v.q);
            for a in 0..3 {
                w[a][i] = d[a];
            }
        }
        i += 1;
    }
}

multiversion! {
    pub fn level_decode(v: &Level, first: usize, err: &[i64], act: &mut [f64], w: Option<[&mut [f64]; 3]>) = level_body
}

/// Predict targets `first..first + out.len()` from grid values that are all known.
#[inline(always)]
fn predict_body(v: &Level, first: usize, out: &mut [f64]) {
    let whole = out.len() - out.len() % N;
    for i in (0..whole).step_by(N) {
        let jb: [usize; N] = std::array::from_fn(|l| (first + i + l).saturating_sub(5).min(v.j_max));
        let (pred, _) = predict_block(v, first + i, &jb);
        let mut good = true;
        for l in 0..N {
            good &= pred[l].abs() < f64::MAX;
        }
        if good {
            out[i..i + N].copy_from_slice(&pred);
        } else {
            for l in 0..N {
                out[i + l] = predict_scalar(v, first + i + l, jb[l]);
            }
        }
    }
    for i in whole..out.len() {
        let r = first + i;
        out[i] = predict_scalar(v, r, r.saturating_sub(5).min(v.j_max));
    }
}

multiversion! {
    pub fn level_predict(v: &Level, first: usize, out: &mut [f64]) = predict_body
}

#[inline(always)]
pub fn direction(act_deg: f64, row: usize, p: &[f64], q: &[f64]) -> [f64; 3] {
    let (s, c) = det_sincos_scalar(act_deg * DEG2RAD);
    let b = row * 3;
    [p[b] * s + q[b] * c, p[b + 1] * s + q[b + 1] * c, p[b + 2] * s + q[b + 2] * c]
}

/// Scalar reference path for block tails and non-finite systems. It feeds the
/// existing kernel a private copy of the twelve support points.
fn predict_scalar(v: &Level, r: usize, jb: usize) -> f64 {
    let xr = v.offset + r * v.piece;
    let b = v.row[xr] as usize * 3;
    let mut tm = [0i64; 13];
    let mut w = [0.0f64; 39];
    for k in 0..12 {
        tm[k] = v.tm_grid[jb + k];
        w[3 * k] = v.wx[jb + k];
        w[3 * k + 1] = v.wy[jb + k];
        w[3 * k + 2] = v.wz[jb + k];
    }
    tm[12] = v.tm[xr];
    angles::predict_spin_axis_row12(12, 0, 1, &[0; 13], &tm, &v.p[b..b + 3], &v.q[b..b + 3], &w)
}

// An extension module does not link as a test program without help. On macOS, run
// RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" cargo test -p novasaur-py
#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> Vec<f64> {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut v =
            vec![0.0, -0.0, 1.0, -1.0, 0.5, f64::NAN, f64::INFINITY, -f64::INFINITY, 1e-310, 1e300, f64::MIN_POSITIVE];
        for i in 0..200_003u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 11) as f64 / (1u64 << 53) as f64;
            v.push(match i % 5 {
                0 => f64::from_bits(x),
                1 => u * 2.0 - 1.0,
                2 => (u - 0.5) * 1.0e6,
                3 => u,
                _ => (u * 64.0).round() * 0.25 * std::f64::consts::PI - 8.0,
            });
        }
        v
    }

    #[test]
    fn lanes_match_scalar_kernels() {
        let x = samples();
        let n = x.len();
        let (mut s, mut c) = (vec![0.0; n], vec![0.0; n]);
        sincos_into(&x, &mut s, &mut c);
        let same = |p: f64, q: f64| p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan());
        for i in 0..n {
            let (es, ec) = det_sincos_scalar(x[i]);
            assert!(same(s[i], es) && same(c[i], ec), "sincos {:e}", x[i]);
        }
    }
}
