//! Elementary functions on four values at a time, bit for bit as in `maths.rs`.

use crate::maths::{det_atan2_scalar, det_sincos_scalar};

/// Compiles `$inner` a second time with AVX2 on x86-64 and picks at run time.
/// Other targets use their baseline (NEON on arm64). Neither version may
/// contract a multiply and an add, so both give the same bits.
macro_rules! dispatch {
    ($(#[$m:meta])* $vis:vis fn $name:ident = $inner:ident ( $($a:ident : $t:ty),* $(,)? ) $(-> $r:ty)?) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $vis fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn wide($($a: $t),*) $(-> $r)? { $inner($($a),*) }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi1")
                    && is_x86_feature_detected!("bmi2") && is_x86_feature_detected!("lzcnt")
                    && is_x86_feature_detected!("popcnt")
                {
                    return unsafe { wide($($a),*) };
                }
            }
            $inner($($a),*)
        }
    };
}

pub const LANES: usize = 4;

pub type Lane = [f64; LANES];

#[inline(always)]
pub fn lanes(f: impl Fn(usize) -> f64) -> Lane {
    [f(0), f(1), f(2), f(3)]
}

#[inline(always)]
pub fn pick(cond: bool, a: f64, b: f64) -> f64 {
    if cond {
        a
    } else {
        b
    }
}

/// `det_sincos_scalar` on four values. The quadrant is reduced as a float,
/// which equals the integer reduction only below 2^62 quarter turns. Larger,
/// infinite and NaN arguments take the scalar path.
#[inline(always)]
fn sincos4(x: Lane) -> (Lane, Lane) {
    use crate::maths::{C1, C2, C3, C4, C5, C6, INV_PIO2, PIO2_1, PIO2_1T, S1, S2, S3, S4, S5, S6};
    let k = lanes(|l| (x[l] * INV_PIO2).round_ties_even());
    let usual = |l: usize| k[l].abs() < 4611686018427387904.0;
    if !(usual(0) & usual(1) & usual(2) & usual(3)) {
        let r = x.map(det_sincos_scalar);
        return (lanes(|l| r[l].0), lanes(|l| r[l].1));
    }
    let t = lanes(|l| x[l] - k[l] * PIO2_1);
    let w = lanes(|l| k[l] * PIO2_1T);
    let y0 = lanes(|l| t[l] - w[l]);
    let y1 = lanes(|l| (t[l] - y0[l]) - w[l]);
    let z = lanes(|l| y0[l] * y0[l]);
    let v = lanes(|l| z[l] * y0[l]);
    let r_sin = lanes(|l| S2 + z[l] * (S3 + z[l] * (S4 + z[l] * (S5 + z[l] * S6))));
    let sr = lanes(|l| y0[l] - ((z[l] * (0.5 * y1[l] - v[l] * r_sin[l]) - y1[l]) - v[l] * S1));
    let r_cos = lanes(|l| z[l] * (C1 + z[l] * (C2 + z[l] * (C3 + z[l] * (C4 + z[l] * (C5 + z[l] * C6))))));
    let hz = lanes(|l| 0.5 * z[l]);
    let w_cos = lanes(|l| 1.0 - hz[l]);
    let cr = lanes(|l| w_cos[l] + (((1.0 - w_cos[l]) - hz[l]) + (z[l] * r_cos[l] - y0[l] * y1[l])));
    let q = lanes(|l| k[l] - (k[l] * 0.25).floor() * 4.0);
    let odd = |l: usize| (q[l] == 1.0) | (q[l] == 3.0);
    let s = lanes(|l| pick(odd(l), cr[l], sr[l]));
    let c = lanes(|l| pick(odd(l), sr[l], cr[l]));
    let s = lanes(|l| pick(q[l] >= 2.0, -s[l], s[l]));
    let c = lanes(|l| pick((q[l] == 1.0) | (q[l] == 2.0), -c[l], c[l]));
    (s, c)
}

/// `det_atan2_scalar` on four pairs.
#[inline(always)]
fn atan2_4(y: Lane, x: Lane) -> Lane {
    use crate::maths::{ATAN_C, PI, PI_2, PI_4, TAN_PI_8};
    let ay = lanes(|l| y[l].abs());
    let ax = lanes(|l| x[l].abs());
    let num = lanes(|l| pick(ay[l] > ax[l], ax[l], ay[l]));
    let den = lanes(|l| pick(ay[l] > ax[l], ay[l], ax[l]));
    let t = lanes(|l| pick(den[l] == 0.0, 0.0, num[l] / den[l]));
    let u = lanes(|l| pick(t[l] > TAN_PI_8, (t[l] - 1.0) / (t[l] + 1.0), t[l]));
    let u2 = lanes(|l| u[l] * u[l]);
    let mut p = [ATAN_C[20]; LANES];
    for &c in ATAN_C[..20].iter().rev() {
        p = lanes(|l| c + u2[l] * p[l]);
    }
    let r = lanes(|l| u[l] * p[l]);
    let r = lanes(|l| pick(t[l] > TAN_PI_8, PI_4 + r[l], r[l]));
    let r = lanes(|l| pick(ay[l] > ax[l], PI_2 - r[l], r[l]));
    let r = lanes(|l| pick(x[l] < 0.0, PI - r[l], r[l]));
    let r = lanes(|l| pick(y[l] < 0.0, -r[l], r[l]));
    let r = lanes(|l| pick((x[l] == 0.0) & (y[l] == 0.0), 0.0, r[l]));
    lanes(|l| pick((ax[l] < f64::INFINITY) & (ay[l] < f64::INFINITY), r[l], f64::NAN))
}

#[inline(always)]
fn sincos_inner(xs: &[f64], s: &mut [f64], c: &mut [f64]) {
    let mut at = 0;
    while at + LANES <= xs.len() {
        let (a, b) = sincos4(xs[at..at + LANES].try_into().unwrap());
        s[at..at + LANES].copy_from_slice(&a);
        c[at..at + LANES].copy_from_slice(&b);
        at += LANES;
    }
    for i in at..xs.len() {
        (s[i], c[i]) = det_sincos_scalar(xs[i]);
    }
}

dispatch!(pub fn sincos_into = sincos_inner(xs: &[f64], s: &mut [f64], c: &mut [f64]));

#[inline(always)]
fn atan2_inner(ys: &[f64], xs: &[f64], out: &mut [f64]) {
    let mut at = 0;
    while at + LANES <= xs.len() {
        let r = atan2_4(ys[at..at + LANES].try_into().unwrap(), xs[at..at + LANES].try_into().unwrap());
        out[at..at + LANES].copy_from_slice(&r);
        at += LANES;
    }
    for i in at..xs.len() {
        out[i] = det_atan2_scalar(ys[i], xs[i]);
    }
}

dispatch!(pub fn atan2_into = atan2_inner(ys: &[f64], xs: &[f64], out: &mut [f64]));

/// `libm::log2` for positive normal arguments, four at a time.
#[inline(always)]
fn log2_normal4(x: Lane) -> Lane {
    const IVLN2HI: f64 = f64::from_bits(0x3ff7_1547_6520_0000);
    const IVLN2LO: f64 = f64::from_bits(0x3de7_05fc_2eef_a200);
    const LG1: f64 = 6.666666666666735130e-01;
    const LG2: f64 = 3.999999999940941908e-01;
    const LG3: f64 = 2.857142874366239149e-01;
    const LG4: f64 = 2.222219843214978396e-01;
    const LG5: f64 = 1.818357216161805012e-01;
    const LG6: f64 = 1.531383769920937332e-01;
    const LG7: f64 = 1.479819860511658591e-01;
    // 2^52 plus a small integer holds that integer in its low bits
    const SHIFT: u64 = 0x4330_0000_0000_0000;
    let mut f = [0.0; LANES];
    let mut y = [0.0; LANES];
    for l in 0..LANES {
        let bits = x[l].to_bits();
        let high = (bits >> 32) + (0x3ff0_0000 - 0x3fe6_a09e);
        let reduced = (((high & 0x000f_ffff) + 0x3fe6_a09e) << 32) | (bits & 0xffff_ffff);
        f[l] = f64::from_bits(reduced) - 1.0;
        y[l] = f64::from_bits(SHIFT | (high >> 20)) - (4503599627370496.0 + 1023.0);
    }
    let hfsq = lanes(|l| 0.5 * f[l] * f[l]);
    let s = lanes(|l| f[l] / (2.0 + f[l]));
    let z = lanes(|l| s[l] * s[l]);
    let w = lanes(|l| z[l] * z[l]);
    let t1 = lanes(|l| w[l] * (LG2 + w[l] * (LG4 + w[l] * LG6)));
    let t2 = lanes(|l| z[l] * (LG1 + w[l] * (LG3 + w[l] * (LG5 + w[l] * LG7))));
    let r = lanes(|l| t2[l] + t1[l]);
    let hi = lanes(|l| f64::from_bits((f[l] - hfsq[l]).to_bits() & 0xffff_ffff_0000_0000));
    let lo = lanes(|l| f[l] - hi[l] - hfsq[l] + s[l] * (hfsq[l] + r[l]));
    let val_hi = lanes(|l| hi[l] * IVLN2HI);
    let val_lo = lanes(|l| (lo[l] + hi[l]) * IVLN2LO + lo[l] * IVLN2HI);
    let w = lanes(|l| y[l] + val_hi[l]);
    lanes(|l| (val_lo[l] + ((y[l] - w[l]) + val_hi[l])) + w[l])
}

#[inline(always)]
fn log2_4(x: Lane) -> Lane {
    let normal = |v: f64| (v >= f64::MIN_POSITIVE) & (v < f64::INFINITY);
    if normal(x[0]) & normal(x[1]) & normal(x[2]) & normal(x[3]) {
        log2_normal4(x)
    } else {
        x.map(libm::log2)
    }
}

#[inline(always)]
fn log2_inner(xs: &[f64], out: &mut [f64]) {
    let whole = xs.len() / LANES * LANES;
    for at in (0..whole).step_by(LANES) {
        out[at..at + LANES].copy_from_slice(&log2_4(xs[at..at + LANES].try_into().unwrap()));
    }
    for at in whole..xs.len() {
        out[at] = libm::log2(xs[at]);
    }
}

dispatch!(pub fn log2_into = log2_inner(xs: &[f64], out: &mut [f64]));
