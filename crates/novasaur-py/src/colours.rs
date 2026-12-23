//! Colour factors of the image centres: calibration tables and their residuals.

use crate::maths::{det_solve_const, CANON_NAN_F64};
use crate::sorting::{f64_sort_key, i64_sort_key, median_f64_inplace, par_argsort_i64, radix_argsort, radix_order};
use crate::support::{blocks, run_with_threads, Out};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Robust quadratic fit of the three coefficients.
#[inline]
fn fit_quad_irls_one(xg: &[f64], yg: &[f64]) -> [f32; 3] {
    let n = xg.len();
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for &x in xg {
        if x < xmin {
            xmin = x;
        }
        if x > xmax {
            xmax = x;
        }
    }
    let xm = 0.5 * (xmin + xmax);
    let xr = (0.5 * (xmax - xmin)).max(1.0);

    let solve_weighted = |weights: Option<&[f64]>| -> [f64; 3] {
        let mut g = [0.0f64; 9];
        let mut rhs = [0.0f64; 3];
        for i in 0..n {
            let u = (xg[i] - xm) / xr;
            let u2 = u * u;
            let w2 = match weights {
                Some(ws) => ws[i] * ws[i],
                None => 1.0,
            };
            let yi = yg[i];
            let x0 = 1.0;
            let x1 = u;
            let x2 = u2;
            g[0] += w2 * x0 * x0;
            g[1] += w2 * x0 * x1;
            g[2] += w2 * x0 * x2;
            g[4] += w2 * x1 * x1;
            g[5] += w2 * x1 * x2;
            g[8] += w2 * x2 * x2;
            rhs[0] += w2 * x0 * yi;
            rhs[1] += w2 * x1 * yi;
            rhs[2] += w2 * x2 * yi;
        }
        g[3] = g[1];
        g[6] = g[2];
        g[7] = g[5];
        // A small ridge, for groups that cannot determine three coefficients.
        g[0] += 1e-15;
        g[4] += 1e-15;
        g[8] += 1e-15;
        let mut sol = [0.0f64; 3];
        det_solve_const::<3, 9>(&mut g, &mut rhs, &mut sol);
        for v in &mut sol {
            if !v.is_finite() {
                *v = 0.0;
            }
        }
        sol
    };

    let c1 = solve_weighted(None);
    let mut res = Vec::with_capacity(n);
    for i in 0..n {
        let u = (xg[i] - xm) / xr;
        let pred = c1[0] + u * c1[1] + (u * u) * c1[2];
        res.push((yg[i] - pred).abs());
    }
    let mut res_copy = res.clone();
    let mr = median_f64_inplace(&mut res_copy).max(1e-7);
    let thresh = 3.0 * mr;
    let mut w = Vec::with_capacity(n);
    for &r in &res {
        if r <= thresh {
            w.push(1.0);
        } else {
            w.push(thresh / r.max(1e-12));
        }
    }
    let c2 = solve_weighted(Some(&w));
    [c2[0] as f32, c2[1] as f32, c2[2] as f32]
}

pub struct FitColorTablesOut {
    pub grp_coefs: Vec<f32>, // shape (n_grp, 3)
    pub cfg_coefs: Vec<f32>, // shape (n_cfg, 3)
    pub key_ok: Vec<i64>,    // shape (m_ok,)
    pub c0: Vec<f64>,
    pub c1: Vec<f64>,
    pub c2: Vec<f64>,
    pub xm_v: Vec<f64>,
    pub xr_v: Vec<f64>,
    pub has_fit: Vec<u8>,
}

#[inline]
fn build_color_groups_internal(
    ok: &[u8],
    tm_c: &[i64],
    fov_row: &[i64],
    g_c: &[i32],
    is_2d: &[u8],
    has_z: &[u8],
    threads: usize,
) -> (Vec<usize>, Vec<i64>, Vec<i64>, Vec<(i64, usize)>, Vec<usize>) {
    let mut ok_rows = Vec::new();
    let mut tb_min = i64::MAX;
    let mut tb_max = i64::MIN;
    for (i, &b) in ok.iter().enumerate() {
        if b != 0 {
            ok_rows.push(i);
            let tb = tm_c[i].div_euclid(10_000_000_000_000);
            if tb < tb_min {
                tb_min = tb;
            }
            if tb > tb_max {
                tb_max = tb;
            }
        }
    }
    let m_ok = ok_rows.len();
    if m_ok == 0 {
        return (ok_rows, Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let tb_span = (tb_max - tb_min) + 1;
    let mut cfg = Vec::with_capacity(m_ok);
    let mut key = Vec::with_capacity(m_ok);
    for &r in &ok_rows {
        let tb_rel = tm_c[r].div_euclid(10_000_000_000_000) - tb_min;
        let g_clip = g_c[r].clamp(0, 15) as i64;
        let i2d = if is_2d[r] != 0 { 1i64 } else { 0i64 };
        let hz = if has_z[r] != 0 { 1i64 } else { 0i64 };
        let cfg_k = ((fov_row[r] * 16 + g_clip) * 2 + i2d) * 2 + hz;
        let key_k = cfg_k * tb_span + tb_rel;
        cfg.push(cfg_k);
        key.push(key_k);
    }
    let _ = threads;
    let keys: Vec<u64> = key.iter().map(|&k| i64_sort_key(k)).collect();
    let pairs: Vec<(i64, usize)> = radix_argsort(&keys).into_iter().map(|k| (key[k as usize], k as usize)).collect();
    let mut cuts = Vec::with_capacity(2048);
    cuts.push(0usize);
    for i in 1..m_ok {
        if pairs[i].0 != pairs[i - 1].0 {
            cuts.push(i);
        }
    }
    cuts.push(m_ok);
    (ok_rows, key, cfg, pairs, cuts)
}

#[inline]
fn slice_xmin_xmax(xs: &[f64]) -> (f64, f64) {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for &x in xs {
        if x < xmin {
            xmin = x;
        }
        if x > xmax {
            xmax = x;
        }
    }
    let xm = 0.5 * (xmin + xmax);
    let xr = (0.5 * (xmax - xmin)).max(1.0);
    (xm, xr)
}

#[allow(clippy::too_many_arguments)]
pub fn fit_color_tables_rs(
    y_col: &[f32],
    x_col: &[f64],
    ok: &[u8],
    tm_c: &[i64],
    fov_row: &[i64],
    g_c: &[i32],
    is_2d: &[u8],
    has_z: &[u8],
    threads: usize,
) -> FitColorTablesOut {
    let n = y_col.len();
    let mut c0 = vec![0.0f64; n];
    let mut c1 = vec![0.0f64; n];
    let mut c2 = vec![0.0f64; n];
    let mut xm_v = vec![0.0f64; n];
    let mut xr_v = vec![1.0f64; n];
    let mut has_fit = vec![0u8; n];

    let (ok_rows, key, cfg, pairs, cuts) = build_color_groups_internal(ok, tm_c, fov_row, g_c, is_2d, has_z, threads);
    let m_ok = ok_rows.len();
    if m_ok == 0 {
        return FitColorTablesOut {
            grp_coefs: Vec::new(),
            cfg_coefs: Vec::new(),
            key_ok: Vec::new(),
            c0,
            c1,
            c2,
            xm_v,
            xr_v,
            has_fit,
        };
    }

    let mut rows_o = Vec::with_capacity(m_ok);
    let mut xs = Vec::with_capacity(m_ok);
    let mut ys = Vec::with_capacity(m_ok);
    let mut cfg_o = Vec::with_capacity(m_ok);
    for &(_, k) in &pairs {
        let r = ok_rows[k];
        rows_o.push(r);
        xs.push(x_col[r]);
        ys.push(y_col[r] as f64);
        cfg_o.push(cfg[k]);
    }

    let n_seg = cuts.len() - 1;
    let mut valid_segs: Vec<(usize, usize)> = Vec::with_capacity(n_seg);
    let mut small_mask = vec![false; m_ok];
    let mut any_small = false;
    for seg_i in 0..n_seg {
        let s_i = cuts[seg_i];
        let e_i = cuts[seg_i + 1];
        if e_i - s_i < 4 {
            small_mask[s_i..e_i].fill(true);
            any_small = true;
        } else {
            valid_segs.push((s_i, e_i));
        }
    }

    let n_valid = valid_segs.len();
    let mut grp_coefs = vec![0.0f32; n_valid * 3];
    if threads == 1 || n_valid < 128 {
        for (k_fit, &(s_i, e_i)) in valid_segs.iter().enumerate() {
            let cf4 = fit_quad_irls_one(&xs[s_i..e_i], &ys[s_i..e_i]);
            grp_coefs[k_fit * 3] = cf4[0];
            grp_coefs[k_fit * 3 + 1] = cf4[1];
            grp_coefs[k_fit * 3 + 2] = cf4[2];
        }
    } else {
        run_with_threads(threads, || {
            grp_coefs.par_chunks_mut(3).zip(valid_segs.par_iter()).for_each(|(dst, &(s_i, e_i))| {
                let cf4 = fit_quad_irls_one(&xs[s_i..e_i], &ys[s_i..e_i]);
                dst[0] = cf4[0];
                dst[1] = cf4[1];
                dst[2] = cf4[2];
            });
        });
    }

    for (k_fit, &(s_i, e_i)) in valid_segs.iter().enumerate() {
        let (xm, xr) = slice_xmin_xmax(&xs[s_i..e_i]);
        let cf0 = grp_coefs[k_fit * 3] as f64;
        let cf1 = grp_coefs[k_fit * 3 + 1] as f64;
        let cf2 = grp_coefs[k_fit * 3 + 2] as f64;
        for &rr in &rows_o[s_i..e_i] {
            c0[rr] = cf0;
            c1[rr] = cf1;
            c2[rr] = cf2;
            xm_v[rr] = xm;
            xr_v[rr] = xr;
            has_fit[rr] = 1;
        }
    }

    let mut cfg_coefs: Vec<f32> = Vec::new();
    if any_small {
        // Because key = cfg * tb_span + tb_rel with 0 <= tb_rel < tb_span,
        // cfg_o never decreases, so each configuration is one run.
        debug_assert!(cfg_o.windows(2).all(|w| w[0] <= w[1]));
        let mut cs_i = 0usize;
        while cs_i < m_ok {
            let cg = cfg_o[cs_i];
            let mut ce_i = cs_i + 1;
            while ce_i < m_ok && cfg_o[ce_i] == cg {
                ce_i += 1;
            }
            let has_small_in_cfg = small_mask[cs_i..ce_i].iter().any(|&b| b);
            if has_small_in_cfg && (ce_i - cs_i) >= 4 {
                let xg = &xs[cs_i..ce_i];
                let yg = &ys[cs_i..ce_i];
                let (xm, xr) = slice_xmin_xmax(xg);
                let cf4 = fit_quad_irls_one(xg, yg);
                cfg_coefs.extend_from_slice(&cf4);
                let cf0 = cf4[0] as f64;
                let cf1 = cf4[1] as f64;
                let cf2 = cf4[2] as f64;
                for idx in cs_i..ce_i {
                    if small_mask[idx] {
                        let rr = rows_o[idx];
                        c0[rr] = cf0;
                        c1[rr] = cf1;
                        c2[rr] = cf2;
                        xm_v[rr] = xm;
                        xr_v[rr] = xr;
                        has_fit[rr] = 1;
                    }
                }
            }
            cs_i = ce_i;
        }
    }

    FitColorTablesOut { grp_coefs, cfg_coefs, key_ok: key, c0, c1, c2, xm_v, xr_v, has_fit }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub fn solve_dx_obs_scalar(
    y_f4: f32,
    base_x: f64,
    c0: f64,
    c1: f64,
    c2: f64,
    xm: f64,
    xr: f64,
    vf: bool,
) -> (f64, f64) {
    let u = (base_x - xm) / xr;
    let p = (c0 + c1 * u) + (c2 * u) * u;
    let slope = (c1 + (2.0 * c2) * u) / xr;
    let y8 = y_f4 as f64;
    let mut dx = if vf && slope.abs() > 5.0e-5 { (y8 - p) / slope } else { CANON_NAN_F64 };
    if !(dx.abs() < 20.0) {
        dx = CANON_NAN_F64;
    }
    let dx_clean = if dx.is_nan() { 0.0 } else { dx };
    let u2 = ((base_x + dx_clean) - xm) / xr;
    let p2 = (c0 + c1 * u2) + (c2 * u2) * u2;
    let slope2 = (c1 + (2.0 * c2) * u2) / xr;
    let step2 = if dx.is_finite() && slope2.abs() > 5.0e-5 { (y8 - p2) / slope2 } else { 0.0 };
    if dx.is_finite() && step2.abs() < 5.0 {
        dx += step2;
    }
    if !(dx.abs() < 20.0) {
        dx = CANON_NAN_F64;
    }
    (dx, slope)
}

#[inline(always)]
pub fn f32_to_ord_u32(x: f32) -> u32 {
    let u = x.to_bits();
    if (u >> 31) != 0 {
        !u
    } else {
        u ^ 0x8000_0000
    }
}

#[inline(always)]
pub fn ord_to_f32_bits(o: u32) -> u32 {
    if (o >> 31) != 0 {
        o ^ 0x8000_0000
    } else {
        !o
    }
}

pub fn colour_base(
    tm: &[i64],      // (n, 10)
    m: &[u8],        // (n, 10)
    zeta: &[f32],    // (n,)
    ac_rate: &[f32], // (n,)
    mu: &[f32],      // (n, 10)
    threads: usize,
) -> (Vec<f64>, Vec<f64>, Vec<u8>) {
    let n = zeta.len();
    let mut base_z = vec![0.0f64; n * 10];
    let mut dt_s = vec![0.0f64; n * 10];
    let mut has_z = vec![0u8; n];
    const PRIO: [usize; 10] = [5, 4, 6, 3, 7, 2, 8, 1, 9, 0];

    let compute_one = |i: usize, bz_row: &mut [f64], dt_row: &mut [f64]| -> u8 {
        let base = i * 10;
        let mut t_ref = tm[base + 5];
        for &c in &PRIO {
            if m[base + c] != 0 {
                t_ref = tm[base + c];
                break;
            }
        }
        let z_val = zeta[i];
        let hz = z_val.is_finite();
        let z0 = if hz { (z_val as f64) * 3600.0 / 0.1768 } else { 0.0 };
        let rate = ac_rate[i] as f64;
        for c in 0..10 {
            let dt = (tm[base + c] - t_ref) as f64 / 1.0e9;
            dt_row[c] = dt;
            bz_row[c] = if hz { z0 + rate * dt } else { mu[base + c] as f64 };
        }
        if hz {
            1
        } else {
            0
        }
    };

    if threads == 1 || n < 4096 {
        for i in 0..n {
            has_z[i] = compute_one(i, &mut base_z[i * 10..(i + 1) * 10], &mut dt_s[i * 10..(i + 1) * 10]);
        }
    } else {
        run_with_threads(threads, || {
            base_z.par_chunks_mut(10).zip(dt_s.par_chunks_mut(10)).zip(has_z.par_iter_mut()).enumerate().for_each(
                |(i, ((bz_row, dt_row), hz_dst))| {
                    *hz_dst = compute_one(i, bz_row, dt_row);
                },
            );
        });
    }
    (base_z, dt_s, has_z)
}

/// Codes the along-scan factor of all ten detectors.
/// Returns the group and configuration tables per detector, the sorted residuals, the raw
/// words and the displacements.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn encode_colour_along(
    c12: &[f32],     // (n, 10)
    ok_all: &[u8],   // (n, 10)
    m: &[u8],        // (n, 10)
    g: &[i32],       // (n, 10)
    tid: &[i64],     // (n,)
    tm: &[i64],      // (n, 10)
    zeta: &[f32],    // (n,)
    ac_rate: &[f32], // (n,)
    mu: &[f32],      // (n, 10)
    gclass: &[i32],  // (n,)
    threads: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<i32>>, Vec<Vec<u32>>, Vec<f64>) {
    let n = tid.len();
    let (base_z, dt_s, has_z) = colour_base(tm, m, zeta, ac_rate, mu, threads);
    let fov_row: Vec<i64> = tid.iter().map(|&t| (t >> 12) & 15).collect();
    let is_2d: Vec<u8> = gclass.iter().map(|&gc| if gc < 2 { 1 } else { 0 }).collect();

    let fit_one_ccd = |c: usize| -> FitColorTablesOut {
        let mut y_c = Vec::with_capacity(n);
        let mut x_c = Vec::with_capacity(n);
        let mut ok_c = Vec::with_capacity(n);
        let mut tm_c = Vec::with_capacity(n);
        let mut g_c = Vec::with_capacity(n);
        for i in 0..n {
            let idx = i * 10 + c;
            y_c.push(c12[idx]);
            x_c.push(base_z[idx]);
            ok_c.push(ok_all[idx]);
            tm_c.push(tm[idx]);
            g_c.push(g[idx]);
        }
        fit_color_tables_rs(&y_c, &x_c, &ok_c, &tm_c, &fov_row, &g_c, &is_2d, &has_z, threads)
    };

    let fits: Vec<FitColorTablesOut> = if threads == 1 {
        (0..10).map(fit_one_ccd).collect()
    } else {
        run_with_threads(threads, || (0..10).into_par_iter().map(fit_one_ccd).collect())
    };

    let mut grp_t_list = Vec::with_capacity(10);
    let mut cfg_t_list = Vec::with_capacity(10);
    for f in &fits {
        grp_t_list.push(transpose_3col_f32(&f.grp_coefs));
        cfg_t_list.push(transpose_3col_f32(&f.cfg_coefs));
    }

    const COL12_ORDER: [usize; 10] = [5, 2, 8, 3, 7, 4, 6, 1, 9, 0];
    let mut s_2 = vec![0.0f64; n];
    let mut s_3 = vec![0.0f64; n];
    let mut s_4 = vec![0.0f64; n];
    let mut s_ty = vec![0.0f64; n];
    let mut s_t2y = vec![0.0f64; n];
    let mut dx_mat = vec![CANON_NAN_F64; n * 10];

    let mut d_sorted_list = Vec::with_capacity(10);
    let mut raw_u4_list = Vec::with_capacity(10);

    for (idx_i, &c) in COL12_ORDER.iter().enumerate() {
        let f = &fits[c];
        // Map key_ok onto full n
        let mut key_col = vec![0i64; n];
        let mut ki = 0usize;
        for i in 0..n {
            if ok_all[i * 10 + c] != 0 {
                key_col[i] = f.key_ok[ki];
                ki += 1;
            }
        }

        let mut vc_keys = Vec::new();
        let mut d_i4 = Vec::new();
        let mut raw_u4 = Vec::new();

        for i in 0..n {
            let idx = i * 10 + c;
            let is_vc = f.has_fit[i] != 0;
            let is_ok = ok_all[idx] != 0;
            if is_vc {
                let dt_c = dt_s[idx];
                let dx_hat = if idx_i < 3 {
                    0.0
                } else {
                    let a11 = s_2[i] + 1.0e-3;
                    let a12 = s_3[i];
                    let a22 = s_4[i] + 1.0e-1;
                    let det = a11 * a22 - a12 * a12;
                    let (b_hat, cq_hat) = if det > 1.0e-2 {
                        let den = det.max(1.0e-9);
                        ((a22 * s_ty[i] - a12 * s_t2y[i]) / den, (a11 * s_t2y[i] - a12 * s_ty[i]) / den)
                    } else {
                        (0.0, 0.0)
                    };
                    (b_hat * dt_c + cq_hat * (dt_c * dt_c)).clamp(-5.0, 5.0)
                };
                let u_hat = ((base_z[idx] + dx_hat) - f.xm_v[i]) / f.xr_v[i];
                let p_hat = ((f.c0[i] + f.c1[i] * u_hat) + (f.c2[i] * u_hat) * u_hat) as f32;
                let diff = f32_to_ord_u32(c12[idx]).wrapping_sub(f32_to_ord_u32(p_hat)) as i32;
                d_i4.push(diff);
                vc_keys.push(key_col[i]);
            } else if is_ok {
                raw_u4.push(c12[idx].to_bits());
            }
        }

        let d_sorted = if d_i4.is_empty() {
            Vec::new()
        } else {
            let ko = par_argsort_i64(&vc_keys, threads);
            ko.into_iter().map(|ix| d_i4[ix as usize]).collect()
        };
        d_sorted_list.push(d_sorted);
        raw_u4_list.push(raw_u4);

        // Observed displacement, and the sums for the next detector
        let update_s = c != 5;
        if threads == 1 || n < 8192 {
            for i in 0..n {
                let idx = i * 10 + c;
                let vc_b = f.has_fit[i] != 0;
                let (dx_c, slope_c) =
                    solve_dx_obs_scalar(c12[idx], base_z[idx], f.c0[i], f.c1[i], f.c2[i], f.xm_v[i], f.xr_v[i], vc_b);
                dx_mat[idx] = dx_c;
                if update_s {
                    let t1 = dt_s[idx];
                    let t2 = t1 * t1;
                    let w = if vc_b && dx_c.is_finite() && slope_c.abs() > 1.0e-4 && dx_c.abs() < 2.0 {
                        ((slope_c * slope_c) * 1.0e6).min(10.0)
                    } else {
                        0.0
                    };
                    let y_o = if dx_c.is_nan() { 0.0 } else { dx_c };
                    s_2[i] += w * t2;
                    s_3[i] += (w * t1) * t2;
                    s_4[i] += (w * t2) * t2;
                    s_ty[i] += (w * t1) * y_o;
                    s_t2y[i] += (w * t2) * y_o;
                }
            }
        } else {
            let mut dx_col = vec![0.0f64; n];
            let mut sl_col = vec![0.0f64; n];
            run_with_threads(threads, || {
                dx_col.par_iter_mut().zip(sl_col.par_iter_mut()).enumerate().for_each(|(i, (d_dst, s_dst))| {
                    let idx = i * 10 + c;
                    let (d, s) = solve_dx_obs_scalar(
                        c12[idx],
                        base_z[idx],
                        f.c0[i],
                        f.c1[i],
                        f.c2[i],
                        f.xm_v[i],
                        f.xr_v[i],
                        f.has_fit[i] != 0,
                    );
                    *d_dst = d;
                    *s_dst = s;
                });
            });
            for i in 0..n {
                let idx = i * 10 + c;
                let dx_c = dx_col[i];
                let slope_c = sl_col[i];
                dx_mat[idx] = dx_c;
                if update_s {
                    let vc_b = f.has_fit[i] != 0;
                    let t1 = dt_s[idx];
                    let t2 = t1 * t1;
                    let w = if vc_b && dx_c.is_finite() && slope_c.abs() > 1.0e-4 && dx_c.abs() < 2.0 {
                        ((slope_c * slope_c) * 1.0e6).min(10.0)
                    } else {
                        0.0
                    };
                    let y_o = if dx_c.is_nan() { 0.0 } else { dx_c };
                    s_2[i] += w * t2;
                    s_3[i] += (w * t1) * t2;
                    s_4[i] += (w * t2) * t2;
                    s_ty[i] += (w * t1) * y_o;
                    s_t2y[i] += (w * t2) * y_o;
                }
            }
        }
    }

    (grp_t_list, cfg_t_list, d_sorted_list, raw_u4_list, dx_mat)
}

/// Codes the across-scan factor of all ten detectors in parallel.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn encode_colour_across(
    c13: &[f32],     // (n, 10)
    ok_all: &[u8],   // (n, 10)
    m: &[u8],        // (n, 10)
    g: &[i32],       // (n, 10)
    tid: &[i64],     // (n,)
    tm: &[i64],      // (n, 10)
    zeta: &[f32],    // (n,)
    ac_rate: &[f32], // (n,)
    mu: &[f32],      // (n, 10)
    gclass: &[i32],  // (n,)
    dx_c12: &[f64],  // (n, 10)
    threads: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<i32>>, Vec<Vec<u32>>) {
    let n = tid.len();
    let (base_z, _, has_z) = colour_base(tm, m, zeta, ac_rate, mu, threads);
    let fov_row: Vec<i64> = tid.iter().map(|&t| (t >> 12) & 15).collect();
    let is_2d: Vec<u8> = gclass.iter().map(|&gc| if gc < 2 { 1 } else { 0 }).collect();

    let run_ccd = |c: usize| -> (Vec<f32>, Vec<f32>, Vec<i32>, Vec<u32>) {
        let mut y_c = Vec::with_capacity(n);
        let mut x_c = Vec::with_capacity(n);
        let mut ok_c = Vec::with_capacity(n);
        let mut tm_c = Vec::with_capacity(n);
        let mut g_c = Vec::with_capacity(n);
        for i in 0..n {
            let idx = i * 10 + c;
            let dx = if dx_c12[idx].is_nan() { 0.0 } else { dx_c12[idx] };
            y_c.push(c13[idx]);
            x_c.push(base_z[idx] + dx);
            ok_c.push(ok_all[idx]);
            tm_c.push(tm[idx]);
            g_c.push(g[idx]);
        }
        let f = fit_color_tables_rs(&y_c, &x_c, &ok_c, &tm_c, &fov_row, &g_c, &is_2d, &has_z, threads);
        let grp_t = transpose_3col_f32(&f.grp_coefs);
        let cfg_t = transpose_3col_f32(&f.cfg_coefs);

        let mut key_full = vec![0i64; n];
        let mut ki = 0usize;
        for i in 0..n {
            if ok_c[i] != 0 {
                key_full[i] = f.key_ok[ki];
                ki += 1;
            }
        }
        let mut hf_keys = Vec::new();
        let mut d_i4 = Vec::new();
        let mut raw_u4 = Vec::new();
        for i in 0..n {
            if f.has_fit[i] != 0 {
                let u_hat = (x_c[i] - f.xm_v[i]) / f.xr_v[i];
                let p_hat = ((f.c0[i] + f.c1[i] * u_hat) + (f.c2[i] * u_hat) * u_hat) as f32;
                let diff = f32_to_ord_u32(y_c[i]).wrapping_sub(f32_to_ord_u32(p_hat)) as i32;
                d_i4.push(diff);
                hf_keys.push(key_full[i]);
            } else if ok_c[i] != 0 {
                raw_u4.push(y_c[i].to_bits());
            }
        }
        let d_sorted = if d_i4.is_empty() {
            Vec::new()
        } else {
            let ko = par_argsort_i64(&hf_keys, threads);
            ko.into_iter().map(|ix| d_i4[ix as usize]).collect()
        };
        (grp_t, cfg_t, d_sorted, raw_u4)
    };

    let res: Vec<(Vec<f32>, Vec<f32>, Vec<i32>, Vec<u32>)> = if threads == 1 {
        (0..10).map(run_ccd).collect()
    } else {
        run_with_threads(threads, || (0..10).into_par_iter().map(run_ccd).collect())
    };

    let mut grp_list = Vec::with_capacity(10);
    let mut cfg_list = Vec::with_capacity(10);
    let mut d_list = Vec::with_capacity(10);
    let mut raw_list = Vec::with_capacity(10);
    for (g_t, c_t, d_s, r_u) in res {
        grp_list.push(g_t);
        cfg_list.push(c_t);
        d_list.push(d_s);
        raw_list.push(r_u);
    }
    (grp_list, cfg_list, d_list, raw_list)
}

#[inline]
fn transpose_3col_f32(flat_kx3: &[f32]) -> Vec<f32> {
    let k = flat_kx3.len() / 3;
    let mut out = vec![0.0f32; k * 3];
    for i in 0..k {
        out[i] = flat_kx3[i * 3];
        out[k + i] = flat_kx3[i * 3 + 1];
        out[2 * k + i] = flat_kx3[i * 3 + 2];
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn code_row_group_colour(
    c_u4: &[u32],  // (n * 10)
    mu: &[f32],    // (n * 10)
    t: &[i64],     // (n * 10)
    ipdac: &[f32], // (n * 10)
    gate: &[i32],  // (n * 10)
    tid: &[i64],   // (n,)
    zeta: &[f32],  // (n,)
    rate: &[f32],  // (n,)
    ipdal: &[f32], // (n * 10)
    ac: bool,
    rev: bool,
    threads: usize,
) -> Vec<u32> {
    let n = tid.len();
    let total = n * 10;
    let mut x = vec![0.0f64; total];
    let mut good_tuples: Vec<(i64, u64, usize)> = Vec::with_capacity(total);
    let mut bad_indices: Vec<usize> = Vec::new();

    for r in 0..n {
        let base = r * 10;
        let t1_b = t[base + 1].div_euclid(10_000_000_000_000);
        let iac1_fin = if ipdac[base + 1].is_finite() { 1i64 } else { 0i64 };
        let fr = (tid[r] >> 12) & 15;
        let z_val = zeta[r];
        let hz = z_val.is_finite();
        let hz_i = if hz { 1i64 } else { 0i64 };
        let z0 = if hz { ((z_val as f64) * 3600.0) / 0.1768 } else { 0.0 };
        let rt = rate[r] as f64;
        let t5 = t[base + 5];
        let key_prefix = (t1_b * 2 + iac1_fin) * 32;

        for cc in 0..10 {
            let idx = base + cc;
            let ok_cell = if ac { ipdac[idx].is_finite() } else { ipdal[idx].is_finite() };
            let x_val = if hz { z0 + (rt * ((t[idx] - t5) as f64)) / 1.0e9 } else { mu[idx] as f64 };
            x[idx] = x_val;
            if ok_cell {
                let k_cell = (((key_prefix + (gate[idx] as i64)) * 16 + fr) * 2 + hz_i) * 10 + (cc as i64);
                good_tuples.push((k_cell, f64_sort_key(x_val), idx));
            } else {
                bad_indices.push(idx);
            }
        }
    }

    if threads == 1 || good_tuples.len() < 8192 {
        good_tuples.sort_unstable();
    } else {
        run_with_threads(threads, || {
            good_tuples.par_sort_unstable();
        });
    }

    let n_good = good_tuples.len();
    let mut ro = Vec::with_capacity(n_good);
    for &(_, _, idx) in &good_tuples {
        ro.push(idx);
    }

    let mut groups: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    let mut raw = vec![true; total];
    let mut s = 0usize;
    while s < n_good {
        let k_val = good_tuples[s].0;
        let mut e = s + 1;
        while e < n_good && good_tuples[e].0 == k_val {
            e += 1;
        }
        let ll = e - s;
        if ll >= 4 {
            let a = ro[s + (ll * 1) / 10];
            let b = ro[s + (ll * 5) / 10];
            let d = ro[s + (ll * 9) / 10];
            for &r_ix in &ro[s..e] {
                raw[r_ix] = false;
            }
            raw[a] = true;
            raw[b] = true;
            raw[d] = true;
            groups.push((s, e, a, b, d));
        }
        s = e;
    }

    let mut perm = Vec::with_capacity(total);
    for &r_ix in &ro {
        if !raw[r_ix] {
            perm.push(r_ix);
        }
    }
    for &r_ix in &ro {
        if raw[r_ix] {
            perm.push(r_ix);
        }
    }
    perm.extend_from_slice(&bad_indices);

    let mut f_u4 = vec![0u32; total];
    if rev {
        for (i, &p_ix) in perm.iter().enumerate() {
            f_u4[p_ix] = c_u4[i];
        }
    } else {
        f_u4.copy_from_slice(c_u4);
    }
    let mut out = f_u4.clone();

    for &(gs, ge, a, b, d) in &groups {
        let xa = x[a];
        let xb = x[b];
        let xd = x[d];
        let wa = (f32::from_bits(f_u4[a]) as f64) / ((xa - xb) * (xa - xd));
        let wb = (f32::from_bits(f_u4[b]) as f64) / ((xb - xd) * (xb - xa));
        let wd = (f32::from_bits(f_u4[d]) as f64) / ((xd - xa) * (xd - xb));
        for &r_ix in &ro[gs..ge] {
            if r_ix == a || r_ix == b || r_ix == d {
                out[r_ix] = f_u4[r_ix];
                continue;
            }
            let xr = x[r_ix];
            let mut pred = 0.0f64;
            pred = pred + (wa * (xr - xb)) * (xr - xd);
            pred = pred + (wb * (xr - xd)) * (xr - xa);
            pred = pred + (wd * (xr - xa)) * (xr - xb);
            if !pred.is_finite() {
                pred = 0.0;
            }
            let p_u4 = (pred as f32).to_bits();
            let z = out[r_ix];
            if rev {
                let uz_i = ((z >> 1) as i32) ^ (-((z & 1) as i32));
                out[r_ix] = (uz_i as u32).wrapping_add(p_u4);
            } else {
                let u = z.wrapping_sub(p_u4) as i32;
                out[r_ix] = ((u << 1) ^ (u >> 31)) as u32;
            }
        }
        out[a] = f_u4[a];
        out[b] = f_u4[b];
        out[d] = f_u4[d];
    }

    if rev {
        out
    } else {
        perm.into_iter().map(|ix| out[ix]).collect()
    }
}

struct Rows<'a> {
    ok: &'a [u8],
    tm: &'a [i64],
    g: &'a [i32],
    tid: &'a [i64],
    gclass: &'a [i32],
    has_z: &'a [u8],
}

const NONE: u32 = u32::MAX;

/// One detector's calibration: a group number per row and each group's
/// [c0, c1, c2, centre, half width]. `delta` holds a row's integer correction,
/// or its stored word where no group applies.
struct Table {
    group: Vec<u32>,
    coef: Vec<[f64; 5]>,
    delta: Vec<u32>,
}

fn colour_table(
    c: usize,
    v: &Rows,
    x: impl Fn(usize) -> f64,
    grp: &[f32],
    cfg: &[f32],
    delta: &[i32],
    raw: &[u32],
) -> Result<Table, String> {
    const BIN: i64 = 10_000_000_000_000;
    let n = v.tid.len();
    let mut rows: Vec<u32> = Vec::with_capacity(n);
    let mut keys: Vec<u64> = Vec::with_capacity(n);
    let mut bins: Vec<i64> = Vec::with_capacity(n);
    for i in 0..n {
        if v.ok[i * 10 + c] != 0 {
            rows.push(i as u32);
            bins.push(v.tm[i * 10 + c].div_euclid(BIN));
        }
    }
    let mut t = Table { group: vec![NONE; n], coef: Vec::new(), delta: vec![0; n] };
    if rows.is_empty() {
        return Ok(t);
    }
    let (lo, hi) = bins.iter().fold((i64::MAX, i64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let span = hi - lo + 1;
    for (&i, &b) in rows.iter().zip(&bins) {
        let i = i as usize;
        let g = v.g[i * 10 + c].clamp(0, 15) as i64;
        let two = (v.gclass[i] < 2) as i64;
        let z = (v.has_z[i] != 0) as i64;
        let config = ((((v.tid[i] >> 12) & 15) * 16 + g) * 2 + two) * 2 + z;
        keys.push((config * span + (b - lo)) as u64);
    }
    let order = radix_order(&keys);
    let key = |k: usize| keys[order[k] as usize];
    let m = order.len();
    let bounds = |lo: usize, hi: usize| {
        // Same visiting order as the encoder, so equal extremes keep the same zero sign.
        let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
        for &k in &order[lo..hi] {
            let x = x(rows[k as usize] as usize);
            if x < a {
                a = x;
            }
            if x > b {
                b = x;
            }
        }
        (0.5 * (a + b), (0.5 * (b - a)).max(1.0))
    };
    let (mut gi, mut ci, mut s) = (0usize, 0usize, 0usize);
    // Walk one configuration at a time and one time bin at a time inside it.
    while s < m {
        let config = key(s) / span as u64;
        let first = s;
        let mut small: Vec<(usize, usize)> = Vec::new();
        while s < m && key(s) / span as u64 == config {
            let mut e = s + 1;
            while e < m && key(e) == key(s) {
                e += 1;
            }
            if e - s < 4 {
                small.push((s, e));
            } else {
                let k = grp.get(gi * 3..gi * 3 + 3).ok_or("Colour groups truncated")?;
                gi += 1;
                let (xm, xr) = bounds(s, e);
                for &r in &order[s..e] {
                    t.group[rows[r as usize] as usize] = t.coef.len() as u32;
                }
                t.coef.push([k[0] as f64, k[1] as f64, k[2] as f64, xm, xr]);
            }
            s = e;
        }
        if !small.is_empty() && s - first >= 4 {
            let k = cfg.get(ci * 3..ci * 3 + 3).ok_or("Colour configurations truncated")?;
            ci += 1;
            let (xm, xr) = bounds(first, s);
            for (a, b) in small {
                for &r in &order[a..b] {
                    t.group[rows[r as usize] as usize] = t.coef.len() as u32;
                }
            }
            t.coef.push([k[0] as f64, k[1] as f64, k[2] as f64, xm, xr]);
        }
    }
    let mut d = delta.iter();
    for &r in &order {
        let i = rows[r as usize] as usize;
        if t.group[i] != NONE {
            t.delta[i] = *d.next().ok_or("Colour corrections truncated")? as u32;
        }
    }
    if d.next().is_some() {
        return Err("Unexpected colour corrections".to_string());
    }
    let mut w = raw.iter();
    for &i in &rows {
        if t.group[i as usize] == NONE {
            t.delta[i as usize] = *w.next().ok_or("Colour words truncated")?;
        }
    }
    Ok(t)
}

fn untranspose(flat: &[f32]) -> Vec<f32> {
    let k = flat.len() / 3;
    (0..k).flat_map(|i| [flat[i], flat[k + i], flat[2 * k + i]]).collect()
}

pub(crate) struct Streams<'a> {
    pub(crate) grp: Vec<&'a [f32]>,
    pub(crate) cfg: Vec<&'a [f32]>,
    pub(crate) delta: Vec<&'a [i32]>,
    pub(crate) raw: Vec<&'a [u32]>,
}

const ORDER12: [usize; 10] = [5, 2, 8, 3, 7, 4, 6, 1, 9, 0];

/// `slot` gives the position of detector c in the delta and raw lists.
fn tables<X: Fn(usize) -> f64>(
    v: &Rows,
    s: &Streams,
    slot: [usize; 10],
    x: impl Fn(usize) -> X + Sync,
    threads: usize,
) -> Result<Vec<Table>, String> {
    let one = |c: usize| {
        let (g, f) = (untranspose(s.grp[c]), untranspose(s.cfg[c]));
        colour_table(c, v, x(c), &g, &f, s.delta[slot[c]], s.raw[slot[c]])
    };
    if threads == 1 {
        (0..10).map(one).collect()
    } else {
        run_with_threads(threads, || (0..10).into_par_iter().map(one).collect())
    }
}

#[inline(always)]
pub fn step(x: f64, k: &[f64; 5], d: u32) -> u32 {
    let u = (x - k[3]) / k[4];
    let p = ((k[0] + k[1] * u) + (k[2] * u) * u) as f32;
    ord_to_f32_bits(f32_to_ord_u32(p).wrapping_add(d))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn colour12(
    words: &mut [u32],
    s: &Streams,
    ok: &[u8],
    m: &[u8],
    g: &[i32],
    tid: &[i64],
    tm: &[i64],
    zeta: &[f32],
    rate: &[f32],
    mu: &[f32],
    gclass: &[i32],
    threads: usize,
) -> Result<Vec<f64>, String> {
    let n = tid.len();
    let (base, dt, has_z) = colour_base(tm, m, zeta, rate, mu, threads);
    let v = Rows { ok, tm, g, tid, gclass, has_z: &has_z };
    let mut slot = [0; 10];
    for (i, &c) in ORDER12.iter().enumerate() {
        slot[c] = i;
    }
    let t = tables(
        &v,
        s,
        slot,
        |c| {
            let b = &base;
            move |i: usize| b[i * 10 + c]
        },
        threads,
    )?;
    let mut dx = vec![CANON_NAN_F64; n * 10];
    let (w, d) = (Out(words.as_mut_ptr()), Out(dx.as_mut_ptr()));
    blocks(threads, n, 8192, |first, len| {
        for i in first..first + len {
            // SAFETY: each row belongs to one block.
            let (w, d) = unsafe { (w.part(i * 10, 10), d.part(i * 10, 10)) };
            let (base, dt) = (&base[i * 10..i * 10 + 10], &dt[i * 10..i * 10 + 10]);
            let (mut s2, mut s3, mut s4, mut sy, mut sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (pass, &c) in ORDER12.iter().enumerate() {
                let gid = t[c].group[i];
                if gid == NONE {
                    if ok[i * 10 + c] != 0 {
                        w[c] = t[c].delta[i];
                    }
                    continue;
                }
                let k = &t[c].coef[gid as usize];
                let hat = if pass < 3 {
                    0.0
                } else {
                    let (a11, a12, a22) = (s2 + 1.0e-3, s3, s4 + 1.0e-1);
                    let det = a11 * a22 - a12 * a12;
                    let (b, q) = if det > 1.0e-2 {
                        let den = det.max(1.0e-9);
                        ((a22 * sy - a12 * sq) / den, (a11 * sq - a12 * sy) / den)
                    } else {
                        (0.0, 0.0)
                    };
                    (b * dt[c] + q * (dt[c] * dt[c])).clamp(-5.0, 5.0)
                };
                w[c] = step(base[c] + hat, k, t[c].delta[i]);
                let (x, slope) = solve_dx_obs_scalar(f32::from_bits(w[c]), base[c], k[0], k[1], k[2], k[3], k[4], true);
                d[c] = x;
                if c != 5 {
                    let (t1, t2) = (dt[c], dt[c] * dt[c]);
                    let weight = if x.is_finite() && slope.abs() > 1.0e-4 && x.abs() < 2.0 {
                        ((slope * slope) * 1.0e6).min(10.0)
                    } else {
                        0.0
                    };
                    let y = if x.is_nan() { 0.0 } else { x };
                    s2 += weight * t2;
                    s3 += (weight * t1) * t2;
                    s4 += (weight * t2) * t2;
                    sy += (weight * t1) * y;
                    sq += (weight * t2) * y;
                }
            }
        }
    });
    Ok(dx)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn colour13(
    words: &mut [u32],
    s: &Streams,
    ok: &[u8],
    m: &[u8],
    g: &[i32],
    tid: &[i64],
    tm: &[i64],
    zeta: &[f32],
    rate: &[f32],
    mu: &[f32],
    gclass: &[i32],
    dx: &[f64],
    threads: usize,
) -> Result<(), String> {
    let n = tid.len();
    let (mut base, _, has_z) = colour_base(tm, m, zeta, rate, mu, threads);
    for (b, &d) in base.iter_mut().zip(dx) {
        *b += if d.is_nan() { 0.0 } else { d };
    }
    let v = Rows { ok, tm, g, tid, gclass, has_z: &has_z };
    let slot = std::array::from_fn(|c| c);
    let t = tables(
        &v,
        s,
        slot,
        |c| {
            let b = &base;
            move |i: usize| b[i * 10 + c]
        },
        threads,
    )?;
    let w = Out(words.as_mut_ptr());
    blocks(threads, n, 8192, |first, len| {
        for i in first..first + len {
            // SAFETY: each row belongs to one block.
            let w = unsafe { w.part(i * 10, 10) };
            for c in 0..10 {
                let gid = t[c].group[i];
                if gid != NONE {
                    w[c] = step(base[i * 10 + c], &t[c].coef[gid as usize], t[c].delta[i]);
                } else if ok[i * 10 + c] != 0 {
                    w[c] = t[c].delta[i];
                }
            }
        }
    });
    Ok(())
}

/// Decodes one colour factor: the across-scan one with `dx`, else the along-scan one, which
/// also returns the displacements.
#[pyfunction]
#[pyo3(signature = (words, grp, cfg, delta, raw, ok, m, g, tid, tm, zeta, rate, mu, gclass, dx = None, threads = 0))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn decode_colour<'py>(
    py: Python<'py>,
    words: PyReadonlyArray2<'py, u32>,
    grp: Vec<PyReadonlyArray1<'py, f32>>,
    cfg: Vec<PyReadonlyArray1<'py, f32>>,
    delta: Vec<PyReadonlyArray1<'py, i32>>,
    raw: Vec<PyReadonlyArray1<'py, u32>>,
    ok: PyReadonlyArray2<'py, u8>,
    m: PyReadonlyArray2<'py, u8>,
    g: PyReadonlyArray2<'py, i32>,
    tid: PyReadonlyArray1<'py, i64>,
    tm: PyReadonlyArray2<'py, i64>,
    zeta: PyReadonlyArray1<'py, f32>,
    rate: PyReadonlyArray1<'py, f32>,
    mu: PyReadonlyArray2<'py, f32>,
    gclass: PyReadonlyArray1<'py, i32>,
    dx: Option<PyReadonlyArray2<'py, f64>>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<u32>>, Option<Bound<'py, PyArray2<f64>>>)> {
    let n = tid.len();
    let s = Streams {
        grp: grp.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?,
        cfg: cfg.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?,
        delta: delta.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?,
        raw: raw.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?,
    };
    if [s.grp.len(), s.cfg.len(), s.delta.len(), s.raw.len()] != [10; 4] {
        return Err(PyValueError::new_err("decode_colour: expected ten detectors"));
    }
    let full = [words.shape(), ok.shape(), m.shape(), g.shape(), tm.shape(), mu.shape()];
    if full.iter().any(|x| *x != [n, 10]) || [zeta.len(), rate.len(), gclass.len()] != [n; 3] {
        return Err(PyValueError::new_err("decode_colour: bad input shapes"));
    }
    let mut out = words.as_slice()?.to_vec();
    let a = (ok.as_slice()?, m.as_slice()?, g.as_slice()?, tid.as_slice()?, tm.as_slice()?);
    let b = (zeta.as_slice()?, rate.as_slice()?, mu.as_slice()?, gclass.as_slice()?);
    let shift = match &dx {
        Some(d) => {
            let d = d.as_slice()?;
            if d.len() != n * 10 {
                return Err(PyValueError::new_err("decode_colour: bad displacement shape"));
            }
            py.allow_threads(|| colour13(&mut out, &s, a.0, a.1, a.2, a.3, a.4, b.0, b.1, b.2, b.3, d, threads))
                .map_err(PyValueError::new_err)?;
            None
        }
        None => Some(
            py.allow_threads(|| colour12(&mut out, &s, a.0, a.1, a.2, a.3, a.4, b.0, b.1, b.2, b.3, threads))
                .map_err(PyValueError::new_err)?,
        ),
    };
    let wrap = |e: numpy::ndarray::ShapeError| PyValueError::new_err(e.to_string());
    let out = Array2::from_shape_vec((n, 10), out).map_err(wrap)?.into_pyarray(py);
    let shift = match shift {
        Some(d) => Some(Array2::from_shape_vec((n, 10), d).map_err(wrap)?.into_pyarray(py)),
        None => None,
    };
    Ok((out, shift))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_colour, m)?)?;
    Ok(())
}
