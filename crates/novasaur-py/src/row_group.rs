//! Predictions for files coded one row group at a time.

use crate::positions::RADAL;
use crate::sorting::f32_sort_key;
use crate::support::run_with_threads;
use rayon::prelude::*;

const TIME_CC_POS: [f64; 10] = [-2.04, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0];

pub fn predict_ccd_times(
    d_s: &[i64],          // (n, 10)
    decoded_cols: &[i64], // len 1..=9
    f_s: &[u8],           // (n,)
    target_c: usize,
    threads: usize,
) -> Vec<i64> {
    let n = f_s.len();
    let k = decoded_cols.len();
    let mut cols = [0usize; 9];
    let mut xs = [0.0f64; 9];
    let mut x_sum = 0.0f64;
    for j in 0..k {
        let cj = decoded_cols[j] as usize;
        cols[j] = cj;
        xs[j] = TIME_CC_POS[cj];
        x_sum += xs[j];
    }
    let xm = x_sum / (k as f64);
    let mut dx = [0.0f64; 9];
    let mut dx2_sum = 0.0f64;
    for j in 0..k {
        dx[j] = xs[j] - xm;
        dx2_sum += dx[j] * dx[j];
    }

    let predict_one = |i: usize, row: &[i64]| -> i64 {
        let mut vals = [0.0f64; 9];
        for j in 0..k {
            vals[j] = row[cols[j]] as f64;
        }
        let off_hat = if k == 1 {
            vals[0]
        } else if k == 2 {
            (vals[0] + vals[1]) / 2.0
        } else {
            let mut sbuf = vals;
            for a in 1..k {
                let x = sbuf[a];
                let mut b = a;
                while b > 0 && sbuf[b - 1] > x {
                    sbuf[b] = sbuf[b - 1];
                    b -= 1;
                }
                sbuf[b] = x;
            }
            if k % 2 == 1 {
                sbuf[k / 2]
            } else {
                0.5 * (sbuf[k / 2 - 1] + sbuf[k / 2])
            }
        };

        if k >= 4 {
            let mut num = 0.0f64;
            for j in 0..k {
                let dy = (vals[j] - off_hat).clamp(-500_000.0, 500_000.0);
                num += dy * dx[j];
            }
            let slope = num / dx2_sum;
            let pos_c = if target_c == 0 {
                if f_s[i] != 0 {
                    -5.04
                } else {
                    -6.04
                }
            } else {
                TIME_CC_POS[target_c]
            };
            (off_hat + slope * (pos_c - xm)).round_ties_even() as i64
        } else {
            off_hat.round_ties_even() as i64
        }
    };

    let mut out = vec![0i64; n];
    if threads == 1 || n < 4096 {
        for i in 0..n {
            out[i] = predict_one(i, &d_s[i * 10..(i + 1) * 10]);
        }
    } else {
        run_with_threads(threads, || {
            out.par_iter_mut().zip(d_s.par_chunks_exact(10)).enumerate().for_each(|(i, (dst, row))| {
                *dst = predict_one(i, row);
            });
        });
    }
    out
}

// Positions of the astrometric field and the sky mapper.

const ALAC_OMEGA0: f64 = 59955.65e-9;

const ALAC_AF_ORDER: [usize; 9] = [5, 4, 3, 2, 1, 6, 7, 8, 9];

const ALAC_STRIDES: [usize; 7] = [64, 32, 16, 8, 4, 2, 1];

#[inline(always)]
fn position_from_lattice(y_val: i64, ac_val: f64, c_val: f64, s_val: f64, u_val: bool, qx1: f64, qy1: f64) -> f64 {
    let ac_r = ac_val / RADAL;
    if u_val {
        (((y_val as f64) / qy1 - s_val * ac_r) / c_val) * RADAL
    } else {
        ((c_val * ac_r - (y_val as f64) / qx1) / s_val) * RADAL
    }
}

#[inline(always)]
fn lattice_primary(al_val: f64, ac_val: f64, c_val: f64, s_val: f64, u_val: bool, qx1: f64, qy1: f64) -> i64 {
    let p = if u_val {
        (c_val * al_val + s_val * ac_val) * (qy1 / RADAL)
    } else {
        (c_val * ac_val - s_val * al_val) * (qx1 / RADAL)
    };
    let pc = if p.is_finite() { p } else { 0.0 };
    pc.round_ties_even() as i64
}

#[inline(always)]
fn lattice_secondary(y_val: i64, ac_val: f64, c_val: f64, s_val: f64, u_val: bool, qx1: f64, qy1: f64) -> i64 {
    let sc = if u_val { s_val } else { c_val };
    let q_den = if u_val { qy1 } else { qx1 };
    let d = (ac_val / RADAL) - (sc * (y_val as f64)) / q_den;
    let q_num = if u_val { qx1 } else { qy1 };
    let cs_den = if u_val { c_val } else { s_val };
    let b = ((d * q_num) / cs_den).round_ties_even();
    if b.is_finite() {
        b as i64
    } else {
        0
    }
}

fn interpolate_dyadic(vals: &[f64], grp_key: &[i64], coord: &[f64]) -> Vec<f64> {
    let m = vals.len();
    let mut pred = vec![0.0f64; m];
    if m == 0 {
        return pred;
    }
    let mut known = vec![false; m];
    for &stride in &ALAC_STRIDES {
        if stride == 64 {
            let mut pos = 0usize;
            while pos < m {
                known[pos] = true;
                pos += 64;
            }
        } else {
            let mut pos = stride;
            while pos < m {
                let lp = pos - stride;
                let rp = (pos + stride).min(m - 1);
                let sl = grp_key[pos] == grp_key[lp];
                let sr = known[rp] && (grp_key[pos] == grp_key[rp]);
                let w = ((coord[pos] - coord[lp]) / (coord[rp] - coord[lp]).max(1.0e-6)).clamp(0.0, 1.0);
                pred[pos] = if sl && sr {
                    vals[lp] + w * (vals[rp] - vals[lp])
                } else if sl {
                    vals[lp]
                } else if sr {
                    vals[rp]
                } else {
                    0.0
                };
                known[pos] = true;
                pos += 2 * stride;
            }
        }
    }
    pred
}

#[inline]
fn sort_valid(
    idx_ok: &[usize],
    cc: usize,
    mu: &[f32],
    bucket: &[i64],
    row: &[i64],
    ref_ccd: &[i64],
    threads: usize,
) -> (Vec<usize>, Vec<i64>) {
    let m = idx_ok.len();
    let mut tuples: Vec<(i64, i64, i64, u32, usize)> = Vec::with_capacity(m);
    for &i in idx_ok {
        tuples.push((ref_ccd[i], row[i], bucket[i], f32_sort_key(mu[i * 10 + cc]), i));
    }
    if threads == 1 || m < 8192 {
        tuples.sort_unstable();
    } else {
        run_with_threads(threads, || {
            tuples.par_sort_unstable();
        });
    }
    let mut s_idx = Vec::with_capacity(m);
    let mut grp = Vec::with_capacity(m);
    for (rc, rw, bk, _, i) in tuples {
        s_idx.push(i);
        grp.push((rc << 44) | ((rw & 0x3F) << 38) | (bk & 0x3FFF_FFFF_FFFF));
    }
    (s_idx, grp)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_field_positions(
    y: &[i64],    // (n, 10)
    v: &[u8],     // (n, 10)
    c: &[f64],    // (n, 10)
    s: &[f64],    // (n, 10)
    use_m: &[u8], // (n, 10)
    qx1: &[f64],  // (n,)
    qy1: &[f64],  // (n,)
    p_ac: &[f64], // (n, 10)
    p_al: &[f64], // (n, 10)
    t: &[i64],    // (n, 10)
    use_tobs: bool,
    row: Option<&[i64]>,    // (n,)
    bucket: Option<&[i64]>, // (n,)
    t_corr: Option<&[i64]>, // (n, 10)
    mu: Option<&[f32]>,     // (n, 10)
    threads: usize,
) -> Vec<Vec<u64>> {
    let n = qx1.len();
    let mut decoded_mask = vec![false; n * 10];
    let mut decoded_al = vec![0.0f64; n * 10];
    let mut decoded_t = vec![0i64; n * 10];
    let mut out_streams = Vec::with_capacity(18);

    for (step, &cc) in ALAC_AF_ORDER.iter().enumerate() {
        let mut al_rec_c = vec![0.0f64; n];
        for i in 0..n {
            let idx = i * 10 + cc;
            al_rec_c[i] = position_from_lattice(y[idx], p_ac[idx], c[idx], s[idx], use_m[idx] != 0, qx1[i], qy1[i]);
        }

        let mut p_c: Vec<f64> = (0..n).map(|i| p_al[i * 10 + cc]).collect();
        if step > 0 && use_tobs {
            let rw = row.unwrap();
            let bk = bucket.unwrap();
            let tc = t_corr.unwrap();
            let mu_arr = mu.unwrap();
            let mut ref_al = vec![0.0f64; n];
            let mut ref_t = vec![0i64; n];
            let mut ref_ccd = vec![-1i64; n];
            let mut idx_ok = Vec::new();

            for i in 0..n {
                if v[i * 10 + cc] == 0 {
                    continue;
                }
                let mut found = false;
                if cc < 5 {
                    for rc in (cc + 1)..6 {
                        if decoded_mask[i * 10 + rc] {
                            ref_al[i] = decoded_al[i * 10 + rc];
                            ref_t[i] = decoded_t[i * 10 + rc];
                            ref_ccd[i] = rc as i64;
                            found = true;
                            break;
                        }
                    }
                } else {
                    for rc in (5..cc).rev() {
                        if decoded_mask[i * 10 + rc] {
                            ref_al[i] = decoded_al[i * 10 + rc];
                            ref_t[i] = decoded_t[i * 10 + rc];
                            ref_ccd[i] = rc as i64;
                            found = true;
                            break;
                        }
                    }
                }
                if found {
                    idx_ok.push(i);
                }
            }

            if !idx_ok.is_empty() {
                let (s_idx, grp) = sort_valid(&idx_ok, cc, mu_arr, bk, rw, &ref_ccd, threads);
                let mut q_s = Vec::with_capacity(s_idx.len());
                let mut coord = Vec::with_capacity(s_idx.len());
                for &gi in &s_idx {
                    let dt_ns = (tc[gi * 10 + cc] - ref_t[gi]) as f64;
                    q_s.push((al_rec_c[gi] - ref_al[gi]) - ALAC_OMEGA0 * dt_ns);
                    coord.push(mu_arr[gi * 10 + cc] as f64);
                }
                let q_pred_s = interpolate_dyadic(&q_s, &grp, &coord);
                for (pos, &gi) in s_idx.iter().enumerate() {
                    let dt_ns = (tc[gi * 10 + cc] - ref_t[gi]) as f64;
                    p_c[gi] = ref_al[gi] + ALAC_OMEGA0 * dt_ns + q_pred_s[pos];
                }
            }
        }

        let mut s_true = Vec::new();
        let mut s_false = Vec::new();
        let tc_src = t_corr.unwrap_or(t);
        for i in 0..n {
            let idx = i * 10 + cc;
            let u_b = use_m[idx] != 0;
            let py = lattice_primary(p_c[i], p_ac[idx], c[idx], s[idx], u_b, qx1[i], qy1[i]);
            let yd = y[idx].wrapping_sub(py);
            let vc_b = v[idx] != 0;
            if vc_b {
                let zz = ((yd << 1) ^ (yd >> 63)) as u64;
                if u_b {
                    s_true.push(zz);
                } else {
                    s_false.push(zz);
                }
            }
            decoded_mask[idx] = vc_b;
            decoded_al[idx] = al_rec_c[i];
            decoded_t[idx] = tc_src[idx];
        }
        out_streams.push(s_true);
        out_streams.push(s_false);
    }

    out_streams
}

#[allow(clippy::too_many_arguments)]
pub fn decode_field_positions(
    yd_streams: &[Vec<u64>], // 18 streams (af_order x (True, False))
    v: &[u8],                // (n, 10)
    c: &[f64],               // (n, 10)
    s: &[f64],               // (n, 10)
    use_m: &[u8],            // (n, 10)
    qx1: &[f64],             // (n,)
    qy1: &[f64],             // (n,)
    p_ac: &[f64],            // (n, 10)
    p_al: &[f64],            // (n, 10)
    t: &[i64],               // (n, 10)
    use_tobs: bool,
    row: Option<&[i64]>,
    bucket: Option<&[i64]>,
    t_corr: Option<&[i64]>,
    mu: Option<&[f32]>,
    threads: usize,
) -> Result<Vec<i64>, String> {
    if yd_streams.len() != 18 {
        return Err("decode_field_positions: expected 18 yd streams".to_string());
    }
    let n = qx1.len();
    let mut y = vec![0i64; n * 10];
    let mut decoded_mask = vec![false; n * 10];
    let mut decoded_al = vec![0.0f64; n * 10];
    let mut decoded_t = vec![0i64; n * 10];
    let tc_src = t_corr.unwrap_or(t);

    for (step, &cc) in ALAC_AF_ORDER.iter().enumerate() {
        let st_true = &yd_streams[step * 2];
        let st_false = &yd_streams[step * 2 + 1];
        let mut pt = 0usize;
        let mut pf = 0usize;
        let mut yd_c = vec![0i64; n];
        for i in 0..n {
            let idx = i * 10 + cc;
            if v[idx] != 0 {
                let u_val = if use_m[idx] != 0 {
                    if pt >= st_true.len() {
                        return Err("decode_field_positions: true stream truncated".to_string());
                    }
                    let w = st_true[pt];
                    pt += 1;
                    w
                } else {
                    if pf >= st_false.len() {
                        return Err("decode_field_positions: false stream truncated".to_string());
                    }
                    let w = st_false[pf];
                    pf += 1;
                    w
                };
                yd_c[i] = ((u_val >> 1) as i64) ^ (-((u_val & 1) as i64));
            }
        }

        if step == 0 || !use_tobs {
            for i in 0..n {
                let idx = i * 10 + cc;
                if v[idx] != 0 {
                    let py = lattice_primary(p_al[idx], p_ac[idx], c[idx], s[idx], use_m[idx] != 0, qx1[i], qy1[i]);
                    y[idx] = yd_c[i].wrapping_add(py);
                }
            }
        } else {
            let rw = row.unwrap();
            let bk = bucket.unwrap();
            let tc = t_corr.unwrap();
            let mu_arr = mu.unwrap();
            let mut ref_al = vec![0.0f64; n];
            let mut ref_t = vec![0i64; n];
            let mut ref_ccd = vec![-1i64; n];
            let mut idx_ok = Vec::new();

            for i in 0..n {
                let idx = i * 10 + cc;
                if v[idx] == 0 {
                    continue;
                }
                let mut found = false;
                if cc < 5 {
                    for rc in (cc + 1)..6 {
                        if decoded_mask[i * 10 + rc] {
                            ref_al[i] = decoded_al[i * 10 + rc];
                            ref_t[i] = decoded_t[i * 10 + rc];
                            ref_ccd[i] = rc as i64;
                            found = true;
                            break;
                        }
                    }
                } else {
                    for rc in (5..cc).rev() {
                        if decoded_mask[i * 10 + rc] {
                            ref_al[i] = decoded_al[i * 10 + rc];
                            ref_t[i] = decoded_t[i * 10 + rc];
                            ref_ccd[i] = rc as i64;
                            found = true;
                            break;
                        }
                    }
                }
                if found {
                    idx_ok.push(i);
                } else {
                    let py = lattice_primary(p_al[idx], p_ac[idx], c[idx], s[idx], use_m[idx] != 0, qx1[i], qy1[i]);
                    y[idx] = yd_c[i].wrapping_add(py);
                }
            }

            if !idx_ok.is_empty() {
                let (s_idx, grp) = sort_valid(&idx_ok, cc, mu_arr, bk, rw, &ref_ccd, threads);
                let m_len = s_idx.len();
                let coord: Vec<f64> = s_idx.iter().map(|&gi| mu_arr[gi * 10 + cc] as f64).collect();
                let dt_ns_s: Vec<f64> = s_idx.iter().map(|&gi| (tc[gi * 10 + cc] - ref_t[gi]) as f64).collect();
                let ref_al_s: Vec<f64> = s_idx.iter().map(|&gi| ref_al[gi]).collect();
                let mut q_s = vec![0.0f64; m_len];
                let mut known = vec![false; m_len];

                for &stride in &ALAC_STRIDES {
                    let mut pos = if stride == 64 { 0 } else { stride };
                    let step_p = if stride == 64 { 64 } else { 2 * stride };
                    while pos < m_len {
                        let q_pred_p = if stride == 64 {
                            0.0
                        } else {
                            let lp = pos - stride;
                            let rp = (pos + stride).min(m_len - 1);
                            let sl = grp[pos] == grp[lp];
                            let sr = known[rp] && (grp[pos] == grp[rp]);
                            let w = ((coord[pos] - coord[lp]) / (coord[rp] - coord[lp]).max(1.0e-6)).clamp(0.0, 1.0);
                            if sl && sr {
                                q_s[lp] + w * (q_s[rp] - q_s[lp])
                            } else if sl {
                                q_s[lp]
                            } else if sr {
                                q_s[rp]
                            } else {
                                0.0
                            }
                        };
                        let gi = s_idx[pos];
                        let idx = gi * 10 + cc;
                        let u_b = use_m[idx] != 0;
                        let p_c = ref_al_s[pos] + ALAC_OMEGA0 * dt_ns_s[pos] + q_pred_p;
                        let py = lattice_primary(p_c, p_ac[idx], c[idx], s[idx], u_b, qx1[gi], qy1[gi]);
                        let y_p = yd_c[gi].wrapping_add(py);
                        y[idx] = y_p;
                        let al_p = position_from_lattice(y_p, p_ac[idx], c[idx], s[idx], u_b, qx1[gi], qy1[gi]);
                        q_s[pos] = (al_p - ref_al_s[pos]) - ALAC_OMEGA0 * dt_ns_s[pos];
                        known[pos] = true;
                        pos += step_p;
                    }
                }
            }
        }

        for i in 0..n {
            let idx = i * 10 + cc;
            decoded_mask[idx] = v[idx] != 0;
            decoded_al[idx] = position_from_lattice(y[idx], p_ac[idx], c[idx], s[idx], use_m[idx] != 0, qx1[i], qy1[i]);
            decoded_t[idx] = tc_src[idx];
        }
    }

    Ok(y)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_sky_mapper_positions(
    y: &[i64],      // (n, 10)
    x: &[i64],      // (n, 10)
    v: &[u8],       // (n, 10)
    c: &[f64],      // (n, 10)
    s: &[f64],      // (n, 10)
    use_m: &[u8],   // (n, 10)
    qx1: &[f64],    // (n,)
    qy1: &[f64],    // (n,)
    p_ac: &[f64],   // (n, 10)
    p_al: &[f64],   // (n, 10)
    k_anc: &[i64],  // (n,)
    al_o: &[f64],   // (n, 10)
    ac_o: &[f64],   // (n, 10)
    row: &[i64],    // (n,)
    bucket: &[i64], // (n,)
    t_corr: &[i64], // (n, 10)
    mu: &[f32],     // (n, 10)
    threads: usize,
) -> (Vec<i64>, Vec<i64>) {
    let n = qx1.len();
    let mut ref_al0 = vec![0.0f64; n];
    let mut ref_t0 = vec![0i64; n];
    let mut ref_c0 = vec![-1i64; n];
    let mut idx0 = Vec::new();

    for i in 0..n {
        let mut has_ref = false;
        for rc in 1..10 {
            if v[i * 10 + rc] != 0 {
                ref_al0[i] = al_o[i * 10 + rc];
                ref_t0[i] = t_corr[i * 10 + rc];
                ref_c0[i] = rc as i64;
                has_ref = true;
                break;
            }
        }
        let ki = k_anc[i] as usize;
        if v[i * 10] != 0 && has_ref && v[i * 10 + ki] != 0 {
            idx0.push(i);
        }
    }

    let mut pred_al0: Vec<f64> = (0..n).map(|i| p_al[i * 10]).collect();
    let mut pred_ac0: Vec<f64> = (0..n).map(|i| p_ac[i * 10]).collect();

    if !idx0.is_empty() {
        let (s0, grp0) = sort_valid(&idx0, 0, mu, bucket, row, &ref_c0, threads);
        let m0 = s0.len();
        let mut mu0_s = Vec::with_capacity(m0);
        let mut q_al0_s = Vec::with_capacity(m0);
        let mut q_ac0_s = Vec::with_capacity(m0);
        for &gi in &s0 {
            let dt0 = (t_corr[gi * 10] - ref_t0[gi]) as f64;
            mu0_s.push(mu[gi * 10] as f64);
            q_al0_s.push((al_o[gi * 10] - ref_al0[gi]) - ALAC_OMEGA0 * dt0);
            let ki = k_anc[gi] as usize;
            q_ac0_s.push(ac_o[gi * 10] - ac_o[gi * 10 + ki]);
        }
        let qp_al0 = interpolate_dyadic(&q_al0_s, &grp0, &mu0_s);
        let qp_ac0 = interpolate_dyadic(&q_ac0_s, &grp0, &mu0_s);
        for (pos, &gi) in s0.iter().enumerate() {
            let dt0 = (t_corr[gi * 10] - ref_t0[gi]) as f64;
            let ki = k_anc[gi] as usize;
            pred_al0[gi] = ref_al0[gi] + ALAC_OMEGA0 * dt0 + qp_al0[pos];
            pred_ac0[gi] = ac_o[gi * 10 + ki] + qp_ac0[pos];
        }
    }

    let mut yd0 = vec![0i64; n];
    let mut ct0 = vec![0i64; n];
    for i in 0..n {
        let idx = i * 10;
        let u_b = use_m[idx] != 0;
        let py0 = lattice_primary(pred_al0[i], pred_ac0[i], c[idx], s[idx], u_b, qx1[i], qy1[i]);
        let px0 = lattice_secondary(y[idx], pred_ac0[i], c[idx], s[idx], u_b, qx1[i], qy1[i]);
        yd0[i] = y[idx].wrapping_sub(py0);
        ct0[i] = x[idx].wrapping_sub(px0);
    }
    (yd0, ct0)
}

#[allow(clippy::too_many_arguments)]
pub fn decode_sky_mapper_positions(
    yd0: &[i64],    // (n,)
    ct0: &[i64],    // (n,)
    v: &[u8],       // (n, 10)
    c: &[f64],      // (n, 10)
    s: &[f64],      // (n, 10)
    use_m: &[u8],   // (n, 10)
    qx1: &[f64],    // (n,)
    qy1: &[f64],    // (n,)
    p_ac: &[f64],   // (n, 10)
    p_al: &[f64],   // (n, 10)
    k_anc: &[i64],  // (n,)
    al_o: &[f64],   // (n, 10)
    ac_o: &[f64],   // (n, 10)
    row: &[i64],    // (n,)
    bucket: &[i64], // (n,)
    t_corr: &[i64], // (n, 10)
    mu: &[f32],     // (n, 10)
    threads: usize,
) -> (Vec<i64>, Vec<i64>) {
    let n = qx1.len();
    let mut y0_out = vec![0i64; n];
    let mut x0_out = vec![0i64; n];
    let mut ref_al0 = vec![0.0f64; n];
    let mut ref_t0 = vec![0i64; n];
    let mut ref_c0 = vec![-1i64; n];
    let mut idx0 = Vec::new();

    for i in 0..n {
        if v[i * 10] == 0 {
            continue;
        }
        let mut has_ref = false;
        for rc in 1..10 {
            if v[i * 10 + rc] != 0 {
                ref_al0[i] = al_o[i * 10 + rc];
                ref_t0[i] = t_corr[i * 10 + rc];
                ref_c0[i] = rc as i64;
                has_ref = true;
                break;
            }
        }
        let ki = k_anc[i] as usize;
        if has_ref && v[i * 10 + ki] != 0 {
            idx0.push(i);
        } else {
            let idx = i * 10;
            let u_b = use_m[idx] != 0;
            let py_fb = lattice_primary(p_al[idx], p_ac[idx], c[idx], s[idx], u_b, qx1[i], qy1[i]);
            let yp = yd0[i].wrapping_add(py_fb);
            y0_out[i] = yp;
            let px_fb = lattice_secondary(yp, p_ac[idx], c[idx], s[idx], u_b, qx1[i], qy1[i]);
            x0_out[i] = ct0[i].wrapping_add(px_fb);
        }
    }

    if !idx0.is_empty() {
        let (s0, grp0) = sort_valid(&idx0, 0, mu, bucket, row, &ref_c0, threads);
        let m0 = s0.len();
        let mu0_s: Vec<f64> = s0.iter().map(|&gi| mu[gi * 10] as f64).collect();
        let dt0_s: Vec<f64> = s0.iter().map(|&gi| (t_corr[gi * 10] - ref_t0[gi]) as f64).collect();
        let ref_al0_s: Vec<f64> = s0.iter().map(|&gi| ref_al0[gi]).collect();
        let ac_k_s: Vec<f64> = s0.iter().map(|&gi| ac_o[gi * 10 + (k_anc[gi] as usize)]).collect();
        let mut q_al0_s = vec![0.0f64; m0];
        let mut q_ac0_s = vec![0.0f64; m0];
        let mut known = vec![false; m0];

        for &stride in &ALAC_STRIDES {
            let mut pos = if stride == 64 { 0 } else { stride };
            let step_p = if stride == 64 { 64 } else { 2 * stride };
            while pos < m0 {
                let (qp_al, qp_ac) = if stride == 64 {
                    (0.0, 0.0)
                } else {
                    let lp = pos - stride;
                    let rp = (pos + stride).min(m0 - 1);
                    let sl = grp0[pos] == grp0[lp];
                    let sr = known[rp] && (grp0[pos] == grp0[rp]);
                    let w = ((mu0_s[pos] - mu0_s[lp]) / (mu0_s[rp] - mu0_s[lp]).max(1.0e-6)).clamp(0.0, 1.0);
                    let q1 = if sl && sr {
                        q_al0_s[lp] + w * (q_al0_s[rp] - q_al0_s[lp])
                    } else if sl {
                        q_al0_s[lp]
                    } else if sr {
                        q_al0_s[rp]
                    } else {
                        0.0
                    };
                    let q2 = if sl && sr {
                        q_ac0_s[lp] + w * (q_ac0_s[rp] - q_ac0_s[lp])
                    } else if sl {
                        q_ac0_s[lp]
                    } else if sr {
                        q_ac0_s[rp]
                    } else {
                        0.0
                    };
                    (q1, q2)
                };
                let gi = s0[pos];
                let idx = gi * 10;
                let u_p = use_m[idx] != 0;
                let p_al0 = ref_al0_s[pos] + ALAC_OMEGA0 * dt0_s[pos] + qp_al;
                let p_ac0 = ac_k_s[pos] + qp_ac;
                let py_p = lattice_primary(p_al0, p_ac0, c[idx], s[idx], u_p, qx1[gi], qy1[gi]);
                let y_p = yd0[gi].wrapping_add(py_p);
                y0_out[gi] = y_p;
                let px_p = lattice_secondary(y_p, p_ac0, c[idx], s[idx], u_p, qx1[gi], qy1[gi]);
                let x_p = ct0[gi].wrapping_add(px_p);
                x0_out[gi] = x_p;

                let mut xp = ((if u_p { x_p } else { y_p }) as f64) / qx1[gi];
                let mut yp = ((if u_p { y_p } else { x_p }) as f64) / qy1[gi];
                let hp = 1.0 + 0.5 * (xp * xp + yp * yp);
                xp *= hp;
                yp *= hp;
                let al_p = (c[idx] * yp - s[idx] * xp) * RADAL;
                let ac_p = (c[idx] * xp + s[idx] * yp) * RADAL;
                q_al0_s[pos] = (al_p - ref_al0_s[pos]) - ALAC_OMEGA0 * dt0_s[pos];
                q_ac0_s[pos] = ac_p - ac_k_s[pos];
                known[pos] = true;
                pos += step_p;
            }
        }
    }

    (y0_out, x0_out)
}
