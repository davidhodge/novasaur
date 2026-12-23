//! Scan angles, coded along the time order of each star from a coarse grid to a fine one.

use crate::angle_lanes;
use crate::angle_lanes::{direction, Level};
use crate::maths::{det_atan2_scalar, det_sincos_scalar, det_solve_const, CANON_NAN_F64, DEG2RAD, RAD2DEG};
use crate::numbers::pco_compress_typed;
use crate::sorting::{flip, i64_sort_key, radix_argsort, radix_order};
use crate::support::{blocks, run_with_threads, Out};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub fn scan_frame(ra: &[f64], dec: &[f64], threads: usize) -> (Vec<f64>, Vec<f64>) {
    let n = ra.len();
    let mut p = vec![0.0f64; n * 3];
    let mut q = vec![0.0f64; n * 3];
    if threads == 1 || n < 4096 {
        for i in 0..n {
            let (s, c) = det_sincos_scalar(ra[i] * DEG2RAD);
            let (sv, cv) = det_sincos_scalar(dec[i] * DEG2RAD);
            p[i * 3] = -s;
            p[i * 3 + 1] = c;
            p[i * 3 + 2] = 0.0;
            q[i * 3] = -c * sv;
            q[i * 3 + 1] = -s * sv;
            q[i * 3 + 2] = cv;
        }
    } else {
        run_with_threads(threads, || {
            p.par_chunks_mut(3).zip(q.par_chunks_mut(3)).enumerate().for_each(|(i, (pi, qi))| {
                let (s, c) = det_sincos_scalar(ra[i] * DEG2RAD);
                let (sv, cv) = det_sincos_scalar(dec[i] * DEG2RAD);
                pi[0] = -s;
                pi[1] = c;
                pi[2] = 0.0;
                qi[0] = -c * sv;
                qi[1] = -s * sv;
                qi[2] = cv;
            });
        });
    }
    (p, q)
}

#[inline]
fn extract_and_sort_angle_mask(
    t_flat: &[i64],
    mask_flat: &[u8],
    n_cols: usize,
    threads: usize,
) -> (Vec<i64>, Vec<usize>, Vec<usize>, Vec<(i64, usize)>) {
    let mut flat_pos = Vec::new();
    let mut keys = Vec::new();
    for (i, &m) in mask_flat.iter().enumerate() {
        if m != 0 {
            flat_pos.push(i);
            keys.push(i64_sort_key(t_flat[i]));
        }
    }
    let m_len = keys.len();
    let _ = threads;
    let order: Vec<(i64, usize)> =
        radix_argsort(&keys).into_iter().map(|k| (t_flat[flat_pos[k as usize]], k as usize)).collect();
    let mut tm = Vec::with_capacity(m_len);
    let mut id_ = Vec::with_capacity(m_len);
    for &(t_val, k) in &order {
        tm.push(t_val);
        id_.push(flat_pos[k] / n_cols);
    }
    (tm, id_, flat_pos, order)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_spin_axis_row12(
    xr: usize,
    j_base: usize,
    piece: usize,
    id_: &[usize],
    tm: &[i64],
    p: &[f64],
    q: &[f64],
    w: &[f64],
) -> f64 {
    let t_x = tm[xr];
    let mut near_row = [0usize; 12];
    for k in 0..12 {
        near_row[k] = piece * (j_base + k);
    }
    let mut dy = [0.0f64; 12];
    let mut max_dy = 1.0e-6f64;
    for k in 0..12 {
        let v = (tm[near_row[k]] - t_x) as f64 * 1.0e-9;
        dy[k] = v;
        let av = v.abs();
        if av > max_dy || av.is_nan() {
            max_dy = av;
        }
    }
    for k in 0..12 {
        dy[k] /= max_dy;
    }

    let mid_idx = near_row[6];
    let midw = [w[mid_idx * 3], w[mid_idx * 3 + 1], w[mid_idx * 3 + 2]];

    let src_id = id_[xr];
    let px = [p[src_id * 3], p[src_id * 3 + 1], p[src_id * 3 + 2]];
    let qx = [q[src_id * 3], q[src_id * 3 + 1], q[src_id * 3 + 2]];

    let e0 = [px[1] * qx[2] - px[2] * qx[1], px[2] * qx[0] - px[0] * qx[2], px[0] * qx[1] - px[1] * qx[0]];
    let e1 = [e0[1] * midw[2] - e0[2] * midw[1], e0[2] * midw[0] - e0[0] * midw[2], e0[0] * midw[1] - e0[1] * midw[0]];

    let mut a_arr = [0.0f64; 12];
    let mut b_arr = [0.0f64; 12];
    let mut c_arr = [0.0f64; 12];
    let mut max_c = 1.0e-12f64;

    for k in 0..12 {
        let wi = near_row[k] * 3;
        let w0 = w[wi];
        let w1 = w[wi + 1];
        let w2 = w[wi + 2];
        b_arr[k] = (w0 * e1[0] + w1 * e1[1]) + w2 * e1[2];
        a_arr[k] = (w0 * midw[0] + w1 * midw[1]) + w2 * midw[2];
        let ck = (w0 * e0[0] + w1 * e0[1]) + w2 * e0[2];
        c_arr[k] = ck;
        let ac = ck.abs();
        if ac > max_c || ac.is_nan() {
            max_c = ac;
        }
    }
    let scale = max_c;
    for k in 0..12 {
        c_arr[k] /= scale;
    }

    let mut gram = [0.0f64; 64];
    let mut rhs = [0.0f64; 8];
    let mut mk = [0.0f64; 8];

    for k in 0..12 {
        let mut u = 1.0f64;
        let d = dy[k];
        let ak = a_arr[k];
        let ck = c_arr[k];
        for dp in 0..4 {
            mk[2 * dp] = ak * u;
            mk[2 * dp + 1] = ck * u;
            if dp + 1 < 4 {
                u *= d;
            }
        }
        let bk = b_arr[k];
        for i in 0..8 {
            let mi = mk[i];
            for j in i..8 {
                gram[i * 8 + j] += mi * mk[j];
            }
            rhs[i] -= mi * bk;
        }
    }
    for i in 0..8 {
        gram[i * 8 + i] += 1.0e-12;
        for j in (i + 1)..8 {
            gram[j * 8 + i] = gram[i * 8 + j];
        }
    }

    let mut coef = [0.0f64; 8];
    det_solve_const::<8, 64>(&mut gram, &mut rhs, &mut coef);

    let c0 = coef[0];
    let c1_scaled = coef[1] / scale;
    let z0 = (e1[0] + c0 * midw[0]) + c1_scaled * e0[0];
    let z1 = (e1[1] + c0 * midw[1]) + c1_scaled * e0[1];
    let z2 = (e1[2] + c0 * midw[2]) + c1_scaled * e0[2];

    let zq = (z0 * qx[0] + z1 * qx[1]) + z2 * qx[2];
    let zp = (z0 * px[0] + z1 * px[1]) + z2 * px[2];
    let pred = det_atan2_scalar(zq, -zp) * RAD2DEG;
    if pred.is_finite() {
        pred
    } else {
        0.0
    }
}

#[inline(always)]
fn compute_w_vec(act_deg: f64, src_id: usize, p: &[f64], q: &[f64]) -> [f64; 3] {
    let (sa, ca) = det_sincos_scalar(act_deg * DEG2RAD);
    let b = src_id * 3;
    [p[b] * sa + q[b] * ca, p[b + 1] * sa + q[b + 1] * ca, p[b + 2] * sa + q[b + 2] * ca]
}

#[allow(clippy::too_many_arguments)]
pub fn encode_angle_words(
    t_flat: &[i64],
    ra: &[f64],
    dec: &[f64],
    mask_flat: &[u8],
    n_cols: usize,
    values_flat: &[f64],
    threads: usize,
) -> Vec<u64> {
    let ((tm, id_, flat_pos, order), (p, q)) = if threads == 1 {
        (extract_and_sort_angle_mask(t_flat, mask_flat, n_cols, 1), scan_frame(ra, dec, 1))
    } else {
        run_with_threads(threads, || {
            rayon::join(
                || extract_and_sort_angle_mask(t_flat, mask_flat, n_cols, threads),
                || scan_frame(ra, dec, threads),
            )
        })
    };

    let m_len = tm.len();
    if m_len == 0 {
        return Vec::new();
    }
    let mut actual = Vec::with_capacity(m_len);
    for &(_, k) in &order {
        actual.push(values_flat[flat_pos[k]]);
    }
    let mut errors = vec![0i64; m_len];
    let mut w = vec![0.0f64; m_len * 3];

    let strides = [64usize, 32, 16, 8, 4, 2, 1];
    for &stride in &strides {
        let v_off = if stride == 64 { 0 } else { stride };
        if v_off >= m_len {
            continue;
        }
        let piece = stride * if v_off != 0 { 2 } else { 1 };
        let n_lvl = (m_len - 1 - v_off) / piece + 1;
        let do_pred = v_off != 0 && m_len > stride * 24;
        let j_max = if do_pred { ((m_len - 1) / piece) as isize - 11 } else { 0 };
        let need_w = stride > 1;

        if threads == 1 || n_lvl < 256 {
            for r in 0..n_lvl {
                let xr = v_off + r * piece;
                let pred = if do_pred {
                    let j_base = ((xr / piece) as isize - 5).max(0).min(j_max) as usize;
                    predict_spin_axis_row12(xr, j_base, piece, &id_, &tm, &p, &q, &w)
                } else {
                    0.0
                };
                let act = actual[xr];
                errors[xr] = (act.to_bits() as i64).wrapping_sub(pred.to_bits() as i64);
                if need_w {
                    let wv = compute_w_vec(act, id_[xr], &p, &q);
                    w[xr * 3] = wv[0];
                    w[xr * 3 + 1] = wv[1];
                    w[xr * 3 + 2] = wv[2];
                }
            }
        } else if need_w {
            let mut res_lvl = vec![(0i64, [0.0f64; 3]); n_lvl];
            run_with_threads(threads, || {
                res_lvl.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let xr = v_off + r * piece;
                    let pred = if do_pred {
                        let j_base = ((xr / piece) as isize - 5).max(0).min(j_max) as usize;
                        predict_spin_axis_row12(xr, j_base, piece, &id_, &tm, &p, &q, &w)
                    } else {
                        0.0
                    };
                    let act = actual[xr];
                    let err = (act.to_bits() as i64).wrapping_sub(pred.to_bits() as i64);
                    let wv = compute_w_vec(act, id_[xr], &p, &q);
                    *dst = (err, wv);
                });
            });
            for (r, &(err, wv)) in res_lvl.iter().enumerate() {
                let xr = v_off + r * piece;
                errors[xr] = err;
                w[xr * 3] = wv[0];
                w[xr * 3 + 1] = wv[1];
                w[xr * 3 + 2] = wv[2];
            }
        } else {
            let mut err_lvl = vec![0i64; n_lvl];
            run_with_threads(threads, || {
                err_lvl.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let xr = v_off + r * piece;
                    let pred = if do_pred {
                        let j_base = ((xr / piece) as isize - 5).max(0).min(j_max) as usize;
                        predict_spin_axis_row12(xr, j_base, piece, &id_, &tm, &p, &q, &w)
                    } else {
                        0.0
                    };
                    let act = actual[xr];
                    *dst = (act.to_bits() as i64).wrapping_sub(pred.to_bits() as i64);
                });
            });
            for (r, &err) in err_lvl.iter().enumerate() {
                errors[v_off + r * piece] = err;
            }
        }
    }

    errors.into_iter().map(|e| ((e << 1) ^ (e >> 63)) as u64).collect()
}

#[allow(clippy::too_many_arguments)]
pub fn decode_angle_words(
    t_flat: &[i64],
    ra: &[f64],
    dec: &[f64],
    mask_flat: &[u8],
    n_cols: usize,
    zz_values: &[u64],
    threads: usize,
) -> Result<Vec<f64>, String> {
    let ((tm, id_, flat_pos, order), (p, q)) = if threads == 1 {
        (extract_and_sort_angle_mask(t_flat, mask_flat, n_cols, 1), scan_frame(ra, dec, 1))
    } else {
        run_with_threads(threads, || {
            rayon::join(
                || extract_and_sort_angle_mask(t_flat, mask_flat, n_cols, threads),
                || scan_frame(ra, dec, threads),
            )
        })
    };

    let m_len = tm.len();
    if zz_values.len() != m_len {
        return Err(format!("decode_angle_words length mismatch: values={} vs mask={m_len}", zz_values.len()));
    }
    let mut z = vec![CANON_NAN_F64; mask_flat.len()];
    if m_len == 0 {
        return Ok(z);
    }

    let errors: Vec<i64> = zz_values.iter().map(|&u| ((u >> 1) as i64) ^ (-((u & 1) as i64))).collect();
    let mut actual = vec![0.0f64; m_len];
    let mut w = vec![0.0f64; m_len * 3];

    let strides = [64usize, 32, 16, 8, 4, 2, 1];
    for &stride in &strides {
        let v_off = if stride == 64 { 0 } else { stride };
        if v_off >= m_len {
            continue;
        }
        let piece = stride * if v_off != 0 { 2 } else { 1 };
        let n_lvl = (m_len - 1 - v_off) / piece + 1;
        let do_pred = v_off != 0 && m_len > stride * 24;
        let j_max = if do_pred { ((m_len - 1) / piece) as isize - 11 } else { 0 };
        let need_w = stride > 1;

        if threads == 1 || n_lvl < 256 {
            for r in 0..n_lvl {
                let xr = v_off + r * piece;
                let pred = if do_pred {
                    let j_base = ((xr / piece) as isize - 5).max(0).min(j_max) as usize;
                    predict_spin_axis_row12(xr, j_base, piece, &id_, &tm, &p, &q, &w)
                } else {
                    0.0
                };
                let act_bits = (pred.to_bits() as i64).wrapping_add(errors[xr]) as u64;
                let act = f64::from_bits(act_bits);
                actual[xr] = act;
                if need_w {
                    let wv = compute_w_vec(act, id_[xr], &p, &q);
                    w[xr * 3] = wv[0];
                    w[xr * 3 + 1] = wv[1];
                    w[xr * 3 + 2] = wv[2];
                }
            }
        } else if need_w {
            let mut res_lvl = vec![(0.0f64, [0.0f64; 3]); n_lvl];
            run_with_threads(threads, || {
                res_lvl.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let xr = v_off + r * piece;
                    let pred = if do_pred {
                        let j_base = ((xr / piece) as isize - 5).max(0).min(j_max) as usize;
                        predict_spin_axis_row12(xr, j_base, piece, &id_, &tm, &p, &q, &w)
                    } else {
                        0.0
                    };
                    let act_bits = (pred.to_bits() as i64).wrapping_add(errors[xr]) as u64;
                    let act = f64::from_bits(act_bits);
                    let wv = compute_w_vec(act, id_[xr], &p, &q);
                    *dst = (act, wv);
                });
            });
            for (r, &(act, wv)) in res_lvl.iter().enumerate() {
                let xr = v_off + r * piece;
                actual[xr] = act;
                w[xr * 3] = wv[0];
                w[xr * 3 + 1] = wv[1];
                w[xr * 3 + 2] = wv[2];
            }
        } else {
            let mut act_lvl = vec![0.0f64; n_lvl];
            run_with_threads(threads, || {
                act_lvl.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let xr = v_off + r * piece;
                    let pred = if do_pred {
                        let j_base = ((xr / piece) as isize - 5).max(0).min(j_max) as usize;
                        predict_spin_axis_row12(xr, j_base, piece, &id_, &tm, &p, &q, &w)
                    } else {
                        0.0
                    };
                    let act_bits = (pred.to_bits() as i64).wrapping_add(errors[xr]) as u64;
                    *dst = f64::from_bits(act_bits);
                });
            });
            for (r, &act) in act_lvl.iter().enumerate() {
                actual[v_off + r * piece] = act;
            }
        }
    }

    for (pos, &(_, k)) in order.iter().enumerate() {
        z[flat_pos[k]] = actual[pos];
    }
    Ok(z)
}

const ANGLE_V3_STRIDES: [usize; 10] = [512, 256, 128, 64, 32, 16, 8, 4, 2, 1];

#[inline]
fn frame_pco_blob_typed<T: pco::data_types::Number>(slice: &[T], pco_level: usize) -> Result<Vec<u8>, String> {
    if slice.is_empty() {
        return Ok(0u32.to_le_bytes().to_vec());
    }
    let comp = pco_compress_typed(slice, pco_level, None)?;
    let mut out = Vec::with_capacity(4 + comp.len());
    out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn encode_angles(
    t_flat: &[i64],
    ra: &[f64],
    dec: &[f64],
    mask_flat: &[u8],
    n_cols: usize,
    values_flat: &[f64],
    pco_level: usize,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let ((tm, id_, flat_pos, order), (p, q)) = if threads == 1 {
        (extract_and_sort_angle_mask(t_flat, mask_flat, n_cols, 1), scan_frame(ra, dec, 1))
    } else {
        run_with_threads(threads, || {
            rayon::join(
                || extract_and_sort_angle_mask(t_flat, mask_flat, n_cols, threads),
                || scan_frame(ra, dec, threads),
            )
        })
    };

    let m_len = tm.len();
    let mut actual = Vec::with_capacity(m_len);
    for &(_, k) in &order {
        actual.push(values_flat[flat_pos[k]]);
    }
    // The encoder knows every angle, so the star directions that support the
    // predictions are ready before the first level. The finest level supports
    // nothing, which leaves the even observations.
    let row: Vec<u32> = id_.iter().map(|&i| i as u32).collect();
    let even = m_len.div_ceil(2);
    let mut dirs: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0f64; even]);
    {
        let [wx, wy, wz] = &mut dirs;
        let fill = |(part, ((wx, wy), wz)): (usize, ((&mut [f64], &mut [f64]), &mut [f64]))| {
            let first = part * 4096;
            let x: Vec<f64> = (0..wx.len()).map(|i| actual[2 * (first + i)] * DEG2RAD).collect();
            let (mut s, mut c) = (vec![0.0; x.len()], vec![0.0; x.len()]);
            angle_lanes::sincos_into(&x, &mut s, &mut c);
            for i in 0..x.len() {
                let b = row[2 * (first + i)] as usize * 3;
                wx[i] = p[b] * s[i] + q[b] * c[i];
                wy[i] = p[b + 1] * s[i] + q[b + 1] * c[i];
                wz[i] = p[b + 2] * s[i] + q[b + 2] * c[i];
            }
        };
        if threads == 1 {
            wx.chunks_mut(4096).zip(wy.chunks_mut(4096)).zip(wz.chunks_mut(4096)).enumerate().for_each(fill);
        } else {
            run_with_threads(threads, || {
                wx.par_chunks_mut(4096)
                    .zip(wy.par_chunks_mut(4096))
                    .zip(wz.par_chunks_mut(4096))
                    .enumerate()
                    .for_each(fill)
            });
        }
    }

    let anc: Vec<f64> = actual.iter().step_by(ANGLE_V3_STRIDES[0]).copied().collect();
    let mut lvl_errs: Vec<Vec<i64>> = Vec::with_capacity(9);
    for &stride in &ANGLE_V3_STRIDES[1..] {
        if stride >= m_len {
            lvl_errs.push(Vec::new());
            continue;
        }
        let piece = 2 * stride;
        let n_lvl = (m_len - 1 - stride) / piece + 1;
        let mut pred = vec![0.0f64; n_lvl];
        if m_len > stride * 24 {
            let tm_grid: Vec<i64> = tm.iter().step_by(piece).copied().collect();
            let [wx, wy, wz]: [Vec<f64>; 3] =
                std::array::from_fn(|k| dirs[k].iter().step_by(stride).copied().collect());
            let level = angle_lanes::Level {
                tm_grid: &tm_grid,
                wx: &wx,
                wy: &wy,
                wz: &wz,
                offset: stride,
                piece,
                j_max: (m_len - 1) / piece - 11,
                tm: &tm,
                row: &row,
                p: &p,
                q: &q,
            };
            if threads == 1 || n_lvl < 256 {
                angle_lanes::level_predict(&level, 0, &mut pred);
            } else {
                run_with_threads(threads, || {
                    pred.par_chunks_mut(2048)
                        .enumerate()
                        .for_each(|(part, out)| angle_lanes::level_predict(&level, part * 2048, out));
                });
            }
        }
        lvl_errs.push(
            pred.iter()
                .enumerate()
                .map(|(r, x)| (actual[stride + r * piece].to_bits() as i64).wrapping_sub(x.to_bits() as i64))
                .collect(),
        );
    }

    let (b0_res, rest_res): (Result<Vec<u8>, String>, Result<Vec<Vec<u8>>, String>) = if threads == 1 {
        (frame_pco_blob_typed(&anc, pco_level), lvl_errs.iter().map(|le| frame_pco_blob_typed(le, pco_level)).collect())
    } else {
        run_with_threads(threads, || {
            rayon::join(
                || frame_pco_blob_typed(&anc, pco_level),
                || lvl_errs.par_iter().map(|le| frame_pco_blob_typed(le, pco_level)).collect(),
            )
        })
    };
    let b0 = b0_res?;
    let rest = rest_res?;
    let total_bytes = b0.len() + rest.iter().map(|v| v.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&b0);
    for chunk in rest {
        out.extend_from_slice(&chunk);
    }
    Ok(out)
}

const STRIDES: [usize; 10] = [512, 256, 128, 64, 32, 16, 8, 4, 2, 1];

const BLOCK: usize = 4096;

/// Merge the grid with the new points that lie halfway between its points.
fn interleave<T: Copy + Default + Send + Sync>(grid: &[T], new: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(grid.len() + new.len());
    for (i, &g) in grid.iter().enumerate() {
        out.push(g);
        if let Some(&x) = new.get(i) {
            out.push(x);
        }
    }
    out
}

pub fn angles_decode(
    anchors: &[f64],
    errs: &[&[i64]],
    t: &[i64],
    ra: &[f64],
    dec: &[f64],
    mask: &[u8],
    n_cols: usize,
    threads: usize,
) -> Result<Vec<f64>, String> {
    let gather = || {
        let count = mask.iter().filter(|&&m| m != 0).count();
        let mut place = Vec::with_capacity(count);
        let mut keys = Vec::with_capacity(count);
        for (i, (&m, &x)) in mask.iter().zip(t).enumerate() {
            if m != 0 {
                place.push(i as u32);
                keys.push(flip(x));
            }
        }
        let order = radix_order(&keys);
        let tm: Vec<i64> = order.iter().map(|&k| (keys[k as usize] ^ (1 << 63)) as i64).collect();
        let place: Vec<u32> = order.iter().map(|&k| place[k as usize]).collect();
        let row: Vec<u32> = place.iter().map(|&i| i / n_cols as u32).collect();
        (tm, place, row)
    };
    if mask.len() >= u32::MAX as usize {
        return Err("Too many position angles for one packet".to_string());
    }
    let ((tm, place, row), (p, q)) = if threads == 1 {
        (gather(), scan_frame(ra, dec, 1))
    } else {
        run_with_threads(threads, || rayon::join(gather, || scan_frame(ra, dec, threads)))
    };
    let m = tm.len();
    let mut z = vec![CANON_NAN_F64; mask.len()];
    if m == 0 {
        return Ok(z);
    }
    let out = Out(z.as_mut_ptr());
    let n0 = (m - 1) / STRIDES[0] + 1;
    if anchors.len() != n0 {
        return Err(format!("Position angle anchor count mismatch: {} != {n0}", anchors.len()));
    }
    let mut tg: Vec<i64> = tm.iter().step_by(STRIDES[0]).copied().collect();
    let mut wg: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(n0));
    for (r, &a) in anchors.iter().enumerate() {
        let x = r * STRIDES[0];
        let d = direction(a, row[x] as usize, &p, &q);
        for k in 0..3 {
            wg[k].push(d[k]);
        }
        // SAFETY: `place` holds distinct positions below mask.len().
        unsafe { out.put(place[x] as usize, a) };
    }
    for (level, &stride) in STRIDES.iter().enumerate().skip(1) {
        let err = errs[level - 1];
        let n = if stride < m { (m - 1 - stride) / (2 * stride) + 1 } else { 0 };
        if err.len() != n {
            return Err(format!("Position angle level {level} count mismatch: {} != {n}", err.len()));
        }
        if n == 0 {
            continue;
        }
        let piece = 2 * stride;
        let want = stride > 1;
        let model = m > stride * 24;
        let v = Level {
            tm_grid: &tg,
            wx: &wg[0],
            wy: &wg[1],
            wz: &wg[2],
            offset: stride,
            piece,
            j_max: if model { (m - 1) / piece - 11 } else { 0 },
            tm: &tm,
            row: &row,
            p: &p,
            q: &q,
        };
        let mut wn: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; if want { n } else { 0 }]);
        let [w0, w1, w2] = &mut wn;
        let w = [Out(w0.as_mut_ptr()), Out(w1.as_mut_ptr()), Out(w2.as_mut_ptr())];
        blocks(threads, n, BLOCK, |first, len| {
            let mut buf = [0.0f64; BLOCK];
            let act = &mut buf[..len];
            let e = &err[first..first + len];
            if model {
                // SAFETY: blocks cover disjoint ranges of the level.
                let dir =
                    want.then(|| unsafe { [w[0].part(first, len), w[1].part(first, len), w[2].part(first, len)] });
                angle_lanes::level_decode(&v, first, e, act, dir);
            } else {
                for i in 0..len {
                    act[i] = f64::from_bits(e[i] as u64);
                    if want {
                        let d = direction(act[i], row[stride + (first + i) * piece] as usize, &p, &q);
                        for k in 0..3 {
                            unsafe { w[k].put(first + i, d[k]) };
                        }
                    }
                }
            }
            for (i, &a) in act.iter().enumerate() {
                // SAFETY: `place` holds distinct positions below mask.len().
                unsafe { out.put(place[stride + (first + i) * piece] as usize, a) };
            }
        });
        if want {
            let tn: Vec<i64> = tm[stride..].iter().step_by(piece).copied().collect();
            tg = interleave(&tg, &tn);
            for k in 0..3 {
                wg[k] = interleave(&wg[k], &wn[k]);
            }
        }
    }
    Ok(z)
}

/// Position angles from decoded anchors and per-level residuals.
#[pyfunction]
#[pyo3(signature = (anchors, errs, t, ra, dec, mask, threads = 0))]
#[allow(clippy::too_many_arguments)]
pub fn decode_angles<'py>(
    py: Python<'py>,
    anchors: PyReadonlyArray1<'py, f64>,
    errs: Vec<PyReadonlyArray1<'py, i64>>,
    t: PyReadonlyArrayDyn<'py, i64>,
    ra: PyReadonlyArray1<'py, f64>,
    dec: PyReadonlyArray1<'py, f64>,
    mask: PyReadonlyArrayDyn<'py, u8>,
    threads: usize,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = mask.shape().to_vec();
    if t.shape() != shape || shape.len() != 2 || errs.len() != 9 {
        return Err(PyValueError::new_err("decode_angles: bad input shapes"));
    }
    let e: Vec<&[i64]> = errs.iter().map(|x| x.as_slice()).collect::<Result<_, _>>()?;
    let (a, ts, r, d, m) = (anchors.as_slice()?, t.as_slice()?, ra.as_slice()?, dec.as_slice()?, mask.as_slice()?);
    if r.len() != shape[0] || d.len() != shape[0] {
        return Err(PyValueError::new_err("decode_angles: ra/dec length must match the mask"));
    }
    let z = py.allow_threads(|| angles_decode(a, &e, ts, r, d, m, shape[1], threads)).map_err(PyValueError::new_err)?;
    let z = ArrayD::from_shape_vec(IxDyn(&shape), z).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(z.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_angles, m)?)?;
    Ok(())
}
