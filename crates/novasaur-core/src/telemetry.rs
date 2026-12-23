//! Telemetry profile (`NVSR-TLM-v2\0`) for tables with a time and an entity column.
//!
//! Every numeric column is predicted from the same entity's earlier rows, or from
//! neighbouring rows, whichever packs smallest.

use std::collections::HashMap;

use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::reader::{FileReader, SerializedFileReader};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::columns::{
    column_chunk_offset, compute_row_group_spans, count_parquet_leaves, extract_column_from_batches, is_eligible_field,
    TypedColumn,
};
use crate::error::{NovasaurError, Result};
use crate::pages::{dehydrate_column_chunk, read_blob, read_u32, rehydrate_column_chunk, write_blob, write_u32};
use crate::values::{
    adaptive_compress_u32, adaptive_compress_u64, adaptive_decompress_u32, adaptive_decompress_u64,
    dyadic_linear_decode_32, dyadic_linear_decode_64, dyadic_linear_encode_32, dyadic_linear_encode_64,
    entity_lag_decode_32, entity_lag_decode_64, entity_lag_encode_32, entity_lag_encode_64, entity_linear_decode_32,
    entity_linear_decode_64, entity_linear_encode_32, entity_linear_encode_64, CompressionLevel,
};

pub const MAGIC: &[u8; 12] = b"NVSR-TLM-v2\0";
const DEFAULT_DYADIC_STRIDE: usize = 64;

const MODE_ADAPTIVE: u8 = 0;
const MODE_ORDERED: u8 = 1;
const MODE_DYADIC_LINEAR: u8 = 2;
const MODE_ENTITY_LAG: u8 = 3;
const MODE_ENTITY_LINEAR: u8 = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TelemetryHeaderCfg {
    time_col: Option<String>,
    entity_col: Option<String>,
    dyadic_stride: usize,
}

const TIME_CANDIDATES: &[&str] = &["timestamp_ns", "timestamp", "time_ns", "ts", "epoch_ns", "time", "t_ns"];

const ENTITY_CANDIDATES: &[&str] =
    &["vehicle_id", "vin", "symbol", "ticker", "entity_id", "device_id", "patient_id", "source_id", "fleet_id"];

#[inline]
fn estimate_residual_bits_64(res: &[u64], entities: Option<&[i64]>) -> u64 {
    let mut raw_bits = 0u64;
    let mut d1_bits = 0u64;
    let mut prev = 0u64;
    if let Some(ev) = entities {
        let mut ent_bits = 0u64;
        let mut prev_ent = [0u64; 64];
        for (i, &w) in res.iter().enumerate() {
            raw_bits += (64 - w.leading_zeros()) as u64;
            let dz1 = crate::values::zz64(w.wrapping_sub(prev) as i64);
            d1_bits += (64 - dz1.leading_zeros()) as u64;
            prev = w;

            let slot = (ev[i] as usize) & 63;
            let dze = crate::values::zz64(w.wrapping_sub(prev_ent[slot]) as i64);
            ent_bits += (64 - dze.leading_zeros()) as u64;
            prev_ent[slot] = w;
        }
        raw_bits.min(d1_bits).min(ent_bits)
    } else {
        for &w in res {
            raw_bits += (64 - w.leading_zeros()) as u64;
            let dz1 = crate::values::zz64(w.wrapping_sub(prev) as i64);
            d1_bits += (64 - dz1.leading_zeros()) as u64;
            prev = w;
        }
        raw_bits.min(d1_bits)
    }
}

#[inline]
fn estimate_residual_bits_32(res: &[u32], entities: Option<&[i64]>) -> u64 {
    let mut raw_bits = 0u64;
    let mut d1_bits = 0u64;
    let mut prev = 0u32;
    if let Some(ev) = entities {
        let mut ent_bits = 0u64;
        let mut prev_ent = [0u32; 64];
        for (i, &w) in res.iter().enumerate() {
            raw_bits += (32 - w.leading_zeros()) as u64;
            let dz1 = crate::values::zz32(w.wrapping_sub(prev) as i32);
            d1_bits += (32 - dz1.leading_zeros()) as u64;
            prev = w;

            let slot = (ev[i] as usize) & 63;
            let dze = crate::values::zz32(w.wrapping_sub(prev_ent[slot]) as i32);
            ent_bits += (32 - dze.leading_zeros()) as u64;
            prev_ent[slot] = w;
        }
        raw_bits.min(d1_bits).min(ent_bits)
    } else {
        for &w in res {
            raw_bits += (32 - w.leading_zeros()) as u64;
            let dz1 = crate::values::zz32(w.wrapping_sub(prev) as i32);
            d1_bits += (32 - dz1.leading_zeros()) as u64;
            prev = w;
        }
        raw_bits.min(d1_bits)
    }
}

fn is_scalar_integer_anchor_field(field: &arrow_schema::Field) -> bool {
    matches!(
        field.data_type(),
        arrow_schema::DataType::Int16
            | arrow_schema::DataType::Int32
            | arrow_schema::DataType::Int64
            | arrow_schema::DataType::UInt16
            | arrow_schema::DataType::UInt32
            | arrow_schema::DataType::UInt64
            | arrow_schema::DataType::Timestamp(_, _)
    )
}

/// Fast schema inspection returning `true` when `time_col` or `entity_col` (explicit or
/// auto-detected candidate) resolves to an eligible scalar integer/timestamp column.
pub fn has_telemetry_anchors(data: &[u8], time_col: Option<&str>, entity_col: Option<&str>) -> Result<bool> {
    let bytes = Bytes::copy_from_slice(data);
    let reader = SerializedFileReader::new(bytes.clone())?;
    let meta = reader.metadata();
    if meta.num_row_groups() == 0 {
        return Ok(false);
    }

    let probe_builder = ParquetRecordBatchReaderBuilder::try_new(bytes)?;
    let arrow_schema = probe_builder.schema();
    let fields = arrow_schema.fields();

    let resolved_time =
        time_col.or_else(|| TIME_CANDIDATES.iter().copied().find(|&c| fields.iter().any(|f| f.name() == c)));
    let resolved_entity =
        entity_col.or_else(|| ENTITY_CANDIDATES.iter().copied().find(|&c| fields.iter().any(|f| f.name() == c)));

    if resolved_time.is_none() && resolved_entity.is_none() {
        return Ok(false);
    }

    let rg0 = meta.row_group(0);
    let mut leaf_cursor = 0usize;
    for field in fields.iter() {
        let n_leaves = count_parquet_leaves(field.data_type());
        if n_leaves == 1 {
            let fname = field.name().as_str();
            let matches_anchor = resolved_time == Some(fname) || resolved_entity == Some(fname);
            if matches_anchor && is_scalar_integer_anchor_field(field) {
                let cm = rg0.column(leaf_cursor);
                if is_eligible_field(field, cm.column_type()) {
                    return Ok(true);
                }
            }
        }
        leaf_cursor += n_leaves;
    }
    Ok(false)
}

/// Encode a Parquet file with the parameterized `telemetry` profile at a chosen `CompressionLevel`.
pub fn encode(
    data: &[u8],
    time_col: Option<&str>,
    entity_col: Option<&str>,
    level: CompressionLevel,
) -> Result<Vec<u8>> {
    let bytes = Bytes::copy_from_slice(data);
    let reader = SerializedFileReader::new(bytes.clone())?;
    let meta = reader.metadata();
    let num_rgs = meta.num_row_groups();

    let probe_builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())?;
    let arrow_schema = probe_builder.schema().clone();
    let field_names: Vec<String> = arrow_schema.fields().iter().map(|f| f.name().clone()).collect();

    let resolved_time = time_col
        .map(|s| s.to_string())
        .or_else(|| TIME_CANDIDATES.iter().find(|&&c| field_names.iter().any(|n| n == c)).map(|s| s.to_string()));
    let resolved_entity = entity_col
        .map(|s| s.to_string())
        .or_else(|| ENTITY_CANDIDATES.iter().find(|&&c| field_names.iter().any(|n| n == c)).map(|s| s.to_string()));

    let cfg = TelemetryHeaderCfg {
        time_col: resolved_time.clone(),
        entity_col: resolved_entity.clone(),
        dyadic_stride: DEFAULT_DYADIC_STRIDE,
    };
    let cfg_bytes = serde_json::to_vec(&cfg)?;

    if num_rgs == 0 {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&Sha256::digest(data));
        write_blob(&mut out, &cfg_bytes);
        write_u32(&mut out, 0);
        write_blob(&mut out, data);
        let trailer = Sha256::digest(&out);
        out.extend_from_slice(&trailer);
        return Ok(out);
    }

    let rg_spans = compute_row_group_spans(meta, data.len());
    let mut field_leaf_map: Vec<(usize, usize)> = Vec::new();
    let mut leaf_cursor = 0usize;
    for (field_idx, field) in arrow_schema.fields().iter().enumerate() {
        let n_leaves = count_parquet_leaves(field.data_type());
        if n_leaves == 1 {
            field_leaf_map.push((field_idx, leaf_cursor));
        }
        leaf_cursor += n_leaves;
    }

    // Encode all row groups in parallel via `rayon`!
    let rg_blobs: Result<Vec<Vec<u8>>> = (0..num_rgs)
        .into_par_iter()
        .map(|rg_idx| {
            let (base, end) = rg_spans[rg_idx];
            let rg_slice = &data[base..end];
            let rg_meta = meta.row_group(rg_idx);
            let n_rows = rg_meta.num_rows() as usize;

            let batch_reader = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())?
                .with_row_groups(vec![rg_idx])
                .with_batch_size(usize::MAX)
                .build()?;
            let mut batches = Vec::new();
            for b in batch_reader {
                batches.push(b?);
            }

            struct Cand {
                c_start: usize,
                c_end: usize,
                field_idx: usize,
                leaf_idx: usize,
            }
            let mut cands = Vec::new();
            for &(field_idx, leaf_idx) in &field_leaf_map {
                let cm = rg_meta.column(leaf_idx);
                if !is_eligible_field(arrow_schema.field(field_idx), cm.column_type()) {
                    continue;
                }
                let abs_start = column_chunk_offset(rg_meta, leaf_idx);
                if abs_start < base {
                    continue;
                }
                let c_start = abs_start - base;
                let c_end = c_start + cm.compressed_size() as usize;
                if c_end > rg_slice.len() {
                    continue;
                }
                cands.push(Cand { c_start, c_end, field_idx, leaf_idx });
            }
            cands.sort_by_key(|c| c.c_start);

            let mut non_overlapping = Vec::with_capacity(cands.len());
            let mut prev_end = 0usize;
            for c in cands {
                if c.c_start >= prev_end {
                    prev_end = c.c_end;
                    non_overlapping.push(c);
                }
            }

            // Dehydrate candidate columns in parallel via `rayon`.
            let dehydrated: Vec<Option<(usize, usize, String, Vec<u8>, TypedColumn)>> = non_overlapping
                .par_iter()
                .map(|c| {
                    let field = arrow_schema.field(c.field_idx);
                    let (vals, _is_list) = extract_column_from_batches(&batches, c.field_idx, field).ok()?;
                    let raw_bytes = vals.to_le_bytes();
                    let cm = rg_meta.column(c.leaf_idx);
                    let col_descr = cm.column_descr();
                    let recipe = dehydrate_column_chunk(
                        &rg_slice[c.c_start..c.c_end],
                        &raw_bytes,
                        vals.elem_size(),
                        cm.compression(),
                        col_descr.max_rep_level(),
                        col_descr.max_def_level(),
                    )
                    .ok()?;
                    Some((c.c_start, c.c_end, field.name().clone(), recipe, vals))
                })
                .collect();

            let mut ctrl = Vec::new();
            let mut extracted: Vec<(String, TypedColumn)> = Vec::new();
            let mut prev = 0usize;
            for item in dehydrated.into_iter().flatten() {
                let (c_start, c_end, fname, recipe, vals) = item;
                write_blob(&mut ctrl, &rg_slice[prev..c_start]);
                write_blob(&mut ctrl, &recipe);
                prev = c_end;
                extracted.push((fname, vals));
            }
            ctrl.extend_from_slice(&rg_slice[prev..]);
            let comp_ctrl = zstd::bulk::compress(&ctrl, level.ctrl_zstd_level())
                .map_err(|e| NovasaurError::Compression(format!("ctrl zstd failed: {e}")))?;

            // Identify anchor columns (`time_col`, `entity_col`) by position in `extracted`.
            let by_name: HashMap<&str, usize> =
                extracted.iter().enumerate().map(|(p, (name, _))| (name.as_str(), p)).collect();

            let time_pos = resolved_time
                .as_deref()
                .and_then(|n| by_name.get(n).copied())
                .filter(|&p| extracted[p].1.len() == n_rows && extracted[p].1.as_i64_anchor().is_some());
            let entity_pos = resolved_entity
                .as_deref()
                .and_then(|n| by_name.get(n).copied())
                .filter(|&p| extracted[p].1.len() == n_rows && extracted[p].1.as_i64_anchor().is_some());

            let t_vec: Option<Vec<i64>> = time_pos.and_then(|p| extracted[p].1.as_i64_anchor());
            let e_vec: Option<Vec<i64>> = entity_pos.and_then(|p| extracted[p].1.as_i64_anchor());

            // Compress all columns in parallel! Anchors are encoded with MODE_ADAPTIVE;
            // dependent columns screen timeline residual vectors in O(N) bit-width and run
            // adaptive compression only on the single lowest-`est_bits` timeline predictor.
            let compressed_cols: Result<Vec<(usize, u8, u8, Vec<u8>)>> = extracted
                .par_iter()
                .enumerate()
                .map(|(p_idx, (_fname, arr))| {
                    let mut best_mode = MODE_ADAPTIVE;
                    let mut best_payload = arr.adaptive_compress(level)?;

                    let is_anchor = Some(p_idx) == time_pos || Some(p_idx) == entity_pos;

                    if arr.is_float() && arr.has_negative_sign_bit() {
                        if let Some(comp_ord) = arr.adaptive_compress_ordered(level)? {
                            if comp_ord.len() < best_payload.len() {
                                best_mode = MODE_ORDERED;
                                best_payload = comp_ord;
                            }
                        }
                    }

                    if !is_anchor && arr.len() == n_rows {
                        let is_f = arr.is_float();
                        match arr.elem_size() {
                            8 => {
                                if let Some(words) = arr.to_u64_words() {
                                    let mut best_tlm: Option<(u8, u64, Vec<u64>)> = None;

                                    if let Some(ref tv) = t_vec {
                                        let res = dyadic_linear_encode_64(&words, tv, DEFAULT_DYADIC_STRIDE, is_f);
                                        let est_bits = estimate_residual_bits_64(&res, None);
                                        best_tlm = Some((MODE_DYADIC_LINEAR, est_bits, res));
                                    }
                                    if let Some(ref ev) = e_vec {
                                        let res = entity_lag_encode_64(&words, ev, is_f);
                                        let est_bits = estimate_residual_bits_64(&res, Some(ev));
                                        if best_tlm.as_ref().is_none_or(|&(_, b, _)| est_bits < b) {
                                            best_tlm = Some((MODE_ENTITY_LAG, est_bits, res));
                                        }
                                    }
                                    if let (Some(ref tv), Some(ref ev)) = (&t_vec, &e_vec) {
                                        let res = entity_linear_encode_64(&words, tv, ev, is_f);
                                        let est_bits = estimate_residual_bits_64(&res, Some(ev));
                                        if best_tlm.as_ref().is_none_or(|&(_, b, _)| est_bits < b) {
                                            best_tlm = Some((MODE_ENTITY_LINEAR, est_bits, res));
                                        }
                                    }

                                    if let Some((tlm_mode, _est_bits, best_res)) = best_tlm {
                                        let cand = adaptive_compress_u64(&best_res, level)?;
                                        if cand.len() < best_payload.len() {
                                            best_mode = tlm_mode;
                                            best_payload = cand;
                                        }
                                    }
                                }
                            }
                            4 => {
                                if let Some(words) = arr.to_u32_words() {
                                    let mut best_tlm: Option<(u8, u64, Vec<u32>)> = None;

                                    if let Some(ref tv) = t_vec {
                                        let res = dyadic_linear_encode_32(&words, tv, DEFAULT_DYADIC_STRIDE, is_f);
                                        let est_bits = estimate_residual_bits_32(&res, None);
                                        best_tlm = Some((MODE_DYADIC_LINEAR, est_bits, res));
                                    }
                                    if let Some(ref ev) = e_vec {
                                        let res = entity_lag_encode_32(&words, ev, is_f);
                                        let est_bits = estimate_residual_bits_32(&res, Some(ev));
                                        if best_tlm.as_ref().is_none_or(|&(_, b, _)| est_bits < b) {
                                            best_tlm = Some((MODE_ENTITY_LAG, est_bits, res));
                                        }
                                    }
                                    if let (Some(ref tv), Some(ref ev)) = (&t_vec, &e_vec) {
                                        let res = entity_linear_encode_32(&words, tv, ev, is_f);
                                        let est_bits = estimate_residual_bits_32(&res, Some(ev));
                                        if best_tlm.as_ref().is_none_or(|&(_, b, _)| est_bits < b) {
                                            best_tlm = Some((MODE_ENTITY_LINEAR, est_bits, res));
                                        }
                                    }

                                    if let Some((tlm_mode, _est_bits, best_res)) = best_tlm {
                                        let cand = adaptive_compress_u32(&best_res, level)?;
                                        if cand.len() < best_payload.len() {
                                            best_mode = tlm_mode;
                                            best_payload = cand;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    Ok((p_idx, arr.dtype_tag(), best_mode, best_payload))
                })
                .collect();
            let compressed_cols = compressed_cols?;

            let mut rg_buf = Vec::new();
            write_u32(&mut rg_buf, compressed_cols.len() as u32);
            write_u32(&mut rg_buf, time_pos.map(|p| p as u32).unwrap_or(u32::MAX));
            write_u32(&mut rg_buf, entity_pos.map(|p| p as u32).unwrap_or(u32::MAX));
            write_blob(&mut rg_buf, &comp_ctrl);
            for (p_idx, dtype_tag, mode, payload) in compressed_cols {
                write_u32(&mut rg_buf, p_idx as u32);
                rg_buf.push(dtype_tag);
                rg_buf.push(mode);
                write_blob(&mut rg_buf, &payload);
            }
            Ok(rg_buf)
        })
        .collect();
    let rg_blobs = rg_blobs?;

    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&Sha256::digest(data));
    write_blob(&mut out, &cfg_bytes);
    write_u32(&mut out, num_rgs as u32);
    for blob in rg_blobs {
        write_blob(&mut out, &blob);
    }
    let trailer = Sha256::digest(&out);
    out.extend_from_slice(&trailer);
    Ok(out)
}

/// Decode a `NVSR-TLM-v2` packet back into the exact original Apache Parquet bytes.
pub fn decode(packet: &[u8]) -> Result<Vec<u8>> {
    if packet.len() < MAGIC.len() + 32 + 4 + 32 || !packet.starts_with(MAGIC) {
        return Err(NovasaurError::InvalidPacket("invalid NVSR-TLM-v2 header".into()));
    }
    let body_end = packet.len() - 32;
    if Sha256::digest(&packet[..body_end]).as_slice() != &packet[body_end..] {
        return Err(NovasaurError::ChecksumMismatch("packet trailer SHA-256 mismatch".into()));
    }

    let mut pos = MAGIC.len();
    let expected_sha = &packet[pos..pos + 32];
    pos += 32;
    let cfg_bytes = read_blob(packet, &mut pos)?;
    let cfg: TelemetryHeaderCfg = serde_json::from_slice(cfg_bytes)?;
    let num_rgs = read_u32(packet, &mut pos)? as usize;

    if num_rgs == 0 {
        let raw = read_blob(packet, &mut pos)?;
        if pos != body_end {
            return Err(NovasaurError::InvalidPacket("trailing bytes in packet".into()));
        }
        if Sha256::digest(raw).as_slice() != expected_sha {
            return Err(NovasaurError::ChecksumMismatch("restored Parquet SHA-256 mismatch".into()));
        }
        return Ok(raw.to_vec());
    }

    let mut rg_slices = Vec::with_capacity(num_rgs);
    for _ in 0..num_rgs {
        rg_slices.push(read_blob(packet, &mut pos)?);
    }
    if pos != body_end {
        return Err(NovasaurError::InvalidPacket("trailing bytes in NVSR-TLM-v2 packet".into()));
    }

    // Decode all row groups in parallel via `rayon`!
    let restored_rgs: Result<Vec<Vec<u8>>> = rg_slices
        .par_iter()
        .map(|rg_bytes| {
            let mut rpos = 0usize;
            let n_cols = read_u32(rg_bytes, &mut rpos)? as usize;
            let time_pos_raw = read_u32(rg_bytes, &mut rpos)?;
            let entity_pos_raw = read_u32(rg_bytes, &mut rpos)?;
            let time_pos = if time_pos_raw == u32::MAX { None } else { Some(time_pos_raw as usize) };
            let entity_pos = if entity_pos_raw == u32::MAX { None } else { Some(entity_pos_raw as usize) };
            let comp_ctrl = read_blob(rg_bytes, &mut rpos)?;
            let ctrl = zstd::stream::decode_all(comp_ctrl)
                .map_err(|e| NovasaurError::Compression(format!("ctrl zstd decode failed: {e}")))?;

            let mut specs = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                let p_idx = read_u32(rg_bytes, &mut rpos)? as usize;
                if rpos + 2 > rg_bytes.len() {
                    return Err(NovasaurError::InvalidPacket("truncated col header".into()));
                }
                let dtype_tag = rg_bytes[rpos];
                let mode = rg_bytes[rpos + 1];
                rpos += 2;
                let payload = read_blob(rg_bytes, &mut rpos)?;
                specs.push((p_idx, dtype_tag, mode, payload));
            }

            // Decode anchor columns first so dependent columns can decode in parallel!
            let decode_anchor = |pos_opt: Option<usize>| -> Result<Option<Vec<i64>>> {
                if let Some(target_p) = pos_opt {
                    let &(_, dtype_tag, mode, payload) = specs
                        .iter()
                        .find(|s| s.0 == target_p)
                        .ok_or_else(|| NovasaurError::InvalidPacket("missing anchor column".into()))?;
                    let col = match mode {
                        MODE_ADAPTIVE => TypedColumn::adaptive_decompress(dtype_tag, payload)?,
                        MODE_ORDERED => TypedColumn::adaptive_decompress_ordered(dtype_tag, payload)?,
                        _ => {
                            return Err(NovasaurError::InvalidPacket(
                                "anchor column cannot use dependent predictor mode".into(),
                            ));
                        }
                    };
                    Ok(col.as_i64_anchor())
                } else {
                    Ok(None)
                }
            };

            let t_vec = decode_anchor(time_pos)?;
            let e_vec = decode_anchor(entity_pos)?;

            // Parse `ctrl` gaps and recipes sequentially.
            let mut cpos = 0usize;
            let mut gaps_and_recipes = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                let gap = read_blob(&ctrl, &mut cpos)?;
                let recipe = read_blob(&ctrl, &mut cpos)?;
                gaps_and_recipes.push((gap, recipe));
            }
            let tail = &ctrl[cpos..];

            // Decode + rehydrate all columns in parallel via `rayon`!
            let chunks: Result<Vec<(usize, Vec<u8>)>> = specs
                .par_iter()
                .map(|&(p_idx, dtype_tag, mode, payload)| {
                    let is_float = dtype_tag == crate::columns::DTYPE_F32 || dtype_tag == crate::columns::DTYPE_F64;
                    let is_64 = dtype_tag == crate::columns::DTYPE_I64
                        || dtype_tag == crate::columns::DTYPE_U64
                        || dtype_tag == crate::columns::DTYPE_F64;

                    let col = match mode {
                        MODE_ADAPTIVE => TypedColumn::adaptive_decompress(dtype_tag, payload)?,
                        MODE_ORDERED => TypedColumn::adaptive_decompress_ordered(dtype_tag, payload)?,
                        MODE_DYADIC_LINEAR => {
                            let tv = t_vec
                                .as_deref()
                                .ok_or_else(|| NovasaurError::InvalidPacket("missing time anchor".into()))?;
                            if is_64 {
                                let res = adaptive_decompress_u64(payload)?;
                                let words = dyadic_linear_decode_64(&res, tv, cfg.dyadic_stride, is_float);
                                TypedColumn::from_u64_words(dtype_tag, words)?
                            } else {
                                let res = adaptive_decompress_u32(payload)?;
                                let words = dyadic_linear_decode_32(&res, tv, cfg.dyadic_stride, is_float);
                                TypedColumn::from_u32_words(dtype_tag, words)?
                            }
                        }
                        MODE_ENTITY_LAG => {
                            let ev = e_vec
                                .as_deref()
                                .ok_or_else(|| NovasaurError::InvalidPacket("missing entity anchor".into()))?;
                            if is_64 {
                                let res = adaptive_decompress_u64(payload)?;
                                let words = entity_lag_decode_64(&res, ev, is_float);
                                TypedColumn::from_u64_words(dtype_tag, words)?
                            } else {
                                let res = adaptive_decompress_u32(payload)?;
                                let words = entity_lag_decode_32(&res, ev, is_float);
                                TypedColumn::from_u32_words(dtype_tag, words)?
                            }
                        }
                        MODE_ENTITY_LINEAR => {
                            let tv = t_vec
                                .as_deref()
                                .ok_or_else(|| NovasaurError::InvalidPacket("missing time anchor".into()))?;
                            let ev = e_vec
                                .as_deref()
                                .ok_or_else(|| NovasaurError::InvalidPacket("missing entity anchor".into()))?;
                            if is_64 {
                                let res = adaptive_decompress_u64(payload)?;
                                let words = entity_linear_decode_64(&res, tv, ev, is_float);
                                TypedColumn::from_u64_words(dtype_tag, words)?
                            } else {
                                let res = adaptive_decompress_u32(payload)?;
                                let words = entity_linear_decode_32(&res, tv, ev, is_float);
                                TypedColumn::from_u32_words(dtype_tag, words)?
                            }
                        }
                        other => {
                            return Err(NovasaurError::InvalidPacket(format!("unknown telemetry mode {other}")));
                        }
                    };

                    let raw = col.to_le_bytes();
                    let (_, recipe) = gaps_and_recipes[p_idx];
                    let chunk = rehydrate_column_chunk(recipe, &raw)?;
                    Ok((p_idx, chunk))
                })
                .collect();
            let mut chunks = chunks?;
            chunks.sort_by_key(|(p, _)| *p);

            let total_len: usize = gaps_and_recipes.iter().map(|(g, _)| g.len()).sum::<usize>()
                + chunks.iter().map(|(_, c)| c.len()).sum::<usize>()
                + tail.len();
            let mut rg_out = Vec::with_capacity(total_len);
            for ((gap, _), (_, chunk)) in gaps_and_recipes.into_iter().zip(chunks.into_iter()) {
                rg_out.extend_from_slice(gap);
                rg_out.extend_from_slice(&chunk);
            }
            rg_out.extend_from_slice(tail);
            Ok(rg_out)
        })
        .collect();
    let restored_rgs = restored_rgs?;

    let total_out: usize = restored_rgs.iter().map(|v| v.len()).sum();
    let mut out = Vec::with_capacity(total_out);
    for rg in restored_rgs {
        out.extend_from_slice(&rg);
    }

    if Sha256::digest(&out).as_slice() != expected_sha {
        return Err(NovasaurError::ChecksumMismatch("restored Parquet SHA-256 mismatch against source digest".into()));
    }
    Ok(out)
}
