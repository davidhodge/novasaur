//! Generic profile (`NVSR-GEN-v2\0`) for any Parquet file. Works on row groups, columns and
//! page frames in parallel.

use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::reader::{FileReader, SerializedFileReader};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crate::columns::{
    column_chunk_offset, compute_row_group_spans, count_parquet_leaves, extract_column_from_batches, is_eligible_field,
    TypedColumn,
};
use crate::error::{NovasaurError, Result};
use crate::pages::{dehydrate_column_chunk, read_blob, read_u32, rehydrate_column_chunk, write_blob, write_u32};
use crate::values::CompressionLevel;

pub const MAGIC: &[u8; 12] = b"NVSR-GEN-v2\0";

/// Encode any Apache Parquet file into a `NVSR-GEN-v2` packet at the specified `CompressionLevel`.
pub fn encode(data: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
    let bytes = Bytes::copy_from_slice(data);
    let reader = SerializedFileReader::new(bytes.clone())?;
    let meta = reader.metadata();
    let num_rgs = meta.num_row_groups();

    // Handle 0-row-group Parquet files cleanly as a single verbatim block.
    if num_rgs == 0 {
        let mut out = Vec::with_capacity(MAGIC.len() + 32 + 4 + 4 + data.len() + 32);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&Sha256::digest(data));
        write_u32(&mut out, 0);
        write_blob(&mut out, data);
        let trailer = Sha256::digest(&out);
        out.extend_from_slice(&trailer);
        return Ok(out);
    }

    let rg_spans = compute_row_group_spans(meta, data.len());

    // Build top-level Arrow schema once to map field_idx -> leaf_idx.
    let probe_builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())?;
    let arrow_schema = probe_builder.schema().clone();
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

            let batch_reader = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())?
                .with_row_groups(vec![rg_idx])
                .with_batch_size(usize::MAX)
                .build()?;
            let mut batches = Vec::new();
            for b in batch_reader {
                batches.push(b?);
            }

            // Collect candidate eligible columns sorted by physical byte offset inside the row group.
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

            // Filter overlapping spans sequentially (fast).
            let mut non_overlapping = Vec::with_capacity(cands.len());
            let mut prev_end = 0usize;
            for c in cands {
                if c.c_start >= prev_end {
                    prev_end = c.c_end;
                    non_overlapping.push(c);
                }
            }

            // Extract values + dehydrate columns in parallel via `rayon`!
            let dehydrated: Vec<Option<(usize, usize, usize, Vec<u8>, TypedColumn)>> = non_overlapping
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
                    Some((c.c_start, c.c_end, c.field_idx, recipe, vals))
                })
                .collect();

            // Assemble `ctrl` stream sequentially (verbatim gaps + recipes).
            let mut ctrl = Vec::new();
            let mut extracted: Vec<(usize, TypedColumn)> = Vec::new();
            let mut prev = 0usize;
            for item in dehydrated.into_iter().flatten() {
                let (c_start, c_end, field_idx, recipe, vals) = item;
                write_blob(&mut ctrl, &rg_slice[prev..c_start]);
                write_blob(&mut ctrl, &recipe);
                prev = c_end;
                extracted.push((field_idx, vals));
            }
            ctrl.extend_from_slice(&rg_slice[prev..]);
            let comp_ctrl = zstd::bulk::compress(&ctrl, level.ctrl_zstd_level())
                .map_err(|e| NovasaurError::Compression(format!("ctrl zstd failed: {e}")))?;

            // Compress extracted column arrays in parallel via `rayon`!
            let col_payloads: Result<Vec<(usize, u8, u8, Vec<u8>)>> = extracted
                .par_iter()
                .map(|(field_idx, arr)| {
                    let comp_nat = arr.adaptive_compress(level)?;
                    let mut mode = 0u8;
                    let mut payload = comp_nat;
                    if arr.is_float() && arr.has_negative_sign_bit() {
                        if let Some(comp_ord) = arr.adaptive_compress_ordered(level)? {
                            if comp_ord.len() < payload.len() {
                                mode = 1;
                                payload = comp_ord;
                            }
                        }
                    }
                    Ok((*field_idx, arr.dtype_tag(), mode, payload))
                })
                .collect();
            let col_payloads = col_payloads?;

            let mut rg_buf = Vec::new();
            write_u32(&mut rg_buf, col_payloads.len() as u32);
            write_blob(&mut rg_buf, &comp_ctrl);
            for (field_idx, dtype_tag, mode, payload) in col_payloads {
                write_u32(&mut rg_buf, field_idx as u32);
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
    write_u32(&mut out, num_rgs as u32);
    for blob in rg_blobs {
        write_blob(&mut out, &blob);
    }
    let trailer = Sha256::digest(&out);
    out.extend_from_slice(&trailer);
    Ok(out)
}

/// Decode a `NVSR-GEN-v2` packet back into the exact original Apache Parquet bytes.
pub fn decode(packet: &[u8]) -> Result<Vec<u8>> {
    if packet.len() < MAGIC.len() + 32 + 4 + 32 || !packet.starts_with(MAGIC) {
        return Err(NovasaurError::InvalidPacket("invalid NVSR-GEN-v2 header".into()));
    }
    let body_end = packet.len() - 32;
    let actual_trailer = Sha256::digest(&packet[..body_end]);
    if actual_trailer.as_slice() != &packet[body_end..] {
        return Err(NovasaurError::ChecksumMismatch("packet trailer SHA-256 mismatch".into()));
    }

    let mut pos = MAGIC.len();
    let expected_sha = &packet[pos..pos + 32];
    pos += 32;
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
        return Err(NovasaurError::InvalidPacket("trailing bytes in NVSR-GEN-v2 packet".into()));
    }

    // Decode all row groups in parallel via `rayon`!
    let restored_rgs: Result<Vec<Vec<u8>>> = rg_slices
        .par_iter()
        .map(|rg_bytes| {
            let mut rpos = 0usize;
            let n_cols = read_u32(rg_bytes, &mut rpos)? as usize;
            let comp_ctrl = read_blob(rg_bytes, &mut rpos)?;
            let ctrl = zstd::stream::decode_all(comp_ctrl)
                .map_err(|e| NovasaurError::Compression(format!("ctrl zstd decode failed: {e}")))?;

            let mut col_specs = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                let _field_idx = read_u32(rg_bytes, &mut rpos)?;
                if rpos + 2 > rg_bytes.len() {
                    return Err(NovasaurError::InvalidPacket("truncated col header".into()));
                }
                let dtype_tag = rg_bytes[rpos];
                let mode = rg_bytes[rpos + 1];
                rpos += 2;
                let payload = read_blob(rg_bytes, &mut rpos)?;
                col_specs.push((dtype_tag, mode, payload));
            }

            // Parse `ctrl` gaps and recipes sequentially (fast slice pointers).
            let mut cpos = 0usize;
            let mut gaps_and_recipes = Vec::with_capacity(n_cols);
            for _ in 0..n_cols {
                let gap = read_blob(&ctrl, &mut cpos)?;
                let recipe = read_blob(&ctrl, &mut cpos)?;
                gaps_and_recipes.push((gap, recipe));
            }
            let tail = &ctrl[cpos..];

            // Decompress columns AND rehydrate chunks in parallel via `rayon`!
            let chunks: Result<Vec<Vec<u8>>> = col_specs
                .par_iter()
                .zip(gaps_and_recipes.par_iter())
                .map(|(&(dtype_tag, mode, payload), &(_gap, recipe))| {
                    let col = match mode {
                        0 => TypedColumn::adaptive_decompress(dtype_tag, payload)?,
                        1 => TypedColumn::adaptive_decompress_ordered(dtype_tag, payload)?,
                        other => {
                            return Err(NovasaurError::InvalidPacket(format!("unknown generic column mode {other}")));
                        }
                    };
                    let raw = col.to_le_bytes();
                    rehydrate_column_chunk(recipe, &raw)
                })
                .collect();
            let chunks = chunks?;

            let total_len: usize = gaps_and_recipes.iter().map(|(g, _)| g.len()).sum::<usize>()
                + chunks.iter().map(|c| c.len()).sum::<usize>()
                + tail.len();
            let mut rg_out = Vec::with_capacity(total_len);
            for ((gap, _), chunk) in gaps_and_recipes.into_iter().zip(chunks.into_iter()) {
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
