//! Shared Arrow / Parquet column extraction and typed physical value helpers.

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, TimestampMicrosecondType, TimestampMillisecondType,
    TimestampNanosecondType, TimestampSecondType, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, TimeUnit};
use parquet::basic::Type as PhysicalType;
use parquet::file::metadata::RowGroupMetaData;

use crate::error::{NovasaurError, Result};
use crate::values::{
    adaptive_decompress_f32, adaptive_decompress_f64, adaptive_decompress_i32, adaptive_decompress_i64,
    adaptive_decompress_u32, adaptive_decompress_u64, ieee_order_unmap32, ieee_order_unmap64,
};

pub const DTYPE_I32: u8 = 1;
pub const DTYPE_U32: u8 = 2;
pub const DTYPE_I64: u8 = 3;
pub const DTYPE_U64: u8 = 4;
pub const DTYPE_F32: u8 = 5;
pub const DTYPE_F64: u8 = 6;

/// Physical non-null values extracted from a Parquet leaf column (scalar or 1-level list).
#[derive(Debug, Clone)]
pub enum TypedColumn {
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl TypedColumn {
    pub fn dtype_tag(&self) -> u8 {
        match self {
            TypedColumn::I32(_) => DTYPE_I32,
            TypedColumn::U32(_) => DTYPE_U32,
            TypedColumn::I64(_) => DTYPE_I64,
            TypedColumn::U64(_) => DTYPE_U64,
            TypedColumn::F32(_) => DTYPE_F32,
            TypedColumn::F64(_) => DTYPE_F64,
        }
    }

    pub fn elem_size(&self) -> usize {
        match self {
            TypedColumn::I32(_) | TypedColumn::U32(_) | TypedColumn::F32(_) => 4,
            TypedColumn::I64(_) | TypedColumn::U64(_) | TypedColumn::F64(_) => 8,
        }
    }

    pub fn is_float(&self) -> bool {
        matches!(self, TypedColumn::F32(_) | TypedColumn::F64(_))
    }

    pub fn len(&self) -> usize {
        match self {
            TypedColumn::I32(v) => v.len(),
            TypedColumn::U32(v) => v.len(),
            TypedColumn::I64(v) => v.len(),
            TypedColumn::U64(v) => v.len(),
            TypedColumn::F32(v) => v.len(),
            TypedColumn::F64(v) => v.len(),
        }
    }

    pub fn to_le_bytes(&self) -> Vec<u8> {
        match self {
            TypedColumn::I32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            TypedColumn::U32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            TypedColumn::I64(v) => {
                let mut out = Vec::with_capacity(v.len() * 8);
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            TypedColumn::U64(v) => {
                let mut out = Vec::with_capacity(v.len() * 8);
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            TypedColumn::F32(v) => {
                let mut out = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                out
            }
            TypedColumn::F64(v) => {
                let mut out = Vec::with_capacity(v.len() * 8);
                for &x in v {
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                out
            }
        }
    }

    pub fn to_u32_words(&self) -> Option<Vec<u32>> {
        match self {
            TypedColumn::I32(v) => Some(v.iter().map(|&x| x as u32).collect()),
            TypedColumn::U32(v) => Some(v.clone()),
            TypedColumn::F32(v) => Some(v.iter().map(|&x| x.to_bits()).collect()),
            _ => None,
        }
    }

    pub fn to_u64_words(&self) -> Option<Vec<u64>> {
        match self {
            TypedColumn::I64(v) => Some(v.iter().map(|&x| x as u64).collect()),
            TypedColumn::U64(v) => Some(v.clone()),
            TypedColumn::F64(v) => Some(v.iter().map(|&x| x.to_bits()).collect()),
            _ => None,
        }
    }

    pub fn from_u32_words(dtype_tag: u8, words: Vec<u32>) -> Result<Self> {
        match dtype_tag {
            DTYPE_I32 => Ok(TypedColumn::I32(words.into_iter().map(|w| w as i32).collect())),
            DTYPE_U32 => Ok(TypedColumn::U32(words)),
            DTYPE_F32 => Ok(TypedColumn::F32(words.into_iter().map(f32::from_bits).collect())),
            _ => Err(NovasaurError::InvalidPacket(format!("invalid 32-bit dtype tag {dtype_tag}"))),
        }
    }

    pub fn from_u64_words(dtype_tag: u8, words: Vec<u64>) -> Result<Self> {
        match dtype_tag {
            DTYPE_I64 => Ok(TypedColumn::I64(words.into_iter().map(|w| w as i64).collect())),
            DTYPE_U64 => Ok(TypedColumn::U64(words)),
            DTYPE_F64 => Ok(TypedColumn::F64(words.into_iter().map(f64::from_bits).collect())),
            _ => Err(NovasaurError::InvalidPacket(format!("invalid 64-bit dtype tag {dtype_tag}"))),
        }
    }

    /// Convert an integer or float column into `Vec<i64>` for use as a timeline or entity anchor.
    pub fn as_i64_anchor(&self) -> Option<Vec<i64>> {
        match self {
            TypedColumn::I64(v) => Some(v.clone()),
            TypedColumn::U64(v) => Some(v.iter().map(|&x| x as i64).collect()),
            TypedColumn::I32(v) => Some(v.iter().map(|&x| x as i64).collect()),
            TypedColumn::U32(v) => Some(v.iter().map(|&x| x as i64).collect()),
            _ => None,
        }
    }

    pub fn adaptive_decompress(dtype_tag: u8, payload: &[u8]) -> Result<Self> {
        match dtype_tag {
            DTYPE_I32 => Ok(TypedColumn::I32(adaptive_decompress_i32(payload)?)),
            DTYPE_U32 => Ok(TypedColumn::U32(adaptive_decompress_u32(payload)?)),
            DTYPE_I64 => Ok(TypedColumn::I64(adaptive_decompress_i64(payload)?)),
            DTYPE_U64 => Ok(TypedColumn::U64(adaptive_decompress_u64(payload)?)),
            DTYPE_F32 => Ok(TypedColumn::F32(adaptive_decompress_f32(payload)?)),
            DTYPE_F64 => Ok(TypedColumn::F64(adaptive_decompress_f64(payload)?)),
            other => Err(NovasaurError::InvalidPacket(format!("unknown dtype tag {other}"))),
        }
    }

    pub fn adaptive_decompress_ordered(dtype_tag: u8, payload: &[u8]) -> Result<Self> {
        match dtype_tag {
            DTYPE_F32 => {
                let ord = adaptive_decompress_u32(payload)?;
                Ok(TypedColumn::F32(ord.into_iter().map(|u| f32::from_bits(ieee_order_unmap32(u))).collect()))
            }
            DTYPE_F64 => {
                let ord = adaptive_decompress_u64(payload)?;
                Ok(TypedColumn::F64(ord.into_iter().map(|u| f64::from_bits(ieee_order_unmap64(u))).collect()))
            }
            other => Err(NovasaurError::InvalidPacket(format!("ordered mode invalid for dtype tag {other}"))),
        }
    }
}

/// Count how many Parquet leaf columns an Arrow `DataType` expands to.
pub fn count_parquet_leaves(dt: &DataType) -> usize {
    match dt {
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => {
            count_parquet_leaves(f.data_type())
        }
        DataType::Struct(fields) => fields.iter().map(|f| count_parquet_leaves(f.data_type())).sum(),
        DataType::Map(entry, _) => count_parquet_leaves(entry.data_type()),
        _ => 1,
    }
}

/// Check if an Arrow field corresponds to a single extractable numeric Parquet leaf column
/// (either scalar primitive or 1-level `List`/`LargeList` of primitive).
pub fn is_eligible_field(field: &Field, phys_type: PhysicalType) -> bool {
    let inner = match field.data_type() {
        DataType::List(child) | DataType::LargeList(child) => child.data_type(),
        other => other,
    };
    match (inner, phys_type) {
        (DataType::Int32 | DataType::Int16, PhysicalType::INT32) => true,
        (DataType::UInt32 | DataType::UInt16, PhysicalType::INT32) => true,
        (DataType::Int64 | DataType::Timestamp(_, _), PhysicalType::INT64) => true,
        (DataType::UInt64, PhysicalType::INT64) => true,
        (DataType::Float32, PhysicalType::FLOAT) => true,
        (DataType::Float64, PhysicalType::DOUBLE) => true,
        _ => false,
    }
}

fn push_primitive_slice(arr: &ArrayRef, start: usize, end: usize, out: &mut TypedColumn) -> Result<()> {
    match (arr.data_type(), out) {
        (DataType::Int32, TypedColumn::I32(dst)) => {
            let a = arr.as_primitive::<Int32Type>();
            if a.null_count() == 0 {
                dst.extend_from_slice(&a.values()[start..end]);
            } else {
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        }
        (DataType::Int16, TypedColumn::I32(dst)) => {
            let a = arr.as_primitive::<Int16Type>();
            for i in start..end {
                if a.is_valid(i) {
                    dst.push(a.value(i) as i32);
                }
            }
        }
        (DataType::UInt32, TypedColumn::U32(dst)) => {
            let a = arr.as_primitive::<UInt32Type>();
            if a.null_count() == 0 {
                dst.extend_from_slice(&a.values()[start..end]);
            } else {
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        }
        (DataType::UInt16, TypedColumn::U32(dst)) => {
            let a = arr.as_primitive::<UInt16Type>();
            for i in start..end {
                if a.is_valid(i) {
                    dst.push(a.value(i) as u32);
                }
            }
        }
        (DataType::Int64, TypedColumn::I64(dst)) => {
            let a = arr.as_primitive::<Int64Type>();
            if a.null_count() == 0 {
                dst.extend_from_slice(&a.values()[start..end]);
            } else {
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        }
        (DataType::Timestamp(unit, _), TypedColumn::I64(dst)) => match unit {
            TimeUnit::Second => {
                let a = arr.as_primitive::<TimestampSecondType>();
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
            TimeUnit::Millisecond => {
                let a = arr.as_primitive::<TimestampMillisecondType>();
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
            TimeUnit::Microsecond => {
                let a = arr.as_primitive::<TimestampMicrosecondType>();
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
            TimeUnit::Nanosecond => {
                let a = arr.as_primitive::<TimestampNanosecondType>();
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        },
        (DataType::UInt64, TypedColumn::U64(dst)) => {
            let a = arr.as_primitive::<UInt64Type>();
            if a.null_count() == 0 {
                dst.extend_from_slice(&a.values()[start..end]);
            } else {
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        }
        (DataType::Float32, TypedColumn::F32(dst)) => {
            let a = arr.as_primitive::<Float32Type>();
            if a.null_count() == 0 {
                dst.extend_from_slice(&a.values()[start..end]);
            } else {
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        }
        (DataType::Float64, TypedColumn::F64(dst)) => {
            let a = arr.as_primitive::<Float64Type>();
            if a.null_count() == 0 {
                dst.extend_from_slice(&a.values()[start..end]);
            } else {
                for i in start..end {
                    if a.is_valid(i) {
                        dst.push(a.value(i));
                    }
                }
            }
        }
        (dt, _) => {
            return Err(NovasaurError::Unsupported(format!("unsupported Arrow extraction type {dt:?}")));
        }
    }
    Ok(())
}

/// Extract all non-null physical values from column `col_idx` across all `batches` of a row group.
pub fn extract_column_from_batches(
    batches: &[RecordBatch],
    col_idx: usize,
    field: &Field,
) -> Result<(TypedColumn, bool)> {
    let (inner_dt, is_list) = match field.data_type() {
        DataType::List(c) | DataType::LargeList(c) => (c.data_type(), true),
        other => (other, false),
    };

    let mut out = match inner_dt {
        DataType::Int32 | DataType::Int16 => TypedColumn::I32(Vec::new()),
        DataType::UInt32 | DataType::UInt16 => TypedColumn::U32(Vec::new()),
        DataType::Int64 | DataType::Timestamp(_, _) => TypedColumn::I64(Vec::new()),
        DataType::UInt64 => TypedColumn::U64(Vec::new()),
        DataType::Float32 => TypedColumn::F32(Vec::new()),
        DataType::Float64 => TypedColumn::F64(Vec::new()),
        other => {
            return Err(NovasaurError::Unsupported(format!("unsupported column type {other:?}")));
        }
    };

    for batch in batches {
        let col = batch.column(col_idx);
        match field.data_type() {
            DataType::List(_) => {
                let list = col.as_list::<i32>();
                let vals = list.values();
                let offsets = list.value_offsets();
                if list.null_count() == 0 {
                    let s = offsets[0] as usize;
                    let e = offsets[list.len()] as usize;
                    push_primitive_slice(vals, s, e, &mut out)?;
                } else {
                    for row in 0..list.len() {
                        if list.is_valid(row) {
                            let s = offsets[row] as usize;
                            let e = offsets[row + 1] as usize;
                            push_primitive_slice(vals, s, e, &mut out)?;
                        }
                    }
                }
            }
            DataType::LargeList(_) => {
                let list = col.as_list::<i64>();
                let vals = list.values();
                let offsets = list.value_offsets();
                if list.null_count() == 0 {
                    let s = offsets[0] as usize;
                    let e = offsets[list.len()] as usize;
                    push_primitive_slice(vals, s, e, &mut out)?;
                } else {
                    for row in 0..list.len() {
                        if list.is_valid(row) {
                            let s = offsets[row] as usize;
                            let e = offsets[row + 1] as usize;
                            push_primitive_slice(vals, s, e, &mut out)?;
                        }
                    }
                }
            }
            _ => {
                push_primitive_slice(col, 0, col.len(), &mut out)?;
            }
        }
    }

    Ok((out, is_list))
}

/// Compute the physical byte offset of a column chunk inside the Parquet file.
#[inline]
pub fn column_chunk_offset(rg: &RowGroupMetaData, leaf_idx: usize) -> usize {
    let cm = rg.column(leaf_idx);
    cm.dictionary_page_offset().unwrap_or_else(|| cm.data_page_offset()) as usize
}

/// Compute disjoint contiguous `(start, end)` byte slices partitioning `0..data_len`
/// across all `num_rgs` row groups.
pub fn compute_row_group_spans(
    meta: &parquet::file::metadata::ParquetMetaData,
    data_len: usize,
) -> Vec<(usize, usize)> {
    let num_rgs = meta.num_row_groups();
    if num_rgs == 0 {
        return Vec::new();
    }
    let mut starts = Vec::with_capacity(num_rgs);
    for rg_idx in 0..num_rgs {
        if rg_idx == 0 {
            starts.push(0);
        } else {
            let rg = meta.row_group(rg_idx);
            let min_off = (0..rg.num_columns()).map(|c| column_chunk_offset(rg, c)).min().unwrap_or(data_len);
            starts.push(min_off);
        }
    }
    let mut spans = Vec::with_capacity(num_rgs);
    for rg_idx in 0..num_rgs {
        let s = starts[rg_idx];
        let e = if rg_idx + 1 < num_rgs { starts[rg_idx + 1] } else { data_len };
        spans.push((s, e));
    }
    spans
}
