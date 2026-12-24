//! Parquet pages: Zstandard frames, dictionary indices, and columns split into values and layout.

use crate::support::run_with_threads;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn ZSTD_decompressBound(src: *const std::ffi::c_void, srcSize: usize) -> u64;
}

pub fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>, String> {
    unsafe {
        let bound = zstd_sys::ZSTD_compressBound(data.len());
        let mut out = vec![0u8; bound];
        let n = zstd_sys::ZSTD_compress(
            out.as_mut_ptr() as *mut _,
            out.len(),
            data.as_ptr() as *const _,
            data.len(),
            level,
        );
        if zstd_sys::ZSTD_isError(n) != 0 {
            return Err(format!("ZSTD_compress failed: code {n}"));
        }
        out.truncate(n);
        Ok(out)
    }
}

pub fn zstd_decompress(data: &[u8]) -> Result<Vec<u8>, String> {
    unsafe {
        let limit = ZSTD_decompressBound(data.as_ptr() as *const _, data.len());
        if limit > 0xffff_ffff {
            return Err("Invalid Zstandard frame or unsupported frame size".to_string());
        }
        let cap = (limit as usize).max(1);
        let mut out = vec![0u8; cap];
        let n = zstd_sys::ZSTD_decompress(
            out.as_mut_ptr() as *mut _,
            limit as usize,
            data.as_ptr() as *const _,
            data.len(),
        );
        if zstd_sys::ZSTD_isError(n) != 0 || n > limit as usize {
            return Err("Zstandard frame decompression failed".to_string());
        }
        out.truncate(n);
        Ok(out)
    }
}

pub fn zstd_decompress_exact(data: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    unsafe {
        let mut out = vec![0u8; expected_len];
        let n =
            zstd_sys::ZSTD_decompress(out.as_mut_ptr() as *mut _, expected_len, data.as_ptr() as *const _, data.len());
        if zstd_sys::ZSTD_isError(n) != 0 || n != expected_len {
            return Err(format!("ZSTD_decompress exact mismatch: got {n}, expected {expected_len}"));
        }
        Ok(out)
    }
}

/// Finds the Zstandard frames in `seg` and decompresses them in parallel.
pub fn unpack_frames(seg: &[u8], threads: usize) -> Result<Vec<(usize, usize, Vec<u8>)>, String> {
    let magic = [0x28u8, 0xb5, 0x2f, 0xfd];
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + 4 <= seg.len() {
        if let Some(pos) = seg[i..].windows(4).position(|w| w == magic) {
            let off = i + pos;
            let n = unsafe { zstd_sys::ZSTD_findFrameCompressedSize(seg[off..].as_ptr() as *const _, seg.len() - off) };
            if unsafe { zstd_sys::ZSTD_isError(n) != 0 } || n > seg.len() - off {
                i = off + 1;
                continue;
            }
            spans.push((off, n));
            i = off + n;
        } else {
            break;
        }
    }

    if threads == 1 || spans.len() < 2 {
        spans.into_iter().map(|(off, n)| Ok((off, n, zstd_decompress(&seg[off..off + n])?))).collect()
    } else {
        run_with_threads(threads, || {
            spans.into_par_iter().map(|(off, n)| Ok((off, n, zstd_decompress(&seg[off..off + n])?))).collect()
        })
    }
}

#[inline(always)]
pub fn read_varint(buf: &[u8], mut p: usize) -> Result<(usize, usize), String> {
    let mut x = 0usize;
    let mut sh = 0u32;
    loop {
        if p >= buf.len() {
            return Err("Truncated varint".to_string());
        }
        let y = buf[p];
        p += 1;
        x |= ((y & 127) as usize) << sh;
        if y < 128 {
            return Ok((x, p));
        }
        sh += 7;
    }
}

pub fn decode_rle_bitpacked(payload: &[u8], count: usize) -> Result<Vec<u32>, String> {
    if payload.is_empty() {
        return Err("Empty RLE payload".to_string());
    }
    let w = payload[0] as usize;
    if w == 0 {
        return Ok(vec![0u32; count]);
    }
    let mut out = vec![0u32; count];
    let mut p = 1usize;
    let mut pos = 0usize;
    let n_bytes = (w + 7) / 8;
    let mask = if w == 32 { u32::MAX } else { (1u32 << w) - 1 };

    while pos < count && p < payload.len() {
        let (hdr, np) = read_varint(payload, p)?;
        p = np;
        if (hdr & 1) != 0 {
            let num_groups = hdr >> 1;
            let raw_len = num_groups * w;
            if p + raw_len > payload.len() {
                return Err("Truncated bitpacked block".to_string());
            }
            let raw = &payload[p..p + raw_len];
            p += raw_len;
            for grp in 0..num_groups {
                let base = grp * w;
                for k in 0..8 {
                    if pos >= count {
                        break;
                    }
                    let bit_start = k * w;
                    let byte_idx = bit_start / 8;
                    let bit_off = bit_start % 8;
                    let mut v = (raw[base + byte_idx] as u32) >> bit_off;
                    let mut bits_have = 8 - bit_off;
                    let mut bi = byte_idx + 1;
                    while bits_have < w {
                        v |= (raw[base + bi] as u32) << bits_have;
                        bits_have += 8;
                        bi += 1;
                    }
                    out[pos] = v & mask;
                    pos += 1;
                }
            }
        } else {
            let run_len = hdr >> 1;
            if p + n_bytes > payload.len() {
                return Err("Truncated RLE value".to_string());
            }
            let mut val = 0u32;
            for b in 0..n_bytes {
                val |= (payload[p + b] as u32) << (8 * b);
            }
            p += n_bytes;
            let take = run_len.min(count - pos);
            out[pos..pos + take].fill(val);
            pos += take;
        }
    }
    if pos != count {
        return Err(format!("RLE decode count mismatch: {pos} != {count}"));
    }
    Ok(out)
}

pub fn dict_plan(payload: &[u8]) -> Result<(Vec<u8>, usize), String> {
    if payload.is_empty() {
        return Err("Empty RLE payload in dict_plan".to_string());
    }
    let w = payload[0] as usize;
    let mut p = 1usize;
    let mut ns = 0usize;
    let rle_bytes = (w + 7) / 8;
    let mut tape = Vec::with_capacity(payload.len() / 4 + 16);
    tape.push(payload[0]);
    while p < payload.len() {
        let q = p;
        let (x, np) = read_varint(payload, p)?;
        p = np;
        if (x & 1) != 0 {
            tape.extend_from_slice(&payload[q..p]);
            let groups = x >> 1;
            ns += groups * 8;
            p += w * groups;
        } else {
            p += rle_bytes;
            if p > payload.len() {
                return Err("Truncated RLE block in dict_plan".to_string());
            }
            tape.extend_from_slice(&payload[q..p]);
            ns += x >> 1;
        }
    }
    if p != payload.len() {
        return Err(format!("dict_plan trailing mismatch: p={p} != len={}", payload.len()));
    }
    Ok((tape, ns))
}

#[inline]
fn count_def_ones_1bit(buf: &[u8], total_rows: usize) -> Result<usize, String> {
    let mut p = 0usize;
    let mut seen = 0usize;
    let mut ones = 0usize;
    while seen < total_rows && p < buf.len() {
        let (x, np) = read_varint(buf, p)?;
        p = np;
        if (x & 1) != 0 {
            let groups = x >> 1;
            if p + groups > buf.len() {
                return Err("Truncated bitpacked definition levels in split_column".to_string());
            }
            for &byte_val in &buf[p..p + groups] {
                let rem = total_rows - seen;
                if rem >= 8 {
                    ones += byte_val.count_ones() as usize;
                    seen += 8;
                } else if rem > 0 {
                    let mask = (1u8 << rem) - 1;
                    ones += (byte_val & mask).count_ones() as usize;
                    seen += rem;
                }
            }
            p += groups;
        } else {
            let cnt = x >> 1;
            if p >= buf.len() {
                return Err("Truncated RLE definition levels in split_column".to_string());
            }
            let val = buf[p];
            p += 1;
            let take = cnt.min(total_rows - seen);
            if val != 0 {
                ones += take;
            }
            seen += take;
        }
    }
    if seen != total_rows {
        return Err(format!("Definition-level row count mismatch in split_column: seen={seen}, expected={total_rows}"));
    }
    Ok(ones)
}

#[inline]
fn push_blob_u32(dst: &mut Vec<u8>, slice: &[u8]) {
    dst.extend_from_slice(&(slice.len() as u32).to_le_bytes());
    dst.extend_from_slice(slice);
}

pub fn split_column(
    seg: &[u8],
    raw_data: &[u8],
    itemsize: usize,
    ndim: usize,
    dic: Option<&[u8]>,
    threads: usize,
) -> Result<Vec<u8>, String> {
    if itemsize == 0 {
        return Err("itemsize must be > 0 in split_column".to_string());
    }
    let frames = unpack_frames(seg, threads)?;
    let dictmode = dic.is_some();
    let mut pos = 0usize;
    let mut ctrl = Vec::with_capacity(frames.len() * 64 + 64);
    let mut cursor = 0usize;
    let mut head = true;
    let n_lvl_streams = if ndim == 2 { 2 } else { 1 };

    for (off, comp_len, v) in frames {
        let prefix = &seg[pos..off];
        pos = off + comp_len;
        push_blob_u32(&mut ctrl, prefix);

        if head && dictmode {
            let d = dic.unwrap();
            if v.len() > d.len() || v.as_slice() != &d[..v.len()] {
                return Err(format!(
                    "Dictionary page mismatch in split_column: v_len={}, dic_len={}",
                    v.len(),
                    d.len()
                ));
            }
            ctrl.push(b'D');
            ctrl.extend_from_slice(&(v.len() as u32).to_le_bytes());
            head = false;
            continue;
        }
        head = false;

        // DataPageV1 compresses the length-prefixed level streams with the
        // values. DataPageV2 leaves levels in the prefix we already saved.
        use novasaur_core::pages::{parse_thrift_page_header, PAGE_TYPE_DATA_PAGE, PAGE_TYPE_DATA_PAGE_V2};
        let (hdr, header_len) =
            parse_thrift_page_header(prefix).map_err(|e| format!("split_column Thrift header parse error: {e}"))?;
        let v2_count = match hdr.page_type {
            PAGE_TYPE_DATA_PAGE => None,
            PAGE_TYPE_DATA_PAGE_V2 => {
                let page = hdr.data_page_header_v2.as_ref().ok_or("Missing DataPageHeaderV2 in split_column")?;
                let levels = page
                    .definition_levels_byte_length
                    .checked_add(page.repetition_levels_byte_length)
                    .ok_or("Invalid DataPageV2 level lengths")?;
                if !page.is_compressed
                    || page.definition_levels_byte_length < 0
                    || page.repetition_levels_byte_length < 0
                    || page.num_nulls < 0
                    || page.num_values < page.num_nulls
                    || prefix.len() != header_len + levels as usize
                    || usize::try_from(hdr.compressed_page_size).ok() != Some(comp_len + levels as usize)
                    || usize::try_from(hdr.uncompressed_page_size).ok() != Some(v.len() + levels as usize)
                {
                    return Err("Inconsistent DataPageV2 frame in split_column".to_string());
                }
                Some((page.num_values - page.num_nulls) as usize)
            }
            _ => return Err("Expected a data page in split_column".to_string()),
        };
        let mut j = 0usize;
        let in_frame_levels = if v2_count.is_some() { 0 } else { n_lvl_streams };
        for _ in 0..in_frame_levels {
            if j + 4 > v.len() {
                return Err("Truncated level length in split_column".to_string());
            }
            let l = u32::from_le_bytes([v[j], v[j + 1], v[j + 2], v[j + 3]]) as usize;
            j += 4 + l;
            if j > v.len() {
                return Err("Level stream exceeds page size in split_column".to_string());
            }
        }
        let payload = &v[j..];
        let byte_start = cursor * itemsize;
        let plain = v2_count.is_none_or(|count| count.checked_mul(itemsize) == Some(payload.len()))
            && byte_start + payload.len() <= raw_data.len()
            && payload == &raw_data[byte_start..byte_start + payload.len()];
        if plain {
            ctrl.push(b'P');
            push_blob_u32(&mut ctrl, &v[..j]);
            ctrl.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            cursor += payload.len() / itemsize;
        } else if dictmode {
            let (tape, padded) = dict_plan(payload)?;
            let used = if let Some(count) = v2_count {
                count
            } else {
                let page = hdr.data_page_header.as_ref().ok_or("Missing DataPageHeader in split_column")?;
                let rows = usize::try_from(page.num_values).map_err(|_| "Negative num_values in split_column")?;
                if ndim == 1 && j > 4 {
                    count_def_ones_1bit(&v[4..j], rows)?
                } else {
                    rows
                }
            };
            if padded < used || (padded - used) >= 8 {
                return Err(format!("split_column RLE padding mismatch: padded={padded}, used={used}"));
            }
            ctrl.push(b'I');
            push_blob_u32(&mut ctrl, &v[..j]);
            push_blob_u32(&mut ctrl, &tape);
            ctrl.extend_from_slice(&(used as u32).to_le_bytes());
            cursor += used;
        } else {
            return Err(format!(
                "split_column page neither plain nor dictmode at cursor={cursor}, len={}",
                payload.len()
            ));
        }
    }

    let a_size = raw_data.len() / itemsize;
    if cursor.abs_diff(a_size) >= 8 {
        return Err(format!("split_column cursor mismatch: cursor={cursor}, a_size={a_size}"));
    }
    push_blob_u32(&mut ctrl, &seg[pos..]);
    ctrl.push(b'E');
    Ok(ctrl)
}

const HEAD: usize = 64;

/// Freed libzstd blocks of this thread, kept for the next page.
///
/// A reused context is not an option: libzstd then salts its row hash with
/// leftover state, and the frame can differ from the one a new context writes.
/// Handing a new context the same memory again keeps the output and saves the
/// page faults. libzstd never assumes that allocated memory is zero.
#[derive(Default)]
struct Spare(Vec<(*mut u8, usize)>);

impl Drop for Spare {
    fn drop(&mut self) {
        for &(p, size) in &self.0 {
            // SAFETY: every entry came from `alloc` with this layout.
            unsafe { dealloc(p, Layout::from_size_align_unchecked(size, HEAD)) };
        }
    }
}

thread_local!(static SPARE: RefCell<Spare> = RefCell::new(Spare::default()));

unsafe extern "C" fn z_alloc(_: *mut c_void, size: usize) -> *mut c_void {
    let need = size + HEAD;
    let hit = SPARE.try_with(|s| {
        let v = &mut s.borrow_mut().0;
        v.iter().position(|&(_, have)| have == need).map(|i| v.swap_remove(i).0)
    });
    let p = match hit {
        Ok(Some(p)) => p,
        _ => {
            let Ok(layout) = Layout::from_size_align(need, HEAD) else {
                return std::ptr::null_mut();
            };
            alloc(layout)
        }
    };
    if p.is_null() {
        return std::ptr::null_mut();
    }
    (p as *mut usize).write(need);
    p.add(HEAD) as *mut c_void
}

unsafe extern "C" fn z_free(_: *mut c_void, p: *mut c_void) {
    if p.is_null() {
        return;
    }
    let p = (p as *mut u8).sub(HEAD);
    let size = (p as *const usize).read();
    let kept = SPARE.try_with(|s| {
        let v = &mut s.borrow_mut().0;
        let room = v.len() < 4;
        if room {
            v.push((p, size));
        }
        room
    });
    if !matches!(kept, Ok(true)) {
        dealloc(p, Layout::from_size_align_unchecked(size, HEAD));
    }
}

#[repr(C)]
struct CustomMem {
    alloc: Option<unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void>,
    free: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    opaque: *mut c_void,
}

extern "C" {
    fn ZSTD_createCStream_advanced(mem: CustomMem) -> *mut zstd_sys::ZSTD_CStream;
    #[allow(clashing_extern_declarations)]
    fn ZSTD_CCtx_setParameter(ctx: *mut zstd_sys::ZSTD_CCtx, param: c_int, value: c_int) -> usize;
}

/// The frame the one-shot encoder writes for the concatenation of `parts`.
fn zstd_page(parts: &[&[u8]], level: i32, no_split: bool) -> Result<Vec<u8>, String> {
    struct Guard(*mut zstd_sys::ZSTD_CStream);
    impl Drop for Guard {
        fn drop(&mut self) {
            unsafe { zstd_sys::ZSTD_freeCStream(self.0) };
        }
    }
    let total: usize = parts.iter().map(|p| p.len()).sum();
    unsafe {
        let bad = |code: usize| zstd_sys::ZSTD_isError(code) != 0;
        let ctx = ZSTD_createCStream_advanced(CustomMem {
            alloc: Some(z_alloc),
            free: Some(z_free),
            opaque: std::ptr::null_mut(),
        });
        if ctx.is_null() {
            return Err("ZSTD_createCStream_advanced returned null".to_string());
        }
        let _guard = Guard(ctx);
        if bad(zstd_sys::ZSTD_initCStream(ctx, level)) {
            return Err("ZSTD_initCStream failed".to_string());
        }
        if no_split && bad(ZSTD_CCtx_setParameter(ctx, 1017, 1)) {
            return Err("Zstd pre-splitter setting unavailable".to_string());
        }
        let mut buf: Vec<u8> = Vec::with_capacity(zstd_sys::ZSTD_compressBound(total) + 1024);
        let mut dst = zstd_sys::ZSTD_outBuffer { dst: buf.as_mut_ptr() as *mut _, size: buf.capacity(), pos: 0 };
        let mut step = |part: &[u8], mode, last: bool| -> Result<(), String> {
            let mut src = zstd_sys::ZSTD_inBuffer { src: part.as_ptr() as *const _, size: part.len(), pos: 0 };
            let left = zstd_sys::ZSTD_compressStream2(ctx, &mut dst, &mut src, mode);
            if bad(left) || src.pos != part.len() || (last && left != 0) {
                return Err(format!("ZSTD_compressStream2 failed: {left}"));
            }
            Ok(())
        };
        for part in parts {
            if !part.is_empty() || parts.len() == 1 {
                step(part, zstd_sys::ZSTD_EndDirective::ZSTD_e_continue, false)?;
            }
        }
        step(&[], zstd_sys::ZSTD_EndDirective::ZSTD_e_flush, true)?;
        step(&[], zstd_sys::ZSTD_EndDirective::ZSTD_e_end, true)?;
        let n = dst.pos;
        buf.set_len(n);
        Ok(buf)
    }
}

struct Reader<'a>(&'a [u8], usize);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.1.checked_add(n).filter(|&e| e <= self.0.len());
        let end = end.ok_or("Truncated page control stream")?;
        let s = &self.0[self.1..end];
        self.1 = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn blob(&mut self) -> Result<&'a [u8], String> {
        let n = self.u32()?;
        self.take(n)
    }
}

/// First-appearance dictionary of fixed-width values, by bit pattern. Stops once
/// `need` values are indexed and the dictionary holds `dict_len` bytes.
fn dictionary<const W: usize>(raw: &[u8], need: usize, dict_len: usize) -> (Vec<u8>, Vec<u32>) {
    let n = raw.len() / W;
    let word = |i: usize| -> u64 {
        let mut b = [0u8; 8];
        b[..W].copy_from_slice(&raw[i * W..(i + 1) * W]);
        u64::from_le_bytes(b)
    };
    let mut cap = 1usize << 12;
    let mut table: Vec<(u64, u32)> = vec![(0, u32::MAX); cap];
    let mut values: Vec<u64> = Vec::new();
    let mut ix = Vec::with_capacity(need.min(n));
    let slot = |v: u64, cap: usize| (v.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize & (cap - 1);
    let mut last = (0u64, u32::MAX);
    for i in 0..n {
        if i >= need && values.len() * W >= dict_len {
            break;
        }
        let v = word(i);
        if v == last.0 && last.1 != u32::MAX {
            ix.push(last.1);
            continue;
        }
        let mut h = slot(v, cap);
        let id = loop {
            let (key, id) = table[h];
            if id == u32::MAX {
                let id = values.len() as u32;
                values.push(v);
                table[h] = (v, id);
                break id;
            }
            if key == v {
                break id;
            }
            h = (h + 1) & (cap - 1);
        };
        last = (v, id);
        ix.push(id);
        if values.len() * 2 > cap {
            cap *= 4;
            table = vec![(0, u32::MAX); cap];
            for (id, &v) in values.iter().enumerate() {
                let mut h = slot(v, cap);
                while table[h].1 != u32::MAX {
                    h = (h + 1) & (cap - 1);
                }
                table[h] = (v, id as u32);
            }
        }
    }
    let mut dic = Vec::with_capacity(values.len() * W);
    for v in values {
        dic.extend_from_slice(&v.to_le_bytes()[..W]);
    }
    (dic, ix)
}

/// Writes the runs of a dictionary index page through a 64-bit accumulator. parquet-mr uses
/// width 0 for a dictionary with one value: its runs hold a length and nothing else.
fn index_page(tape: &[u8], ix: &[u32]) -> Result<Vec<u8>, String> {
    let w = *tape.first().ok_or("Empty index tape")? as usize;
    if w > 25 {
        return Err(format!("Unsupported bit width {w} in an index page"));
    }
    let mut out = Vec::with_capacity(tape.len() + (ix.len() + 8) * w / 8 + 16);
    out.push(tape[0]);
    let (mut p, mut t) = (1usize, 0usize);
    while p < tape.len() {
        let q = p;
        let (x, np) = read_varint(tape, p)?;
        p = np;
        if x & 1 != 0 {
            out.extend_from_slice(&tape[q..p]);
            if (x >> 1) > ix.len() / 8 + 1 {
                return Err("Index run exceeds its page".to_string());
            }
            for _ in 0..x >> 1 {
                let mut g = [0u32; 8];
                if t + 8 <= ix.len() {
                    g.copy_from_slice(&ix[t..t + 8]);
                } else if t < ix.len() {
                    g[..ix.len() - t].copy_from_slice(&ix[t..]);
                }
                t += 8;
                let mut acc = 0u64;
                let mut have = 0usize;
                for v in g {
                    acc |= (v as u64) << have;
                    have += w;
                    if have >= 32 {
                        out.extend_from_slice(&(acc as u32).to_le_bytes());
                        acc >>= 32;
                        have -= 32;
                    }
                }
                out.extend_from_slice(&acc.to_le_bytes()[..have / 8]);
            }
        } else {
            let end = p + w.div_ceil(8);
            if end > tape.len() {
                return Err("Truncated repeated value in an index page".to_string());
            }
            out.extend_from_slice(&tape[q..end]);
            p = end;
            t += x >> 1;
        }
    }
    if t >= ix.len() + 8 {
        return Err(format!("Index page length mismatch: {t}, {}", ix.len()));
    }
    Ok(out)
}

enum Page<'a> {
    Raw(&'a [u8]),
    Dict(usize),
    Plain(&'a [u8], usize, usize),
    Index(&'a [u8], &'a [u8], usize, usize),
}

/// Compress the pages in parallel and place each after its uncompressed prefix.
fn frame_pages<'py>(
    py: Python<'py>,
    prefixes: &[&[u8]],
    pages: &[Page],
    raw: &[u8],
    width: usize,
    no_split: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let frames = py
        .allow_threads(|| -> Result<Vec<Vec<u8>>, String> {
            let (mut need, mut dict_len) = (0, 0);
            for p in pages {
                match *p {
                    Page::Dict(n) => dict_len = dict_len.max(n),
                    Page::Index(_, _, start, n) => need = need.max(start + n),
                    _ => {}
                }
            }
            if need * width > raw.len() {
                return Err("Index pages exceed the column".to_string());
            }
            let (dic, ix) = match (need > 0 || dict_len > 0, width) {
                (false, _) => (Vec::new(), Vec::new()),
                (_, 4) => dictionary::<4>(raw, need, dict_len),
                (_, 8) => dictionary::<8>(raw, need, dict_len),
                _ => return Err(format!("Unsupported dictionary value width {width}")),
            };
            if dict_len > dic.len() {
                return Err("Dictionary page exceeds the column's values".to_string());
            }
            let one = |p: &Page| -> Result<Vec<u8>, String> {
                match *p {
                    Page::Raw(b) => zstd_page(&[b], 5, no_split),
                    Page::Dict(n) => zstd_page(&[&dic[..n]], 5, no_split),
                    Page::Plain(levels, start, n) => zstd_page(&[levels, &raw[start..start + n]], 5, no_split),
                    Page::Index(levels, tape, start, n) => {
                        let body = index_page(tape, &ix[start..start + n])?;
                        zstd_page(&[levels, &body], 5, no_split)
                    }
                }
            };
            if threads == 1 || pages.len() < 2 {
                pages.iter().map(one).collect()
            } else {
                run_with_threads(threads, || pages.par_iter().map(one).collect())
            }
        })
        .map_err(PyValueError::new_err)?;
    let total = prefixes.iter().map(|p| p.len()).sum::<usize>() + frames.iter().map(|f| f.len()).sum::<usize>();
    PyBytes::new_with(py, total, |mut out| {
        for (i, prefix) in prefixes.iter().enumerate() {
            for part in [Some(*prefix), frames.get(i).map(|f| f.as_slice())].into_iter().flatten() {
                let (head, rest) = out.split_at_mut(part.len());
                head.copy_from_slice(part);
                out = rest;
            }
        }
        Ok(())
    })
}

/// Rebuilds a column chunk from its values and the recipe of `split_column`.
#[pyfunction]
#[pyo3(signature = (ctrl, values, itemsize, no_split = false, threads = 0))]
pub fn join_column<'py>(
    py: Python<'py>,
    ctrl: &[u8],
    values: PyReadonlyArray1<'py, u8>,
    itemsize: usize,
    no_split: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let raw = values.as_slice()?;
    let (prefixes, pages) = (|| -> Result<_, String> {
        let mut r = Reader(ctrl, 0);
        let (mut prefixes, mut pages) = (Vec::new(), Vec::new());
        let mut cursor = 0usize;
        loop {
            prefixes.push(r.blob()?);
            match r.take(1)?[0] {
                b'E' => break,
                b'D' => pages.push(Page::Dict(r.u32()?)),
                b'P' => {
                    let levels = r.blob()?;
                    let n = r.u32()?;
                    let start = cursor * itemsize;
                    if start + n > raw.len() {
                        return Err("Plain page exceeds the column".to_string());
                    }
                    pages.push(Page::Plain(levels, start, n));
                    cursor += n / itemsize;
                }
                b'I' => {
                    let levels = r.blob()?;
                    let tape = r.blob()?;
                    let n = r.u32()?;
                    pages.push(Page::Index(levels, tape, cursor, n));
                    cursor += n;
                }
                k => return Err(format!("Unknown page opcode: {k}")),
            }
        }
        Ok((prefixes, pages))
    })()
    .map_err(PyValueError::new_err)?;
    frame_pages(py, &prefixes, &pages, raw, itemsize, no_split, threads)
}

/// Rebuilds a byte range from a control stream and the pages that were coded as numbers.
#[pyfunction]
#[pyo3(signature = (ctrl, cache, no_split = false, threads = 0))]
pub fn repack_frames<'py>(
    py: Python<'py>,
    ctrl: &[u8],
    cache: Vec<Bound<'py, PyBytes>>,
    no_split: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let (prefixes, pages) = (|| -> Result<_, String> {
        let mut r = Reader(ctrl, 0);
        let (mut prefixes, mut pages) = (Vec::new(), Vec::new());
        loop {
            prefixes.push(r.blob()?);
            match r.take(1)?[0] {
                b'E' => break,
                b'P' => {
                    let i = r.u32()?;
                    r.take(1)?;
                    let d = cache.get(i).ok_or("Dictionary page index out of range")?;
                    pages.push(Page::Raw(d.as_bytes()));
                }
                b'Z' => pages.push(Page::Raw(r.blob()?)),
                k => return Err(format!("Unknown page opcode: {k}")),
            }
        }
        Ok((prefixes, pages))
    })()
    .map_err(PyValueError::new_err)?;
    frame_pages(py, &prefixes, &pages, &[], 1, no_split, threads)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(join_column, m)?)?;
    m.add_function(wrap_pyfunction!(repack_frames, m)?)?;
    Ok(())
}
