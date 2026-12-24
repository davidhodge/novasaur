# 12. Other Parquet files

Two packet families hold Parquet files in general: *generic* and *telemetry*. They
do not use the streams, the adaptive coder or the models of Chapters 5 to 11. This chapter
is complete for them, together with these parts of other chapters:

| Name | From | Use here |
| --- | --- | --- |
| `blob` | 2.1 | All blocks with a length |
| Pcodec standalone file | 2.3 | Values of a column |
| `unzigzag64` | 2.9 | Residuals of 64 bits |
| `first_appearance` | 4.5 | Dictionaries |
| varint, hybrid runs | 4.6 | Index pages |

Some other things look like their relatives in Chapters 2 and 4 and are not the same. The
text says so where it matters.

`W` is the width of a value in bytes, 4 or 8. A *word* is the bit pattern of a value, as an
unsigned integer of W bytes. All words are little-endian.

## 12.1 Families of packets

The first 12 bytes tell the family.

| First bytes (ASCII) | Hexadecimal | Family |
| --- | --- | --- |
| `NVSR-GEN-v2` and a zero byte | `4e 56 53 52 2d 47 45 4e 2d 76 32 00` | Generic, this chapter |
| `NVSR-TLM-v2` and a zero byte | `4e 56 53 52 2d 54 4c 4d 2d 76 32 00` | Telemetry, this chapter |
| `NVSR-GAIA`, then 3 bytes | `4e 56 53 52 2d 47 41 49 41` ... | Gaia, Chapter 1 |
| `GaiaDR4-`, then 4 bytes | `47 61 69 61 44 52 34 2d` ... | Gaia, the six headers of 1.2. Others are not supported |
| anything else | | Not a packet |

No packet holds anything but a Parquet file. There is no family for other data and no
packet that is only a Zstandard frame. All families have the same outer shape: 12 bytes of header, the
SHA-256 of the original file, the content, and the SHA-256 of everything before it.

A reader needs only this table. For orientation, this is how the writer chooses:

| Case | Family |
| --- | --- |
| A user asks for generic or telemetry | That family, for any Parquet file |
| The file has the column names of Gaia epoch astrometry, and the Gaia codecs can store it | Gaia |
| The same, but the Gaia codecs cannot store it | Generic |
| Any other file with at least one row group and a usable time or entity column | Telemetry |
| All other files | Generic |

So a generic packet can hold a Gaia file. In the fourth case, a column is usable if it has one of the names below and is a
timestamp or an integer of 16 to 64 bits.

- Time: `timestamp_ns`, `timestamp`, `time_ns`, `ts`, `epoch_ns`, `time`, `t_ns`.
- Entity: `vehicle_id`, `vin`, `symbol`, `ticker`, `entity_id`, `device_id`, `patient_id`, `source_id`, `fleet_id`.

Of each list, only the first name that occurs in the file counts. A user can give another name instead of a list.

## 12.2 Outline

**Generic**

| Offset | Field | Type | Count | Meaning |
| --- | --- | --- | --- | --- |
| 0 | magic | bytes | 12 | See 12.1 |
| 12 | source digest | bytes | 32 | SHA-256 of the original file |
| 44 | G | `u32` | 1 | Number of row groups |
| 48 | file | `blob` | 1, only if G = 0 | The original file as it is |
| 48 | row groups | `blob` | G | One record for each row group (12.3) |
| end - 32 | seal | bytes | 32 | SHA-256 of all bytes before the seal |

**Telemetry**

| Offset | Field | Type | Count | Meaning |
| --- | --- | --- | --- | --- |
| 0 | magic | bytes | 12 | See 12.1 |
| 12 | source digest | bytes | 32 | SHA-256 of the original file |
| 44 | settings | `blob` | 1 | JSON text, see below |
| | G | `u32` | 1 | Number of row groups |
| | file | `blob` | 1, only if G = 0 | The original file as it is |
| | row groups | `blob` | G | One record for each row group (12.3) |
| end - 32 | seal | bytes | 32 | SHA-256 of all bytes before the seal |

Digests are raw bytes. The last blob ends exactly at the seal. No packet is shorter than 84 bytes.

The restored file is the concatenation of the G restored row groups in order. Row groups do not
depend on each other.

**Settings.** One JSON object in UTF-8, for example

```
{"time_col":"timestamp_ns","entity_col":"vehicle_id","dyadic_stride":64}
```

| Key | Value | Use |
| --- | --- | --- |
| `dyadic_stride` | integer, 0 or more. Always present | Section 12.7. The writer uses 64 |
| `time_col` | text or null | None for a reader. Name of the time column that the writer looked for |
| `entity_col` | text or null | None for a reader. Name of the entity column that the writer looked for |

A name in the settings does not mean that the file has the column or that a row group uses it. The record of the row group
tells that by number. A reader ignores unknown keys.

## 12.3 Record of a row group

**Generic**

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| n | `u32` | 1 | Number of coded columns. May be 0 |
| control | `blob` | 1 | One Zstandard frame (12.4) |
| repeat n times: field | `u32` | 1 | Number of the column in the file's schema, top level, from 0. Not needed |
| type | `u8` | 1 | Type of the values (12.5) |
| mode | `u8` | 1 | 0 or 1 (12.6) |
| payload | `blob` | 1 | Values (12.5) |

**Telemetry**

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| n | `u32` | 1 | Number of coded columns. May be 0 |
| time | `u32` | 1 | Position of the time column among the n columns, or 2^32 - 1 for none |
| entity | `u32` | 1 | Position of the entity column, or 2^32 - 1 for none |
| control | `blob` | 1 | One Zstandard frame (12.4) |
| repeat n times: position | `u32` | 1 | 0, 1, ..., n - 1 in this order |
| type | `u8` | 1 | Type of the values (12.5) |
| mode | `u8` | 1 | 0 to 4 (12.6) |
| payload | `blob` | 1 | Values (12.5) |

The columns stand in the order of their bytes in the file. The record ends with the last payload.

A *coded column* is one column chunk whose values were taken out of the file. All other column
chunks (text, truth values, nested types and so on) are in the control as they are. Which chunks are coded is up to the
writer.

## 12.4 Control

The control is a Zstandard frame (RFC 8878), without a dictionary. Unlike `zbytes` it has
no length of the plain bytes in front. The frame header states the content size. The plain bytes are:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| repeat n times: gap | `blob` | 1 | Bytes of the file in front of the chunk of coded column i. May be empty |
| recipe | `blob` | 1 | How to rebuild the chunk of coded column i (12.8) |
| tail | bytes | all that remain | Bytes of the file after the last coded chunk. No length |

```
def rebuild_row_group(record):
    read the fields of 12.3
    plain = decompress(control)
    out = empty
    for i in 0 .. n-1:
        gap = read blob from plain; recipe = read blob from plain
        out += gap
        out += rebuild_chunk(recipe, raw[i])        # 12.8
    return out + the remaining bytes of plain
```

`raw[i]` is the memory of all values of coded column i in this row group: the words of 12.6, W
little-endian bytes each, without gaps.

The first row group starts at offset 0 of the file, so its first gap (or its tail, if n = 0)
starts with `PAR1`. The last tail runs to the end of the file and holds the footer. Page indexes, bloom
filters, statistics and padding are in gaps and tails and are copied.

## 12.5 Payload

| type | T | W | Type byte in a Pcodec file |
| --- | --- | --- | --- |
| 1 | `i32` | 4 | 3 |
| 2 | `u32` | 4 | 1 |
| 3 | `i64` | 8 | 4 |
| 4 | `u64` | 8 | 2 |
| 5 | `f32` | 4 | 5 |
| 6 | `f64` | 8 | 6 |

The numbers of the first column are those of this chapter, not those of Pcodec. 16-bit integers of
Parquet travel as `i32` or `u32`. Timestamps are `i64`.

The values are those that the pages of the chunk hold, in their order. Nulls have no entry. For a list column these are the
elements of all lists, joined. So the number of values can differ from the number of rows.

A payload is `packed(U)` for a number type U of 4 or 8 bytes. It starts with a tag byte.

| Tag | What follows, to the end of the payload |
| --- | --- |
| 0 | Nothing. There are no values |
| 1 | count (`u32`), then one Zstandard frame with `count * W` plain bytes, shuffled |
| 2 | A Pcodec standalone file (2.3) with numbers of type U |

Any other tag is damage. Shuffled bytes have the order of 2.4: byte b of value i is
`plain[b * count + i]`, with b = 0 for the least significant byte. The header of this frame states the content size too.

`packed(U)` differs from `smaller(U)` of 2.4 in all details but this order: the tags are the numbers 0, 1 and 2,
`count` is the number of values and not of bytes, and neither the frame nor the Pcodec file has a
length in front.

The bits of floats are kept, including negative zero and NaN payloads. In mode 0, a column of
type `f32` or `f64` with tag 2 is a Pcodec file of floats and not of integers.

## 12.6 Modes

The mode says what U is and how the numbers become the words of the column.

| Mode | In | U | Words of the column |
| --- | --- | --- | --- |
| 0 | both families | T | The bit patterns of the numbers |
| 1 | both families | `u32` or `u64`, by W | `from_total_order(u)` of each number. Only for types 5 and 6 |
| 2 | telemetry | `u32` or `u64`, by W | Residuals of `dyadic` (12.7) with the time column |
| 3 | telemetry | `u32` or `u64`, by W | Residuals of `entity_last` (12.7) with the entity column |
| 4 | telemetry | `u32` or `u64`, by W | Residuals of `entity_line` (12.7) with both columns |

**Total order.** For W bytes, let `TOP = 2^(8 * W - 1)` and `ALL = 2^(8 * W) - 1`.

```
def total_order(w):                 # word of a float -> number that grows with its value
    return w ^ ALL if w >= TOP else w ^ TOP

def from_total_order(u):            # the inverse
    return u ^ TOP if u >= TOP else u ^ ALL
```

This is a one-to-one mapping of all words. It is not `float_order` of 2.9: negative zero is `TOP - 1` and zero is
`TOP`, and the result is unsigned.

**Residuals.** In modes 2 to 4 a word is stored as its difference from a prediction p, which is also a word. Each number z is
that difference in zigzag form: between the two words for integers, and between their `total_order` numbers for floats. The
integers wrap in W bytes.

```
def add_residual(p, z):
    d = unzigzag(z)                                 # (z >> 1) ^ (0 - (z & 1)) in W bytes
    if T is f32 or f64:
        return from_total_order((total_order(p) + d) mod 2^(8 * W))
    return (p + d) mod 2^(8 * W)
```

For W = 8 this `unzigzag` is `unzigzag64`. For W = 4 it is the same formula in 32 bits.

**Time and entity columns.** `t` and `e` are the words of the coded columns at the positions `time` and
`entity` of the record, as `i64`: type 1 is sign-extended, type 2 is zero-extended, types 3 and 4
are the 64 bits read as `i64` (a `u64` of 2^63 or more becomes negative). Their type is 1 to 4 and their mode is
0. So a reader decodes these two first and then the other columns in any order. `t`, `e` and every column in
mode 2, 3 or 4 have the same number of values, the number of rows of the row group. Value i of a column belongs
to value i of `t` and `e`.

The numbers of time and entity do not have to increase, and can repeat.

## 12.7 Predictors

`n` is the number of residuals `z`, `w` the array of words to compute.

### Points on a line

`predict_line(a, b, ta, tb, tx)` gives the word at time `tx` on the line through the word `a` at time `ta`
and the word `b` at time `tb`. The times are `i64`. All arithmetic is `f64`, one operation at a time, without
fused multiply-add. `f64(i)` of a 64-bit integer rounds to nearest, ties to even.

```
def predict_line(a, b, ta, tb, tx):
    dt = f64(tb) - f64(ta)
    if dt == 0.0: return a
    s = (f64(tx) - f64(ta)) / dt
    if T is f32 or f64:
        x = the float with the word a, as f64
        y = the float with the word b, as f64
        if x or y is infinite or NaN: return a
        p = x + s * (y - x)
        if T is f32: p = f32(p)                     # rounded to nearest, ties to even
        if p is infinite or NaN: return a
        return the word of p
    x = f64(a read as a signed integer of W bytes)
    y = f64(b read as a signed integer of W bytes)
    p = x + s * (y - x)
    if p is infinite or NaN: return a
    if W == 4 and not (-2147483648.0 <= p <= 2147483647.0): return a
    if W == 8 and not (-2^63 <= p <= 2^63): return a
    r = p rounded to an integer, halves away from zero
    if W == 8 and r == 2^63: r = 2^63 - 1
    return r as a word of W bytes
```

- The words of types 2 and 4 (`u32`, `u64`) are read as signed integers here too.
- The conversion of times loses low bits above 2^53. The differences are taken after the conversion.
- `tx` can lie outside `ta` to `tb`.

### Mode 2: `dyadic`

The words of a coarse grid come first, each predicted by the one before it. Then the grid is halved again and again,
and each new point is predicted by the line through its two neighbors.

```
def dyadic(z, t, dyadic_stride):
    S = 64 if dyadic_stride == 0 else the smallest power of two >= dyadic_stride
    k = 0                                           # next residual
    p = 0
    for i in 0, S, 2 * S, ... while i < n:
        w[i] = add_residual(p, z[k]); k += 1
        p = w[i]
    h = S // 2
    while h >= 1:
        for i in h, 3 * h, 5 * h, ... while i < n:
            if i + h < n:
                p = predict_line(w[i - h], w[i + h], t[i - h], t[i + h], t[i])
            else:
                p = w[i - h]
            w[i] = add_residual(p, z[k]); k += 1
        h = h // 2
    return w                                        # now k == n
```

The residuals are thus stored in the order of these loops and not in row order. The first prediction is the word 0,
also for floats.

### Mode 3: `entity_last`

Each word is predicted by the word of the last earlier row with the same entity.

```
def entity_last(z, e):
    last = empty map
    for i in 0 .. n-1:
        p = last[e[i]] if e[i] in last else 0
        w[i] = add_residual(p, z[i])
        last[e[i]] = w[i]
    return w
```

### Mode 4: `entity_line`

Each word is predicted by the line through the last two earlier rows with the same entity.

```
def entity_line(z, t, e):
    seen = empty map                                # entity -> list of its (time, word) so far
    for i in 0 .. n-1:
        h = seen[e[i]], or an empty list
        if len(h) == 0: p = 0
        if len(h) == 1: p = h[0].word
        if len(h) >= 2: p = predict_line(h[-2].word, h[-1].word, h[-2].time, h[-1].time, t[i])
        w[i] = add_residual(p, z[i])
        append (t[i], w[i]) to seen[e[i]]           # only the last two are needed
    return w
```

### Check values

All words and residuals are in hexadecimal. The time column is 0, 10, 25, 30, 40, the entity column is 1, 1, 2, 1, 1, and
`dyadic_stride` is 4. The numbers stand in the order in which they are stored. In mode 2 they belong to the values
number 0, 4, 2, 1 and 3, counted from 0.

`i64` with the values 100, 107, -3, 118, 126:

| Mode | Numbers |
| --- | --- |
| 2 | c8, 34, ed, 60, 9c |
| 3 | c8, e, 5, 16, 10 |
| 4 | c8, e, 5, 5, 4 |

`f64` with the values 1.0, 2.0, -0.0, 4.5, 5.0:

| Mode | Numbers |
| --- | --- |
| 1 | bff0000000000000, c000000000000000, 7fffffffffffffff, c012000000000000, c014000000000000 |
| 2 | 7fe0000000000000, 0048000000000000, 8018000000000001, 003999999999999a, 002eaaaaaaaaaaac |
| 3 | 7fe0000000000000, 0020000000000000, 0000000000000001, 0024000000000000, 0004000000000000 |
| 4 | 7fe0000000000000, 0020000000000000, 0000000000000001, 0004000000000000, 0005ffffffffffff |

`f32` with the same values:

| Mode | Numbers |
| --- | --- |
| 1 | bf800000, c0000000, 7fffffff, c0900000, c0a00000 |
| 2 | 7f000000, 02400000, 80c00001, 01cccccc, 01755556 |
| 3 | 7f000000, 01000000, 00000001, 01200000, 00200000 |
| 4 | 7f000000, 01000000, 00000001, 00200000, 002fffff |

`predict_line`, with words given as values:

| T | a | b | ta | tb | tx | Result | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `i32` | 0 | 5 | 0 | 2 | 1 | 3 | Half away from zero |
| `i32` | 0 | -5 | 0 | 2 | 1 | -3 | Half away from zero |
| `i32` | 0 | 2^31 - 1 | 0 | 1 | 2 | 0 | Out of range, so `a` |
| `u32` | 0 | 2^32 - 4 | 0 | 1 | 2 | 2^32 - 8 | `b` is read as -4 |
| `i64` | 0 | 2^62 | 0 | 1 | 2 | 2^63 - 1 | The limit |
| `i64` | 0 | 2^62 | 0 | 1 | 3 | 0 | Out of range, so `a` |
| `i64` | 0 | 10 | 2^53 | 2^53 + 1 | 2^53 + 2 | 0 | `ta` and `tb` are equal as `f64`, so `a` |
| `f64` | 1.0 | 2.0 | 0 | 3 | 1 | 3ff5555555555555 | The word of 1.3333333333333333 |
| `f32` | 1.0 | 3e38 | 0 | 1 | 9 | 1.0 | Infinite as `f32`, so `a` |

## 12.8 Recipe of a column chunk

A recipe describes one column chunk page by page. It is not the recipe of 4.5: every page is one
entry with its own operation, and the entries say where their values start.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| W | `u8` | 1 | Width of a value, 4 or 8. Agrees with the type of the column |
| has_dictionary | `u8` | 1 | Not 0: the operations `D` and `R` may occur, together or alone |
| pages | `u32` | 1 | Number of entries |
| repeat: op | `u8` | 1 | `D`, `P`, `R` or `V` (ASCII) |
| fields of the entry | | | See the table below |

Fields of each entry, in this order:

| Field | Type | `D` 0x44 | `P` 0x50 | `R` 0x52 | `V` 0x56 |
| --- | --- | --- | --- | --- | --- |
| page | `blob` | | | | yes |
| header | `blob` | yes | yes | yes | |
| v2 | `u8` | | yes | yes | |
| compressed | `u8` | | yes | yes | |
| levels | `blob` | | yes | yes | |
| tag | `u8` | yes | yes | yes | |
| w | `u8` | | | yes | |
| first | `u32` | | yes | yes | |
| used | `u32` | | yes | yes | |
| plan | `blob` | | | yes | |

| Field | Meaning |
| --- | --- |
| page | The whole page as it is in the file, header included |
| header | The Thrift page header, copied to the file |
| v2 | Not 0: data page of version 2. 0: version 1 |
| compressed | Version 2 only. 0: the values are stored without compression, and `tag` is ignored. In version 1 this byte has no effect |
| levels | Version 1: the plain bytes in front of the values, with the length words of the levels. Version 2: the level bytes between header and values. Empty if the column has no levels |
| tag | How to compress (12.10) |
| w | Bit width of the indices, 0 to 32 |
| first | Number of the first value of the page in `raw`, from 0 |
| used | Number of values of the page. Nulls do not count |
| plan | Runs of the index page (12.9) |

```
def rebuild_chunk(recipe, raw):
    read W, has_dictionary, pages
    if has_dictionary != 0:
        dictionary, ix = first_appearance(raw, W)        # 4.5
    out = empty
    repeat pages times:
        op = read u8, and the fields of the entry
        if op == 'V':
            out += page
            continue
        if op == 'D':
            out += header + compress(tag, dictionary)    # 12.10
            continue
        if op == 'P': values = raw[first * W : (first + used) * W]
        if op == 'R': values = index_bytes(plan, w, ix[first : first + used])      # 12.9
        if v2 != 0:
            body = compress(tag, values) if compressed != 0 else values
            out += header + levels + body
        else:
            out += header + compress(tag, levels + values)
    return out
```

- `D` is the dictionary page of the chunk. Its content is the complete dictionary of the chunk, in the order of first
  appearance over all values of the chunk. This is `first_appearance` of 4.5 with this W: the words are compared as
  integers, so 0.0 and -0.0 are two entries.
- `P` is a data page in the encoding PLAIN. `R` is a data page with dictionary indices (RLE_DICTIONARY or
  PLAIN_DICTIONARY).
- A reader does not parse page headers. Sizes, encodings, statistics and checksums are in the copied bytes.
- After the last entry, the recipe has no bytes left.

**Pages that cannot be regenerated.** The writer tries the pages one by one. If no method of this chapter gives the same
bytes, the page becomes a `V` with all its bytes. That is the case for

- pages compressed with gzip, Brotli, LZ4, LZ4_RAW or LZO. Pages of version 2 in the same chunk whose values
  are not compressed can still be `P` or `R`,
- pages from a Snappy or Zstandard library that gives other bytes, or with a level or parameters
  that 12.10 does not list,
- data pages in other encodings, such as DELTA_BINARY_PACKED or BYTE_STREAM_SPLIT,
- a dictionary page whose content is not the complete dictionary of `first_appearance`. For example, it has another
  order, or it is cut off because the program that wrote the file gave up on the dictionary (4.5).

In the last case the writer goes further. It does not try the index pages of the chunk and stores all of them as `V`,
even those that could be regenerated, and `has_dictionary` is 0. The plain pages of the chunk can still be `P`.

A reader depends on none of this. It follows the operations. It only has to form `dictionary` and `ix` from all values
of the chunk, and not from those of the pages with `R`.

The payload of the column holds all its values even if some or all pages are `V`. A reader can skip the payload
if every page is `V` and no other column needs it as time or entity.

## 12.9 Index pages

The values of an `R` page are the bit width, then runs, as in 4.6. The `plan` is not the `tape` of 4.6: it
has a count, no width, and no repeated values.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| runs | `u32` | 1 | Number of runs |
| x | varint | runs | Head of each run. A page with a head that is not of the shortest length is a `V` |

```
def index_bytes(plan, w, ix):                       # ix: the `used` indices of this page
    out = [w]                                       # one byte
    t = 0
    B = (w + 7) // 8
    for each x of the plan:
        out += x as a varint of the shortest length
        c = x >> 1
        if x is even:                               # c times the same index
            v = ix[t] if t < len(ix) else 0
            out += v as B little-endian bytes
            t += c
        else:                                       # c groups of 8 indices
            repeat c times:
                g = ix[t], ..., ix[t + 7], with 0 for every position >= len(ix)
                out += the w bytes of the bit-packed group g        # 4.6
                t += 8
    return out
```

The width w can be 0. Then a run has no bytes after its head. After the last run, `t >= len(ix)`.

## 12.10 Compression of a page

`compress(tag, data)` must give the bytes that the original writer of the file made. The
tag names the library, the way to call it and the level.

| Tag | Method | Level |
| --- | --- | --- |
| 0 | None. The result is `data` | |
| 1 | Snappy (12.11) | |
| 10 to 32 | Zstandard, `ZSTD_compress` | tag - 10 |
| 40 to 62 | Zstandard, `ZSTD_compress2` with the content size in the frame | tag - 40 |
| 70 to 92 | Zstandard, `ZSTD_compress2` without the content size | tag - 70 |
| 100 to 122 | Zstandard, stream with a flush | tag - 100 |
| 130 to 152 | Zstandard, stream with a flush, block splitter level 1 | tag - 130 |
| 160 to 182 | Zstandard, stream without a flush | tag - 160 |

Any other tag is an error. There are no tags for gzip and the other codecs of Parquet: their pages are
always `V`. The level is 0 to 22. Level 0 means the default level of the library, which is 3.

The tag belongs to the page. Pages of one chunk can have different tags, also different levels: at a small size many levels give
the same bytes. The writer tries the tags in an order of its own and takes the first that fits. So the tag can differ from the
level that the original writer used, and need not be the smallest one that fits.

All Zstandard frames must be equal, byte for byte, to those of **libzstd 1.5.7**, as in 4.9. These are the
calls. `ctx` is a new context for every page, made with `ZSTD_createCCtx()`. No other parameter is set: one thread,
no dictionary, no checksum, no pledged size.

```
tags 10 to 32:
    ZSTD_compress(out, bound, data, size, level)

tags 40 to 62 and 70 to 92:
    ZSTD_CCtx_setParameter(ctx, 100, level)         # ZSTD_c_compressionLevel
    ZSTD_CCtx_setParameter(ctx, 200, flag)          # ZSTD_c_contentSizeFlag: 1 for 40 to 62, 0 for 70 to 92
    ZSTD_compress2(ctx, out, bound, data, size)

tags 100 to 122, 130 to 152 and 160 to 182:
    ZSTD_CCtx_setParameter(ctx, 100, level)         # ZSTD_c_compressionLevel
    if tag is 130 to 152:
        ZSTD_CCtx_setParameter(ctx, 1017, 1)        # ZSTD_c_blockSplitterLevel
    if size > 0:
        ZSTD_compressStream2(ctx, out, data, ZSTD_e_continue)     # until all of data is taken
    if tag is not 160 to 182:
        ZSTD_compressStream2(ctx, out, data, ZSTD_e_flush)        # until it returns 0
    ZSTD_compressStream2(ctx, out, data, ZSTD_e_end)              # until it returns 0
```

`size` is the number of bytes of `data`, and `bound` is `ZSTD_compressBound(size)`. The output buffer of the stream has
`bound + 64` bytes, so one call of each kind is enough. In the calls with flush and end, no input is left.

- **Empty data.** With no input, the stream without a flush starts with `ZSTD_e_end`. The library then
  knows that the size is 0 and writes it into the frame: tag 163 gives `28 b5 2f fd 20 00 01 00 00`. With a
  flush, the frame does not have the size: tag 103 gives `28 b5 2f fd 00 58 01 00 00`. A reader that calls the library gets this
  by itself. For tags 160 to 182 it must leave out the call with `ZSTD_e_continue`: with that call the size is not in the frame.
- **Frames of 4.9.** The tags 105 and 135 give the frames of writer letters `v` and `n`.
- **Which families differ.** For the same level L, the tags 10 + L and 40 + L always give the same frame. The writer tries 10 + L
  first, so its packets do not have the tags 40 to 62. Tag 70 + L gives the same blocks behind another frame header.
  These one-shot functions know the size of the data and choose the parameters of the match finder by it. The stream
  functions do not, except for empty data with tags 160 to 182. So the blocks of a stream can differ from those of a
  one-shot call.
- The levels of the Zstandard frames inside the packet (12.4, 12.5) are free. They are only decompressed.

## 12.11 Snappy

The published format of Snappy does not fix what a compressor writes. Tag 1 stands for the exact output
of the Rust library `snap`, version 1.1.2 (raw format, without framing). It is described here in full.

```
def snappy(data):
    out = len(data) as a varint                     # 7 bits per byte, lowest first, as in 4.6
    for each block of 65536 bytes of data, the last one can be shorter:
        out += snappy_block(block)
    return out
```

Empty data gives the single byte 0. Blocks are compressed independently.

```
def snappy_block(b):
    n = len(b)                                      # 1 to 65536
    if n < 17: return literal(b)
    size = 256; shift = 24
    while size < 16384 and size < n:
        size = size * 2; shift = shift - 1
    table = `size` zeros                            # position of an earlier group of 4 bytes
    limit = n - 15
    hash(i) = ((b[i:i+4] as a little-endian u32) * 0x1E35A7BD mod 2^32) >> shift

    out = empty
    start = 0                                       # first byte that is not in the output yet
    s = 1
    h = hash(1)
    loop:
        # 1. Look for a match, in steps that grow
        skip = 32
        next = s
        loop:
            s = next
            step = skip >> 5
            next = s + step
            skip = skip + step
            if next > limit: return finish()
            c = table[h]
            table[h] = s
            h = hash(next)
            if b[s:s+4] == b[c:c+4]: break
        out += literal(b[start:s])                  # never empty
        # 2. Copies, as long as one follows the other
        loop:
            base = s
            s = s + 4
            while s < n and b[s] == b[c + (s - base)]: s = s + 1
            out += copies(base - c, s - base)
            start = s
            if s >= limit: return finish()
            table[hash(s - 1)] = s - 1
            h = hash(s)
            c = table[h]
            table[h] = s
            if b[s:s+4] != b[c:c+4]:
                h = hash(s + 1)
                s = s + 1
                break

    finish(): return out + literal(b[start:n]) if start < n else out
```

The table starts with zeros, and 0 is also the position of the first byte. So a group of 4 bytes that is not in the
table is compared with the start of the block. That is intended. Positions are below 65536 and fit in 16 bits.

```
def literal(x):                                     # 1 to 65536 bytes
    m = len(x) - 1
    if m <= 59:  head = [m << 2]
    elif m < 256: head = [0xF0, m]
    else:         head = [0xF4, m & 255, m >> 8]
    return head + x

def copies(offset, length):                         # offset 1 to 65535, length 4 or more
    out = empty
    while length >= 68:
        out += copy2(offset, 64); length = length - 64
    if length > 64:
        out += copy2(offset, 60); length = length - 60
    if length <= 11 and offset <= 2047:
        out += [((offset >> 8) << 5) | ((length - 4) << 2) | 1, offset & 255]
    else:
        out += copy2(offset, length)
    return out

def copy2(offset, length):
    return [((length - 1) << 2) | 2, offset & 255, offset >> 8]
```

Examples, in hexadecimal:

| Data | Result |
| --- | --- |
| Empty | `00` |
| `novasaur` (ASCII) | `08 1c 6e 6f 76 61 73 61 75 72` |
| 20 times `a` | `14 00 61 4a 01 00` |
| 5 times `0123456789abcdefghij` | `64 4c 30 31 32 33 34 35 36 37 38 39 61 62 63 64 65 66 67 68 69 6a fe 14 00 3e 14 00` |
| 100000 zero bytes | 4696 bytes with SHA-256 `f315524d13865d987922ea75779bfef82cb9974f9c3c251660e78d5fd4286cf0` |
| `i * i` as `u32` for i = 0 .. 19999 | 79986 bytes with SHA-256 `44c6b86f4c67180518cc213f560535704280e7fd297868b81bdead27b8a045d9` |

The result is not the same as that of other Snappy libraries, such as the C++ library in its
current versions. Pages from those are `V` unless the bytes happen to agree.

## 12.12 Example of a complete packet

This generic packet has 452 bytes. The original file has 334 bytes, one row group, and two optional columns of 14 values without
nulls.

| | SHA-256 |
| --- | --- |
| Packet | `d307eff50462d4cda83b20c6ac1a6d8b0b89243be9881518ca0989a33bd65eef` |
| Original file | `e44453ea84c52aaa505bd53f4f413645b2addae72ecdf9e9e0f28f5e4062da9f` |

```
4e5653522d47454e2d763200e44453ea84c52aaa505bd53f4f413645b2addae7
2ecdf9e9e0f28f5e4062da9f0100000070010000020000000901000028b52ffd
606000fd0700e20e3331706bd218fcffffabaa8a7688753c13e993a7d5432469
f99046c3cbc58b8045031b58c31d3da844ad4cb3182cb163b72d53986ac3f93d
9654bc582e16048329e2f330915d16d3c527cbac0a86792a14578544666153c1
6d0342534288065cd08ca91cb075400901b6a352fc4d62e4191f4573dba8edeb
96a240336162c00c4ad8d6522946ef4c6c2b9f549451c23b91dd52a94ddaeed6
82b81c3c134f3aa3896e036e58fd90e8d07f0091acf27ffa2fdfbe8d562e3541
a53ff0be65902baddb5f40e16feafe0a536d38bf0b142880a231eb0110b0b3c0
58ef911d80090866a22f3007c9c6f2224e6af92a9c92df95a644bc0e7181e0f9
4102c74d190000000001001d000000010e00000028b52ffd20387d0000380707
0908070900020000d404c0020100000006002e000000010e00000028b52ffd20
70050100c00000f8000400080c10f03fc0c0804040403f3f3f3f3f3f3f020060
e08f022ca3b5c1c2fd6da3cbc1679b011d6612b2f8991c3c53cee0595b8525b0
dfaa066c
```

| Offset | Bytes | Content |
| --- | --- | --- |
| 0 | 12 | Magic |
| 12 | 32 | Source digest |
| 44 | 4 | G = 1 |
| 48 | 4 | Size of the record: 368 |
| 52 | 4 | n = 2 |
| 56 | 4 + 265 | Control: 352 plain bytes |
| 325 | 6 | Column 0: field 0, type 1 (`i32`), mode 0 |
| 331 | 4 + 29 | Its payload: tag 1, count 14 |
| 364 | 6 | Column 1: field 1, type 6 (`f64`), mode 0 |
| 370 | 4 + 46 | Its payload: tag 1, count 14 |
| 420 | 32 | Seal |

The values:

```
column 0:  7 7 7 7 7 7 7 7 7 7 9 8 7 9
column 1:  1.5 -2.0 -2.5 -0.0 3.0 3.5 4.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0
```

The plain control:

| Part | Size | Bytes |
| --- | --- | --- |
| gap 0 | 4 | `50 41 52 31` |
| recipe 0 | 82 | W = 4, has_dictionary = 1, 2 pages: `D` and `R` |
| gap 1 | 0 | |
| recipe 1 | 52 | W = 8, has_dictionary = 0, 1 page: `P` |
| tail | 198 | `15 04 19 3c` ... `50 41 52 31`, the footer |

The three pages. Both data pages have version 1 and the levels `02 00 00 00 1c 01`.

| Op | tag | Other fields | Plain bytes of the page | Compressed page |
| --- | --- | --- | --- | --- |
| `D` | 1 | | `07 00 00 00 09 00 00 00 08 00 00 00` | `0c 2c`, then the plain bytes |
| `R` | 1 | w = 2, first = 0, used = 14, plan = `02 00 00 00 14 03` | levels, then `02 14 00 03 49 00` | `0c 2c`, then the plain bytes |
| `P` | 13 | first = 0, used = 14 | levels, then the 112 bytes of the values | 51 bytes: `28 b5 2f fd 20 76 55 01` ... `5a b0 05` |

## 12.13 Checks a reader should make

- The packet has at least 84 bytes, and the seal is right. Check the seal before anything else.
- The row group blobs, or the blob of the whole file, end exactly at the seal.
- In a telemetry packet, the positions are 0 to n - 1. `time` and `entity` are below n or 2^32 - 1.
- Modes 2 and 4 need a time column, and modes 3 and 4 an entity column. Both columns have
  integer types and mode 0.
- `count * W` is the size of the plain bytes of a payload with tag 1. The number type of a Pcodec file is U.
- In modes 2 to 4 the number of residuals equals the number of values of the time and entity columns.
- W of a recipe agrees with the type of the column.
- `(first + used) * W` is not larger than `raw`.
- An `R` or `D` occurs only with `has_dictionary`. The width w is at most 32, and every index of the page is below 2^w
  (with w = 32 this always holds).
- Unknown operations, modes, types and tags are errors.
- libzstd reports version 1.5.7 (`ZSTD_versionNumber()` is 10507).
- SHA-256 of the file equals the source digest.

## 12.14 Source files

| Sections | File |
| --- | --- |
| 12.1 | `python/novasaur/api.py`, `crates/novasaur-core/src/lib.rs` |
| 12.2 to 12.4 | `crates/novasaur-core/src/generic.rs`, `telemetry.rs` |
| 12.5 to 12.7 | `crates/novasaur-core/src/values.rs`, `columns.rs` |
| 12.8 to 12.10 | `crates/novasaur-core/src/pages.rs` |
| 12.11 | Crate `snap` 1.1.2, `compress.rs` |
