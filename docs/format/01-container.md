# 1. Container

A packet is one byte string. It holds a header, the digest of the original file, a sequence
of streams, and a digest of the packet itself. This chapter gives the order of the
streams, the way to find each of them, and the order in which they can be decoded.

## 1.1 Outline

| Offset | Field | Type | Count | Meaning |
| --- | --- | --- | --- | --- |
| 0 | header | bytes | 12 | Family, version, writer letter, codec letter (1.2) |
| 12 | source digest | bytes | 32 | SHA-256 of the original Parquet file |
| 44 | streams | bytes | | Section 1.6 for Standard, 1.7 for Max, Chapter 11 for the others |
| end - 32 | seal | bytes | 32 | SHA-256 of all bytes before the seal: header, source digest and streams |

Streams follow each other without padding, tags or a directory. The last stream ends exactly
at the seal.

Digests are the 32 raw bytes of SHA-256, not hexadecimal text.

## 1.2 Header

| Offset | Bytes | Meaning |
| --- | --- | --- |
| 0 | `NVSR-GAIA` (9 bytes, ASCII) | Family |
| 9 | `1` (0x31) | Format version |
| 10 | `v` or `n` | Writer letter: how Zstandard frames are regenerated (4.9) |
| 11 | `S`, `M`, `R` or `C` | Codec letter |

| Codec letter | Codec | Streams |
| --- | --- | --- |
| `S` | Standard | 1.6 |
| `M` | Max | 1.7 |
| `R` | Missing readings | Chapter 11 |
| `C` | Missing colors | Chapter 11, with the layout stream and number table of 1.4 and 1.5 |

Six other headers of 12 bytes are valid. Each stands for one of the headers above. All bytes
after the header have the same meaning.

| Header (ASCII) | Same as | Writer | Codec |
| --- | --- | --- | --- |
| `GaiaDR4-vW4B` | `NVSR-GAIA1vS` | `v` | Standard |
| `GaiaDR4-nW4B` | `NVSR-GAIA1nS` | `n` | Standard |
| `GaiaDR4-vW4M` | `NVSR-GAIA1vM` | `v` | Max |
| `GaiaDR4-nW4M` | `NVSR-GAIA1nM` | `n` | Max |
| `GaiaDR4-g2.7` | `NVSR-GAIA1vR` | `v` | Missing readings |
| `GaiaDR4-h2.7` | `NVSR-GAIA1nR` | `n` | Missing readings |

A reader rejects every other header. In particular, any other header that starts with
`GaiaDR4-` belongs to a format that this specification does not describe. Packets of general
Parquet files start with other bytes (Chapter 12).

The seal covers the header as stored. The seal of a packet with one of the six headers is
the digest of those bytes, not of the equivalent header.

## 1.3 Notation for the length of a stream

A reader has to find the end of each stream. The tables below describe the extent of a stream
with these items, in the order in which they occur.

| Item | Bytes |
| --- | --- |
| raw k | k bytes |
| `u32` | 4 bytes |
| B | One `blob`: a `u32` length L, then L bytes. An empty array is a `blob` with L = 0 |
| k B | k blobs, one after the other |
| `zbytes` | `u32` plain length, then one B |
| `smaller` | 1 tag byte. After `0`: nothing. After `p`: one B. After `z`: `u32`, then one B |

`array(T)` and `adaptive(...)` each occupy one B. Contents are defined in Chapter 2.

## 1.4 Layout stream

The layout stream is the first stream. It holds everything of the Parquet file except the
values of 19 measurement columns and some dictionary pages: page headers, levels, run
structure, all other columns, and the footer.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| layout | B | 1 | Compressed layout |

The method depends on the codec letter.

- **Standard (`S`) and missing colors (`C`).** The blob is one Zstandard frame. There is no
  plain length in front of it, so this is a `blob`, not a `zbytes`. The frame header states
  the content size.
- **Max (`M`).** The blob is a raw LZMA2 stream (2.8): LZMA2 chunks up to and including the end marker
  0x00. There is no `.xz` container, no block header, no check, and no byte for the dictionary size.
  A decoder needs a dictionary of 32 MiB (33,554,432 bytes). The writer uses lc = 4, lp = 0,
  pb = 0. A decoder does not have to be told, because the LZMA2 chunk headers carry these
  properties. With liblzma this is `LZMA_FILTER_LZMA2` in a raw decoder with
  `dict_size = 1 << 25`.

The plain layout is this.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| G | `u32` | 1 | Number of row groups, at least 1 |
| then for each row group j = 0 .. G-1: | | | |
| rows[j] | `u32` | 1 | Number of rows of the row group |
| control[j] | B | 1 | Control of the row group (4.2) |

The layout ends after the last control. The number of rows of the file is
`n = rows[0] + ... + rows[G-1]`. The rows of group j are
`cuts[j] .. cuts[j+1]-1` with `cuts[0] = 0` and `cuts[j+1] = cuts[j] + rows[j]`.

## 1.5 Number table

The number table follows the layout stream. It is not compressed again as a whole.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| count | `u32` | 1 | Number of entries, may be 0 |
| numbers[i] | B | count | One stand-alone Pcodec file with the values of one dictionary page |

Each entry holds an array of `i64`, `f64` or `f32`. The type is in the Pcodec data. It is also in the
control that refers to the entry (4.3). Entries are never empty. Let `number_page(i)` be the
values of entry i in memory order as little-endian bytes: 8 bytes for each `i64` or `f64`,
4 bytes for each `f32`, with every NaN payload kept. This is the plain content of a dictionary
page. Entries are numbered through the whole file, in the order of their pages.

Layout stream and number table together give a reader the *catalogue columns*
c1, c3, c4, c14, c30 and c31 (4.4) before any other stream is decoded.

## 1.6 Streams of Standard

The extent of every stream is known without decoding any of them. A reader can therefore find all
streams first and then decode them in any order that 1.8 allows.

| # | Stream | Extent | Restores | Defined in |
| --- | --- | --- | --- | --- |
| 1 | `layout` | B | Pages, catalogue columns, footer | 1.4, Ch. 4 |
| 2 | `numbers` | `u32` count, count B | Dictionary pages | 1.5 |
| 3 | `mask` | `smaller` | `m`, `valid` | 5.4 |
| 4 | `rows` | `zbytes` | `f`, `row` | 5.5 |
| 5 | `gates` | `zbytes` | c32 | 5.6 |
| 6 | `error_al` | B | c28 | 6.2 |
| 7 | `times` | see below | c6 | 6.3 |
| 8 | `angles` | 10 B | c8 | 5.13 |
| 9 | `zeta` | 8 B | c9 | 5.14 |
| 10 | `rate` | raw 1, 8 B | c34 | 5.7 |
| 11 | `windows` | raw 384, 4 B | c36, `low` | 5.8 |
| 12 | `transit_ids` | 6 B | c2 | 5.9 |
| 13 | `fractions` | raw 4, 18 B | c35 | 5.10 |
| 14 | `injection` | 9 B | c33 | 5.11 |
| 15 | `observer` | 3 B | c7, c10, c11 | 5.15 |
| 16 | `positions` | G B, one for each row group in order | c16, c18 | 6.4 |
| 17 | `error_ac` | B | c29 | 6.5 |
| 18 | `centroid_error` | B | c19 | 5.12 |
| 19 | `color_al` | B | c12 | 6.6 |
| 20 | `color_ac` | B | c13 | 6.6 |

Extent of `times` in Standard:

| Part | Extent |
| --- | --- |
| Frame | `u32`, 2 B, raw 128, `smaller` |
| Residuals of AF5 by class | 5 B |
| Calibration | raw 1280, raw 1040 |
| Planes and clock | 2 B |
| Nine CCDs | 9 times (8 B, then 4 B) |

The number of blobs never depends on the data. Empty arrays keep their blob of length 0.

## 1.7 Streams of Max

| # | Stream | Extent | Restores | Defined in |
| --- | --- | --- | --- | --- |
| 1 | `layout` | B | Pages, catalogue columns, flags, footer | 1.4, Ch. 4 |
| 2 | `numbers` | `u32` count, count B | Dictionary pages | 1.5 |
| 3 | `mask` | `smaller` | `m`, `valid` | 5.4 |
| 4 | `attitude` | `u32` V, 5 B, raw (V+7)//8, 4 B | Spline of the spin axis, V passages | 7.3 |
| 5 | `motion` | 3 B | Velocity and position of the spacecraft, motion of the sources | 7.6 |
| 6 | `spin` | B | Model of the spin phase | 8.3 |
| 7 | `rows` | see below | Passage of each row, `f`, `row` | 8.7 |
| 8 | `gates` | `zbytes` | c32 | 5.6 |
| 9 | `duplicates` | 2 B | Links between rows, kept rows | 8.8 |
| 10 | `error_mask` | B | Mode of the flags, missing images, magnitude law | 9.5 |
| 11 | `times` | see below | c6 | 8.9 |
| 12 | `angles` | 3 B, and 10 B more if `attitude` marks any passage as a bad passage | c8 | 7.8 |
| 13 | `observer` | 9 B | c10, c11, c7 | 7.9 |
| 14 | `zeta` | 4 B | c9 | 7.11 |
| 15 | `rate` | raw 1, 8 B | c34 | 5.7 |
| 16 | `windows` | raw 384, 4 B | c36, `low` | 5.8 |
| 17 | `transit_ids` | 6 B | c2 | 5.9 |
| 18 | `fractions` | raw 4, 18 B | c35 | 5.10 |
| 19 | `injection` | 9 B | c33 | 5.11 |
| 20 | `error_al` | B | c28 | 9.10 |
| 21 | `positions` | B, one for the whole file | c16, c18 | 10.1 |
| 22 | `error_ac` | B | c29 | 9.10 |
| 23 | `centroid_error` | B | c19 | 5.12, with the grid of 9.2 |
| 24 | `color_al` | B | c12 | 9.12 |
| 25 | `color_ac` | B | c13 | 9.12 |

Streams 1 to 11 are read in order. The extents of `rows` and `times` depend on values that
are decoded before them. After `times`, all remaining streams can be located at once.

Extent of `rows` in Max. *Model* means that at least one row is `valid` and that the first byte
inside the blob of `spin` is 0x01.

| Part | Present | Extent |
| --- | --- | --- |
| Passages, fields and centers | model | raw (2V+7)//8, raw 64 |
| Rows given one by one (`odd_row`) | model | 3 B. The first is an `array(i64)` with one value for each of these rows |
| Counts | model | B |
| Blocks and moves | model, and `odd_row` has fewer entries than there are `valid` rows | 6 B |
| Groups of the rows without a scan angle, or of all rows without a model | always | `smaller` |

Extent of `times` in Max. *Kept* rows are the rows that `duplicates` does not list as
repeats. The passage of a row comes from `rows` and is -1 for a row without a passage.

| Part | Present | Extent |
| --- | --- | --- |
| A. Model of the crossing | a kept row has a passage of 0 or more | B, raw 1280, raw 128, 2 B |
| Key lists | as A | K times: one byte 0x00, or one byte 0x01 and one B |
| Residuals | as A | 10 B |
| Clock | as A | B |
| Failed images | as A, and a kept row with a passage of 0 or more has a slot with `m` false | 4 B |
| B. Frame | a kept row has passage -1 | `u32`, 2 B, raw 128, `smaller` |
| Residuals of AF5 | as B | 3 B |
| Calibration | as B | raw 1280, raw 1040 |
| Planes, clock, waves, bends | as B | 4 B |
| Nine CCDs | as B | 9 times (1 B, then 4 B) |
| C. Times of the repeats | always | 3 B |

Let A be the kept rows with a passage of 0 or more. K is the sum of 15, of 10 if any row of A has a
slot 1 to 9 with `m` true and (gate not 0 or c31 < 2), and of 17 if any row of A has slot 0 with `m`
true. Section 8.9 defines the key lists.

## 1.8 Order of decoding

A stream can be decoded as soon as everything in the column *Needs* is known. Names without a
number are defined in 1.9. "Catalogue" means c1, c3, c4, c14, c30, c31.

**Standard**

| Stream | Restores | Needs |
| --- | --- | --- |
| `layout`, `numbers` | catalogue | |
| `mask` | `m`, `valid` | n |
| `rows` | `f`, `row`, `group` | n |
| `gates` | c32 | n |
| `error_al` | c28 | `m`, `group`, c14, c30, c32 |
| `times` | c6 | `f`, `row`, c3, c4, c28, c32 |
| `angles` | c8 | `m`, c3, c4, c6 |
| `zeta` | c9 | `m`, c3, c4, c6, c8 |
| `rate` | c34 | `row`, c6 |
| `windows` | c36, `low` | `m`, `f`, `row`, c6, c9, c34 |
| `transit_ids` | c2 | `f`, `row`, `low`, c6 |
| `fractions` | c35 | c6 |
| `injection` | c33 | c2, c6, c28, c32, c35 |
| `observer` | c7, c10, c11 | `m`, c3, c4, c6, c8 |
| `positions` j | c16, c18 of group j | rows of group j of `m`, catalogue, c2, c6 to c11, c32, c34, c36 |
| `error_ac` | c29 | c2, c6, c8, `zeta_rows`, c28, c30, c31, c32, c34, c35, c36 |
| `centroid_error` | c19 | `m`, c2, c6, `zeta_rows`, c28, c30, c32, c34 |
| `color_al` | c12, `shift` | `m`, c2, c6, `zeta_rows`, c28, c31, c32, c34, c36 |
| `color_ac` | c13 | as `color_al` with c29 in place of c28, and `shift` |

One valid order is: the order of the packet up to `transit_ids`, then `observer`, `fractions`,
`injection`, `positions`, `error_ac`, `centroid_error`, `color_al`, `color_ac`.

**Max**

| Stream | Restores | Needs |
| --- | --- | --- |
| `layout`, `numbers` | catalogue, quality flags (4.10) | |
| `mask` | `m`, `valid` | n |
| `attitude` | spline | c3, c4 |
| `motion` | velocity, position, source motion | |
| `rows` | passage, `f`, `row` | `valid`, spline, velocity, `spin` (first part), c1, c3, c4, c30 |
| `gates` | c32 | n |
| `duplicates` | links, kept rows | n |
| `error_mask` | missing images, law, rough errors | `m`, `f`, `row`, kept rows, flags, c14, c30, c31, c32 |
| `times` | c6 | everything above |
| `angles` | c8 | `m`, spline, c3, c4, c6 |
| `observer` | c10, c11, c7 | `m`, spline, velocity, position, c3, c4, c6, c8 |
| `zeta` | c9 | `m`, spline, velocity, source motion, c1, c3, c4, c6, c7, c11 |
| `rate` | c34 | `row`, links, c6 |
| `windows` | c36, `low` | `m`, `f`, `row`, c6, c9, c34 |
| `transit_ids` | c2 | `f`, `row`, `low`, c6 |
| `fractions` | c35 | c6 |
| `injection` | c33 | links, rough errors, c2, c6, c32, c35 |
| `error_al` | c28 | geometry of `zeta`, `error_mask`, links, `f`, `row`, c1, c6, c14, c30 to c36 |
| `error_ac` | c29 | as `error_al`, and c28 |
| `spin` (all) | predicted positions | `m`, spline, c2, c3, c4, c6, c9, c14, c30 to c36 |
| `positions` | c16, c18 | `spin` (all), catalogue, c2, c6 to c11, c28, c29, c32 to c36 |
| `color_al` | c12 | geometry of `zeta`, c2, c6, c18, c28, c30, c31, c32, c36 |
| `color_ac` | c13 | `color_al`, c29 |
| `centroid_error` | c19 | `m`, c2, c6, `zeta_rows`, c28, c30, c32, c34 |

One valid order is: the order of the packet up to `injection`, then `error_al`, `error_ac`, `spin`
(all), `positions`, `color_al`, `color_ac`, `centroid_error`. The blob of `spin` is read more than
once, each time from its first byte: its first part serves `rows` and `times`, and the complete model serves `positions`.

The chapters of the streams are authoritative for the exact inputs.

The remaining columns c0, c5, c15, c17 and c20 to c27 are never decoded into values. Their pages
pass through the layout (4.3).

When all 19 measurement columns are known, Chapter 4 turns them into the bytes of the file.
SHA-256 of these bytes must equal the source digest.

## 1.9 Shared quantities

| Name | Type | Shape | Definition |
| --- | --- | --- | --- |
| `m` | bool | n, 10 | True where c8 is finite. Restored by `mask`, before c8 |
| `valid` | bool | n | True for a row with at least one true value in `m` |
| `f` | bool | n | Field of view of the transit, restored by `rows` |
| `row` | `i32` | n | Detector row, 0 to 7, restored by `rows` |
| `group` | `i32` | n | `8 * f + row`, 0 to 15 |
| `low` | `i32` | n | Low twelve bits of c2, restored by `windows` |
| `zeta_rows` | `f32` | n | `valid_rows(c9)` |

**Columns of valid rows.** c7, c9, c10 and c11 are null in the file for every row that is not `valid`,
and have a value in every other row. Their arrays hold only the values of the valid rows, in row order. Their length is the
number of true values in `valid`. The part of row group j is the slice from
`count(valid[0:cuts[j]])` to `count(valid[0:cuts[j+1]])`. All other measurement columns have n
rows. None of them has nulls: a missing measurement is a NaN word.

**`valid_rows(x)`** spreads such a column over all rows:

```
def valid_rows(x):                # x: f32, one value per valid row
    out = f32 array of n values, all NaN (word 0x7FC00000)
    k = 0
    for i in 0 .. n-1:
        if valid[i]:
            out[i] = x[k]; k += 1
    return out
```

**`brightness_class(E)`** gives each row a class from 0 to 4. `E` is an `f32` array of N rows and
10 slots, N at least 1. Slot 0 is not used.

```
def brightness_class(E):
    for i in 0 .. N-1:
        s = the values E[i, 1] .. E[i, 9] that are not NaN, in ascending order
        k = len(s)
        if k == 0:          med = NaN
        elif k is odd:      med = s[k // 2]
        else:               med = 0.5 * (s[k // 2 - 1] + s[k // 2])     # f32 sum, f32 product
        if med is finite and med > 0:
            x[i] = f32(log2(f64(med)))
        else:
            x[i] = 0.0
    q = quantiles_f32(x, (0.1, 0.25, 0.45, 0.7))      # four f64 values
    b = f32(q)                                        # each rounded to f32
    return [number of k in 0 .. 3 with b[k] <= x[i]  for i in 0 .. N-1]
```

`log2` and `quantiles_f32` are those of Chapter 3. The quantiles are taken over all N rows, and rows
without a usable median take part with x = 0.0. Infinite values take part in the median. The
comparison `b[k] <= x[i]` is between `f32` values. Standard calls the function with
c28 of all rows (6.3.2), and so does the codec for missing colors (11.13). Max does not need it: 8.12.1
replaces the part of 6.3 that does.

## 1.10 Checks a reader should make

- The packet has at least 76 bytes and a header of 1.2.
- The seal equals the SHA-256 of everything before it. Make this check before using any stream.
- No length runs past the seal. The last stream ends exactly at the seal.
- A located stream is consumed completely by its decoder.
- G is at least 1, and every control is consumed as 4.2 says.
- Every array has the length that the text gives for it.
- SHA-256 of the restored file equals the source digest. Do not hand out the file before this
  check has passed.
