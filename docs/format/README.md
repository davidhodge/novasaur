# Packet format

**Start with the [overview](00-overview.md).** It explains in about ten pages what a packet holds and how a reader restores the file. The twelve
chapters below are the reference for people who write a reader. They are long because they define every calculation to the last bit.

This is the format of the packets that Novasaur writes. It has not changed since version 0.1.0. The chapters describe what a
reader must do. How a writer chooses its parameters is left open: any packet
that this reader restores to a file with the stored digest is valid.

| Chapter | Contents |
| --- | --- |
| [1. Container](01-container.md) | Header, seal, layout stream, number table, order of the streams |
| [2. Primitives](02-primitives.md) | Blobs, number arrays, the adaptive coder |
| [3. Arithmetic](03-arithmetic.md) | Elementary functions, sums, linear systems, fits, sorting |
| [4. Parquet pages](04-parquet.md) | Page recipes, catalogue columns, rebuilding the file |
| [5. Shared columns](05-shared-columns.md) | Streams that Standard and Max have in common |
| [6. Standard](06-standard.md) | The streams of Standard |
| [7. Max: attitude](07-max-attitude.md) | Spin axis, field angles, scan angle, zeta, time correction, parallax factors |
| [8. Max: transits](08-max-transits.md) | Spin phase, transit list, duplicates, times |
| [9. Max: images](09-max-images.md) | Image errors, their networks, color factors |
| [10. Max: positions](10-max-positions.md) | Direction vectors and their network |
| [11. Gaia files with gaps](11-gaps.md) | Missing readings, missing colors |
| [12. Other Parquet files](12-other-parquet.md) | Packets of general Parquet files |

**What to read.** Every reader of Gaia packets needs Chapters 1 to 4.

- *Standard:* Chapters 5 and 6. Skip 2.8, 2.10 to 2.12, 4.10 and 6.4.10.
- *Max:* Chapter 5 without 5.5, 5.14 and 5.15, then Chapters 7 to 10. They refer to parts of Chapter 6: 6.3.2 to 6.3.7,
  6.4.2 to 6.4.4, 6.4.10 and 6.5.1.
- *Gaia files with gaps:* Chapter 11, and the parts of Chapters 5 and 6 that it names.
- *Other Parquet files:* Chapter 12 alone. It names the few parts it needs of Chapters 2 and 4.

## Conventions

**Bytes.** Integers are little-endian. `u8 u16 u32 u64 i8 i16 i32 i64` have the usual
sizes. `f32` and `f64` are IEEE 754 binary32 and binary64. Offsets count from 0.
`a[i:j]` includes `i` and excludes `j`.

**Arithmetic.** Every operation on floating-point numbers is one IEEE 754 operation in
the stated type, rounded to nearest, ties to even. No fused multiply-add, no extended
precision and no reordering. An expression is evaluated from left to right, with
the usual precedence and the parentheses as written. A sum over a list adds the terms in the
stated order, starting from the stated value. Integer arithmetic wraps in its type
where the text says so, and never overflows otherwise. `>>` on a signed integer is
arithmetic. `//` rounds toward minus infinity.

**Rounding to integers.** `rint(x)` rounds to the nearest integer, ties to even.
`floor(x)` rounds down. `trunc(x)` rounds toward zero.

**Files.** A file has `n` transits (rows), in the order of the Parquet file, with the row
groups joined. A detector column is an array of `n` rows and 10 slots. Slot 0 is the Sky
Mapper (SM) and slots 1 to 9 are AF1 to AF9. Arrays of rows and slots are
stored row by row unless the text says otherwise.

**Names.** Columns are written `c0` to `c36` by their number in the Parquet file:

| | | | |
| --- | --- | --- | --- |
| c0 solution_id | c1 source_id | c2 transit_id | c3 ra0 |
| c4 dec0 | c5 agis_source_excess_noise | c6 obs_time_tcb | c7 obs_time_bary_corr |
| c8 scan_pos_angle | c9 zeta | c10 parallax_factor_al | c11 parallax_factor_ac |
| c12 colour_factor_al | c13 colour_factor_ac | c14 nu_eff_used_in_astrometry | c15 nu_eff_error |
| c16 centroid_pos_al | c17 centroid_pos_ac | c18 calculated_pos_ac | c19 centroid_pos_error_al |
| c20 centroid_pos_error_ac | c21 used_by_agis_al | c22 used_by_agis_ac | c23 transit_acq_flags |
| c24 transit_proc_flags | c25 ccd_proc_flags | c26 multipeak | c27 blended |
| c28 ipd_error_al | c29 ipd_error_ac | c30 g_mag | c31 g_class |
| c32 gates | c33 source_dist_to_last_ci | c34 ac_rate | c35 sub_pixel_coord |
| c36 mu | | | |

**Pseudocode** is Python-like. Names in `code` that end in parentheses are functions of
Section 1.9, Chapter 2, Chapter 3 or Sections 5.1 and 5.2, unless the chapter defines them or names
another section.

## How this text was tested

Three readers were written in Rust from this text alone, without sight of the source code: one for
Standard and Gaia files with gaps, one for Max, and one for other Parquet files. They restored 102 of 102
packets byte for byte, each on its first complete run. Many of the packets are small and made for the
test. Four hold full-size Gaia files of 220 to 315 MB (three files, one of them at both levels). Afterwards the text was made clearer in the places where a
reader had had to guess, check values were added, and one rule for absurd values in Chapter 11 was corrected.
The readers were not written again from the final text.

Some limits of this test:

- The authors of the text and of the readers were AI agents of the same kind. Nobody else has written a reader yet.
- All runs were on one arm64 Mac.
- Some rare branches occur in no test packet. Examples are a missing magnitude in Standard, and mode 1 of
  telemetry packets. The authors compared those branches with the software where they could.

If this text and Novasaur disagree about a packet that Novasaur restores, the text is wrong. Please
[open an issue](https://github.com/davidhodge/novasaur/issues).
