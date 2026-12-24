# 6. Standard

This chapter defines the streams that only Standard uses: the along-scan image error
(c28), the times (c6), both positions (c16 and c18), the across-scan image error (c29)
and the color factors (c12 and c13). The other streams of a Standard packet are defined in
Chapter 5. Chapter 1 gives the order of all streams.

A reader of these streams never fits anything. All coefficients are stored. A
reader evaluates the models below with exactly the stated operations, and adds the stored
residuals. One wrong bit in a prediction gives a wrong value, and in most streams also
wrong values in the rows and slots that follow.

## 6.1 Common definitions

### 6.1.1 Streams and what they need

| Stream | Column | Container | Needs |
| --- | --- | --- | --- |
| 6.2 | c28 `ipd_error_al` | one `blob` | valid mask, c32, group, c30, c14 |
| 6.3 | c6 `obs_time_tcb` | no length prefix | c32, field and detector row, c3, c4, c28 |
| 6.4 | c16, c18 | one `blob` per row group | valid mask, c1, c3, c4, c14, c30, c31, c6, c8, c7, c10, c11, c9, c34, c32, c36, c2 |
| 6.5 | c29 `ipd_error_ac` | one `blob` | c28, c6, c8, c9, c32, c36, c34, c35, c2, c30, c31 |
| 6.6 | c12 `colour_factor_al` | one `blob` | c28, valid mask, c32, c2, c6, c9, c34, c36, c31 |
| 6.6 | c13 `colour_factor_ac` | one `blob` | c29, the shifts from c12, and the columns that c12 needs except c28 |

A `blob` must be used up exactly when its last field has been read.

### 6.1.2 Notation

- `i` is a row, `c` a slot from 0 to 9. `A[i][c]` is a value of a detector column. The
  *cell* (i, c) has the number `k = 10 * i + c`. *Cell order* is ascending `k`. *Row
  order* is ascending `i`.
- `valid[i][c]`, with two indices, is the valid mask of Section 5.4, called `m` in Chapter 1. It
  is true where the scan angle c8 is finite. A row is *valid* if any of its ten slots is. Chapter 1
  writes that flag `valid[i]`, with one index.
- c7, c9, c10 and c11 hold one value per valid row. Before use, spread them over
  all rows: an invalid row gets the f32 NaN 0x7FC00000. `zeta[i]` is the spread c9,
  `correction[i]` the spread c7, `factor_al[i]` and `factor_ac[i]` the spread c10 and c11.
- `ra`, `dec` are c3 and c4 (f64, degrees). `mag` is c30 (f32), `cls` is c31 (i32), `color`
  is c14 (f32), `gate` is c32 (i32), `window` is c36 (f32), `rate` is c34 (f32), `t` is c6 (i64), `angle` is c8 (f64).
- `f[i]` (0 or 1) and `row[i]` (0 to 7) come from the stream of fields and rows in Chapter
  5. `group[i] = 8 * f[i] + row[i]`.
- `tid4[i] = (c2[i] >> 12) & 15`. By Section 5.9, c2 is built from `group`, so `tid4`
  equals `group` in ordinary files. They differ if `rest` or `low` of 5.9 changes bits 12 to
  15 of c2. The text always says which of the two is meant.
- `word(v)` is the 32-bit pattern of an f32. `value(w)` is the f32 with the pattern `w`.
  `NAN32 = 0x7FC00000`. `UNFITTED = 0x4D44B59E`, the word of 206264800.0 (Chapter 5).
- `flag(b)` is 1.0 if `b` is true, else 0.0.
- Arithmetic is f64 unless the text says f32. An f32 or integer that enters an f64
  expression is converted to f64 first. A difference of two times is formed in i64 (wrapping) and then converted.
- `clip`, `maximum`, `minimum`, `nan_to_num`, `to_i64`, `to_i32`, `to_i16`, `next_up`,
  `next_down`, `floor_divide`, `median`, `pairwise_sum`, `pairwise_mean` and the
  elementary functions are those of Chapter 3. `GATE_DELAY`, `gate_delay`, `GATE_PHASE`,
  `PIXEL_TIME`, `MAS`, `central_ccd` and `scan_frame` are those of Chapter 5.
  `brightness_class` is defined in Chapter 1. `time_step` and `group_predict` are in Section 3.8.
- `nan_to_num` of an f32 that enters an f64 expression is applied after the
  conversion to f64, unless the text says f32.

An expected f32 word follows from a base-2 logarithm by

```python
def octave_word(z):                       # z: f64
    return word(f32(exp2(clip(z, -100.0, 100.0))))   # one rounding from f64 to f32
```

Residuals of words are added as integers: `word = (expected + residual) mod 2^32`, with
the i32 residual reinterpreted as u32.

### 6.1.3 Check values

Sections 6.3.8, 6.4.11, 6.5.5 and 6.6.6 follow single rows through the streams of a real packet, that of the public file
`EpochAstrometryGoldenSample_71230_001_005.parquet` (118010 bytes), packed as Standard by Novasaur 0.1.0. Another writer may
choose other parameters for the same file. This packet has 74959 bytes and the SHA-256
`1215338c6fff210f1f74af1cbe5cef30487a85e4d4a850cd522c4195478a74fd`. The file has 175 rows in one row group.

Most values belong to row 37, counted from 0. In this row all ten slots are valid, `group` and `tid4` are 1, `cls` is 3,
and `gate` is 12 in slot 0 and 0 in the others. Values with 16 hexadecimal digits are the words of f64 numbers, those with 8 digits the words of f32 numbers.
The other numbers are decimal integers. The tables list the slots in the order in which a reader restores them.

## 6.2 Along-scan image error (c28)

### 6.2.1 Fields

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| absent | `bools` | cells with `valid` false | 1 if the word is `NAN32`, in cell order |
| odd | `array(u64)` | any | Cell numbers `k` of the cells with `valid` true whose word is `NAN32` |
| placeholder | `bools` | n | 1 if the word of slot 0 is `UNFITTED` |
| *then for c = 4, 3, 2, 1, 5, 6, 7, 8, 9, 0, if slot c has a coded row:* | | | |
| code | i16, raw | 10 + T + 48 | Coefficients in steps of 1/4096 |
| residual | `array(i32)` | coded rows of slot c | Differences of words |

The flags `absent` and the numbers `odd` mark *missing* cells. Their word is `NAN32`. A row
with `placeholder` gets the word `UNFITTED` in slot 0, and that cell counts as missing
from there on. All other cells are *coded*. If no row of slot c is coded, neither
`code` nor `residual` is present for that slot.

T depends on K, the number of slots that have been decoded before c and had at least one
coded row:

| K | 0 | 1 | 2 | 3 or more |
| --- | --- | --- | --- | --- |
| T | 0 | 5 | 8 | 11 |
| Number of i16 | 58 | 63 | 66 | 69 |

### 6.2.2 Terms per row

All in f64, once for the whole file:

```python
G          = clip(18.0 if isnan(mag[i]) else nan_to_num(mag[i]), 8.0, 22.0)
x          = clip(G - 18.0, -5.0, 4.0)
b          = pow10(0.4 * (x - 0.5))
prior      = (0.6643856 * x + 0.5 * log2(1.0 + b)) - 0.8
sky        = b / (1.0 + b)
width      = 1.45 / clip(1.45 if isnan(color[i]) else nan_to_num(color[i]), 0.9, 2.2) - 1.0
saturation = minimum(maximum(0.0, 13.0 - G), 5.0)
bright     = G < 13.0
```

### 6.2.3 Known slots

After slot c is decoded, the reader computes its *excess* for every row and appends the pair (c,
excess) to the list of known slots:

```python
v = value(word[i][c])
e = clip(1.0 if isnan(v) else nan_to_num(v), 0.001, 250.0)
excess[i] = clip(log2(e) - prior[i], -3.0, 5.0)      # a coded cell
excess[i] = 0.0                                     # a missing cell
```

For the next slot c, sort the known slots by the distance `|c' - c|`. Slots at
the same distance stay in the order in which they were decoded. Call the
excess arrays in this order `k0, k1, k2, ...`. The gate `g` is `gate[i][c]`. The gate
`g0` is `gate[i][c']` of the nearest known slot c', or `g` if K is 0. Both are the
values of c32 as they are, also in slot 0.

### 6.2.4 Prediction

`C[j] = code[j] / 4096.0`. The first `nt = 10 + T` coefficients belong to these terms, in this order:

| j | Term |
| --- | --- |
| 0 | 1.0 |
| 1 | x |
| 2 | sky |
| 3 | x * sky |
| 4 | width |
| 5 | width * sky |
| 6 | saturation |
| 7 | g * 0.1 |
| 8 | sky * sky |
| 9 | flag(bright) |

If K >= 1, further terms follow without gaps. Those with a condition are left out if it does not hold.

| Condition | Term |
| --- | --- |
| | k0 |
| | sky * k0 |
| K >= 2 | k1 |
| K >= 3 | k2 |
| K >= 2 | clip(k0 - k1, -0.12, 0.12) |
| K >= 2 | clip(k0 - k1, -0.5, 0.5) * sky |
| | clip(k0, -0.4, 0.4) |
| | clip(k0, -1.0, 1.0) * sky |
| K >= 3 | (((0.0 + k0) + k1) + ... + k(K-1)) / K |
| K >= 3 | clip(k0 - k1, -0.3, 0.3) |
| | flag(g != g0) * k0 |

The mean runs over all known slots, nearest first. The last 48 coefficients belong to the
`group` of the row, 16 each for a constant, `sky` and `width`:

```python
z = ((prior + C[nt + group]) + C[nt + 16 + group] * sky) + C[nt + 32 + group] * width
for j in range(nt):
    z = z + term[j] * C[j]
expected = octave_word(z)
```

### 6.2.5 Residuals

Take the coded rows of slot c in row order. Sort them by `G` with `argsort` (stable).
Residual number p belongs to the p-th row of the sorted list. The word of that cell is
`expected + residual[p]` modulo 2^32.

*Writer.* The coefficients come from a robust ridge regression on at most about 40000 rows,
rounded to 1/4096. Any coefficients are valid.

## 6.3 Times (c6)

### 6.3.1 Order of the stream

`SLOT_BITS = 39`. A *time slot* is a period of 2^39 ns. `origin(t) = (t >> 39) << 39`.
`CCD_ORDER = (4, 6, 3, 7, 2, 8, 1, 9, 0)`.

| Part | Field | Type | Count | Meaning |
| --- | --- | --- | --- | --- |
| Frame | count | u32 | 1 | The number of time slots |
| | slots | `array(i64)` | count | Numbers of the time slots, `time >> 39` |
| | coef | `array(i64)` | 6 × count | Six coefficients of slot 0, then of slot 1, ... |
| | offset | i64, raw | 16 | Offset per `group` |
| | slot | `smaller(u16)` | n | Index into `slots` for every row |
| Lead | lead 0 ... lead 4 | 5 × `array(i64)` | rows of the class | Residuals of the AF5 times |
| Calibration | centre | i64, raw | 160 | 16 groups × 10 slots, group by group |
| | gate_centre | i64, raw | 130 | 10 slots × 13 gates, slot by slot. The 26 entries of slots 0 and 5 are 0 |
| Chain | planes | `array(i64)` | 27 M | 6.3.5 |
| | clock | `blob` | 16 L bytes | L pairs of f64: origin, drift |
| | *for each c of CCD_ORDER:* | | | |
| | step -2 ... step 5 | 8 × `array(i64)` | rows of the zone | Residuals, 6.3.5 |
| | lost | 4 arrays | | Times without an image fit, 6.3.6 |

M is the number of segments (6.3.3). All arrays are present, also those without values. The
stream has no length prefix. The next stream of the packet starts right after the last
array of slot 0. All integer sums in 6.3 wrap in i64.

### 6.3.2 Frame

```python
ra_mean, dec_mean = fsum_mean(ra), fsum_mean(dec)      # all n rows of the file
x[i] = (ra[i] - ra_mean) * cos(dec[i] * DEG2RAD)
y[i] = dec[i] - dec_mean
basis[i] = (x, y, 1.0, x * x, x * y, y * y)
```

With `co = coef[slot[i]]`, converted to f64, the time at AF5 without the delay of its gate is

```python
P  = ((((basis[0]*co[0] + basis[1]*co[1]) + basis[2]*co[2]) + basis[3]*co[3]) + basis[4]*co[4]) + basis[5]*co[5]
t5[i] = (slots[slot[i]] << 39) + to_i64(rint(P)) + offset[group[i]] + lead[i]
```

The lead residuals are split by `brightness_class` of c28, which is 0 to 4: `lead b` holds the
values of the rows of class b in row order.

The *gradient* of a row is `(a, b, norm)` with `a = co[0]`, `b = co[1]` in f64 and `norm = maximum(hypot(a, b), 1.0)`.

### 6.3.3 Order and segments

```python
across[i] = ((-b) * x[i] + a * y[i]) / norm
ts[i] = t5[i] >> 39                      # from the restored time, not from slots[slot[i]]
```

Sort the rows by `group`, then `ts`, then `across`. Ties keep the row order. `across`
compares as in `argsort`: -0.0 equals 0.0 and NaN is last. Let `order[p]` be the row at
place p. A *segment* is a run of places with the same `group` and `ts`. Segments are numbered 0 to M - 1 in this order.

### 6.3.4 Inputs per place

All arrays from here to the end of 6.3.6 are indexed by the place p. With `i = order[p]`:

```python
t5[p], gate[p][c], group[p], seg[p]              # the values of row i
x[p]  = across[i] - mean of across over the segment
u     = (t5[p] - origin(t5[p])) * 1.0e-9
dt[p] = u - mean of u over the segment
base[p][c] = t5[p] + centre[group][c] + gate_centre[c][gate[p][c]] + gate_delay(c, gate[p][c])
e = c28[i][c]
seen[p][c] = isfinite(e)
w = 1000.0 if isnan(e) else nan_to_num(e)
variance[p][c] = w * w + 0.08
```

`x[p]` is another quantity than the `x[i]` of 6.3.2.

Both means are the sum of the values in place order, starting from 0.0, divided by the
number of places as f64.

### 6.3.5 Planes, clock and chain

`planes` holds, for each c of CCD_ORDER, three rows of M integers: the constant, the slope
in x and the slope in dt. The value for CCD number q of CCD_ORDER, coefficient j and segment s is

`plane[q][j][s] = planes[(3 * q + j) * M + s] * STEP[j]`, with `STEP = (2048.0, 65536.0, 64.0)`.

The *clock* of a place: take all places with at least one slot that is not `seen`. Their
distinct `ts`, in ascending order, number the L pairs. A place with a slot that is not seen has the pair of its
`ts`. If L is 0, no place needs one.

The chain estimates for each place a shift and a drift of the image from the slots that are
already known. It uses `time_step` (Section 3.8), which updates five sums and extrapolates a line.
`CCD_POSITION = (-5.5, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)`. For every place p:

```python
state = (1.0 / variance[p][5], 0.0, 0.0, 0.0, 0.0)         # sw, sx, sxx, sy, sxy
last = absent
for q, c in enumerate(CCD_ORDER):
    geometry, expected, zone, state = time_step(
        state, last, plane[q], seg[p], x[p], dt[p],
        variance[p][c], seen[p][c], CCD_POSITION[c], 40.0)
    d[p][c] = ...                                          # see below
    last = (var = variance[p][c], d = d[p][c], geom = geometry, z = CCD_POSITION[c])
```

The state is updated for every place, whether the slot was seen or not. `zone` is -2 to 5 for a slot that is
`seen` and 6 for all others.

After the prediction for all places at one slot c, the stream holds the residuals of
that slot. The eight arrays are for the zones -2, -1, 0, 1, 2, 3, 4 and 5. Each holds the residuals of the places
of its zone, in place order: `d[p][c] = expected + residual`.

The places in zone 6 follow, also in place order: with
`b = base[p][c] + expected` and the clock pair of the place, call `unpack_lost` (6.3.6) for all of them at once. It gives a value
`v` for each, and `d[p][c] = expected + (v - b)`.

### 6.3.6 Lost images

`unpack_lost(r, base, t5, gates, clock)` reads the times of any number of images from the
stream. It gets four arrays with one entry per image: the expected time, a time in the
time slot that serves as origin, the gate, and a pair (origin, drift). The gate is that of c32, also
in slot 0. It reads four arrays, which are all present even if there is no image:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| hit | `array(i16)` | images | Not 0 if the time lies on the grid |
| number | `array(i64)` | hits | Grid steps from the expected time |
| rest | `array(i64)` | hits | ns from the grid point |
| other | `array(i64)` | images - hits | ns from the expected time |

```python
o      = origin(t5)                                  # i64
slope  = 1.0 - clock.drift * 1.0e-6
shift  = GATE_PHASE[gate] - clock.origin
near   = to_i64(rint(10.0 * ((f64(base - o) / PIXEL_TIME) * slope + shift)))
if hit:
    point = number + near
    result = o + to_i64(rint(((f64(point) * 0.1 - shift) * PIXEL_TIME) / slope)) + rest
else:
    result = base + other
```

`number`, `rest` and `other` are consumed in the order of the images that use them.

### 6.3.7 Times

For the row `i = order[p]` and every slot c:

```python
v = d[p][c]
if c in (1, 2, 3, 4, 6, 7, 8, 9):
    v += gate_centre[c][gate[i][c]]
v += centre[group[i]][c]
if c == 5:
    v = 0
t[i][c] = t5[i] + v + gate_delay(c, gate[i][c])
```

*Writer.* The coefficients of a time slot are a least-squares fit of `t5 - origin(t5)` on the
basis, the offsets and centers are medians, and the planes are robust fits. `gate_centre` is 0 in
slots 0 and 5, for gate 0, and for gates with fewer than five rows.

### 6.3.8 Check values

Row 37 of the file of 6.1.3. Frame, order and inputs:

| Quantity | Value |
| --- | --- |
| `group`, `slot`, `slots[slot]` | 1, 27, 438574 |
| `x[i]`, `y[i]` of 6.3.2 | 3f6d16017e5025cd, 3f059270d4100000 |
| `rint(P)`, `offset[group]`, `lead` | 412228553042, 41, 6351 |
| `t5` | 241109018548675146 |
| `across` | 3da6e932c27f7697 |
| Place p, segment `s`, M | 5, 2, 95 |
| `x[p]`, `dt[p]` of 6.3.4 | 3da15ee3ec4d2d5f, 3fc34f827aaa5000 |
| `variance[p][5]` | 3fc82bcaebee635e |

The planes are the stored integers of segment 2, before they are multiplied by `STEP`. `geometry`, `expected` and
`zone` are the results of `time_step`:

| c | planes | `variance` | `geometry` | `expected` | `zone` | residual | `d` | c6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 118, 0, -1023 | 3fc7a631f8956b5e | 231787 | 231787 | -1 | -1143 | 230644 | 241109013688794122 |
| 6 | -56, 0, -318 | 3fc67fd39dd2eabe | -117758 | -118228 | -1 | 690 | -117538 | 241109023408327994 |
| 3 | 166, 0, -986 | 3fc71c31e9840abe | 330448 | 329850 | -2 | 239 | 330089 | 241109008829076846 |
| 7 | -27, 0, -817 | 3fc66c736afc685e | -63184 | -63206 | -2 | 248 | -62958 | 241109028268127640 |
| 2 | 192, 0, -996 | 3fc841d8da4adabe | 383599 | 382951 | -2 | 793 | 383744 | 241109003969099260 |
| 8 | -169, 0, 97 | 3fc777b9141aa85e | -345175 | -345083 | -2 | -29 | -345112 | 241109033127682557 |
| 1 | 208, 0, -1104 | 3fca7dfbce38035e | 415325 | 414938 | -2 | -271 | 414667 | 241108999113488671 |
| 9 | -248, 0, 292 | 3fc6e4bcb64e4c3e | -505085 | -504889 | -2 | 518 | -504371 | 241109037984384995 |
| 0 | 353, 0, -1828 | 3fdf9568d737a91f | 705294 | 704569 | -1 | -1306 | 703263 | 241108989198916040 |

The state after the step for slot 0 is `sw, sx, sxx, sy, sxy` =
40486620bf596cdf, 4010bebd6c8a06d4, 4073f6ecfe5a9ff9, c0acff1f1d277e6d, 40e438eded7eb10b.

For slot 4, `centre[1][4]` is -4860111668, and `gate_centre` and the gate delay are 0. So c6 is `t5 - 4860111668 + 230644`. In slot 5, c6 is `t5`.

All images of row 37 have a fit. Slot 6 of row 151 has none. `unpack_lost` restores its time:

| Quantity | Value |
| --- | --- |
| `base`, `t5` | 280923777204554022, 280923771561062426 |
| `gate`, clock origin, clock drift | 12, bf9adc7512eb730d, bf22eb8c3f3b7a06 |
| `slope`, `shift` | 3ff000000009eb6a, bfd5c9c4aed148cf |
| `near` | 2091727 |
| `number`, `rest` | -3, 0 |
| Result | 280923777204298493 |

## 6.4 Positions (c16 and c18)

Each row group has its own `blob`, and nothing in it depends on other row groups. In this
section, `n` and all row numbers refer to the row group.

The two offsets of a cell are the coordinates of one point in the tangent plane, rotated by
the scan angle. Before that rotation, the coordinates of the original program were
multiples of a power of two. The stream holds these integers. The *primary* integer is that of the axis which lies
closer to the scan direction, the *secondary* one that of the other axis.

### 6.4.1 Fields

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| flags | u8 | 1 | 6 or 7. Bit 0 is set if a mode is 128 or more |
| mode_x, mode_y | u8 | 2 | Exponents of the lattice, 6.4.4 |
| coarse | `array(f32)` | 3 S | Source model: coefficient 0 of all sources, then 1, then 2 |
| fine | `array(u16)` | 3 S | Its lower digits in the same order, `unzigzag16` |
| divisor tags | `array(u16)` | V | 6.4.5 |
| compact | u8 | 1 | 0: the next array is plain. Else it is compact |
| step tags | `array(u16)` | V or fewer | 6.4.5 |
| *for c = 5, 4, 3, 2, 1, 6, 7, 8, 9:* | | | 6.4.6 |
| distortion | 4 arrays | | Only if slot c has a chained row |
| primary | `array(u64)` | rows with slot c valid | `unzigzag64` |
| secondary | 6 × `array(u64)` | | 6.4.7, `unzigzag64` |
| sky mapper | 4 × `array(u64)` | | 6.4.8, `unzigzag64` |
| last_al, last_ac | 2 × `array(u64)` | V each | 6.4.9, `unzigzag64` |
| odd_al, odd_ac | 2 × `oddnans` | | Words of absent cells |

S is the number of runs of equal `source_id` in the row group. V is the number of valid
cells. Reject a packet in which `flags` with bit 0 cleared is not 6.

### 6.4.2 Source model

The functions of 6.4.2 and 6.4.3 are defined for any list of n rows. Chapter 10 calls them for a
whole file. The parallax factors are f32 in Standard and f64 there. Every product
converts them to f64 first, except where the text says otherwise.

`star[i]` is the number of the run of equal `source_id` that row i belongs to, counted from
0. A source that returns after another one starts a new run.

`F[s][j] = f64(coarse[j * S + s]) + f64(unzigzag16(fine[j * S + s])) * 2^-26` for j = 0, 1, 2:
the proper motion east and north, and the parallax.

`YEAR_NS = 365.25 * 86400e9 = 3.15576e16`. `source_terms`, for row i:

```python
years = ((f64(t[i][5]) + f64(correction[i])) / YEAR_NS) - 7.5
sn, cs = sincos(angle[i][5] * DEG2RAD)
al = ((-sn) * years, cs * years, factor_al[i])
ac = (cs * years, sn * years, factor_ac[i])
if any of the six is not finite:
    al = ac = (0.0, 0.0, 0.0)
```

`forecast` gives the offsets of every slot from the model:

```python
m = F[star[i]]
a = (al[0] * m[0] + al[1] * m[1]) + al[2] * m[2]
b = (ac[0] * m[0] + ac[1] * m[1]) + ac[2] * m[2]
turn = (angle[i][c] - angle[i][5]) * DEG2RAD
if not isfinite(turn): turn = 0.0
fal[i][c] = a - turn * b
fac[i][c] = b + turn * a
```

Standard then scales the across-scan part: `fac[i][c] = fac[i][c] * (1.0 + nan_to_num(distance_scale(i)))`, where

```python
AU_S  = 499.0047838361564
AU_NS = AU_S * 1e9                       # 499004783836.1564
distance_scale(i) = m[2] * (f64(correction[i]) / (AU_NS * MAS))
```

From here on `fal` and `fac` mean these forecasts, `fac` with its scale.

### 6.4.3 Motion during a transit

`YEAR_S = 365.25 * 86400.0 = 31557600.0`. `OMEGA = (2.0 * pi) / YEAR_S`. `DEG = pi / 180.0`,
which is the f64 0.017453292519943295.

**Velocity.** First, for every row:

```python
k = central_ccd(valid[i])                   # slot 4 if no slot is valid
sec[i] = f64(t[i][k]) * 1e-9
sight, along, across = scan_frame(angle[i][k], ra[i], dec[i])
q = f64(correction[i]) / AU_NS
pos[i][j] = (sight[j] * q + along[j] * factor_al[i]) + across[j] * factor_ac[i]     # j = 0, 1, 2
vel[i][j] = OMEGA * cross((0.0, -0.397778, 0.917482), pos[i])[j]
```

Take the rows whose `pos` has three finite components. If there are at least two, sort
them by `sec` (stable, starting from row order). A new *cluster* starts at each
row of the sorted list whose `sec` exceeds that of the row before by more than 500.0. For each cluster g, over its
rows in the order of this list:

```python
centre[g][j] = segment_sum(pos[.][j]) / count
epoch[g]     = segment_sum(sec) / count
```

If there are at least two clusters, then for each cluster g:

```python
before = epoch[g] - epoch[g-1]  if g > 0 else infinity
after  = epoch[g+1] - epoch[g]  if g is not the last else infinity
h = g - 1 if before < after else g + 1
gap = epoch[h] - epoch[g]
bend[j] = (-(OMEGA * OMEGA)) * centre[g][j]
v[j]    = (centre[h][j] - centre[g][j]) / gap - (bend[j] * gap) * 0.5
for each row i of the cluster:
    new[j] = v[j] + bend[j] * (sec[i] - epoch[g])
    e[j]   = new[j] - vel[i][j]
    size   = sqrt((e[0]*e[0] + e[1]*e[1]) + e[2]*e[2])
    if abs(gap) < 250000.0 and size < 0.2 * OMEGA:
        vel[i] = new
```

The three components of the velocity, in AU per second, are

`v_along = nan_to_num(vel · along)`, `v_across = nan_to_num(vel · across)`, `v_radial = nan_to_num(vel · sight)`,

each a scalar product `(p0 + p1) + p2`.

**Terms.** `transit_motion` gives for every row:

```python
Z    = nan_to_num(zeta[i])                       # in f32, then to f64
q    = f64(correction[i]) / AU_NS
r    = sqrt((q * q + factor_al * factor_al) + factor_ac * factor_ac)
near = (r + q) * (r + q)
lens = f64((f32(1.974e-8) * factor_al[i]) * factor_ac[i])    # both products in f32
deflection = lens / maximum(0.02, r * near)
growth = 1.0 + v_radial * AU_S
moved  = v_across
tilt   = (-(((Z * DEG) * v_along) * AU_S) + deflection) - ((0.5 * v_along) * v_across) * (AU_S * AU_S)
drift  = (f64(nan_to_num(rate[i])) * (0.1768 / 3600.0)) * DEG      # nan_to_num in f32
speed  = v_along * AU_S
curve  = ((0.5 * Z) * DEG) / MAS
```

`f32(1.974e-8)` has the word 0x32A990B8. If the factors are f64 (Chapter 10), `lens = (1.974e-8 * factor_al) * factor_ac` in f64.

### 6.4.4 Scan axes and lattice

`scan_axes`, for every cell: `sn, cs = sincos(angle / RAD2DEG)` and `use = abs(cs) >= abs(sn)`. This is a
division by RAD2DEG. The product with DEG2RAD of 6.4.2 gives other bits. In cells
without a scan angle, `sn` and `cs` are NaN and `use` is false. In 6.4.4 to 6.4.8, `sn`, `cs` and `use` are those of the cell in question.

The cell has two integers X and Y, for the axes east and north. If `use` is true,
the primary integer is Y and the secondary one is X. Otherwise the primary one is X and the secondary one is Y.

**Scales.** The scales `qx[i]` and `qy[i]` are powers of two per row. A mode below 128 is the exponent for all rows: `qx[i] =
2^mode_x`. With a mode of 128 or more, the exponent depends on the star:

```python
def E(v):
    return to_i32(rint(-log2(maximum(abs(next_up(v) - v), 2^-80))))
sd, cd = sincos(dec[i] * DEG2RAD)
sa, ca = sincos(ra[i] * DEG2RAD)
ex = min(max(E(minimum(abs(cd * ca), abs(cd * sa))), 54), 66)
ey = min(max(max(E(sd), E(cd)), 54), 66)
qx[i] = 2^min(max(ex + (mode_x - 128), 51), 66)
qy[i] = 2^min(max(ey + (mode_y - 128), 51), 66)
```

`mode_x` and `mode_y` are independent. `next_up` goes toward plus infinity, also for negative values.

**Conversions.** Two functions relate the primary integer P of a cell and its along-scan
offset, for a given across-scan offset `w` in mas:

```python
def primary_of(al, w):
    if use: p = (cs * al + sn * w) * (qy / MAS)
    else:   p = (cs * w - sn * al) * (qx / MAS)
    return to_i64(rint(p if isfinite(p) else 0.0))

def along_of(P, w):
    v = w / MAS
    if use: return ((f64(P) / qy - sn * v) / cs) * MAS
    else:   return ((cs * v - f64(P) / qx) / sn) * MAS
```

`turn_back` converts both integers of a cell to offsets, to second order:

```python
def turn_back(X, Y):
    a, b = f64(X) / qx, f64(Y) / qy
    h = 1.0 + 0.5 * (a * a + b * b)
    a, b = a * h, b * h
    return (cs * b - sn * a) * MAS, (cs * a + sn * b) * MAS       # along, across
```

**Anchors.** `anchors` gives two slots per row. `first` is the lowest valid slot of 1 to 9, or 1 if there is none.
`last` is the highest valid slot of 1 to 9, or 9 if there is none. The *anchor* is 5 if slot 5
is valid, else `first`. The second anchor is `last` if `last - anchor >= anchor - first`, else
`first`. Standard uses only the anchor.

### 6.4.5 Tags of the rotation

Each valid cell has a tag. Its `divisor` part is a small signed integer and its `step` part is 0, 1 or 2. The tags are
stored in *time order*: rows sorted by `t[i][0]` (stable), and in each row the valid
slots from 0 to 9.

**Divisor.** Apply `unzigzag16` to the V stored values, keep the low 8 bits as an i8, and
widen them to i16. Call the result `raw`. Divide it into blocks of 64. The last one may be
shorter. The additions to `total` and `B[h]` wrap in i16. The sum in `mean` is exact.

```python
total = 0
for each block B (a slice of raw):
    total += B[0]
    B[0] = total
    for h in range(1, len(B)):
        lo = max(0, h - 6)
        mean = f64(sum(B[lo:h])) / f64(h - lo)        # restored values
        B[h] += to_i16(rint(mean))
```

The low 8 bits of each value, as an i8, are the divisor. A writer uses values from -12 to 5. A reader keeps `j = (divisor + 12) & 31`.

**Step.** If `compact` is 0, the array has V values: the steps. Otherwise determine for each valid cell, in time
order, which step is possible:

```python
r = angle / RAD2DEG
if   next_up(r)   * RAD2DEG == angle: possible = 1
elif next_down(r) * RAD2DEG == angle: possible = 2
else:                                 possible = 0
```

The array then has one value, 0 or 1, for each cell with `possible` not 0. The step is `possible * value` in
these cells and 0 in all others.

### 6.4.6 Primary integers

The slots are decoded in the order 5, 4, 3, 2, 1, 6, 7, 8, 9. The state per row is the along-scan offset
`known` (f64, 0.0 at the start) of the last slot that was valid, and the number `previous` of that slot (-1 at the
start). After slot 5, save `known`. Before slot 6, restore
the saved `known`, and set `previous` to 5 in rows with slot 5 valid and to -1 in all others.

`SCAN_RATE = 59955.65e-9` (mas per ns). The f64 is 5.995565e-05.
`ungated[i][c] = t[i][c] - gate_delay(c, min(max(gate[i][c], 0), 12))`.

For slot c, let `I` be the rows with slot c valid, in row order. The reference slot is `ref = c + 1`
for c < 5 and `ref = c - 1` for c > 5. A row of I is *chained* if c is not 5 and `previous == ref`. Then

```python
al = fal[i][c]                                                    # not chained
al = (known[i] + SCAN_RATE * f64(ungated[i][c] - ungated[i][ref])) + shift[i]    # chained
expected = primary_of(al, fac[i][c])
```

**Distortion.** If at least one row is chained, four arrays precede the residuals of slot c. They give
`shift` for the chained rows. In these, let

- `g0` be the rank of `(t[i][5] >> 41) * 16 + tid4[i]` among its distinct values in the chained rows,
- `g1` the rank of `f64((tid4[i] & 7) * 4096) + floor_divide(f64(window[i][c]), 12.0)`,
- `g2` the rank of `t[i][5] // 1800000000`,

each as `rank`: 0 for the smallest value. NaN values, if any, share the highest rank. G0, G1 and G2 are the numbers of distinct values.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| middle | `array(u64)` | 1 | `unzigzag64` |
| Q0 | `array(i32)` | 5 G0 | Coefficient 0 of all groups, then coefficient 1, ... |
| Q1 | `array(i32)` | G1 | |
| Q2 | `array(i32)` | G2 | |

All are in steps of 1/64. The shift is the sum of a start value and three terms:

```python
u   = f64(window[i][c]) * 0.001 - 1.0
col = 1.45 if isnan(color[i]) else nan_to_num(color[i])
gm  = 18.0 if isnan(mag[i]) else nan_to_num(mag[i])
e   = (1.0, u, u * u, (col - 1.45) * 4.0, (gm - 18.0) * 0.2)
q0  = (Q0[j * G0 + g0] / 64.0  for j = 0 ... 4)

shift = middle / 64.0
shift = shift + ((((e[0]*q0[0] + e[1]*q0[1]) + e[2]*q0[2]) + e[3]*q0[3]) + e[4]*q0[4])
shift = shift + Q1[g1] / 64.0
shift = shift + Q2[g2] / 64.0
```

This is `group_predict` (Section 3.8) with one row block and two constant blocks.

**Residuals.** The residuals of the rows of I are sorted by this key, with `argsort` (stable):

```python
q = qy[i] if use else qx[i]
key = ((log2(q) * 8.0 + (0.0 if chained else 128.0)) + (64.0 if cls[i] < 2 else 0.0)) + minimum(7.0, abs(gm - 16.0))
```

Here `gm` is defined for every row of I as under *Distortion*: 18.0 for a NaN magnitude, else `nan_to_num(mag[i])`. It is
not clipped.

`P = expected + unzigzag64(residual)`, wrapping in i64. Then `known[i] = along_of(P, fac[i][c])` and `previous[i] = c` for all rows of I.

### 6.4.7 Secondary integers of slots 1 to 9

Six arrays hold the residuals `R` of the valid cells of slots 1 to 9:

| Array | Rows | Slots | `use` |
| --- | --- | --- | --- |
| 1, 2 | `cls < 2` | all | true, false |
| 3, 4 | `cls >= 2` | the anchor | true, false |
| 5, 6 | `cls >= 2` | all but the anchor | true, false |

Each is in cell order. Then each row is restored on its own, slot by slot in the order 5, 1, 9, 3, 7,
2, 8, 4, 6. Slots that are not valid are skipped. `m = F[star[i]]`, `P` is the primary integer of the slot, and `anchor` that of the row:

```python
cnt = st = stt = sr = srt = 0.0
for c in (5, 1, 9, 3, 7, 2, 8, 4, 6), if valid:
    if use: own, dep, q_own, q_dep = sn, cs, qy, qx        # those of slot c
    else:   own, dep, q_own, q_dep = cs, sn, qx, qy
    p = f64(P) / q_own
    if use: al = ((p - (sn * fac[i][c]) / MAS) / cs) * MAS
    else:   al = (((cs * fac[i][c]) / MAS - p) / sn) * MAS
    ds  = f64(t[i][c] - t[i][anchor])
    pm  = (ds * 1.0e-9) * (growth * ((m[0] * cs + m[1] * sn) / YEAR_S) + m[2] * moved)
    ab  = tilt - ((drift * f64(t[i][c] - t[i][4])) * 1.0e-9) * speed
    da  = al - fal[i][c]
    baseline = nan_to_num((pm + (ab + curve * da) * da) + fac[i][c])
    tau = ds * 5.0e-11

    ic    = 1.0 / (cnt if cnt > 1.0 else 1.0)
    mean  = sr * ic
    den   = stt - (st * st) * ic
    if den <= 0.0: den = 0.0
    slope = (srt - st * mean) / (den + 3.0)
    ac    = (baseline + mean) + (tau - st * ic) * slope
    e     = rint(((ac / MAS - own * p) * q_dep) / dep)
    expected = to_i64(e) if isfinite(e) else 0
    Q = expected + R                                        # the secondary integer, wrapping

    rest = (own * p + dep * (f64(Q) / q_dep)) * MAS - baseline
    cnt += 1.0
    st  += tau
    stt += tau * tau
    sr  += rest
    srt += tau * rest
```

The expression for `al` divides `sn * fac` by MAS. `along_of` multiplies `sn` by `fac / MAS` instead. The two can differ in the last bit.

### 6.4.8 Sky mapper (slot 0)

Four arrays hold the residuals of the rows with slot 0 valid, in row order: those of the
primary integer (`use[i][0]` true, then false), then those of the secondary integer (true, then false).

A row is *linked* if slot 0 is valid and any slot of 1 to 9 is. For a linked row, let `ref` be its lowest valid slot of 1 to 9, and

```python
al_ref, _   = turn_back of slot ref
_, ac_ref   = turn_back of slot anchor[i]
dt = f64(ungated[i][0] - ungated[i][ref])
u  = f64(window[i][0])
```

A key per row describes the detector and the period of the transit:

```python
F0 = 1 if t[i][1] - t[i][0] < 8000000000 else 0
if every row of the row group is valid:
    zs = f64(nan_to_num(zeta[i]) / f32(0.099))              # both steps in f32
else:
    zs = nan_to_num(f64(zeta[i])) / 0.099                   # in f64, for all rows
det    = 8 * F0 + to_i64(rint((4.0 + (F0 - 0.5) * 1.23) - zs))
period = t[i][0] // 2048000000000
```

`f32(0.099)` has the word 0x3DCAC083. Sort the linked rows by `ref`, then `det`, then `period`, then `window[i][0]` (-0.0 equals 0.0, NaN last), then
row number. Two linked rows are in the same *bin* if they have the same

`(ref << 44) | ((det & 0x3F) << 38) | (period & 0x3FFFFFFFFFFF)`.

Let `links` be the number of linked rows, and let the arrays below be indexed by their place in the sorted list. The places are decoded in
seven passes: first 0, 64, 128, ..., then for H = 32, 16, 8, 4, 2, 1 the
places H, 3H, 5H, ... below `links`. In the first pass `e_al = e_ac = 0.0`. In the other passes, for place j:

```python
lo, hi = j - H, min(j + H, links - 1)
left  = bin[j] == bin[lo]
right = done[hi] and bin[j] == bin[hi]           # done: decoded in an earlier pass
part  = clip((u[j] - u[lo]) / max(u[hi] - u[lo], 1.0e-6), 0.0, 1.0)
e = d[lo] + part * (d[hi] - d[lo])  if left and right
    d[lo]                           if only left
    d[hi]                           if only right
    0.0                             if neither
```

This gives `e_al` from the array `d_al` and `e_ac` from `d_ac`. If `u[hi] - u[lo]` is NaN, the divisor is 1.0e-6. The
places are sorted by `u`, so `clip` acts only on values that are not finite. A NaN stays NaN. `hi`
can be j itself, which is not done yet. Then

```python
w_al = (al_ref + SCAN_RATE * dt) + e_al
w_ac = ac_ref + e_ac
```

In rows with slot 0 valid that are not linked, `w_al = fal[i][0]` and `w_ac = fac[i][0]`. In both cases:

```python
P = primary_of(w_al, w_ac) + residual of the primary integer
if use: v = rint((((w_ac / MAS) - (sn * f64(P)) / qy) * qx) / cs)
else:   v = rint((((w_ac / MAS) - (cs * f64(P)) / qx) * qy) / sn)
Q = (integer of v, or 0 if v is not finite) + residual of the secondary integer
```

In 6.4.8, the conversion of a rounded f64 to i64 saturates, both here and in `primary_of`: values of 2^63 and more give
2^63 - 1, values below -2^63 give -2^63. This differs from `to_i64`. It matters only for damaged packets and
absurd exponents.

A linked row is then done:

```python
al, ac = turn_back of slot 0 with P and Q
d_al[j] = (al - al_ref) - SCAN_RATE * dt
d_ac[j] = ac - ac_ref
```

### 6.4.9 Rotation

For every valid cell, with its integers X and Y, its `j` and its step:

```python
r = angle / RAD2DEG
if step == 1: r = next_up(r)
if step >= 2: r = next_down(r)
sn, cs = sincos(r)                                # differs from scan_axes if step is not 0
a, b = f64(X) / qx, f64(Y) / qy
dv = (1.0 - 0.5 * (a * a + b * b)) + (j - 12) * 2^-53
a, b = a / dv, b / dv
al = (cs * b - sn * a) * MAS
ac = (cs * a + sn * b) * MAS
```

Finally the values of `last_al` and `last_ac`, in cell order, are added to the 64-bit patterns of the
offsets as integers: `bits(al) + unzigzag64(last_al)`, wrapping. The results are c16 and c18.

Cells that are not valid hold the NaN 0x7FF8000000000000. The two `oddnans` lists then replace the words of
some of them. Their positions are cell numbers inside the row group.

*Writer.* The source model is a robust fit of the across-scan offsets at AF5. The exponents are the smallest that put nearly all coordinates on
the lattice. The tags and the last corrections follow from a search for the rounding that reproduces the file.

### 6.4.10 Forecast without AF5

Standard does not use this function. Chapter 10 does. `full_forecast` is `forecast`, with new values in the rows in which slot 5 is not
valid but another slot of 1 to 9 is. In these, let k be the lowest valid slot of 1 to 9, and m the source model of the row:

```python
years = ((f64(t[i][k]) + f64(correction[i])) / YEAR_NS) - 7.5
sn, cs = sincos(angle[i][k] * DEG2RAD)
b = ((cs * m[0] + sn * m[1]) * years) + m[2] * factor_ac[i]
a = ((cs * m[1] - sn * m[0]) * years) + m[2] * factor_al[i]
turn = nan_to_num((angle[i][c] - angle[i][k]) * DEG2RAD)        # for each slot c
fac[i][c] = b + turn * a
fal[i][c] = a - turn * b
```

Then all `fac` are multiplied by `1.0 + nan_to_num(distance_scale(i))` as in 6.4.2.

### 6.4.11 Check values

These are the secondary integers (6.4.7) of row 37 of the file of 6.1.3. For this row, `qx` is 2^55, `qy` is 2^56,
`use` is false in all slots, and the anchor is 5. So P is the integer X and Q the integer Y. The source model and the terms of the motion are

| Quantity | Value |
| --- | --- |
| `m[0]`, `m[1]`, `m[2]` | 3ff4992d80000000, c01ec7466c000000, 3fb65d1600000000 |
| `growth`, `moved`, `tilt` | 3fefff78036d463b, 3e61bb3b010c7719, 3e9693a673815a7b |
| `drift`, `speed`, `curve` | be99797965ae6366, bf1354c4f60061c9, 3da86a22bee83642 |

The inputs per slot are

| c | `t[c] - t[5]` | `sn` | `cs` | `fal` | `fac` | P |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | 3fe6c6363853de9b | 3fe67ac7b6ed7426 | bfed698a7b54814a | bfe27f98ed72b3bb | -67359846 |
| 1 | -19435186475 | 3fe6c620b7d5d313 | 3fe67add7f7d4f9d | bfed699c2ceec2eb | bfe27f7ccb6fb0dc | 82689144 |
| 9 | 19435709849 | 3fe6c64bbef13ec9 | 3fe67ab1e7ffffc9 | bfed6978c49f547f | bfe27fb51793b299 | 85495873 |
| 3 | -9719598300 | 3fe6c62b771562ec | 3fe67ad29c3d65a8 | bfed699354f5fe30 | bfe27f8adb1f8c14 | 26277741 |
| 7 | 9719452494 | 3fe6c640fb0b7e50 | 3fe67abcd014fe77 | bfed6981a0786079 | bfe27fa701ba2193 | 649486 |
| 2 | -14579575886 | 3fe6c62616cb88a7 | 3fe67ad80e8af3db | bfed6997c17edcd6 | bfe27f83d2683fb4 | -1166801 |
| 8 | 14579007411 | 3fe6c6465d1a94e1 | 3fe67ab75bef3846 | bfed697d32752cb8 | bfe27fae0ccaf92f | 48766236 |
| 4 | -4859881024 | 3fe6c630d787937c | 3fe67acd29c45eec | bfed698ee84adbb0 | bfe27f91e40d5397 | 38434581 |
| 6 | 4859652848 | 3fe6c63b9970959d | 3fe67ac243c27402 | bfed69860e1ae67e | bfe27f9ff74301bd | 35028762 |

The steps of 6.4.7 give

| c | `al` | `baseline` | `mean` | `slope` | `ac` | `expected` | R | Q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | bf9d6ec9c63446f9 | bfe27f984cb0f9e1 | 0 | 0 | bfe27f984cb0f9e1 | -150779180 | 12 | -150779168 |
| 1 | bff3c5bbcd41bc3a | bfe27f773b4c0d68 | 3e5943489a000000 | 0 | bfe27f772eaa691b | -446995574 | -3 | -446995577 |
| 9 | bff4221ab747a0c3 | bfe27fbb1e36d649 | 3e55f90757000000 | 3e0d77267de8e5f7 | bfe27fbb128e8511 | -452534417 | -14 | -452534431 |
| 3 | bfe905ffef39d4b4 | bfe27f87dd7b78ba | 3e4841187c000000 | be34de98a211ca69 | bfe27f87d626a47e | -335630324 | -11 | -335630335 |
| 7 | bfe26d1d009cb967 | bfe27fa9a8a865fe | 3e3aaa7494000000 | be2bb4e80388578f | bfe27fa9a660620d | -285040022 | 2 | -285040020 |
| 2 | bfe1f5755caa428f | bfe27f7f3a696af0 | 3e3bf3483ccccccd | be2904419fdf5d15 | bfe27f7f35c73872 | -281449593 | -14 | -281449607 |
| 8 | bfeecfdc215846ad | bfe27fb26bf7d738 | 3e236c8402aaaaaa | bdb996c9e5242a1b | bfe27fb26ac3c75a | -380027384 | 5 | -380027379 |
| 4 | bfec2719327ef470 | bfe27f906a814f5f | 3e2f1d8990000000 | 3e123673afe9acf1 | bfe27f9068b2de4f | -359630213 | -4 | -359630217 |
| 6 | bfeb46a188eb01cc | bfe27fa15da33ea9 | 3e25706378000000 | 3e1726a027a14790 | bfe27fa15c1997b7 | -352907567 | -6 | -352907573 |

After slot 6, `st, stt, sr, srt` = bef5f8d639344000, 400c55ccc7f16bb2, 3e48985870000000, 3e39fd0c8d98fe10.
In slots 5, 1, 7 and 2, `along_of(P, fac)` differs from `al` in the last bits.

The rotation (6.4.9) turns these integers into c16 and c18. The columns `last_al` and `last_ac` are
the values after `unzigzag64`.

| c | `j` | `step` | `last_al` | `last_ac` | c16 | c18 |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 11 | 0 | 0 | 0 | bf9d6eb46191aeb9 | bfe27f98400f5596 |
| 1 | 11 | 0 | 0 | 0 | bff3c5b909c4e20b | bfe27f7731f4aa5d |
| 9 | 11 | 0 | 0 | 0 | bff4221db2769bdc | bfe27fbb21ff0b44 |
| 3 | 12 | 0 | 0 | 0 | bfe905fd00465dbd | bfe27f87e25710cd |
| 7 | 12 | 0 | 0 | 0 | bfe26d1f9aaaa8b5 | bfe27fa9a4859322 |
| 2 | 12 | 0 | 0 | 0 | bfe1f570dde9ab0b | bfe27f7f4498c695 |
| 8 | 9 | 0 | 0 | 0 | bfeecfe06bc4d7d2 | bfe27fb265a39c8d |
| 4 | 11 | 2 | 0 | 0 | bfec2717c0afe1c8 | bfe27f906d6609d2 |
| 6 | 11 | 0 | 0 | 1 | bfeb46a2ef2a8d1c | bfe27fa162355a4b |

## 6.5 Across-scan image error (c29)

### 6.5.1 Special words

`expected_kind(c28, c31)` gives a word per cell. 0 stands for an ordinary value, which the model
predicts:

```python
kind[i][0] = UNFITTED if word(c28[i][0]) == UNFITTED else 0
kind[i][c] = 0 if cls[i] < 2 and isfinite(c28[i][c]) else NAN32          # c = 1 ... 9
```

### 6.5.2 Fields

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| version | u8 | 1 | 2. Reject other values |
| odd | `array(u64)` | any | Cell numbers whose kind becomes 0 |
| code SM | i16, raw | 46 | Coefficients for slot 0, in steps of 1/2048 |
| residual SM | `array(i32)` | cells of slot 0 with kind 0 | |
| code AF | i16, raw | 36 | Coefficients for slots 1 to 9 |
| residual AF | `array(i32)` | cells of slots 1 to 9 with kind 0 | |

Cells with a kind other than 0 have that word. The coefficients are present even if there are no cells for them.

The cells of each of the two parts are listed in cell order. Then they are sorted by `f64(mag[i])` with `argsort` (stable, NaN last).
Residual number p belongs to cell number p of the sorted list: `word = expected + residual`.

### 6.5.3 Terms

For each cell (i, c), with `cl = min(max(cls[i], 0), 3)`:

```python
octave(v) = log2(f64(v) if isfinite(v) and v > 0 and v < 1e8 else 1.0)
al     = octave(c28[i][c])
size   = clip(al, -6.0, 10.0)
bri    = flag(cls[i] < 2)
dim    = flag(cls[i] >= 2)
ms     = (clip(18.0 if isnan(mag[i]) else nan_to_num(mag[i]), 4.0, 23.0) - 16.0) / 4.0
expo   = 4.42 - 2e-9 * f64(GATE_DELAY[min(max(gate[i][c], 0), 12)])      # also in slot 0
rt     = clip(nan_to_num(rate[i]), -1.2, 1.2)
spread = 1.0 + ((rt * expo) * (rt * expo)) / (12.0 * (0.6 * 0.6))
blur   = 0.5 * log2(spread)
frac   = (0.5 if isnan(c35[i][c]) else nan_to_num(c35[i][c])) - 0.5
place  = clip((nan_to_num(window[i][c]) - 1000.0) / 1000.0, -1.0, 1.0)
frac4  = 4.0 * (frac * frac)
c_j    = flag(cl == j)
```

The terms, in the order of the coefficients:

| Slot 0 (46) | Slots 1 to 9 (36) |
| --- | --- |
| 1.0 | 1.0 |
| ms | ms |
| ms * ms | ms * ms |
| size * 0.25 | size * 0.25 |
| c_0, c_1, c_2 | c_0 |
| c_0 * ms, c_1 * ms, c_2 * ms | log2(expo) / 4.0 |
| (bri * size) * 0.25 | flag(c == 1), flag(c == 2), ..., flag(c == 8) |
| blur, blur * blur, rt, frac, frac4, place | blur, blur * blur, rt, frac, frac4, place |
| K1, S1, K2, PH | blur * c_0 |
| K1 * blur, K1 * ms, S1 * c_2, K1 * c_2, K2 * blur | blur * place |
| blur * bri, (blur * blur) * bri, blur * ms | |
| rt * bri, frac * bri, frac4 * bri | |
| flag(tid4 == g) for g = 1 ... 7, 9 ... 15 | flag(tid4 == g) for g = 1 ... 7, 9 ... 15 |

K1, S1, K2 and PH depend on the phase of 6.5.4. The expected word is

```python
z = al
for j in range(number of terms):
    z = z + term[j] * (code[j] / 2048.0)
expected = octave_word(z)
```

### 6.5.4 Phase in the sky mapper window

This runs over all rows whose kind in slot 0 is 0, in row order. First, for each:

```python
k  = the first slot of 5, 4, 6, 3, 7, 2, 8, 1, 9, 0 with a finite angle[i][k], or 5
dt = f64(t[i][0] - t[i][k]) * 1e-9
off = (zeta[i] * (3600.0 / 0.1768) + rt * dt) - window[i][0]
```

`PH = flag(isfinite(off))`. `phase = 0.0` unless it is set below. For each value g of `tid4`, take the
rows with `PH` 1, in row order. If there are any:

```python
centre = median(off)
y  = off - centre
ok = the rows with abs(y) < 3.0
if ok is not empty:
    mx    = pairwise_mean(place[ok])                       # place of slot 0
    dx    = place[ok] - mx
    slope = pairwise_sum(dx * y[ok]) / (1.0 + pairwise_sum(dx * dx))
    rest  = y - slope * place                              # all rows of g
    level = pairwise_mean(rest[ok])
    phase = rest - level
```

Then, for every cell of slot 0:

```python
S1 = (sin((pi * 0.5) * phase) * PH) * dim
K1 = (cos((pi * 0.5) * phase) * PH) * dim
K2 = (cos(pi * phase) * PH) * dim
```

*Writer.* Both sets of coefficients are ridge fits of `octave(c29) - al` on at most 50000 cells.

### 6.5.5 Check values

The first cell is slot 0 of row 37 of the file of 6.1.3. That file has no star with `cls` below 2, so its slots 1 to 9
have no residuals. The second cell is slot 2 of row 1500 of the public file `EpochAstrometryGoldenSample_2110_001_008.parquet` (1276503 bytes),
packed in the same way.

| Quantity | Row 37, slot 0 | Row 1500, slot 2 |
| --- | --- | --- |
| c28, `mag` | 3f249df4, 417e64c5 | 3d869171, 4138b342 |
| `cls`, `gate`, `tid4` | 3, 12, 1 | 0, 11, 3 |
| `rate`, c35, `window` | bee2bedc, 3edfd800, 44c24000 | 3f582b26, 3f1c3e00, 44a78000 |
| `al`, `ms` | bfe4628da9e57376, bf99b3b000000000 | c00f6c2617a6d043, bff1d32f80000000 |
| `blur`, `rt` | 3fcd0b192898a14c, bfdc57db80000000 | 3fd7b329acb26442, 3feb0564c0000000 |
| `frac`, `place` | bfb0140000000000, 3fe1ba5e353f7cee | 3fbc3e0000000000, 3fd5c28f5c28f5c3 |
| `log2(expo) / 4.0` | not used | 3fd02f70182ed5e3 |
| `phase` | bf92e4a1136a0a1a | not used |
| K1, S1 | 3feffc8f538a555e, bf9dac4bbef385b0 | not used |
| K2, PH | 3feff23e0b83774c, 1.0 | not used |
| `z` after the last term | 3ffe86cc270a2242 | bffe166768d334b0 |
| `expected` | 40702b69 | 3e8b0e89 |
| residual | 586255 | -11458 |
| word of c29 | 40791d78 | 3e8ae1c7 |

## 6.6 Color factors (c12 and c13)

The two factors have separate blobs of the same structure. c12 is the along-scan factor and comes first. It also
gives a *shift* per cell that c13 needs.

A cell is *fitted* if its image error is finite: c28 for the factor c12, c29 for c13. A cell with the word `UNFITTED` is
finite and therefore counts as fitted here. The factor of all cells that are not fitted is stored as a word. `blank` is 0 for c12 and `NAN32` for c13.

### 6.6.1 Fields

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| other | `exceptions` | | Words of the cells that are not fitted |
| *for j = 0 ... 9:* | | | |
| table | `array(f32)` | 3 × (groups with 4 cells or more) | Coefficients per group, slot j |
| setup | `array(f32)` | 3 × (setups that take an entry, 6.6.4) | Coefficients per setup, slot j |
| residual | see below | cells with coefficients | Slot `ORDER[j]` |
| plain | `array(u32)` | fitted cells without coefficients | Words, slot `ORDER[j]` |

`other` applies to an array that has one word `blank` for each cell that is not fitted, in cell order. Its positions count in this array.

For c12, `ORDER = (5, 2, 8, 3, 7, 4, 6, 1, 9, 0)`. So `table` and `setup` number j belong to slot j, but `residual` and `plain` number j belong to slot
`ORDER[j]`. For c13, `ORDER[j] = j`.

`residual` is a block array (6.6.2), except in c13 for j = 1 to 9, where it is an `array(i32)`.

The tables have an unusual order. For an array `v` of `3 * entries` values, coefficient a of entry e is

```python
q = a * entries + e
coefficient = v[(q % 3) * entries + q // 3]
```

### 6.6.2 Block arrays

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| count | u32 | 1 | N, the number of values |
| *if N < 40:* values | `array(i32)` | N | |
| *else:* stepped | `bools` | nb = ceil(N / 40) | 1 if a block holds differences |
| size | `array(i32)` | nb | Sort key of each block |
| data | `array(i32)` | 40 × nb | Blocks in sorted order |

The blocks in `data` are sorted by `size`, ascending and stable: part p of `data` is block `argsort(size)[p]`. After they are back in place, a block with
`stepped` 0 holds its values. A block with `stepped` 1 holds differences: each value is the value before it plus
the difference, wrapping in i32. The value before the first one of a block is the last value of the block before it, and 0 for block 0. Only the first N values count.

### 6.6.3 Places

For every row:

```python
k = the first slot of 5, 4, 6, 3, 7, 2, 8, 1, 9, 0 with valid[i][k], or 5
has_zeta = isfinite(zeta[i])
z0 = (f64(zeta[i]) * 3600.0) / 0.1768
dt[i][c]   = f64(t[i][c] - t[i][k]) / 1.0e9
x[i][c] = z0 + f64(rate[i]) * dt[i][c]   if has_zeta
x[i][c] = f64(window[i][c])              otherwise
```

The rate has no replacement for NaN here. For c13, the shift of the cell is then added: `x[i][c] = x[i][c] + shift[i][c]`, or 0.0 for a NaN shift.

### 6.6.4 Groups

For each slot c, take the fitted cells in row order and compute

```python
day    = t[i][c] // 10000000000000
config = ((tid4[i] * 16 + min(max(gate[i][c], 0), 15)) * 2 + (1 if cls[i] < 2 else 0)) * 2 + (1 if has_zeta else 0)
```

Sort them by `config`, then `day` (stable). A *setup* is a run with the same `config`. A *group* is a run with the same `config` and
`day`. Go through the sorted list:

- A group with 4 cells or more takes the next entry of `table`.
- If a setup has a group with fewer than 4 cells, and the setup has 4 cells or more in all its groups together, it takes the next
  entry of `setup`. This entry applies to the cells of its groups with fewer than 4 cells.
- The cells of a setup with fewer than 4 cells have no coefficients.

With the three coefficients `b0`, `b1` and `b2` (f32, converted to f64) come two numbers from the `x` of the cells of the group, or of
*all* cells of the setup:

`xm = 0.5 * (lowest + highest)` and `xr = max(0.5 * (highest - lowest), 1.0)`.

Among equal values, the first one in sorted order counts, which matters only for the sign of a zero. NaN values are ignored. If all
values are NaN, `xm` is NaN and `xr` is 1.0.

`residual` has one value for each cell with coefficients, in sorted order. `plain` has one word for each fitted cell without
coefficients, in row order. A reader needs `x` for c13 only after c12 is complete, so it can prepare all ten slots of a factor at once.

### 6.6.5 Prediction

Words are compared in an order that follows the numbers:

```python
def rank_of(w):   return w ^ 0xFFFFFFFF if w >> 31 else w ^ 0x80000000
def word_of(r):   return r ^ 0x80000000 if r >> 31 else r ^ 0xFFFFFFFF

def restore(x, residual):
    u = (x - xm) / xr
    p = f32((b0 + b1 * u) + (b2 * u) * u)            # f64, then one rounding
    return word_of((rank_of(word(p)) + residual) mod 2^32)
```

This is not `float_order` of Chapter 2. If `x` is NaN, `p` is a NaN with the same sign. As the missing numbers of Chapter 5 have
the word 0x7FC00000, the word of `p` is then 0x7FC00000 as well.

For c13, a cell with coefficients has the word `restore(x[i][c], residual)`.

For c12, the slots of a row depend on each other. A cell with coefficients shows by how much its place differs from `x`. A
quadratic in time through these displacements predicts the next slot:

```python
s2 = s3 = s4 = sy = sq = 0.0
for pass, c in enumerate((5, 2, 8, 3, 7, 4, 6, 1, 9, 0)):
    if the cell has no coefficients: shift[i][c] = NaN; continue
    dc, dc2 = dt[i][c], dt[i][c] * dt[i][c]
    hat = 0.0
    if pass >= 3:
        a11, a12, a22 = s2 + 1.0e-3, s3, s4 + 1.0e-1
        det = a11 * a22 - a12 * a12
        if det > 1.0e-2:
            lin  = (a22 * sy - a12 * sq) / det
            quad = (a11 * sq - a12 * sy) / det
            hat = clip(lin * dc + quad * dc2, -5.0, 5.0)
    w = restore(x[i][c] + hat, residual)
    D, slope = displacement(value(w), x[i][c])
    shift[i][c] = D
    if c != 5:
        g = 0.0
        if isfinite(D) and abs(slope) > 1.0e-4 and abs(D) < 2.0:
            g = min((slope * slope) * 1.0e6, 10.0)
        D0 = 0.0 if isnan(D) else D
        s2 += g * dc2
        s3 += (g * dc) * dc2
        s4 += (g * dc2) * dc2
        sy += (g * dc) * D0
        sq += (g * dc2) * D0
```

`pass` counts all slots, also those without coefficients. `displacement` inverts the quadratic with two Newton steps:

```python
def displacement(y, x):                          # y converted to f64
    def at(u): return (b0 + b1 * u) + (b2 * u) * u, (b1 + (2.0 * b2) * u) / xr
    p, slope = at((x - xm) / xr)
    D = (y - p) / slope if abs(slope) > 5.0e-5 else NaN
    if not abs(D) < 20.0: return NaN, slope
    p2, slope2 = at(((x + D) - xm) / xr)
    step = (y - p2) / slope2 if abs(slope2) > 5.0e-5 else 0.0
    if abs(step) < 5.0: D = D + step
    if not abs(D) < 20.0: D = NaN
    return D, slope                              # the first slope
```

The shift is an f64 and is used in full precision for c13.

*Writer.* The coefficients are robust quadratic fits, rounded to f32.

### 6.6.6 Check values

These are the values of c12 (6.6.5) in row 37 of the file of 6.1.3. All ten cells take their coefficients from `setup`:

| c | `b0` | `b1` | `b2` | `xm` | `xr` | `dt[c]` | `x[c]` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 402fd85f | bf0495e3 | bfd9c2be | 40b26e8be754379a | 40869d7ccb2c73d4 | 0000000000000000 | 40b4df665320b956 |
| 2 | 4088b300 | bf397b63 | c00af40c | 40b276820054e4f0 | 408691759be69254 | c02d28be2ba7d728 | 40b4e5db406c65d6 |
| 8 | 3f591bef | bec8afde | bfe1be91 | 40b26695e3b5aa51 | 4086a983cf1af086 | 402d2873a8ccc5f4 | 40b4d8f17654d179 |
| 3 | 4088a65b | bf195b2a | bfe92d8f | 40b273daa04bfafd | 40869577f6c67150 | c023706f303983af | 40b4e3b44334a75e |
| 7 | 3f3bc9ee | becec15f | bfd36aaf | 40b2693d3a2da4b8 | 4086a5815a4dfbf8 | 4023705c13c982e3 | 40b4db18674821e8 |
| 4 | 4067d803 | bf24dbe6 | c011780a | 40b2713347f9d03c | 4086997a50279260 | c0137084a6b21fbc | 40b4e18d4d8b0335 |
| 6 | 3fc73392 | bf0d907f | bfccd0bd | 40b26be4912c8334 | 4086a17f20da29e0 | 40137048d6104b04 | 40b4dd3f5f55c85b |
| 1 | 40a1b05c | bf2c42fb | c00e770b | 40b27928c3df64bf | 40868d742e6074e0 | c0336f68617dc959 | 40b4e801bee55ce3 |
| 9 | 3dcf7465 | bede180d | bfda5ca8 | 40b263eef6076cca | 4086ad859097ba04 | 40336f8aae400006 | 40b4d6cad82b6ad5 |
| 0 | 40099edb | bf8e075a | bfafdbc4 | 40b27e92be26bea3 | 408685462e74821e | c03d5989d011bf8a | 40b4ec65c9cc2e9a |

`word(p)` is the predicted word, before the residual is added:

| c | `hat` | word(p) | residual | word of c12 | `slope` | `D` | `g` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | 3f841b86 | -1360047 | 3f6f5ad7 | bf738f29cc631730 | NaN |  |
| 2 | 0 | 4001d9d4 | -954304 | 3ff34a14 | bf795df7447b30b8 | NaN | 0 |
| 8 | 0 | bf4e5f4e | -1489342 | bf65190c | bf736bdd91ffed63 | 40327b097717ba56 | 0 |
| 3 | 0 | 401952ce | -529506 | 40113e6c | bf75389da6267aae | NaN | 0 |
| 7 | 0 | bf58db75 | -368853 | bf5e7c4a | bf726838be5baeb4 | 4013809cfca2795b | 0 |
| 4 | 0 | 3fafac3f | -1337658 | 3f9b4305 | bf79e03d78b60a94 | NaN | 0 |
| 6 | 0 | bdea5ae6 | 834036 | bddda0f2 | bf72c20bc3d51a54 | bff5bae74887fb64 | 4024000000000000 |
| 1 | 3fcf3951d4bd16e0 | 4033ff23 | -850561 | 402704a2 | bf79a072afe72094 | NaN | 0 |
| 9 | c014000000000000 | bfc2f595 | -333336 | bfc80bad | bf73155a9cfebfdb | 400c4d14bf5dbb0c | 0 |
| 0 | c006a106d011608a | 3e3c0e2e | 11596298 | 3eed0038 | bf73c8450ea1f713 | NaN | 0 |

Only slot 6 has a weight `g` that is not 0. So the sums are the same from slot 1 on: `s2, s3, s4, sy, sq` =
406d853137c0f208, 4091eeaa96863167, 40b5c942dec717bb, c05080072f10f55e, c0740bd3d70f1b5b.
They give `det` = 403d318eeb2b0000, `lin` = bfccf0245720fd02 and `quad` = bf868028e258e8cf.
In slot 9, `lin * dc + quad * dc2` is c021169c7d32702e, about -8.5, and `clip` makes it -5.0.
In slots 8, 7 and 9, D is not NaN, but its magnitude is 2 or more.

The next cell is c13 in slot 0 of row 6, where the shift is not NaN:

| Quantity | Value |
| --- | --- |
| `b0`, `b1`, `b2` | 40cbf653, 3f1fa909, c03bd6e0 |
| `xm`, `xr` | c0bd5e095a2dc9fe, 4083163a329eb3d0 |
| `shift[c]`, `x[c]` with the shift | c0002c498d18fcde, c0bfc0d0a081a078 |
| `word(p)`, residual | 40342b84, -165773 |
| word of c13 | 4031a3f7 |

## 6.7 Checks a reader should make

- A Standard packet has at least one row, and at least one row in every row group.
- Every array has the count that this chapter gives. All blobs end exactly after their last field.
- c28: `odd` numbers are below 10 n. `group` is 0 to 15.
- c6: every entry of `slot` is below the number of time slots. Gates are 0 to 12. If the clock is not empty, it has one pair for each time slot with a lost image.
- c16 and c18: `flags` is 6 or 7. `oddnans` positions are below 10 n.
- c29: the version byte is 2. `odd` numbers are below 10 n.
- c12 and c13: the number of values in `table`, `setup`, `residual` and `plain` is what the groups require, with nothing left over.
- After all pages are rebuilt, the SHA-256 of the file is the one in the header (Chapter 1).

## 6.8 Source files

For readers who also have the program:

| Section | Files |
| --- | --- |
| 6.2, 6.5 | `standard_errors.rs`, `image_errors.rs` (`error_response`), `standard/errors.py` |
| 6.3 | `standard_times.rs`, `fits.rs` (`time_step`), `times.py`, `standard/times.py` |
| 6.4 | `standard_positions.rs`, `positions.rs`, `row_group.rs` (sky mapper), `positions.py`, `motion.py`, `sky.py` |
| 6.6 | `standard_colours.rs`, `colours.rs`, `standard/colours.py` |
