# 11. Gaia files with gaps

Standard and Max need a value in every slot of c6 and c32 and a color for every row. Files without them have two
codecs of their own.

| Letter | Codec | Files |
| --- | --- | --- |
| `R` | Missing readings | Some lists of c6 `obs_time_tcb` and c32 `gates` have null elements |
| `C` | Missing colors | c14 `nu_eff_used_in_astrometry` has nulls, and c6 and c32 have none |

A file with both kinds of gaps has the letter `R`. The level that the user asks for makes no difference:
these files have the same packet with `standard` and `max`.

Sections 11.1 and 11.2 hold definitions for both codecs. Sections 11.3 to 11.10 describe `R`, Sections 11.11
to 11.17 describe `C`.

## 11.1 Headers

The headers are those of 1.2. `NVSR-GAIA1vR` and `NVSR-GAIA1nR` start a packet of codec `R`. So do the two
earlier headers: `GaiaDR4-g2.7` means the same as `NVSR-GAIA1vR`, and `GaiaDR4-h2.7` the same as
`NVSR-GAIA1nR`. Everything after the 12 bytes of the header is the same. The seal covers the header as
stored.

`NVSR-GAIA1vC` and `NVSR-GAIA1nC` start a packet of codec `C`. It has no earlier header.

The writer letter selects the settings of the Zstandard frames of 4.9 in both codecs.

## 11.2 Common definitions

### 11.2.1 Notation

The notation of 6.1.2 holds: cells, cell order, `valid`, `zeta[i]`, `factor_al`, `factor_ac`, `correction`,
`gate` (c32), `window` (c36), `rate` (c34), `t` (c6), `angle` (c8), `mag` (c30), `cls` (c31), `word`,
`value`, `NAN32`, `octave_word`, `tid4[i]`. In codec `R`, n and all row numbers refer to one row group. All
gates are 0 to 12.

`tid4` is not `group`. As 6.1.2 says, both are equal in ordinary files, but they are different quantities.
The text always says which of the two is meant.

- `cell order` is row by row, and slot 0 to 9 inside a row. `slot order` is slot by slot, and row 0 to n - 1
  inside a slot.
- `pattern[i]` is the sum of `2^c` over the slots c with `valid[i][c]`.
- `gate_delay`, `PIXEL_TIME`, `GRID_CHANGES`, `GATE_PIXELS` and `MAS` are those of 5.1. `bits`, `from_bits`
  and `fmod_floor` are those of 5.2.
- `num(x, other)` is `other` if `x` is NaN, else `x` as f64 with infinities replaced by the largest finite
  numbers.
- `unzigzag32(u)` maps a u32 to an i32: `(u >> 1) ^ (0 - (u & 1))` in 32 bits, with a logical shift. It is
  the 32-bit form of 2.9.
- Sums of i32, i64 and words wrap. Times are subtracted in i64 and then converted to f64.
- *Sorted by A, then B* means: A is the main key, B decides where A is equal, and equal pairs keep their
  order. The comparison is that of 3.6.

**Conversions to integers.** `to_i64` and `to_i32` of 3.3 give the lowest integer for all values out of
range. Two more kinds of conversion occur here. Inside the range, all of them give the same integer.

| Name | Above the range | Below the range | NaN |
| --- | --- | --- | --- |
| `sat_i64(x)`, `sat_i32(x)` | highest integer | lowest integer | 0 |
| `cpu_i64(x)`, `cpu_i32(x)` | written on ARM: highest integer. Written on x86-64: lowest integer | lowest integer | does not occur |

Only absurd values are out of range, for example a rate c34 of 10^8. Where this chapter has `to_i64` or
`to_i32`, the value is in range in every packet that a writer makes, so the kind of conversion does not
matter there.

**Processor of the writer.** The packet does not say on which kind of processor it was written. This matters
in two rare cases: a `cpu_i64` or `cpu_i32` above the range, and a NaN made out of numbers in 11.9. A reader
takes the rules for ARM. If the digest of the restored file is then wrong, it restores the file again with
the rules for x86-64, in both cases at once. Only the digest at the end shows which one is right. So a
reader that hands out data while it decodes must be able to start again.

*Writer.* A writer should avoid both cases, because a reader has to guess. It can write such a file as a
generic packet (Chapter 12). Novasaur 0.1.0 does not look for these cases.

### 11.2.2 Base of the transit number

```python
GATE_TICKS = (0, 0, 0, 0, -10748, 0, 0, -10478, -10169, -9555, -8326, -5868, -3823)      # per gate

def transit_base(i, d):                       # d = 8 * f + row, an integer
    high = to_i64(f64(t[i][1]) * 0.639999991 - 77239861200000000.0) >> 17                # arithmetic shift
    high = high + GATE_TICKS[gate[i][1]]
    return (high << 17) + (d << 12) + to_i64(window[i][1]) - 1                           # i64
```

### 11.2.3 Pixel fractions

c35 is a multiple of 1/g, with a grid g per row. Both codecs store differences of these multiples from a
pixel clock. The arguments are integers `lead[p]` per place in time order and `rest[i][c]` for c = 1 to 9, a
flag `fine[i]` and a period `period[i]` in ns (f64).

```python
def restore_fractions(lead, rest, fine, period):
    grid[i] = 262144 if fine[i] else 262144 >> (number of entries of GRID_CHANGES that are < t[i][0])
    order = argsort(t[:, 0])
    for p in 0 .. n-1:
        i = order[p];  g = grid[i];  scale = f64(g) / period[i]
        dt = t[i][0] - t[order[p-1]][0] if p > 0 else 0
        down = to_i64(rint(f64(dt) * scale)) if dt <= 100000000000 else 0
        if p == 0 or g != grid[order[p-1]]: total = 0
        total = total + (lead[p] + down)
        a = total mod g
        c35[i][0] = f32(f64(a) / f64(g))
        for c in 1 .. 9:
            a = a + rest[i][c] + to_i64(rint(f64(t[i][c] - t[i][c-1]) * scale))
            c35[i][c] = f32(f64(a mod g) / f64(g))
```

`mod` gives a result from 0 to g - 1.

### 11.2.4 Charge injection

c33 is a distance in pixels, which repeats every 2000 pixels. Both codecs give each cell one of two things:

- a *plain* cell has the word of its value;
- a *counted* cell has two signed integers: `k` corrects the number of pixels, and `e` the last digits of
  the word.

The function below restores the counted cells. It needs c6, c35, c32 and c2.

```python
PHASE = (-0.365203857, 0.0, 0.0, 0.0, -0.112533569, 0.0, 0.0, -0.456283569,
         -0.409408569, -0.385971069, -0.374252319, -0.368392944, -0.366668701)            # per gate
```

`PHASE` is not `GATE_PHASE` of 5.1, which has more digits. `LAG[j]` has one entry for each of the slots 2 to
9, for `j = (c2[i] >> 12) & 7`:

| j | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 318 | 628 | 938 | 1248 | 1558 | 1868 | 2178 | 2494 |
| 1 | 318 | 627 | 937 | 1248 | 1557 | 1867 | 2178 | 2493 |
| 2 | 318 | 628 | 938 | 1248 | 1558 | 1868 | 2178 | 2493 |
| 3 | 318 | 628 | 938 | 1248 | 1558 | 1868 | 2177 | 2492 |
| 4 | 318 | 628 | 938 | 1248 | 1558 | 1868 | 2178 | 2494 |
| 5 | 318 | 628 | 938 | 1248 | 1558 | 1868 | 2178 | 2494 |
| 6 | 318 | 628 | 938 | 1247 | 1558 | 1868 | 2178 | 2494 |
| 7 | 318 | 628 | 938 | 1248 | 1558 | 1868 | 2178 | 2494 |

First the pixel number `first[i]` of slot 1. It is 0 in rows whose slot 1 is plain. The other rows are
sorted by `j`, then `t[i][1]`, then i, and run through in one pass, without a new start where `j` changes:

```python
total = 0
for each row i of this list:
    if i is not the first of the list, with h the row before it in the list:
        dt = f64(t[i][1] - t[h][1])
        ds = f64(c35[i][1]) - f64(c35[h][1])
        total = total + to_i64(rint(dt / PIXEL_TIME - ds))
    total = total + k[i][1]
    first[i] = (total + GATE_PIXELS[gate[i][1]]) mod 2000
```

Then for each counted cell:

```python
if   c == 0: q = k[i][0]
elif c == 1: q = first[i]
else:
    dt = f64(t[i][c] - t[i][1])
    q = k[i][c] + first[i] + sat_i32(rint((dt / PIXEL_TIME + f64(c35[i][1])) - f64(c35[i][c])))
    q = q + LAG[j][c] + GATE_PIXELS[gate[i][c]] - GATE_PIXELS[gate[i][1]]
q = q mod 2000
off = f64(c35[i][c]) + PHASE[gate[i][c]]
if q == 0 and off < 0.0: q = 2000
word of c33[i][c] = word(f32(f64(q) + off)) + e[i][c]                 # wrapping in 32 bits
```

`q` is an i32, and its sums wrap in 32 bits before `mod`. This matters if two slots of a transit are more
than 24 days apart.

Finally the cells in a list `negative` get the top bit of their word set: `word | 0x80000000`. The
entries of the list are cell numbers `10 * i + c`. It applies to plain and counted cells.

### 11.2.5 Secondary integers of slots 1 to 9

The positions of both codecs are integers on the lattice of 6.4, with the scales `qx[i]` and `qy[i]`.
`P[i][c]` is the primary integer and `Q[i][c]` the secondary one. `sn`, `cs`, `use`, `turn_back` and the two
*anchors* are those of 6.4.4. `k` is the anchor of the row and `j` its second anchor, both from 1 to 9.
`fal` and `fac` are the forecasts of 6.4.2 *without* the factor of `distance_scale`. The source model F
holds f32 values in both codecs.

`secondary_of` gives the secondary integer of a cell for an across-scan offset `w` in mas. This is the
formula of 6.4.8, but with `cpu_i64` (11.2.1) in place of the conversion that saturates:

```python
def secondary_of(P, w):                        # for a cell with sn, cs, use, qx, qy
    if use: v = rint(((w / MAS - (sn * f64(P)) / qy) * qx) / cs)
    else:   v = rint(((w / MAS - (cs * f64(P)) / qx) * qy) / sn)
    return cpu_i64(v) if isfinite(v) else 0
```

With the residuals `R[i][c]` (i64), and `across(c)` the second result of `turn_back` for slot c, each row is
restored like this:

```python
Q[k] = R[k] + secondary_of(P[k], fac[k])
if j != k:
    w = across(k) + ((angle[j] - angle[k]) / RAD2DEG) * fal[k]
    Q[j] = R[j] + secondary_of(P[j], w)
A, B = across(k), across(j)
span = t[j] - t[k], or 1 if that is 0
for each other slot c of 1 .. 9 that is valid:
    x = f64(t[c] - t[k]) / f64(span)
    line = A + x * (B - A)
    turn = (angle[c] - angle[k]) - x * (angle[j] - angle[k])
    line = line + (turn / RAD2DEG) * fal[k]
    Q[c] = R[c] + secondary_of(P[c], line)
```

Rows without a valid slot in 1 to 9 have nothing to restore.

## 11.3 Codec R: body

The body has no layout stream and no number table. Each row group is coded on its own, and all predictions
stay inside it.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| G | u32 | 1 | Number of row groups |
| *then for each row group:* | | | |
| kind | u8 | 1 | `R` (0x52): no gaps. `S` (0x53): with gaps |
| gaps | `zbytes` | 1, only for `S` | 11.3.2 |
| streams | | | 11.3.1 |

A file can mix both kinds. The restored file is the concatenation of the row groups, each restored as in
11.3.3. The body ends after the last row group.

### 11.3.1 Streams of a row group

They follow each other without padding. nv is the number of valid rows and M the number of valid cells.

| # | Stream | Type | Restores | Section |
| --- | --- | --- | --- | --- |
| 1 | n | u32 | Number of rows | |
| 2 | control | `blob` | One Zstandard frame, without a plain length in front | 11.3.3 |
| 3 | sky | `zbytes`, 24 n bytes | c3 (n f64), then c4 (n f64), then c1 (n i64) | |
| 4 | mask | `zbytes`, ceil(10 n / 8) bytes | `valid`: `unpack_bits` of 10 n bits in cell order | |
| 5 | zeta | `smaller(f32)`, nv values | c9 | |
| 6 | rate | `smaller(f32)`, n values | c34 | |
| 7 | windows | `smaller(u32)`, 10 n values | c36 | 11.4.2 |
| 8 | gates | `smaller(i32)`, 10 n values | c32, in cell order | |
| 9 | times | u8, then `smaller(u64)`, 10 n values | c6 | 11.5 |
| 10 | transit_ids | `smaller(u64)`, n values | c2 | 11.6.1 |
| 11 | fractions | `smaller(u32)`, 10 n values | c35 | 11.6.2 |
| 12 | injection | optional part, then `smaller(u32)`, 10 n values | c33 | 11.6.3 |
| 13 | angles | `smaller(u64)`, M values | c8 | 11.6.4 |
| 14 | observer | `smaller(u32)`, 3 nv values | c7, c10, c11 | 11.6.5 |
| 15 | positions | `blob` | c16, c18 | 11.7 |
| 16 | error_al | `zbytes`, `smaller(f32)` | c28 | 11.8 |
| 17 | centroid_error | u8, then `smaller(u32)`, 10 n values | c19 | 11.9 |
| 18 | error_ac | `zbytes`, `smaller(f32)` | c29 | 11.8 |
| 19 | color_al | `smaller(u32)`, 10 n values | c12 | 11.10 |
| 20 | color_ac | `smaller(u32)`, 10 n values | c13 | 11.10 |

The mask is a string of bits, not the 16-bit patterns of 5.4. The catalogue columns c14, c30 and c31 are not
used.

### 11.3.2 Gaps

A row group of kind `S` has null elements in the lists of c6 and c32. Both columns have them in the same
slots. The lists themselves are not null and have ten elements each. No other column has null elements. The
field `gaps` holds, one after the other:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| missing | bits | ceil(10 n / 8) bytes | `unpack_bits` of 10 n flags in cell order. 1 marks a gap |
| part | u32 | K | Words of c35 in the gaps, in cell order |
| place | u32 | K | Words of c36 in the gaps, in cell order |

K is the number of gaps. n is not known when this field comes. Keep the bytes until stream 1 has been read.

The streams of 11.3.1 hold a number in every slot, also in the gaps. These numbers of c6, c32, c35 and c36
have no meaning, but the predictions of all other cells and columns use them as they are. So a reader first
decodes all 20 streams as if there were no gaps. After that, and only then:

1. replace the words of c35 and c36 in the gaps by those of `part` and `place`;
2. take the c6 values that are not in gaps, in cell order. This shorter list is `raw` of c6 for 11.3.3;
3. discard the restored c32. Its pages are in the control as they are.

*Writer.* It fills the gaps with plausible values. c32 is 0 there and c35 is 0. A time continues with steps
of 4860000000 ns from the neighboring slot. c36 is 0, except in slot 1, where it is `(c2 & 4095) + 1`.

### 11.3.3 Control and pages

The control of a row group is simpler than that of 4.2. There are no places, and no pages are taken apart
except those of the 19 measurement columns. The plain bytes of the frame are:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| for k = 0 .. 18: before[k] | `blob` | 1 | Bytes of the file in front of measurement column k |
| for k = 0 .. 18: recipe[k] | `blob` | 1 | Recipe of measurement column k (4.5) |
| tail | bytes | the rest | Bytes of the file after column k = 18 |

`before[k]` and `recipe[k]` alternate. `before[k]` and `tail` are copied to the file unchanged. They hold
the compressed pages of all other columns, the start of the file and, in the last row group, the footer.
They are *not* passed parts (4.3): there are no operations in them.

```python
for k in 0 .. 18:
    write before[k]
    write rebuild_column(recipe[k], raw values of column k in this row group)
write tail
```

The recipes, the order of the 19 columns, `raw`, the index pages with their limits on the bit width, and the
Zstandard frames are those of 4.1 and 4.5 to 4.9. The dictionary of a column is made from the values of the
row group, as there. Two columns differ in a row group of kind `S`:

- c6: `raw` is the list without the gaps. The recipe has plain pages only, no `D` and no `I`. The levels in
  the recipe record the gaps.
- c32: the recipe is one prefix, which is the whole column chunk with its compressed pages, and then `E`. It
  uses no values.

In a row group of kind `R`, both columns are treated like all others.

## 11.4 Codec R: windows

### 11.4.1 Field angle and detector row

Several streams need the detector row, judged by the field angle. The precision depends on the row group:

```python
if every row of the row group is valid:                 # nv == n
    Z[i] = nan_to_num(zeta[i])                          # f32
    lean[i] = Z[i] / f32(0.099)                         # f32. The divisor has the word 0x3DCAC083
else:
    Z[i] = f64(nan_to_num(zeta[i])) for valid rows, 0.0 for the others      # f64
    lean[i] = Z[i] / 0.099                              # f64
def detector_row(i, f):
    return rint((4.0 + (f - 0.5) * 1.23) - lean[i])     # f64
```

### 11.4.2 windows

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| windows | `smaller(u32)` | 10 n | `unzigzag32`, in cell order |

```python
ELAPSED  = (-9.915, 0.0, 4.856, 9.716, 14.576, 19.436, 24.296, 29.156, 34.016, 38.873)
ROUNDING = (-0.5, 0.0, 0.0, 0.0, 0.2, 0.2, 0.3, 0.45, 0.5, 0.55)
w[c] = unzigzag32(windows[10 * i + c])                  # i32, for c = 0 .. 9
f    = w[0] & 1
w[0] = w[0] >> 1                                        # arithmetic shift
q = f64(nan_to_num(rate[i]))                            # nan_to_num in f32
C = (2246.5 + 2017.0 * (detector_row(i, f) - 4.0)) - 2500.5 * f
C = (C + 20367 * Z[i]) - 19.4 * q
centre = cpu_i32(rint(C)) if row i is valid, else 0
drift[c] = cpu_i32(rint(ELAPSED[c] * q + ROUNDING[c]))   # for c = 0 and 2 .. 9
if f == 1: drift[0] = cpu_i32(rint(-5.06 * q - 0.5))
w[1] = w[1] + centre
w[c] = w[c] + (w[1] + drift[c])                         # for c = 0 and 2 .. 9
c36[i][c] = f32(w[c])
```

The product `20367 * Z[i]` has the type of Z: it is rounded to f32 if every row is valid. The flag f is used
in this stream only.

## 11.5 Codec R: times

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| kind | u8 | 1 | `6` (0x36) or `7` (0x37) |
| words | `smaller(u64)` | 10 n | In slot order. `x[i][c]` is value `c * n + i` |

**First time.** `x[i][0]` gives the time of slot 0. With kind `6`, `t0[i]` is `x[i][0]` read as i64.

With kind `7`, the times follow a polynomial in the position. Its coefficients are in the top bytes. Take
byte 7 (the most significant one) of `x[0][0]`, `x[1][0]`, ... for the first `8 * (n // 8)` rows, and read
this string as little-endian i64 values:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| n_slots | i64 | 1 | Number of time slots, 1 to 65535 |
| slots | i64 | n_slots | Numbers of the slots of 2^39 ns |
| coef | i64 | 6 n_slots | Six coefficients of slot 0, then of slot 1, ... |

The other top bytes are 0. The string is long enough, because n is at least `8 + 56 * n_slots`. Then

```python
low = x[i][0] & (2^40 - 1)
error = unzigzag64(low)
number = (x[i][0] >> 40) & 65535
B = basis[i] of 6.3.2, with the means over the n rows of the row group
K = f64(coef[6 * number + 0 .. 5])
P = ((((B[0]*K[0] + B[1]*K[1]) + B[2]*K[2]) + B[3]*K[3]) + B[4]*K[4]) + B[5]*K[5]
t0[i] = (slots[number] << 39) + to_i64(rint(P)) + error
```

**Steps.** `f[i] = x[i][1] & 1` belongs to row i. Then `x[i][1]` is shifted right by one bit (logical). Let
`d[p][c] = unzigzag64(x[p][c])` for c = 1 to 9 after that shift. These differences are not in row order: the
index p is a place in the order below.

Sort the rows by `8 * f[i] + cpu_i64(detector_row(i, f[i]))`, then `t0[i] // 2048000000000`, then `window[i][1]`
(f32). Let `order[p]` be the row at place p. For each slot c = 1 to 9:

```python
total = 0
for p in 0 .. n-1:
    i = order[p]
    total = total + d[p][c]
    step[i][c] = (gate_delay(c, gate[i][c]) - gate_delay(c-1, gate[i][c-1])) + total
```

and `t[i][0] = t0[i]`, `t[i][c] = t[i][c-1] + step[i][c]`.

*Writer.* It uses kind `6` if the row group has fewer than `8 + 56 * n_slots` rows, or if a residual does
not fit.

## 11.6 Codec R: small columns

### 11.6.1 transit_ids

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| words | `smaller(u64)` | n | One word per row, in the order of `t[:, 1]` |

```python
f = 1 if t[i][1] - t[i][0] < 8000000000 else 0
d = 8 * f + sat_i64(rint((4.0 + (f - 0.5) * 1.23) - f64(Z[i]) / 0.099))       # always in f64
base[i] = transit_base(i, d)
order = argsort(t[:, 1])
total = 0
for p in 0 .. n-1:
    w = words[p]
    total = total + unzigzag64(w >> 8)
    c2[order[p]] = base[order[p]] + (total << 17) + (unzigzag64((w >> 1) & 127) << 12) + (w & 1)
```

The division by 0.099 is in f64 here, also if Z is f32.

### 11.6.2 fractions

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| words | `smaller(u32)` | 10 n | In cell order |

`fine[i]` is bit 31 of word `10 * i`. Clear bit 31 in all words, and apply `unzigzag32`. The result
`a[i][c]` gives `rest[i][c] = a[i][c]` for c = 1 to 9 and `lead[p] = a[p][0]`. So the first word of row p
holds the flag of row p, but the difference of the row at place p in time order. c35 is
`restore_fractions(lead, rest, fine, period)` (11.2.3) with `period[i] = PIXEL_TIME` for all rows.

### 11.6.3 injection

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| mark | u8 | 0 or 1 | `S` (0x53) if a list of negative cells follows |
| negative | `smaller(u64)` | only after `S` | Cell numbers, increasing |
| words | `smaller(u32)` | 10 n | In slot order |

`smaller` starts with `0`, `p` or `z`. So a first byte `S` is always the mark, and any other first byte is
already the tag of `words`.

A stored word `code` of 2^31 or more is a plain cell with the word `code & 0x7FFFFFFF`. Any other word is a
counted cell with `k = unzigzag32((code >> 20) & 2047)` and `e = unzigzag32(code & 0xFFFFF)`. Section 11.2.4
gives c33.

### 11.6.4 angles

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| words | `smaller(u64)` | M | `unzigzag64`: differences between words, in the order of the samples |

This is the method of 5.13 with other levels and one array. The samples, their order by time, `W`, and
`scan_angle(a, r, S)` are those of 5.13. The levels have the strides S = 64, 32, 16, 8, 4, 2, 1. The first
one holds the samples 0, 64, 128, ..., the others the samples `S, 3*S, 5*S, ... < M`.

```python
d = unzigzag64(words)                              # d[a] belongs to sample a
for a in 0, 64, 128, ... < M:
    A[a] = from_bits(d[a])
for S in 32, 16, 8, 4, 2, 1:
    for r, a in enumerate(S, 3*S, 5*S, ... < M):
        pred = scan_angle(a, r, S) if M > 24*S else 0.0
        A[a] = from_bits(bits(pred) + d[a])        # i64, wraps
```

The words are in the order of the samples, not level by level. Cells that are not valid hold the word
0x7FF8000000000000.

### 11.6.5 observer

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| words | `smaller(u32)` | 3 nv | `unzigzag32`: `error 0` for all valid rows, then `error 1`, then `error 2` |

With these three arrays, c7, c10 and c11 follow as in 5.15.

## 11.7 Codec R: positions

One `blob` holds c16 and c18 of the row group. It uses the lattice of 6.4 in a simple form.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| model | `blob` | 12 n_sources bytes | F as f32: three coefficients of source 0, then of source 1, ... |
| kx, ky | u8 | 2 | Exponents for all rows: `qx = 2^kx`, `qy = 2^ky` |
| tags | `blob` | 1 | One Zstandard frame with M bytes, one per valid cell in cell order |
| primary | `smaller(u64)` | M | `unzigzag64`. Valid cells of slots 0 to 9, in slot order |
| secondary | `smaller(u64)` | 10 n | `unzigzag64`. All cells, slot by slot, see below |
| last_al | `smaller(u64)` | 10 n | `unzigzag64`, all cells in cell order |
| last_ac | `smaller(u64)` | 10 n | The same for c18 |

n_sources is the number of runs of equal c1 in the row group. `source_terms` and `forecast` of 6.4.2 give
`fal` and `fac` with F as stored, converted to f64. The factor of `distance_scale` is not applied. There is
no plain length in front of the frame of the tags.

**Primary integers.** For each valid cell, `P = residual + expected`, with `expected = 0` in slot 0 and
`expected = primary_of(fal[i][c], fac[i][c])` in the others. This is `primary_of` of 6.4.4, but with
`cpu_i64` in place of `to_i64`.

**Secondary integers.** The rows are in the order `o = argsort(pattern)`. The value number `c * n + p` is
the residual `R[o[p]][c]`. In slot 0, `Q[i][0] = R[i][0]`: there is no prediction. Section 11.2.5 restores
slots 1 to 9. The values of cells that are not valid are not used. The writer stores 0 there.

**Rotation.** It is that of 6.4.9. The tag of a cell gives `j = tag & 31` and `step = tag >> 5`. The result
of the rotation is c16 and c18 for the valid cells, and the word 0x7FF8000000000000 for all others. Then
`last_al` and `last_ac` are added to the words of *all* cells, also of those that are not valid: `bits(x) +
unzigzag64(last)`, wrapping. There are no `oddnans`.

## 11.8 Codec R: image errors c28 and c29

Both columns have the same form. The two streams are not next to each other (11.3.1).

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| blank | `zbytes` | ceil(10 n / 8) bytes | `unpack_bits` of 10 n flags in cell order |
| values | `smaller(f32)` | cells with flag 0 | In cell order |

A cell with flag 1 has the word `NAN32`.

## 11.9 Codec R: centroid error c19

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| kind | u8 | 1 | `2` (0x32) or `3` (0x33) |
| words | `smaller(u32)` | 10 n | Slot by slot. `w[p][c]` is value `c * n + p` |

The value belongs to a row that depends on the slot. `x[i][c]` is c28 as f64, and `y[i][c]` is c19, the result.
`f64(y[i][c])` below is the restored f32.

**NaN words.** Divisions and roots follow IEEE 754, so a scale can be infinite or NaN. The predictions are
used as words, so the word of a NaN matters. Do not leave it to the floating-point unit: compilers swap
operands, and processors differ. Every operation in 11.9.2 to 11.9.4 follows this rule, with `a` and `b` in
the order in which the text writes them:

```python
def with_nan_rule(a, b, result):               # f64. result is a + b, a - b, a * b or a / b
    if isnan(a): return a                      # with its sign and its payload
    if isnan(b): return b
    if isnan(result): return MADE_NAN          # a NaN made out of numbers
    return result
```

`sqrt(a)` is `a` if `a` is NaN, and `MADE_NAN` if `a < 0.0`. Numbers make a NaN by 0/0, infinity / infinity,
infinity minus infinity, 0 times infinity, and the root of a negative number. `MADE_NAN` depends on the
processor of the writer (11.2.1):

| Written on | `MADE_NAN` | As an f32 |
| --- | --- | --- |
| ARM | 0x7FF8000000000000 | 0x7FC00000 |
| x86-64 | 0xFFF8000000000000 | 0xFFC00000 |

Conversions of a NaN keep the sign and set the top bit of the mantissa. The f32 word `w` becomes the f64 word
`((w >> 31) << 63) | 0x7FF8000000000000 | ((w & 0x7FFFFF) << 29)`. The f64 word `w` becomes the f32 word
`((w >> 63) << 31) | 0x7FC00000 | ((w >> 29) & 0x7FFFFF)`. So `NAN32` stays `NAN32`.

`MADE_NAN` needs a c28 or c19 that is 0, negative or infinite, or a c19 that does not fit its reference row
(11.9.3).

### 11.9.1 Orders and scales

Each of these orders is stable and starts from row order. In sorts by a flag, 0 comes first.

| Order | Sorted by |
| --- | --- |
| `plain` | `pattern[i]` |
| `sky` | `valid[i][0]`, then `t[i][0] // 10^12`, then `zeta[i]` |
| `middle` | `valid[i][4]`, then `tid4[i]`, then `gate[i][4]`, then `t[i][4] // 10^13`, then c28 of slot 4 |
| `grouped` | `follows[i]` (11.9.3), then `pattern[i]` |

`w[p][c]` belongs to this row:

| Slot | Kind `2` | Kind `3` |
| --- | --- | --- |
| 0 | `plain[p]` | `sky[p]` |
| 4 | `plain[p]` | `middle[p]` |
| all others | `grouped[p]` | `grouped[p]` |

From here on, `u[i][c]` is the word that belongs to cell (i, c).

### 11.9.2 Prediction from a table

```python
FAINT  = (0.0, 0.00335, 0.00245, 0.00295, 0.0024, 0.00225, 0.0029, 0.0035, 0.0017, 0.00145)
BRIGHT = (0.0, 0.0078, 0.0055, 0.0045, 0.0042, 0.0052, 0.0034, 0.0034, 0.0042, 0.0042)
def table_word(i, c):
    if not valid[i][c]: return NAN32
    q = x[i][c]
    v = FAINT[c] + BRIGHT[c] * minimum(1.0, (q / 0.26) * sqrt(q / 0.26))
    if c > 0 and gate[i][c] > 0: v = 0.004
    return word(f32(sqrt(q * q + v)))            # if q is NaN: the word of c28 | 0x00400000
def from_table(i, c):
    return value(table_word(i, c) + unzigzag32(u[i][c]))
```

### 11.9.3 Kind `2`

Slots 0 and 4 come first: `y[i][0] = from_table(i, 0)` and `y[i][4] = from_table(i, 4)` for all rows.

**Reference rows.** With these two slots, each row gets a reference row that shares its calibration:

```python
scale[i] = f64(y[i][0]) / x[i][0]
r = f64(y[i][4]) / scale[i]
extra[i] = r * r - x[i][4] * x[i][4]
unit[i]  = gate[i][4] * 16 + tid4[i]
```

Sort the rows by `unit`, then `extra` (NaN last). Let `o` be the list of rows. A new *group* starts at place
0 and at each place p + 1 where

- `unit` differs from that at place p, or
- `|extra[o[p+1]] - extra[o[p]]| > 2.0e-8`, or
- `extra[o[p+1]]` is not finite.

For a group with the places s to s + L - 1, the reference is the row `o[p]` with the smallest

`(10 - number of valid slots of row o[p]) * n + |p - (s + L // 2)|`,

and the lowest p if several are equal. `follows[i]` is 1 if row i is not the reference of its own group,
else 0. Only now is the order `grouped` known.

**Other slots.** For c = 1, 2, 3, 5, 6, 7, 8, 9, all rows with `follows` 0 come first, then the others:

```python
h = reference of row i
if follows[i] and valid[i][c] and valid[h][c]:
    r = f64(y[h][c]) / scale[h]
    added = r * r - x[h][c] * x[h][c]
    p = f32(sqrt(added + x[i][c] * x[i][c]) * scale[i])
    y[i][c] = value(word(p) + unzigzag32(u[i][c]))
else:
    y[i][c] = from_table(i, c)
```

If `p` is NaN and no NaN was made out of numbers, its word comes from the first NaN in this list: `y[h][c]`,
`y[h][0]`, `x[h][0]`, `x[h][c]`, `x[i][c]`, `y[i][0]`, `x[i][0]`. The argument of the root is negative if
`x[h][c]` is large against the other two terms. Then `p` is a NaN made out of numbers.

### 11.9.4 Kind `3`

Slots 0 and 4 have better predictions. All else is as in 11.9.3.

**Slot 0.** For the rows with `valid[i][0]`, in row order, let the *leader* of a row be the first row with
the same `t[.][0] // 10^12`.

```python
z = f64(zeta[i]) * (pi / 180.0)                  # 0.017453292519943295
cosine[i] = 1.0 - 0.5 * (z * z)                  # 1.0 if this is not finite
for the rows that are their own leader:
    y[i][0] = value((word of c28[i][0]) + unzigzag32(u[i][0]))         # the word as it is, also if it is a NaN
for all others, with the leader h:
    s = f64(y[h][0]) / x[h][0]
    p = f32((((x[i][0] * s) * cosine[i]) / cosine[h]))
    y[i][0] = value(word(p) + unzigzag32(u[i][0]))
```

If `p` is NaN and no NaN was made out of numbers, its word comes from the first NaN of `x[i][0]`, `y[h][0]`,
`x[h][0]`. Rows without a valid slot 0 have `y[i][0] = from_table(i, 0)`.

**Slot 4.** For all rows, also for those without a valid slot 4, with `scale[i] = f64(y[i][0]) / x[i][0]`:

```python
code = u[i][4]
if code >= 2^31: word of y[i][4] = code - 2^31
else:
    added = f64(code >> 8) / 16777216.0
    p = f32(sqrt(added + x[i][4] * x[i][4]) * scale[i])
    word of y[i][4] = word(p) + unzigzag32(code & 255)
```

Here the list is `x[i][4]`, `y[i][0]`, `x[i][0]`. Reference rows and the other slots then follow as in 11.9.3.

*Writer.* It uses kind `3` if this restores every word, else kind `2`.

## 11.10 Codec R: color factors c12 and c13

Each factor is one array of u32 with 10 n values. A quadratic through three cells of the same group predicts
the others. The groups of c12 need c28, those of c13 need c29. Both need c29 of slot 1.

**Places.** For every cell:

```python
has_zeta = isfinite(zeta[i])
X[i][c] = (f64(zeta[i]) * 3600.0) / 0.1768 + (f64(rate[i]) * f64(t[i][c] - t[i][5])) / 1.0e9     if has_zeta
X[i][c] = f64(window[i][c])                                                                    otherwise
```

This differs from 6.6.3: the time always counts from slot 5, and the product is divided by 1.0e9.

**Groups.** A cell is *fitted* if c28 (for c12) or c29 (for c13) of the cell is finite. The key of a fitted
cell is the tuple

`(t[i][1] // 10^13, isfinite(c29[i][1]), gate[i][c], tid4[i], has_zeta, c)`.

Sort the fitted cells by the key, element by element from left to right, then by `X` (-0.0 equals 0.0, NaN
last), then by cell number. A group is a run of L cells with the same key. If L is 4 or more, the cells at
the places `L // 10`, `(5 * L) // 10` and `(9 * L) // 10` of the group, counted from 0, are its *supports*
a, b and d. The other cells of the group are *predicted*.

**Order of the values.** The array holds, one after the other:

1. the predicted cells, in sorted order;
2. all other fitted cells, in sorted order: supports and cells of groups with fewer than 4 cells;
3. the cells that are not fitted, in cell order.

The values of the parts 2 and 3 are the words of the factor. For a predicted cell with the place `x =
X[i][c]`, with `xa`, `xb` and `xd` the places of the supports, and `va`, `vb` and `vd` their factors as f64:

```python
wa = va / ((xa - xb) * (xa - xd))
wb = vb / ((xb - xd) * (xb - xa))
wd = vd / ((xd - xa) * (xd - xb))
p = 0.0
p = p + (wa * (x - xb)) * (x - xd)
p = p + (wb * (x - xd)) * (x - xa)
p = p + (wd * (x - xa)) * (x - xb)
if not isfinite(p): p = 0.0
word of the factor = word(f32(p)) + unzigzag32(stored value)
```

## 11.11 Codec C: streams

Codec `C` is close to Standard. The whole file is coded at once, positions excepted. The table gives the
streams in the order of the packet, with their extent in the notation of 1.3. n is the number of rows of the
file and G the number of row groups.

| # | Stream | Extent | Restores | Defined in |
| --- | --- | --- | --- | --- |
| 1 | `layout` | B | Everything else | 1.4, with 5 catalogue places (4.2) |
| 2 | `numbers` | `u32` count, count B | Dictionary pages | 1.5 |
| 3 | `mask` | `smaller` | `valid` | 5.4 |
| 4 | `rows` | `zbytes` | `f`, `row` | 5.5 |
| 5 | `gates` | `zbytes` | c32 | 5.6 |
| 6 | `error_al` | B | c28 | 11.12 |
| 7 | `times` | see below | c6 | 11.13 |
| 8 | `angles` | 10 B | c8 | 5.13 |
| 9 | `zeta` | 8 B | c9 | 5.14 |
| 10 | `rate` | 8 B | c34 | 5.7, without the mode byte |
| 11 | `windows` | raw 1536, 10 B | c36 | 11.14.1 |
| 12 | `transit_ids` | B, `zbytes` | c2 | 11.14.2 |
| 13 | `fractions` | `u32` n_clocks, raw 8 n_clocks, `zbytes`, 2 B | c35 | 11.14.3 |
| 14 | `injection` | see 11.14.4 | c33 | 11.14.4 |
| 15 | `observer` | 3 B | c7, c10, c11 | 5.15 |
| 16 | `positions` | G B | c16, c18 | 11.15 |
| 17 | `error_ac` | B | c29 | 11.12 |
| 18 | `centroid_error` | B | c19 | 11.16 |
| 19 | `color_al` | B | c12 | 11.17 |
| 20 | `color_ac` | B | c13 | 11.17 |

Extent of `times`. The first three parts are as in 1.6:

| Part | Extent |
| --- | --- |
| Frame | `u32`, 2 B, raw 128, `smaller` |
| Residuals of AF5 by class | 5 B |
| Calibration | raw 1280, raw 1040 |
| Nine CCDs | 9 times 5 B |

**rate.** The stream is that of 5.7 with `mode = 0`, but the byte itself is not there. It starts with the
array `first`.

**What replaces the color.** c14 is not a predictor in this codec. Its pages pass through the layout like
those of any other column, and it has no catalogue place. Three streams of Standard use the color: the image
errors c28 and c29, and the distortion in the positions. Codec `C` has other models for them, and also for
c6, c36, c2, c35, c33 and c19. The color factors c12 and c13 have the same prediction as in Standard and
another container.

A valid order of decoding is the order of the packet.

## 11.12 Codec C: image errors

### 11.12.1 Magnitude class

```python
magnitude = num(mag[i], 18.0)
mag_class[i] = number of entries of (14.0, 16.0, 18.0, 19.0, 20.0) that are < magnitude       # 0 to 5
```

*Sorted by magnitude* means: take the rows in question in row order, and sort them by `mag` (f32, NaN last)
with `argsort`. Residual number p belongs to the row at place p of the sorted list.

### 11.12.2 Along-scan image error c28

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| absent | `bools` | cells with `valid` false | 1 if the word is `NAN32`, in cell order |
| odd | `array(u64)` | any | Numbers of the cells with `valid` true whose word is `NAN32` |
| coef | f32, raw | 6 | Polynomial in the magnitude |
| table | `zbytes` | 12480 f32 | 1248 values for slot 0, then for slot 1, ... |
| *for c = 4, 5, 3, 6, 2, 7, 8, 9, 1, 0:* residual | `array(i32)` | present cells of slot c | Differences of words |

All cells are *present* except those marked by `absent` and `odd`. These have the word `NAN32`. All ten
arrays of residuals exist, also empty ones. In f64:

```python
s = clip((magnitude - 18.0) / 5.0, -4.0, 4.0)
prior = 0.0
for k in 0 .. 5: prior = prior * s + f64(coef[k])
offset[c] = f64(table[1248 * c + ((group[i] * 13 + min(max(gate[i][c], 0), 12)) * 6 + mag_class[i])])
total, count = 0.0, 0.0                            # per row, before slot 4
```

For each slot c in the order of the table:

```python
level = prior if c == 4 else (total + 0.25 * prior) / (count + 0.25)
word of c28[i][c] = octave_word(level + offset[c]) + d[i]            # for the present cells
if c >= 2 and the cell is present and v = c28[i][c] is finite and v > 0:
    total = total + (log2(f64(v)) - offset[c])
    count = count + 1.0
```

For all slots except 4, `d` are the residuals, sorted by magnitude. In slot 4, list the rows with a present
cell in row order. A row is a *repeat* if it is not the first of the list and has the same c1 as the row
before it in the list. Sort the list by the repeat flag (0 first), then by `mag` (NaN last). Residual number
p belongs to place p of the sorted list. Call it `e`. Then, along the list in row order, `d = e` for a row
that is not a repeat, and `d = e + (d of the row before)` for a repeat, wrapping in 32 bits.

### 11.12.3 Across-scan image error c29

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| flips | `array(u64)` | any | Numbers of cells whose presence differs from the expected one |
| table | `zbytes` | 384 f32 | Logarithm of the ratio of both errors in slot 0 |
| residual 0 | `array(i32)` | present cells of slot 0 | Sorted by magnitude |
| ratio | f32, raw | 9 | The same logarithm for slots 1 to 9 |
| residual 1 ... 9 | 9 × `array(i32)` | present cells of the slot | Sorted by magnitude |

A cell is expected to be present if c is 0, or if `cls[i] < 2` and c28 of the cell is finite. Each entry of
`flips` inverts this for its cell. Cells that are not present have the word `NAN32`.

```python
L(c) = log2(f64(c28[i][c])) if c28[i][c] is finite and > 0, else 0.0
z = L(0) + f64(table[(tid4[i] * 4 + min(max(cls[i], 0), 3)) * 6 + mag_class[i]])          # slot 0
total, count = 0.0, 0.0                            # per row, before slot 1
for c in 1 .. 9:
    z = total / count if count > 0.0 else L(c) + f64(ratio[c - 1])
    word of c29[i][c] = octave_word(z) + residual
    if the cell is present and v = c29[i][c] is finite and v > 0:
        total = total + log2(f64(v))
        count = count + 1.0
```

The word of slot 0 is `octave_word(z) + residual` as well. Slot 0 does not enter `total`.

## 11.13 Codec C: times

The stream has the parts Frame, Lead, Calibration and Chain of 6.3.1. The first three are those of 6.3.1 and
6.3.2, field by field, and `lead b` uses `brightness_class` (1.9) of c28 of all rows of the file, with the
`log2` of Chapter 3. The order, the segments and the final step are those of 6.3.3 and 6.3.7. Only the chain
differs. It has no `planes`, no `clock` and no lost images:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| *for each c of (4, 6, 3, 7, 2, 8, 1, 9, 0):* | | | |
| error 0 ... error 4 | 5 × `array(i64)` | places of the class | Residuals |

`error b` holds the values of the places whose row has brightness class b, in place order. All arrays exist,
also empty ones. All indices below are places p as in 6.3.4.

**Residuals to neighbors.** The array `d[p][c]` starts with `d[p][5] = 0`. For each slot c in the order
above, `d[p][c] = expected + error`. `known` is the list of the slots that are already restored, in their
order: it starts as (5), and each c is appended after its slot.

```python
POSITION = (-, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)        # slot 0 is never in the list
v[a]  = f64(d[p][known[a]])
off   = median(v)
if len(known) < 4:
    expected = sat_i64(rint(off))
else:
    xm = (sum over a of POSITION[known[a]]) / f64(len(known))
    u[a] = POSITION[known[a]] - xm
    num = sum over a of clip(v[a] - off, -500000.0, 500000.0) * u[a]
    den = sum over a of u[a] * u[a]
    goal = POSITION[c]  if c > 0  else  (-5.04 if group >= 8 else -6.04)
    expected = sat_i64(rint(off + (num / den) * (goal - xm)))
```

The sums start at 0.0 and run in the order of `known`. `group` is that of the place.

**Neighbors in the segment.** When all slots are restored, every eighth place of a segment is complete. The
others are relative to these places. For a segment with the places `start` to `stop - 1`:

```python
r = (p - start) mod 8
if r != 0:
    left   = p - r
    left2  = max(start, left - 8)
    right  = left + 8  if left + 8  < stop else left
    right2 = left + 16 if left + 16 < stop else right
    for c in 0 .. 9:
        g(a) = f64(min(max(d[a][c], -400000), 400000))
        h = 0.35 * (g(left) + g(right)) + 0.15 * (g(left2) + g(right2))
        d[p][c] = d[p][c] + to_i64(rint(h))
```

The four neighbors have r = 0 and do not change, so the order of the places does not matter. The result is
`d` for 6.3.7.

## 11.14 Codec C: small columns

### 11.14.1 windows

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| beta | f64, raw | 48 | 16 groups × 3 coefficients, group by group |
| centre | f64, raw | 144 | 16 groups × 9 steps, group by group |
| first | `array(i32)` | n | Residuals of slot 1 |
| error 1 ... 9 | 9 × `array(i32)` | n | Residuals of the step from slot c - 1 to slot c |

```python
z = f64(nan_to_num(zeta[i])) if row i is valid, else 0.0
q = f64(nan_to_num(rate[i]))
b = beta[group[i]]
expected = cpu_i32(rint((1.0 * b[0] + z * b[1]) + q * b[2])) if row i is valid, else 0
w[1] = first[i] + expected
for c in 1 .. 9:
    drift = (f64(t[i][c] - t[i][c-1]) * 1e-9) * q
    step[c] = error c[i] + cpu_i32(rint(drift + centre[group[i]][c - 1]))
w[0] = w[1] - step[1]
w[c] = w[c-1] + step[c]                            # c = 2 .. 9
c36[i][c] = f32(w[c])
```

### 11.14.2 transit_ids

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| high | `array(i64)` | n | Differences, in the order of `t[:, 1]` |
| low | `zbytes` | ceil(n / 8) bytes | `unpack_bits` of n flags in the same order |

With `order = argsort(t[:, 1])` and `total` the running sum of `high`:

`c2[order[p]] = transit_base(order[p], 8 * f + row) + (total[p] << 17) + low[p]`,

with `f` and `row` of 5.5 for that row.

### 11.14.3 fractions

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| n_clocks | u32 | 1 | Number of clock slots |
| periods | f64, raw | n_clocks | Time per pixel in ns |
| fine | `zbytes` | ceil(n / 8) bytes | `unpack_bits` of n flags, in row order |
| lead | `array(i32)` | n | In time order |
| rest | `array(i32)` | 9 n | In slot order for the slots 1 to 9 |

Sort the rows by `t[:, 0]` with `argsort`. A clock slot is a run of equal `t[i][0] >> 40` in this order. The
runs are numbered from 0, and their number is n_clocks. `period[i]` is the entry of `periods` for the clock
slot of row i. c35 is `restore_fractions(lead, rest, fine, period)` (11.2.3).

### 11.14.4 injection

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| mark | u8 | 1 | `S` (0x53): the next field follows. `0` (0x30): it does not |
| negative | `array(u64)` | only after `S` | Cell numbers, increasing |
| first | u8 | 1 | `1` (0x31): slot 0 is plain in all rows. `0` (0x30): the next field follows |
| plain 0 | `zbytes` | only after `0` | `unpack_bits` of n flags for slot 0, in row order |
| plain 1 ... 9 | `zbytes` | ceil(9 n / 8) bytes | `unpack_bits` of 9 n flags in slot order, for slots 1 to 9 |
| words | `array(u32)` | plain cells | Words of the plain cells, in *cell order* |
| pixels | `array(i16)` | counted cells | `k`, in *slot order* |
| digits | `array(i32)` | counted cells | `e`, in *slot order* |

In slots 1 to 9, a cell is plain if its flag differs from `not valid[i][c]`. So flags of 0 mean: valid cells
are counted, all others plain. `pixels` and `digits` are signed numbers, without any mapping. Section 11.2.4
gives c33.

## 11.15 Codec C: positions

Each row group has its own `blob`. The method is that of 6.4, with these differences: the model has no fine
part, `fac` is not scaled, and the predictions of both integers are others. In this section, n and all row
numbers refer to the row group.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| flags | u8 | 1 | 6 or 7, as in 6.4.1 |
| mode_x, mode_y | u8 | 2 | As in 6.4.4 |
| model | `array(f32)` | 3 n_sources | F: coefficient 0 of all sources, then 1, then 2 |
| divisor tags | `array(u16)` | V | See below, in time order |
| step tags | `array(u16)` | V | The steps 0, 1 or 2, in time order |
| primary | 18 × `array(u64)` | | `unzigzag64`, see below |
| secondary | 6 × `array(u64)` | | `unzigzag64`, see below |
| sky mapper | 4 × `array(u64)` | | 6.4.8, `unzigzag64` |
| last_al, last_ac | 2 × `array(u64)` | V each | 6.4.9, `unzigzag64` |
| odd_al, odd_ac | 2 × `oddnans` | | 6.4.9 |

V is the number of valid cells of the row group and n_sources the number of runs of equal c1. The scales,
`scan_axes`, `primary_of`, `along_of`, `turn_back` and the anchors are those of 6.4.4. `fal` and `fac` are
the forecasts of 6.4.2 without the factor of `distance_scale`.

**Conversions.** `primary_of` has `sat_i64` in place of `to_i64` in this section, for all cells of all
slots. Section 6.4.8 says the same for slot 0. The secondary integers of slots 1 to 9 use `cpu_i64`
(11.2.5), that of slot 0 `sat_i64` as in 6.4.8. `det` of 6.4.8 has `cpu_i64` in place of `to_i64`.

**Tags.** Time order is that of 6.4.5. The divisor is a running sum over all V values: `total = total +
unzigzag16(value)`, starting from 0, of which the low 8 bits, as an i8, are the divisor. There are no blocks
and no means. `j = (divisor + 12) & 31`. There is no byte `compact` in front of the steps.

**Primary integers.** For c = 5, 4, 3, 2, 1, 6, 7, 8, 9, there are two arrays: the residuals of the valid
cells of slot c with `use` true, then those with `use` false, each in row order. The slots are restored in
this order. The *reference* slot of a cell is the nearest valid slot on the way to slot 5: for c < 5 the
first valid one of c + 1, ..., 5, for c > 5 the first valid one of c - 1, ..., 5. A valid cell of slot 5, or
one without a reference, has

`P = primary_of(fal[i][c], fac[i][c]) + residual`.

The other valid cells of slot c are *linked*. They follow the method of 6.4.8, with slot c in place of slot
0. `ungated` and `SCAN_RATE` are those of 6.4.6, `det` and `period` those of 6.4.8. With `ref` the reference
slot of the cell:

```python
al_ref = along_of(P[i][ref], fac[i][ref])
dt     = f64(ungated[i][c] - ungated[i][ref])
u      = f64(window[i][c])
```

Sort the linked rows by `ref`, then `det`, then `period`, then `window[i][c]` (-0.0 equals 0.0, NaN last),
then row number. The bins, the seven passes and the value `e_al` for each place are those of 6.4.8, with
these `ref`, `u` and one array `d_al`. In each pass:

```python
P = primary_of((al_ref + SCAN_RATE * dt) + e_al, fac[i][c]) + residual
d_al[place] = (along_of(P, fac[i][c]) - al_ref) - SCAN_RATE * dt
```

**Secondary integers.** The six arrays hold the residuals `R` of the valid cells of slots 1 to 9:

| Array | Cells | `use` |
| --- | --- | --- |
| 1, 2 | the anchor k | true, false |
| 3, 4 | the second anchor j, if j is not k | true, false |
| 5, 6 | all others | true, false |

Each is in slot order. Section 11.2.5 restores the integers.

**The rest** is as in Standard: slot 0 as in 6.4.8 with the forecasts above, then the rotation, the last
corrections and the `oddnans` as in 6.4.9.

## 11.16 Codec C: centroid error c19

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| other | `exceptions` | | Words of the cells with `valid` false, `NAN32` before |
| scale | `array(f64)` | time cells | Scale of slot 0 |
| residual 0 | `array(i32)` | rows with slot 0 valid | |
| *for c = 1 ... 9:* | | | |
| new | `bools` | groups of slot c | 1 if a group has its own value |
| added | `array(f32)` | flags that are 1 | Added variance |
| residual | `array(i32)` | rows with slot c valid | |

All fields exist for every slot, also if it has no valid cell. Then they have no values. `other` applies to
an array with one word for each cell with `valid` false, in cell order.

Words are compared by `rank_of` and `word_of` of 6.6.5. Here `x = num(c28[i][c], 0.0)` and `cosine[i]` is
that of 11.9.4. `tid4` is meant here, not `group` (11.2.1).

**Slot 0.** List the rows with slot 0 valid in row order and sort them by `t[i][0] // 10^12` with `argsort`.
A *time cell* is a run of equal values. Its rows have the entry of `scale` with the number of the run.
Residual number p belongs to place p of the sorted list.

```python
p = f32((f64(c28[i][0]) * scale) * cosine[i])
word of c19[i][0] = word_of(rank_of(word(p)) + residual)
```

**Exact scale.** After slot 0, for every row:

```python
a, b = c28[i][0], c19[i][0]
s[i] = f64(b) / f64(a)   if slot 0 is valid, a and b are finite and neither is 0,   else 1.0
```

**Slots 1 to 9.** List the rows with slot c valid in row order. Sort them by `unit`, then by `t[i][c] // 10^13`:

```python
unit = (tid4[i] * 16 + min(max(gate[i][c], 0), 15)) * 24 + min(max(cpu_i64(floor(num(mag[i], 18.0))), 0), 22)
```

A *group* is a run in which both are equal. Its value is `added[a - 1]`, with a the number of flags 1 in
`new` up to and including its own. The first flag is 1. Residual number p belongs to place p of the sorted
list.

```python
p = f32(sqrt(maximum(f64(value of the group) + x * x, 0.0)) * s[i])
word of c19[i][c] = word_of(rank_of(word(p)) + residual)
```

## 11.17 Codec C: color factors c12 and c13

The places, groups, setups, predictions and shifts are those of 6.6.3 to 6.6.5. Only the container differs
from 6.6.1. Both blobs start with

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| other | `exceptions` | | As in 6.6.1: `blank` is 0 for c12 and `NAN32` for c13 |

In `color_al`, these arrays follow:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| *for c = 0 ... 9:* table | `array(f32)` | 3 × (groups with 4 cells or more) | Slot c |
| setup | `array(f32)` | 3 × (setups that take an entry, 6.6.4) | Slot c |
| *then for c = 5, 2, 8, 3, 7, 4, 6, 1, 9, 0:* residual | `array(i32)` | cells with coefficients | Slot c |
| plain | `array(u32)` | fitted cells without coefficients | Slot c |

In `color_ac`:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| *for c = 0 ... 9:* table | `array(f32)` | 3 × (groups with 4 cells or more) | Slot c |
| setup | `array(f32)` | 3 × (setups that take an entry, 6.6.4) | Slot c |
| residual | `array(i32)` | cells with coefficients | Slot c |
| plain | `array(u32)` | fitted cells without coefficients | Slot c |

- `residual` is always a plain `array(i32)`. There are no block arrays.
- `table` and `setup` have the simple order. For an array `v` of 3 N values, where N is the number of
  entries, coefficient a of entry e is `v[a * N + e]`.
- The order of the values inside `residual` and `plain` is that of 6.6.4.

## 11.18 Checks a reader should make

- The body is used up exactly after the last row group (`R`) or after `color_ac` (`C`).
- `R`: the kind of a row group is `R` or `S`, that of `times` is `6` or `7`, and that of `centroid_error` is
  `2` or `3`.
- `R`: `gaps` has ceil(10 n / 8) + 8 K bytes. Every array has the count that this chapter gives.
- `R`: with kind `7`, n_slots is 1 to 65535, `8 + 56 * n_slots <= n`, and every slot number is less than
  n_slots.
- `R`: every blob of the control lies inside the control. A recipe uses up the values of its column exactly.
  For c6 in a row group of kind `S`, these are the values that are not in gaps.
- `C`: `flags` of the positions is 6 or 7. The checks of 1.10, 4.11, 5.16 and 6.7 hold for the shared parts.
- Both: gates are 0 to 12, and cell numbers are less than 10 n.
- Every blob ends exactly after its last field.
- SHA-256 of the restored file is the one in the header (Chapter 1). If it is not, try the rules for the
  other processor (11.2.1).

## 11.19 Source files

For readers who also have the program:

| Section | Files |
| --- | --- |
| 11.2 | `transits.rs`, `positions.py` (`interpolate_across`), `fallback/detector.py` |
| 11.3 to 11.10 | `fallback/missing_readings.py`, `fallback/row_group*.py`, `angles.rs`, `colours.rs` (`code_row_group_colour`) |
| 11.11 to 11.17 | `fallback/missing_colour.py`, `errors.py`, `detector.py`, `times.py`, `positions.py`, `colours.py`; `row_group.rs` |
