# 5. Shared columns

This chapter defines the small columns that Standard and Max store in the same way, the scan-angle
streams of Standard, and the constants and geometry helpers that Chapters 6 to 10 use.

| Section | Stream | Column | Standard | Max |
| --- | --- | --- | --- | --- |
| 5.4 | mask | which slots of c8 hold a value | yes | yes |
| 5.5 | rows | field of view and CCD row | yes | no, see Chapter 8 |
| 5.6 | gates | c32 | yes | yes |
| 5.7 | rate | c34 | yes | yes, for part of the rows |
| 5.8 | windows | c36, low bits of c2 | yes | yes |
| 5.9 | transit_ids | c2 | yes | yes |
| 5.10 | fractions | c35 | yes | yes |
| 5.11 | injection | c33 | yes | yes, with stand-ins for c28 |
| 5.12 | centroid_error | c19 | yes | yes, with an error grid |
| 5.13 | angles | c8 | yes | for bad passages (7.3) |
| 5.14 | zeta | c9 | yes | no, see Chapter 7 |
| 5.15 | observer | c7, c10, c11 | yes | no, see Chapter 7 |

Chapter 1 gives the order of the streams in a packet. The streams of 5.4 to 5.11 and 5.13 to 5.15 have
no length of their own: the next stream starts where the last field ends. The stream of 5.12 is the
content of one `blob`.

## 5.1 Constants

Times are in nanoseconds (ns) of barycentric coordinate time, counted from J2010.

| Name | Type | Value | Meaning |
| --- | --- | --- | --- |
| `PIXEL_TIME` | f64 | 982800.01378 | Time in which the charge moves by one pixel |
| `SLOT_BITS` | integer | 39 | The detector clock is modeled per slot of 2^39 ns |
| `GRID_CHANGES` | i64 | 154456050000000000, 188224800000000000, 255762300000000000 | Times after which c35 has steps twice as wide |
| `CLOCK_START` | i64 | 120687283125000000 | Origin of the on-board clock in 5.10 |
| `UNFITTED` | u32 | 0x4D44B59E | Word of the f32 206264800.0, which marks an SM image without a fit |
| `MAS` | f64 | 206264806.2470964 | Milliarcseconds per radian |
| `YEAR` | i64 | 31557600000000000 | Julian year |
| `EPOCH` | i64 | 236682000000000000 | J2017.5 |

Gates run from 0 to 12. Three tables have one entry per gate:

| Gate | `GATE_DELAY` (i64, ns) | `GATE_PIXELS` (i64) | `GATE_PHASE` numerator (f64) |
| --- | --- | --- | --- |
| 0 | 0 | 0 | -95736.0 |
| 1 | 0 | 0 | 0.0 |
| 2 | 0 | 0 | 0.0 |
| 3 | 0 | 0 | 0.0 |
| 4 | 2201100000 | -240 | -29500.0 |
| 5 | 0 | 0 | 0.0 |
| 6 | 0 | 0 | 0.0 |
| 7 | 2145440000 | -183 | -119612.0 |
| 8 | 2082530000 | -119 | -107324.0 |
| 9 | 1956720000 | 9 | -101180.0 |
| 10 | 1705130000 | 265 | -98108.0 |
| 11 | 1201940000 | 777 | -96572.0 |
| 12 | 783290000 | -797 | -96120.75 |

`GATE_PHASE[g]` is the numerator divided by 262144. The quotient is exact, for example
`GATE_PHASE[0]` = -0.365203857421875.

`gate_delay(slot, gate)` is 0 in slot 0 and `GATE_DELAY[gate]` in slots 1 to 9. The SM has no
gates. c32 still holds a number there, and 5.11 uses it.

**Field of view and CCD row.** Each transit has a flag `f` (0 or 1) and a CCD `row` from 0 to 7. `f` is 1
for the field of view with the shorter way from SM to AF1. It equals `t[1] - t[0] < 8000000000` for the
times c6 of the transit, and `row` equals `(c2 >> 12) & 7`. A reader gets both from a stream (5.5 or Chapter
8). The *detector group* of a transit is `8*f + row`, a number from 0 to 15.

## 5.2 Helpers

**Notation.** `bits(x)` is the word of a float as a signed integer of the same size (i32 for f32, i64 for
f64). `from_bits(w)` is the float with that word. Sums, differences and products of words wrap. `f64(k)` of
an i64 rounds to the nearest f64, ties to even. This matters for the times of c6, which exceed 2^53.
`f32(x)` of an f64 rounds in the same way. An f32 that meets an f64 in an expression becomes an f64 first. A
difference of two times is taken in i64 and converted afterwards.

`x mod m` is the remainder with the sign of the positive modulus `m`. For integers, `x // m` and `x mod m`
round toward minus infinity. For f64:

```python
def fmod_floor(a, m):         # m > 0
    r = fmod(a, m)            # exact remainder with the sign of a, as in C
    if r < 0: return r + m    # one rounded addition; may give m itself
    if r == 0: return +0.0
    return r
```

**A sum of ten values.** `row_sum` of Chapter 3 adds from left to right. The clock fit of 5.11 uses another
order:

```python
def sum10(a):
    return ((((a[0]+a[1]) + (a[2]+a[3])) + ((a[4]+a[5]) + (a[6]+a[7]))) + a[8]) + a[9]
```

**Passes from coarse to fine.** `halving(count)` visits the positions 0 to count-1 in eight passes: every 128th
position first, then the positions halfway between the known ones.

```python
def halving(count):
    yield j = [0, 128, 256, ... < count], no neighbors
    for gap in 64, 32, 16, 8, 4, 2, 1:
        top = ((count-1) // (2*gap)) * (2*gap)      # last known position; 0 if count == 0
        j = [gap, 3*gap, 5*gap, ... < count]
        yield j, l = j - gap, h = min(j + gap, top)
```

`l` and `h` are the nearest known positions below and above `j`. Past the last known position `h` equals `l`.
All eight passes exist for every count, also when `j` is empty.

**Central slot.** `central_ccd(valid)` is the first slot in the order 4, 3, 5, 2, 6, 1, 7, 8, 9, 0 for which
`valid` is true, or 4 if there is none.

**Axes at a position.** `tangent_axes(ra, dec)` takes degrees and returns the unit vectors to the east and
to the north:

```python
s,  c  = sincos(ra  * DEG2RAD)
sd, cd = sincos(dec * DEG2RAD)
east  = (-s, c, 0.0)
north = ((-c)*sd, (-s)*sd, cd)
```

**Scan frame.** `scan_frame(angle, ra, dec)` returns three unit vectors for one transit: the line of sight, the
along-scan axis and the across-scan axis. All arguments are in degrees. `scan_frames` is the same function for
each element of three arrays.

```python
sa, ca = sincos(ra    * DEG2RAD)
sd, cd = sincos(dec   * DEG2RAD)
s,  c  = sincos(angle * DEG2RAD)
east  = (-sa, ca, 0.0)
north = ((-ca)*sd, (-sa)*sd, cd)
sight  = (ca*cd, sa*cd, sd)
along  = ((-s)*east[i] - c*north[i]  for i in 0, 1, 2)
across = (  c *east[i] - s*north[i]  for i in 0, 1, 2)
```

**Source inputs.** c7, c9, c10 and c11 hold a value only for the *valid* transits, those with at least one
true slot in the mask (5.4). They are arrays of `nv` values in row order, where `nv` is the number of valid
transits. `valid_rows` (Chapter 1) spreads such an array over all `n` rows, with the f32 NaN 0x7FC00000
elsewhere. `source_inputs` is the group of six arrays that the source models of Chapters 6 and 10 take: c8,
c6, c1, and c10, c11, c7 (in this order), each of the last three spread by `valid_rows`.

**Missing numbers.** The format defines the streams 5.7, 5.14 and 5.15 for finite values. If a value there
is NaN with the word 0x7FC00000, every prediction that depends on it has the word 0x7FC00000 as well.
Infinities and other NaN words in c7, c9, c10, c11 and c34 are outside the format.

## 5.3 What the two levels pass in

Most streams take the same inputs at both levels. `t` is c6 with shape [n, 10], `m` the mask, `f` and `row`
the values of 5.1. The exceptions are:

| Stream | Standard | Max |
| --- | --- | --- |
| rate | All n rows | Only the rows of `keep` (8.8): `t` is `c6[keep]`, with c6 already restored, and `row` is `row[keep]`. c34 is `spread` (8.8) of the result |
| injection | `error_al` is c28 | `error_al` is `spread(rough)`, with `rough` of 9.6. The stream uses only which values are finite |
| centroid_error | No grid. Residuals are in an `array` | The along-scan grid of 9.2. Residuals use the adaptive coder |
| angles | The mask is `m` | The mask selects the samples of bad passages (7.8). The ten arrays of 5.13 are absent if there is no bad passage |

`f` and `row` come from 5.5 in Standard and from the transit list of Chapter 8 in Max.

These columns depend on each other as follows:

| Column | Needs |
| --- | --- |
| c8 (Standard) | c6, c3, c4, mask |
| c9, c7, c10, c11 (Standard) | c6, c8, c3, c4, mask |
| c34 | c6, row |
| c36 and `low` | c6, f, row, c9, c34, mask |
| c2 | c6, f, row, `low` |
| c35 | c6 |
| c33 | c6, c35, c32, c2, error_al |
| c19 | c28, mask, c32, c2, c6, c9, c30, c34 |

## 5.4 mask

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| pattern | `smaller(u16)` | n | Bit c is 1 if slot c of c8 holds a finite value |

`m[i, c] = (pattern[i] >> c) & 1` for c from 0 to 9. The upper six bits are 0. A transit is *valid* if any
of its ten flags is set.

## 5.5 rows

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| joint | `zbytes` | n bytes | `(f << 3) + row` |

`f[i] = 1` if `joint[i] >> 3` is not 0, else 0. `row[i] = joint[i] & 7`.

## 5.6 gates

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| gates | `zbytes` | 10 n bytes | c32 as one unsigned byte per slot, row by row |

c32 is an i32 column. The bytes are its values.

## 5.7 rate

The across-scan rate c34 is an f32 per row. This section uses `t0 = c6[:, 0]` and `row`, for the rows of
5.3. Their number is N.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| mode | u8 | 1 | 0 to 4 |
| first | `array(f32)` | pass 0 | Values |
| words 1 to 7 | 7 × `array(i32)` | passes 1 to 7 | Differences between words |

All eight arrays are present for every N. The array of an empty pass has no values.

The mode selects an order of the rows, and whether the prediction bends:

| Mode | Order | Bend |
| --- | --- | --- |
| 0 | `argsort(t0)` | no |
| 1 | `lexsort(minor=t0, major=(row == 4))` | no |
| 2 | `lexsort(minor=t0, major=row)` | no |
| 3 | as mode 1 | yes |
| 4 | as mode 2 | yes |

In modes 1 and 3 the major key is 0 or 1.

Let `t[p] = t0[order[p]]`. The array `y` (f32) holds the rates in this order. It is filled by the passes of
`halving(N)`. Within a pass, no value depends on another of the same pass.

```python
for each pass (j, l, h) of halving(N):
    if first pass:
        y[j] = array(f32)                       # len(j) values
        continue
    d = array(i32)                              # len(j) values
    for each j with its l, h:
        dt = t[h] - t[l]                        # i64, may be negative in modes 1 to 4
        a  = f64(t[j] - t[l]) / f64(dt) if dt > 0 else 0.0
        yl, yh = f64(y[l]), f64(y[h])
        pred = yl + (yh - yl)*a
        if mode >= 3:
            pred = pred + bend(j, l, h)
        y[j] = from_bits(bits(f32(pred)) + d[j])
c34[order[p]] = y[p]
```

The passes run over the whole order and do not stop at a change of the major key. `dt` can then be negative,
which gives `a = 0`.

`bend` interpolates second divided differences. All of its arithmetic is in f64 except the time differences:

```python
def bend(j, l, h):
    ll = max(0, l - 2*gap)                      # gap of the pass
    hh = min(h + 2*gap, top)                    # top of the pass
    dt, left, right = t[h]-t[l], t[l]-t[ll], t[hh]-t[h]       # i64
    ok = 0 < dt < 2000000000 and 0 < left < 3000000000 and 0 < right < 3000000000
    if not ok: return 0.0
    slope  = (yh - yl) / f64(dt)
    before = (yl - f64(y[ll])) / f64(left)
    after  = (f64(y[hh]) - yh) / f64(right)
    b0 = (slope - before) / f64(dt + left)
    b1 = (after - slope) / f64(dt + right)
    b  = b0 + ((b1 - b0) * f64(t[j] - t[ll])) / f64(t[hh] - t[ll])
    x  = (b * f64(t[j] - t[l])) * f64(t[j] - t[h])
    return x if |x| < 0.25 * |yh - yl| else 0.0
```

In modes 3 and 4 the addition takes place also when `bend` returns 0.0. It turns a prediction of -0.0 into +0.0.

## 5.8 windows

c36 is an f32 per slot that always holds a whole number. Together with it, this stream gives `low`, the
lowest twelve bits of c2, as an i32 per row.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| beta | raw f64 | 16 × 3 (384 bytes) | Coefficients per detector group, group by group |
| low error | `array(i32)` | n | Row order |
| AF1 error | `array(i32)` | n | Row order |
| SM steps | `array(i32)` | n | In the order `first` |
| AF steps | `array(i32)` | 8 n | Slot 2 first, then slots 3 to 9, each in the order `rest` |

`g = 8*f + row` is the detector group. All integers are i32 and wrap.

```python
for each row i:
    if valid[i]:
        z = f64(nan_to_num(c9 of row i))        # f32 rule for infinities
        r = f64(nan_to_num(c34[i]))
        centre = to_i32(rint((1.0*beta[g][0] + z*beta[g][1]) + r*beta[g][2]))
    else:
        centre = 0
    low[i]  = centre + low_error[i]
    w[i][1] = ((low[i] + 1) & ~1) + af1_error[i]

first = lexsort(minor=c6[:, 0], major=2*g + (low & 1))
rest  = lexsort(minor=c6[:, 0], major=g)

total = 0
for p in 0 .. n-1:
    i = first[p]
    total += sm_steps[p]
    w[i][0] = w[i][1] + total

for c in 2 .. 9:
    total = 0
    for p in 0 .. n-1:
        i = rest[p]
        total += af_steps[(c-2)*n + p]
        w[i][c] = low[i] + total

c36[i][c] = f32(w[i][c])
```

The totals run on across the changes of `g`. They restart at 0 only for a new slot. `low[i]` stays an i32 as
computed. It is not cut to twelve bits.

## 5.9 transit_ids

c2 is an i64 per row. Its high bits count on-board time. This stream uses `t0 = c6[:, 0]`, `f`, `row` and
`low` of 5.8.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| coarse | `array(i64)` | S | Clock phase per slot in 1/256 pixel |
| error 0 to 3 | 4 × `array(i64)` | rows of the band | Errors of the count, by band |
| rest | `array(i64)` | n | What remains, in row order |

`slot = rank(t0 >> 39)` numbers the distinct values of `t0 >> 39` from 0 in increasing order. S is their number.

```python
for each row i:
    y    = f64(t0[i]) / PIXEL_TIME + f64(coarse[slot[i]]) / 256.0
    base = to_i64(rint(y))
    side = 1 if y >= f64(base) else -1
    band = min(trunc(|y - f64(base)| * 8.0), 3)
```

The four error arrays hold the rows with band 0, 1, 2 and 3. Each is in row order and has as many values as
there are rows in that band. With `error[i]` from the array of its band:

```python
    count = base + error[i]*side
    c2[i] = (((count*2457 + 890) // 512) << 17) + (((8*f[i] + row[i]) << 12) + low[i]) + rest[i]
```

These integers are i64 and wrap. `//` rounds toward minus infinity.

## 5.10 fractions

c35 is an f32 per slot: a fraction of a pixel in [0, 1), a multiple of 1/`steps`. `steps` is a power of two.
This stream needs only c6.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| fine | `zbytes` | n bits, ceil(n/8) bytes | 1 if the row has `steps` = 262144 regardless of its time |
| clock | `blob` of raw f64 | 2 S | Pairs (c0, c1) per slot |
| phase1 | `array(i16)` | S | First rounding phase, 1/128 |
| phase2 | `array(i16)` | S | Second rounding phase, 1/128 |
| jump1 | `array(i16)` | 2 S | S mean terms, then S parity terms, 1/1024 |
| jump2 | `array(i16)` | S | 1/1024 |
| jump3 | `array(i16)` | S | 1/1024 |
| residual 0 to 10 | 11 × `array(i32)` | slots of the zone | Errors in units of 1/`steps`, by zone |

`fine` is not a `bools` field: it has no count in front. The first row is the most significant bit of the
first byte.

`slot = rank(c6[:, 0] >> 39)`, and S is the number of slots, as in 5.9. The number of steps per pixel is

```
steps = 262144 >> (number of entries of GRID_CHANGES that are < c6[i][0])     if fine[i] == 0
steps = 262144                                                                if fine[i] == 1
```

The prediction repeats the rounding steps of the original calculation. All values are f64. `T` is 982800.0,
which is not `PIXEL_TIME`. For each row i with slot number s, and each slot c of the row:

```python
start = (c6[i][0] >> 39) << 39
e  = f64(max(c6[i][0] - CLOCK_START, 1))
Q1 = spacing(e)                      # f64 spacing, a power of two
Q2 = 1e9 * spacing(e * 1e-9)
G  = f64(steps)
q1 = (Q1*G) / T
q2 = (Q2*G) / T

# clock
dt = f64(c6[i][c] - start)
v  = (dt/PIXEL_TIME - clock[s][0]) - clock[s][1]*(dt*1e-9)
k  = (v*T) / Q1
p  = v*G

# first rounding
h1 = f64(phase1[s]) / 128.0
a  = (k - floor(k)) + h1
a  = a - rint(a)
p  = p - a*q1

# second rounding
h2 = f64(phase2[s]) / 128.0
b  = p * (T / (G*Q2))
b  = (b - floor(b)) + h2
b  = b - rint(b)
p  = p - ((b*G)*Q2) / T
k  = k + h1
u  = p + b*q2
w  = u/q2 + h2

# corrections close to a rounding threshold
odd   = 1.0 if floor(k) is odd else -1.0
moved = k + (f64(jump1[s]) + f64(jump1[S+s])*odd) / 1024.0
turn  = rint(moved) - rint(k)
k = moved
w = w + turn*(q1/q2)
b = w - rint(w)
p = (u + turn*q1) - b*q2
p = p + (rint(w + f64(jump2[s])/1024.0) - rint(w))*q2

# result
p = p + f64(jump3[s])/1024.0
centre = rint(p)
zone = min(trunc(|p - centre| * 12.0), 5)
side = -1 if p < centre else 1
b = w - rint(w)
if |b| > 0.49:
    zone = 6
    side = 1 if b > 0 else -1
a = k - rint(k)
distance = (0.5 - |a|) * Q1
if distance < 1.0:
    zone = 7 + min(trunc(distance*4.0), 3)
    side = 1 if a > 0 else -1
pred = to_i64(centre) mod steps      # 0 <= pred < steps
```

The last test wins over the one before it. `p - ((b*G)*Q2)/T` in the second rounding is not the same as
`p - b*q2`, because it rounds in another order.

The arrays residual 0 to 10 hold the slots of zones 0 to 10. Each covers the slots of its zone in row order,
slot 0 to 9 within a row, over the whole file. Then

```
c35[i][c] = f32(f64((pred + side*residual) mod steps) / f64(steps))
```

The sum and the remainder are integers.

## 5.11 injection

c33 is the distance to the last charge injection in pixels, an f32 per slot. The injections recur every 2000
pixels. This stream uses c6, c35 (called `part` here), c32, c2 and `error_al` of 5.3. A *cell* is a slot of
a row and has the number `10*i + c`.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| flips | `array(u32)` | any | Cells whose presence differs from the expected one, increasing |
| absent | `array(u32)` | absent cells | Words of the absent cells, in cell order |
| base | `array(i16)` | 10 K | Start per clock group and slot, group by group |
| correction | `array(i16)` | present cells | In cell order |
| error 0 to 4 | 5 × `array(i32)` | present cells of the zone | Errors of the word, by zone |

**Presence.** A cell is expected to be present if `c > 0` and `error_al[i][c]` is finite. Each number in
`flips` inverts the flag of that cell. The other fields use the flags after this step. Each absent cell
takes its word from `absent`.

**Clock fit.** The reader fits a clock per slot of 2^39 ns to c35. It uses all rows and slots. `slot`, `S`
are those of 5.10. All values are f64. A sum over rows starts at 0.0 and adds one number per row, in row
order.

```python
origin[i] = (c6[i][0] >> 39) << 39
pixels[i][c] = f64(c6[i][c] - origin[i]) / PIXEL_TIME
x[i][c]      = f64(c6[i][c] - origin[i]) * 1e-9
number[g]    = f64(10 * number of rows in slot g)
start[g]     = pixels[r][0] - f64(part[r][0])             # r is the first row of slot g
y[i][c]      = (pixels[i][c] - f64(part[i][c])) - start[slot[i]]
y[i][c]      = y[i][c] - rint(y[i][c])

xm[g] = (sum over rows of sum10(x[i])) / number[g]
ym[g] = (sum over rows of sum10(y[i])) / number[g]
d[i][c]   = x[i][c] - xm[slot[i]]
top[g]    = sum over rows of sum10(d[i][c]*y[i][c]  for c in 0 .. 9)
bottom[g] = sum over rows of sum10(d[i][c]*d[i][c]  for c in 0 .. 9)
slope[g]  = top[g] / max(bottom[g], 1e-12)
zero[g]   = fmod_floor((start[g] + ym[g]) - slope[g]*xm[g], 1.0)
phase[i][c] = (pixels[i][c] - zero[slot[i]]) - slope[slot[i]]*x[i][c]
```

**Exact value.** For each row, `offset` is -1.0, -0.35, 1.6 or 4.3 if 0, 1, 2 or 3 entries of `GRID_CHANGES`
are less than `c6[i][0]`. `origin1` below comes from AF1, not from the SM. With `gate = c32[i][c]` in all
ten slots, slot 0 included:

```python
origin1 = (c6[i][1] >> 39) << 39
q = phase[i][c]
q = q - rint(q - f64(part[i][c]))
q = q + offset/PIXEL_TIME
whole    = to_i64(rint(f64(c6[i][c] - origin1)/PIXEL_TIME - q)) + GATE_PIXELS[gate]
fraction = q + GATE_PHASE[gate]
```

The clock groups are `group = rank((c6[:, 1] >> 39)*8 + ((c2 >> 12) & 7))`. K is their number. For each
present cell:

```python
W = whole + base[10*group[i] + c] + correction          # i64
X = fmod_floor(f64(W mod 2000) + fraction, 2000.0)
centre = f32(X)
delta  = (X - f64(centre)) * PIXEL_TIME
side   = 1 if delta >= 0 else -1
margin = f64(spacing(centre))*(PIXEL_TIME*0.5) - |delta|
zone   = number of entries of (0.5, 1.0, 2.0, 4.0) that are < margin
c33    = from_bits(bits(centre) + error*side)           # i32, wraps
```

The arrays error 0 to 4 hold the present cells of zones 0 to 4, each in cell order.

## 5.12 centroid_error

c19 is an f32 per slot. Its present cells are those of the mask `m`. This stream uses c28 (`error_al`), `m`,
c32, c2, c6, c34, the magnitude c30 and c9 spread over all rows by `valid_rows` (`zeta`).

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| absent | `exceptions` | cells with m = 0 | Words of the absent cells in cell order. The expected word is 0x7FC00000 |
| scale | `array(i32)` | 3 C | Coefficients: C of term 0, C of term 1, C of term 2 |
| slot 0 to slot 9 | see below | | One part per slot. A slot without a true `m` has no part at all |

The positions in `exceptions` count the absent cells only: 0 is the first cell with m = 0.

The part of slot c has these fields. J is the number of rows with `m[i][c]` = 1:

| Field | Type | Count | Present |
| --- | --- | --- | --- |
| new | `bools` | V, the number of variance groups | Slots 1 to 9 |
| shared | `array(f32)` | number of ones in `new` | Slots 1 to 9 |
| difference | Standard: `array(i32)`. Max: `adaptive` | J | All slots |

The stream ends after the last part.

**Inputs in Max.** Max passes the along-scan grid of 9.2. `refine` of that grid turns c28 into `error_al` as
f64, the value before its last rounding, and gives a flag `ambiguous` per cell. In Standard, `error_al` is
c28 itself. Everything else up to the residuals is the same.

**Classes.**

```python
group[i] = (c2[i] >> 12) & 15
G[i]     = clip(clip(to_i64(floor(g)), 0, 22), 7, 20)   # g = c30[i], 18.0 if it is NaN
gate[i][c] = clip(c32[i][c], 0, 15)
```

The order matters for magnitudes that no star has. In Standard, `floor(g)` goes through `to_i64`, so an
infinite magnitude or one of 2^63 and more gives G = 7. In Max, magnitudes of 2^63 and more are outside the
format.

**Scale.** All values are f64. Let Z be the rows with `m[i][0]` = 1, in row order, and
`z[i] = nan_to_num(f64(zeta[i]))`.

```python
rad(x)  = x * 0.017453292519943295
cosine  = 1.0 - 0.5*(rad(z)*rad(z))
period  = rank(c6[i][0] // 10^12)                              # over the rows of Z; C is the number of periods
u       = f64(c6[i][0] mod 10^12) / 1e12 - 0.5
mean    = (group_sum of u per period) / f64(number of rows in the period)
term    = (1.0, (u - mean)*25.0, z)
total   = (term[0]*f64(scale[period]) + term[1]*f64(scale[C + period])) + term[2]*f64(scale[2*C + period])
s[i]    = cosine * (1.0 + (1e-7*total)/128.0)                  # rows of Z
s[i]    = 1.0                                                  # all other rows, without the cosine
```

`group_sum` adds in the order of the rows, from 0.0.

**Expected value.** Take the rows with `m[i][c]` = 1 in row order. For each:

```python
x = nan_to_num(f64(error_al[i][c]))
if c == 0:
    k = s[i]
else:
    dt = f64(c6[i][c] - c6[i][0]) * 1e-9
    dz = nan_to_num(((f64(c34[i])*dt)*0.1768) / 3600.0)
    k  = s[i] * (1.0 - rad(f64(zeta[i]))*rad(dz))
```

In slot 0 the expected value is `v = x*k`. In the other slots a variance is added, one per group of rows:

```python
q    = c6[i][c] // 10^13
kind = (group[i]*16 + gate[i][c])*24 + G[i]
key  = kind*(max(q) - min(q) + 1) + q - min(q)          # max and min over the J rows
```

Sort the rows by `key` with a stable `argsort`. Each run of equal keys is a variance group. V is their
number, and `new` and `shared` follow this order. The variance of a group is
`shared[(number of ones in new up to and including this group) - 1]`. The first flag is always 1.

```python
v = sqrt(max(0.0, x*x + f64(variance))) * k
```

**Residuals, both levels.**

```python
P    = f32(v)
step = f64(spacing(P))
side = 1 if v >= f64(P) else -1
near = |(v - f64(P)) / step|
ratio = |(f64(spacing(f32(x)))*x) / (max(v, 1e-9)*step)|
```

**Residuals in Standard.** The differences are not in row order. Rows whose exact value lies far from a
rounding boundary come last. The J rows are numbered 0 to J-1 in row order, and `order[p]` is such a number:

```python
ratio = clip(ratio, 0.01, 3.0)
key   = to_i32(rint(nan_to_num((0.5 - near) / sqrt(ratio*ratio + 0.01)) * 32.0))
order = argsort(key)
j = order[p]                                             # for p in 0 .. J-1
c19[row of j][c] = from_bits(bits(P[j]) + difference[p]*side[j])
```

**Residuals in Max.** The differences are in row order. They come from `adaptive(128, a0, a1, a2, a3)` with
four contexts:

```python
ratio  = ratio * (1.0 if ambiguous[i][c] else 0.0)
clipped = clip(ratio, 0.01, 3.0)
margin = (0.5 - near) / sqrt(clipped*clipped + 0.01)
a  = clip(rint(nan_to_num(margin)*32.0), -24, 167) + 24
b  = min(bit length of the number of rows in the variance group, 15)      # 0 in slot 0
a0 = a
a1 = 24*b + a // 8
a2 = clip(rint(nan_to_num(ratio)*8.0), 0, 31) + 32*(1 if ambiguous[i][c] else 0)
a3 = 16*b + G[i] - 7
c19[i][c] = from_bits(bits(P) + difference*side)
```

The bit length of 1 is 1, of 2 and 3 it is 2, of 4 to 7 it is 3. `ratio` in `a2` is the value before the
clip. The scale of the coder is 128 for all values. Each slot has its own adaptive stream, which starts from
fresh probabilities. In both levels the word arithmetic is i32 and wraps.

## 5.13 angles

`plain_angles(t, ra, dec, mask)` reads this stream and returns an f64 array of shape [n, 10] in degrees.
`mask` is any array of flags of the same shape. In Standard it is `m`, and the result is c8. Cells outside
the mask hold the NaN 0x7FF8000000000000.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| first | `array(f64)` | level 0 | Values |
| words 1 to 9 | 9 × `array(i64)` | levels 1 to 9 | Differences between words |

List the cells of the mask row by row and sort them by their time `t[i][c]` with a stable `argsort`. This
gives M samples. Sample `a` has a time `T[a]` and a row `R[a]`. `east` and `north` are the `tangent_axes` of
each row.

Level 0 holds the samples 0, 512, 1024 and so on. Level q = 1 to 9 has the stride `S = 512 >> q`, that is
256, 128, ..., 1. It holds the samples `S, 3*S, 5*S, ... < M`. A level without samples is an empty array.
All ten fields exist for every M, also for M = 0.

```python
A[0], A[512], ... = first
for q in 1 .. 9:
    S = 512 >> q
    d = words q
    for r in 0 .. len(d)-1:
        a = S + 2*S*r
        pred = scan_angle(a, r, S) if M > 24*S else 0.0
        A[a] = from_bits(bits(pred) + d[r])            # i64, wraps
result[cell of sample a] = A[a]
```

With `pred = 0.0` the difference is the word of the value itself.

**Prediction.** The scan direction of a decoded sample is the vector

```python
s, c = sincos(A[a] * DEG2RAD)
W[a] = (east[R[a]][i]*s + north[R[a]][i]*c  for i in 0, 1, 2)
```

The function below fits a spin axis that moves as a cubic in time to twelve samples around the target. All
of them belong to earlier levels:

```python
def scan_angle(a, r, S):
    jb = min(max(r - 5, 0), (M-1)//(2*S) - 11)
    b[k] = 2*S*(jb + k)                       for k in 0 .. 11        # sample numbers
    p, q = east[R[a]], north[R[a]]

    d[k] = f64(T[b[k]] - T[a]) * 1e-9
    m = max(1e-6, |d[0]|, ..., |d[11]|)
    d[k] = d[k] / m

    mid = W[b[6]]
    e0 = cross(p, q)
    e1 = cross(e0, mid)
    B[k] = dot3(W[b[k]], e1)
    X[k] = dot3(W[b[k]], mid)
    Y[k] = dot3(W[b[k]], e0)
    scale = max(1e-12, |Y[0]|, ..., |Y[11]|)
    Y[k] = Y[k] / scale

    gram = 8 x 8 zeros;  rhs = 8 zeros
    for k in 0 .. 11:
        u = 1.0
        for i in 0 .. 3:
            z[2*i]   = X[k]*u
            z[2*i+1] = Y[k]*u
            u = u*d[k]
        for i in 0 .. 7:
            for j in i .. 7:
                gram[i][j] = gram[i][j] + z[i]*z[j]
            rhs[i] = rhs[i] - z[i]*B[k]
    gram[i][i] = gram[i][i] + 1e-12           for all i
    gram[j][i] = gram[i][j]                   for j > i
    g = solve(gram, rhs)

    g1 = g[1] / scale
    v = ((e1[i] + g[0]*mid[i]) + g1*e0[i]     for i in 0, 1, 2)
    pred = atan2(dot3(v, q), -dot3(v, p)) * RAD2DEG
    return pred if it is finite else 0.0
```

The sums start at 0.0. The third component of `east` is 0.0 and takes part in all products.

## 5.14 zeta

c9 is an f32 per valid transit, in degrees. Only Standard uses this stream. It uses c6, c8, c3, c4 and `m`.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| first | `array(f32)` | pass 0 | Values |
| words 1 to 7 | 7 × `array(i32)` | passes 1 to 7 | Differences between words |

**Time line.** For each valid transit, in row order, let `k = central_ccd(m[i])`. Its time is `c6[i][k]` and
its angle is `c8[i][k]`. Sort the valid transits by this time with a stable `argsort`. Position p in this
order has the row `i`, the time `T[p]` and the angle `angle[p]`. The number of positions is nv. The value at
position p is `y[p]`, an f32.

**Frames.** For each position:

```python
east, north = tangent_axes(c3[i], c4[i])
star = cross(east, north)
s, c = sincos(angle[p] * DEG2RAD)
w    = (east[a]*s + north[a]*c  for a in 0, 1, 2)
pole = cross(star, w)
```

When `y[p]` is known, the spin axis at this position is

```python
s, c = sincos(f64(y[p]) * DEG2RAD)
axis[p] = (pole[a]*c + star[a]*s  for a in 0, 1, 2)
```

**Passes.** They are those of `halving(nv)`:

```python
first pass: y[j] = array(f32)
other passes, with d = array(i32):
    dt = f64(T[h] - T[l])
    a  = f64(T[j] - T[l]) / dt if dt > 0 else 0.0
    x[b] = axis[l][b] + (axis[h][b] - axis[l][b])*a     for b in 0, 1, 2
    norm = max(sqrt(dot3(x, x)), 1e-12)
    x[b] = x[b] / norm
    s = clip(0.0 + dot3(star[j], x), -1.0, 1.0)        # never -0.0
    pred = atan2(s, sqrt(1.0 - s*s)) * RAD2DEG
    y[j] = from_bits(bits(f32(pred)) + d[j])
```

`axis` of the positions of a pass is computed after the pass. Finally `y[p]` goes to the place of its
transit in c9.

## 5.15 observer

This stream holds c7, c10 and c11, each an f32 per valid transit. Only Standard uses it. The three values
are the position of Gaia, seen in the frame of the star and the scan.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| error 0 | `array(i32)` | nv | Differences between words of c7 |
| error 1 | `array(i32)` | nv | The same for c10 |
| error 2 | `array(i32)` | nv | The same for c11 |

The three arrays are in row order of the valid transits, not in the order of the passes.

The time line is that of 5.14. Each position has a frame `F = scan_frame(angle[p], c3[i], c4[i])`: `F[0]` is
the line of sight, `F[1]` along scan, `F[2]` across scan. The units are `U = (499004783836.1564, 1.0, 1.0)`.
The first is the light travel time of one astronomical unit in ns, word 0x425D0BC02F370A02. It is not `UNITS[2]` of 7.1, which is one unit in the last place larger.

```python
for each pass (j, l, h) of halving(nv):
    for each j:
        if first pass:
            word[r] = 0                                     for r in 0, 1, 2
        else:
            a = f64(T[j] - T[l]) / f64(max(T[h] - T[l], 1))
            x[b] = place[l][b] + (place[h][b] - place[l][b])*a      for b in 0, 1, 2
            word[r] = bits(f32(dot3(F[r], x) * U[r]))
        y[j][r] = from_bits(word[r] + error r of the transit at j)
    for each j:
        X[r] = f64(y[j][r]) / U[r]
        place[j][b] = (F[0][b]*X[0] + F[1][b]*X[1]) + F[2][b]*X[2]
c7, c10, c11 = y[.][0], y[.][1], y[.][2]                    # put back into row order
```

In the first pass the difference is the word of the value itself.

## 5.16 Checks a reader should make

- The pattern of the mask has n values, `rows` n bytes and `gates` 10 n bytes. Every gate that 5.11 uses is
  at most 12.
- Every `array` has the count given in its table. The arrays of the bands and zones fit the number of rows
  or cells that the prediction puts there.
- The mode of the rate is at most 4.
- Numbers in `flips` are less than 10 n. Positions in `exceptions` are less than the number of absent cells.
- In 5.10, `clock` has 16 S bytes and `fine` ceil(n/8) bytes.
- In 5.12, `new` has V flags and starts with 1. No bytes are left in the blob after the last slot.
- In each section, the next stream starts exactly after the last field.
