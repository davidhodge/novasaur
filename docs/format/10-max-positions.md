# 10. Max: positions

This stream restores two columns, `c16` (centroid_pos_al) and `c18` (calculated_pos_ac). Both are
f64 and in milliarcseconds (mas).

The original software calculated both values of a slot from one direction vector with three f64
components: gnomonic coordinates about the reference position of the source, turned by the scan
angle. This stream stores the vector, as integer steps of its components from the reference
direction. A reader repeats the calculation (10.5.3) and gets both values, usually with all their
bits. The few values that no vector gives carry an exception (10.9.5).

The reader predicts each vector and decodes the difference. Every prediction must be exact to the
last bit, because it steers the adaptive coder.

## 10.1 The stream

The stream is one `blob` of the packet. Chapter 1 gives its place. `S` is the number of runs of
equal `c1` (source_id) in file order: `start, star = runs(c1)`. `star[i]` is the run of row `i` and
`start[s]` the first row of run `s`. A source that appears in two separate runs counts twice.

The blob holds these fields, one after the other, with nothing between them and nothing after the
last one:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `coarse` | `array(f32)` | 3 S | Source model: two components of proper motion, parallax (10.3.3) |
| `lower` | `array(i64)` | 3 S | Lower digits of `coarse`, in steps of 2^-28 |
| `offset` | `array(i64)` | 2 S | Offset of the reference position, in steps of 2^-54 rad |
| `radial` | `array(i64)` | S | Relative change of the distance, in steps of 10.3.4 |
| `nudge` | `array(i16)` | 2 S | Last-bit steps of the reference angles (10.5.2), -1 to 1 |
| per detector | 3 `blob`s | up to 10 times | Streams A, B and C, see below |
| `odd16` | `oddnans` | | Words of `c16` in absent slots |
| `odd18` | `oddnans` | | Words of `c18` in absent slots |

Arrays with several values per run are stored component by component. The first S values belong to
component 0 of runs 0 to S-1, the next S values to component 1, and so on.

The detectors follow in this order of slots:

```
ORDER = 5, 4, 3, 2, 1, 6, 7, 8, 9, 0
```

A slot is *present* if its `c8` is finite. A detector without any present slot in the file has no
blobs and is skipped. It changes no state. Every other detector has exactly three blobs:

| Stream | Coder | Values |
| --- | --- | --- |
| A | First network (10.7) | One integer `n1` per sample |
| B | Second network (10.7) | One integer `n2` per *measured* sample. Empty blob if there are none |
| C | Direction coder (10.8, 10.9) | What is left of each vector, one sample after the other |

A *sample* is a present slot of the current detector. The samples of every detector are coded in the
order of time (10.4.1).

## 10.2 Inputs and notation

These values are known before this stream is decoded:

| Name | Type | Meaning |
| --- | --- | --- |
| `c2`, `c6` | i64 | transit_id per row, times per slot |
| `c8` | f64 | Scan angle per slot, degrees, NaN if absent |
| `c7`, `c9`, `c10`, `c11` | f32 | Per row, spread over all rows, NaN in rows without a present slot |
| `c28`, `c29`, `c33`, `c35`, `c36` | f32 | Per slot |
| `c32` | i32 | Gate per slot |
| `c34` | f32 | Across-scan rate per row |
| `c3`, `c4` | f64 | Reference position per row, degrees |
| `c14`, `c30` | f32 | Color and magnitude per row. Without nulls (4.4), but a value can be NaN |
| `c31` | i32 | g_class per row, 0 to 3 |
| `spin_al` | f64 | Along-scan position per slot from 8.6, mas, NaN where the model gives none |
| `mapper_shift` | f64 | Across-scan shift per row for slot 0, from 8.6, mas |

All arithmetic is in f64 unless the text says f32. Integers and f32 values are converted to f64
before they enter an f64 operation. Differences of times are taken in i64 and then converted. Arrays
with an index `i` hold one value per row, with `i, c` one value per row and slot.

```
def num(x, d=0.0):                            # x: f64
    return d if x is NaN else nan_to_num(x)   # infinities become the largest finite values

def tame(x):
    return x if abs(x) < 1e17 else 0.0        # NaN gives 0.0
```

`clip`, `spacing`, `exponent`, `rint` and the other small functions are those of 3.3. Divisions by
zero give infinities or NaN, as in IEEE 754. The conversions `i64(x)`, `i32(x)` and `trunc(x)` of
this chapter drop the fraction. Values outside the range of the type give its nearest limit, and NaN
gives 0. This differs from `to_i64` of 3.3. It matters only for files with absurd positions. Sums of
integers wrap in 64 bits.

| Constant | Value | Meaning |
| --- | --- | --- |
| `U` | 2^-53 = 1.1102230246251565e-16 | Unit of the coordinates, rad |
| `MAS` | 206264806.2470964, word 41a896b3cc7e836b | mas per rad, as in 5.1. Not `MASRAD` of 7.1, whose last bit differs |
| `PER_MAS` | 43668134.27178049 | `1.0 / (MAS * U)`, units per mas |
| `RAD2DEG` | 57.29577951308232 | |
| `AU_S` | 499.0047838361564, word 407f301398373d75 | Light time of one astronomical unit, s, as in 6.4.2. Not `LIGHT` of 7.1, see below |
| `AU32` | f32 499004768256.0 | `AU_S * 1e9` rounded to f32 |
| `YEAR_S` | 31557600.0 | |
| `SCAN_RATE` | 5.995565e-05 | mas per ns |
| `SUN` | 1.97412574e-8 | |
| `BIN` | 16384.0 | Step of `n1` for measured samples, in `U` |

`LIGHT` of 7.1 (499.00478383615643, word 407f301398373d76) is one unit in the last place larger than
`AU_S`. Do not exchange them. `AU32` is the same for both, but the functions of 6.4 that this
chapter calls use `AU_S` in f64. A wrong last bit there spoils some files and leaves others intact,
so the mistake is easy to miss.

Coordinates of a direction appear in two units: mas, and `U`. One mas is `PER_MAS` units.

## 10.3 Source model

The calculated across-scan position follows from six numbers per run: proper motion (2), parallax,
an offset of the reference position (2) and a relative change of the distance.

### 10.3.1 Refined parallax factors

The f32 parallax factors `c10` and `c11` are too coarse. All rows of a passage share one position of
Gaia, which gives better values. The results `fac_al[i]` and `fac_ac[i]` are f64.

```
PICK = 5, 4, 3, 6, 2, 7, 1, 8, 9, 0

fac_al, fac_ac = NaN for all rows
for rows i with a present slot:
    fac_al[i], fac_ac[i] = f64(c10[i]), f64(c11[i])
    x[i] = (f64(c7[i] / AU32), f64(c10[i]), f64(c11[i]))      # the division is in f32

rows = the rows with a present slot and three finite numbers x[i], in file order
if rows is empty: stop
for i in rows:
    k     = the first slot in the order of PICK that is present
    T[i]  = c6[i, k]
    b[i]  = scan_frames(c8[i, k], c3[i], c4[i])               # vectors b[i][0], b[i][1], b[i][2]
sort rows by T, stable
```

`scan_frames` gives the line of sight, the along-scan axis and the across-scan axis of a row, each
as three f64 components. It is defined in 5.2.

From here on, `rows` has the sorted order. A new group starts at the first row and at every row
whose `T` exceeds the `T` of the row before by more than 500000000000 ns. The groups are numbered
from 0. `g` is the group of a row, `first[g]` the first row of a group, `count[g]` its number of
rows as f64. All `group_sum`s run in the sorted order. From here on, `x[d]` is component `d` of the
triple `x` of a row, and `b[j][d]` component `d` of its vector `j`.

```
z      = f64(T - T[first[g]]) * 1e-9
z      = z - (group_sum(g, z) / count)[g]
z      = z / 100.0 if count[g] > 30 else 0.0
P      = (1.0, z, z * z)                                       # per row
G[a,b] = group_sum(g, P[a] * P[b])      for a, b in 0..2       # one 3 x 3 matrix per group
G[a,a] = G[a,a] + 1e-9

for d in 0, 1, 2:
    y      = x[0] * b[0][d] + x[1] * b[1][d] + x[2] * b[2][d]
    q      = solve(G, (group_sum(g, P[0] * y), group_sum(g, P[1] * y), group_sum(g, P[2] * y)))
    fit[d] = q[g][0] + q[g][1] * P[1] + q[g][2] * P[2]

for j in 1, 2:
    f    = fit[0] * b[j][0] + fit[1] * b[j][1] + fit[2] * b[j][2]
    half = f64(spacing(abs(f32(x[j])))) * 0.51
    f    = min(max(f, x[j] - half), x[j] + half)
    store f in fac_al (j = 1) or fac_ac (j = 2) of the row
```

`spacing` is taken in f32.

### 10.3.2 Geometry of the transits

`transit_motion` is defined in 6.4.3 and the anchor in 6.4.4. Here they get all rows of the file at
once, so the clusters of 6.4.3 run through the whole file. The arguments are the angles `c8`, the
times `c6`, the source `c1`, the position `c3`, `c4`, the refined factors `fac_al` and `fac_ac`
(f64, in place of `c10` and `c11`), the correction `c7`, the field angle `c9` and the rate `c34`.
All products with a factor are in f64, also in the term `lens`.

```
m         = transit_motion(...)                 # growth, moved, tilt, drift, speed, curve per row
a[i]      = anchor of row i                     # slot 5 if present, else the lowest present slot of 1..9, else 1

turn[i,c]  = (m.drift[i] * f64(c6[i,c] - c6[i,4])) * 1e-9
bend[i,c]  = m.tilt[i] - turn[i,c] * m.speed[i]
curve[i]   = m.curve[i]
sn, cs     = sincos(num(c8[i,c]) * DEG2RAD)
sx, cx     = sincos(c8[i,c] / RAD2DEG)          # NaN for absent slots
years[i,c] = num((f64(c6[i,c]) + f64(c7[i])) / 3.15576e16 - 7.5)
```

The two pairs of sine and cosine can differ in their last bits, because the angle is converted in
two ways.

### 10.3.3 Coefficients

```
coef[s,k]  = f64(coarse[k*S + s]) + f64(lower[k*S + s]) * 2^-28         for k in 0, 1, 2
off[s,k]   = f64(offset[k*S + s]) * 0.5                                 for k in 0, 1
```

`full_forecast` of 6.4.10 gives the along-scan and across-scan offsets `fal`, `fac` of every slot in
mas. It gets the same rows as `transit_motion` and `coef` in place of the model `F` (f64). Then,
with `s = star[i]`:

```
ds         = f64(c6[i,c] - c6[i,a[i]]) * 1e-9
mot        = (coef[s,0] * cx[i,c] + coef[s,1] * sx[i,c]) / YEAR_S
drift      = ds * (m.growth[i] * mot + coef[s,2] * m.moved[i])
base[i,c]  = num(fac[i,c] + drift)
pal[i,c]   = fal[i,c]
```

`pal` is finite in absent slots too, because a turn that is not finite counts as 0 (6.4.2, 6.4.10).
The only exception is a row in which slot 5 is absent, another slot of 1 to 9 is present, and `c7`,
`c10` or `c11` is not finite. There `pal` can be NaN, and the `num` of 10.3.5 and 10.4.3 replaces
the result.

### 10.3.4 Radial term

The step of `radial` depends on the largest `abs(years * base)` of a run:

```
top[s]   = maximum over the rows i of run s and all slots c of
           (abs(years[i,c] * base[i,c]) if slot (i,c) is present else 0.0), at least 0.0
v        = 0.5 / (max(top[s], 1e-3) * PER_MAS)
step[s]  = 2^exponent(v)
rad[s]   = f64(radial[s]) * step[s]

pac[i,c] = base[i,c] * (1.0 - rad[s] * years[i,c])
           + (cs[i,c] * off[s,0] + sn[i,c] * off[s,1]) / PER_MAS
```

So `step` is the smallest power of two that is larger than `v`.

### 10.3.5 Across-scan position for an along-scan position

`across` gives the calculated across-scan position in mas if the along-scan position is `al`, also
in mas:

```
def across(i, c, al):
    d = al - pal[i,c]
    return num(pac[i,c] + (bend[i,c] + curve[i] * d) * d)
```

## 10.4 Prediction of a sample

### 10.4.1 Values per row

```
ref[i]   = c6[i,5] if slot 5 is present, else c6 of the first present slot (0, 1, ..., 9), else c6[i,0]
order    = argsort(ref)                                                 # stable
bright   = c31[i] < 2
group[i,c] = 2 if c32[i,c] > 0 else 1 if bright else 0                  for c = 1..9
group[i,0] = 1 if bright else 0
```

The samples of detector `c` are the rows `i` of `order`, in that order, whose slot `c` is present.

The deflection of light by the Sun shortens the vectors. `rho0[i]` is the expected change of the
length in `U`. It uses the stored f32 columns, not the refined factors:

```
x  = (num(f64(c7[i] / AU32)), num(f64(c10[i])), num(f64(c11[i])))       # the division is in f32
d2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
d  = sqrt(max(d2, 0.25))
co = clip(-x[0] / d, -0.99, 0.99)
q  = SUN / d
rho0[i] = -0.984 * 0.5 * (q * q) * ((1.0 + co) / (1.0 - co)) / U        # 0.0 in rows without a present slot
```

### 10.4.2 State

What the decoded detectors say about the next one is kept per row. All values except `have` are f64
and start at 0:

| Name | Meaning |
| --- | --- |
| `cnt[i]` | Number of decoded samples of slots 1 to 9 |
| `mac[i]` | Mean deviation across the scan, in `U` |
| `mrad[i]` | Mean radial deviation, in `U` |
| `last[i]` | Last decoded `c16`, mas |
| `have[i]` | Slot of `last[i]`, an integer, -1 before the first one |
| `hist[c][i]` | Scaled along-scan deviation in detector `c`. Exists once detector `c` is decoded |
| `side[c][i]` | The same across the scan |

### 10.4.3 Guess

For a sample `i` of detector `c`, the reader calculates seven numbers. They depend only on the state
that the detectors before left behind.

```
al    = spin_al[i,c]
model = al is finite
if not model:
    if have[i] >= 0: al = num(last[i] + SCAN_RATE * f64(c6[i,c] - c6[i,have[i]]))
    else:            al = num(pal[i,c])
g     = group[i,c] if model else 3
seen  = c == 0 or bright                                                # the sample is "measured"
e28   = clip(num(f64(c28[i,c]), 1.0), 1e-3, 1e3)
e29   = clip(num(f64(c29[i,c]), 0.1), 1e-3, 1e3)
k     = cnt[i]

kappa = num(bend[i,c] + 2.0 * curve[i] * (al - pal[i,c]))
ac    = across(i, c, al) * PER_MAS + mac[i] * (k / (k + (1.0 if bright else 0.05)))
if c == 0: ac = ac + mapper_shift[i] * PER_MAS
rho   = rho0[i] + mrad[i] * (k / (k + 1.4))
if   not model: w = 100.0
elif c == 0:    w = e28 * 0.25
else:           w = (0.01, 0.05, 0.2)[g]
sal   = w * PER_MAS
if seen:        sac = e29 * 0.5 * PER_MAS
else:           sac = 1.0 if k > 0 else 3.0
```

`2.0 * curve[i] * (...)` is evaluated from the left, as everywhere. The guess `e` of the sample is

| Field | Value | Meaning |
| --- | --- | --- |
| `e.al` | `al * PER_MAS` | Along-scan position, `U` |
| `e.ac` | `ac` | Across-scan position, `U` |
| `e.rho` | `rho` | Radial coordinate, `U` |
| `e.kappa` | `kappa` | Change of the across-scan position per along-scan position |
| `e.sal` | `sal` | Spread along the scan, `U` |
| `e.sac` | `sac` | Spread across the scan, `U` |
| `e.srho` | 1.0 | Radial spread, `U` |

### 10.4.4 Contexts of the direction coder

```
if c > 0: kind = 0 if not bright else 2 if g == 2 else 1
else:     kind = 4 if bright else 3
if kind == 0: class = min(trunc(k), 5) * 6 + min(trunc(sn[i,c] * sn[i,c] * 6), 5)
else:         class = 35 + kind
```

`kind` is 0 to 4 and `class` 0 to 39. A sample is measured (`seen`) exactly if `kind > 0`. In
`kind`, `g` is the value of 10.4.3, so a gated sample without a model has kind 1.

## 10.5 Direction vectors

### 10.5.1 Sine and cosine of the original software

The geometry of the vectors does not use `sincos` of Chapter 3. The original software ran on x86-64
with Java 8. Its sine and cosine are correctly rounded up to pi/4 and those of fdlibm 5.3 above.
`sincos87(x)` repeats them. Let `hx` be the upper 32 bits of the f64 word of `x` with the sign bit
cleared.

- If not `abs(x) < 1e5`, both results are NaN.
- If `hx <= 0x3fe921fb`, `rounded(x)` gives the results.
- Else `n, a, b = reduce(x)`, `s = k_sin(a, b)`, `c = k_cos(a, b)`. With `n & 3` (two's complement)
  equal to 0, 1, 2, 3 the results (sine, cosine) are `(s, c)`, `(c, -s)`, `(-s, -c)`, `(-c, s)`.

**Double-double arithmetic.** A pair `(h, l)` stands for the sum of two f64.

```
def two_sum(a, b):  s = a + b; t = s - a;  return (s, (a - (s - t)) + (b - t))
def quick(a, b):    s = a + b;             return (s, b - (s - a))
def split(a):       t = 134217729.0 * a; h = t - (t - a);  return (h, a - h)
def two_prod(a, b):
    p = a * b;  x, y = split(a);  u, v = split(b)
    return (p, ((x * u - p) + x * v + y * u) + y * v)
def add(a, b):
    s = two_sum(a[0], b[0]);  t = two_sum(a[1], b[1])
    r = quick(s[0], s[1] + t[0])
    return quick(r[0], r[1] + t[1])
def mul(a, b):
    p = two_prod(a[0], b[0])
    return quick(p[0], p[1] + (a[0] * b[1] + a[1] * b[0]))
def div(a, b):                                          # b: one f64
    q = a[0] / b;  p = two_prod(q, b)
    return quick(q, ((a[0] - p[0]) - p[1] + a[1]) / b)
```

**Small arguments.** The Taylor series in double-double:

```
def rounded(x):
    x2 = two_prod(x, x)
    s = t = (x, 0.0)
    c = u = (1.0, 0.0)
    for i in 1, 2, ..., 13:
        n = f64(2 * i)
        u = div(mul(u, x2), (n - 1.0) * n);  u = (-u[0], -u[1]);  c = add(c, u)
        t = div(mul(t, x2), n * (n + 1.0));  t = (-t[0], -t[1]);  s = add(s, t)
        if abs(u[0]) < 1e-36: break
    return s[0] + s[1], c[0] + c[1]
```

**Large arguments.** `k_sin` and `k_cos` are the kernels of fdlibm with the second argument as the
tail:

```
def k_sin(x, y):
    if abs(x) < 7.450580596923828e-09: return x
    z = x * x;  v = z * x
    r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)))
    return x - ((z * (0.5 * y - v * r) - y) - v * S1)

def k_cos(x, y):                                        # hx: upper word of abs(x)
    if hx < 0x3e400000: return 1.0
    z = x * x
    r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))))
    if hx < 0x3fd33333: return 1.0 - (0.5 * z - (z * r - x * y))
    q = 0.28125 if hx > 0x3fe90000 else the f64 with upper word hx - 0x00200000 and lower word 0
    h = 0.5 * z - q
    return (1.0 - q) - (h - (z * r - x * y))
```

| | | | |
| --- | --- | --- | --- |
| S1 | -1.66666666666666324348e-01 | C1 | 4.16666666666666019037e-02 |
| S2 | 8.33333333332248946124e-03 | C2 | -1.38888888888741095749e-03 |
| S3 | -1.98412698298579493134e-04 | C3 | 2.48015872894767294178e-05 |
| S4 | 2.75573137070700676789e-06 | C4 | -2.75573143513906633035e-07 |
| S5 | -2.50507602534068634195e-08 | C5 | 2.08757232129817482790e-09 |
| S6 | 1.58969099521155010221e-10 | C6 | -1.13596475577881948265e-11 |

`reduce` takes multiples of pi/2 away, with `hx` as above and `sg` = -1.0 for `x < 0`, else 1.0:

```
def reduce(x):
    if hx < 0x4002d97c:
        z = x - sg * P1;  t = P1T
        if hx == 0x3ff921fb: z = z - sg * P2;  t = P2T
        y = z - sg * t
        return int(sg), y, (z - y) - sg * t
    t = abs(x)
    n = trunc(t * 6.36619772367581382433e-01 + 0.5);  f = f64(n)
    r = t - f * P1;  w = f * P1T;  y = r - w
    if ex(y) > 16:
        q = r;  w = f * P2;  r = q - w;  w = f * P2T - ((q - r) - w);  y = r - w
        if ex(y) > 49:
            q = r;  w = f * P3;  r = q - w;  w = f * P3T - ((q - r) - w);  y = r - w
    y1 = (r - y) - w
    return (-n, -y, -y1) if x < 0 else (n, y, y1)
```

`ex(y)` is `(hx >> 20)` minus the 11-bit exponent field of `y`.

| | | | |
| --- | --- | --- | --- |
| P1 | 1.57079632673412561417e+00 | P1T | 6.07710050650619224932e-11 |
| P2 | 6.07710050630396597660e-11 | P2T | 2.02226624879595063154e-21 |
| P3 | 2.02226624871116645580e-21 | P3T | 8.47842766036889956997e-32 |

### 10.5.2 Reference direction of a run

`bits(x)` is the 64-bit word of an f64. Adding 1 to the word gives the neighbor with the larger
magnitude.

```
def star_of(s):
    ra  = the f64 with word bits(c3[start[s]] / RAD2DEG) + nudge[s]
    dec = the f64 with word bits(c4[start[s]] / RAD2DEG) + nudge[S + s]
    sa, ca = sincos87(ra);  sd, cd = sincos87(dec)
    p = (-sa, ca, 0.0)
    q = (-sd * ca, -sd * sa, cd)
    r = (cd * ca, cd * sa, sd)
    for k in 0, 1, 2:
        a = max(abs(r[k]), 1e-6)
        ulp[k] = (the f64 with word bits(a) + 1) - a
    dot = (dd_dot(p, r, 0.0), dd_dot(q, r, 0.0), dd_dot(r, r, 1.0))

def dd_dot(a, b, one):
    s = (-one, 0.0)
    for k in 0, 1, 2: s = add(s, two_prod(a[k], b[k]))
    return s[0] + s[1]
```

The additions to words wrap in 64 bits. `-sd * ca` is `(-sd) * ca`. `dot` holds what the rounded
axes lack to be orthogonal and of unit length.

### 10.5.3 From the vector to the positions

`n` is a triple of integers. The vector is `u[k] = r[k] + f64(n[k]) * ulp[k]`. The positions for the
sine `s` and cosine `c` of the scan angle are

```
def forward(u, s, c):                           # p, q, r of the star
    x = p[0] * u[0] + p[1] * u[1]
    y = (q[0] * u[0] + q[1] * u[1]) + q[2] * u[2]
    d = (r[0] * u[0] + r[1] * u[1]) + r[2] * u[2]
    a = x / d;  b = y / d
    return (a * s + b * c) * MAS, (b * s - a * c) * MAS         # c16, c18
```

This is the calculation of the original software. Its order of operations decides the last bits.

### 10.5.4 Radians of the scan angle

`th = c8[i,c]` holds degrees. The original radians are lost. Three candidates exist: `t0 = th /
RAD2DEG`, `t1` with the word of `t0` plus 1 and `t2` with the word of `t0` minus 1 (wrapping).
Candidate `j` = 1, 2 is *valid* if `t_j * RAD2DEG == th`. The functions below use

```
s, c = sincos87(th / RAD2DEG)
```

whether or not `t0 * RAD2DEG == th` holds.

### 10.5.5 Local coordinates

`coords` turns the integers into the along-scan, across-scan and radial coordinates in `U`. `steps`
is the inverse, with real-valued results.

```
def coords(n, s, c):
    d = (f64(n[0]) * ulp[0], f64(n[1]) * ulp[1], f64(n[2]) * ulp[2])
    x = (p[0] * d[0] + p[1] * d[1] + p[2] * d[2]) + dot[0]
    y = (q[0] * d[0] + q[1] * d[1] + q[2] * d[2]) + dot[1]
    z = (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) + dot[2]
    w = 1.0 + z
    return ((x * s + y * c) / w / U, (y * s - x * c) / w / U, (z + (x * x + y * y) * 0.5) / U)

def steps(al, ac, rho, s, c):
    a = al * U;  b = ac * U
    x = a * s - b * c;  y = a * c + b * s
    z = rho * U - (x * x + y * y) * 0.5
    w = 1.0 + z
    x = x * w - dot[0];  y = y * w - dot[1];  z = z - dot[2]
    return (((x * p[k] + y * q[k]) + z * r[k]) / ulp[k]   for k in 0, 1, 2)
```

The unit vectors along and across the scan are

```
ea[k] = p[k] * s + q[k] * c
ec[k] = q[k] * s - p[k] * c
```

## 10.6 Linear prediction of the components

`chain(e)` takes the guess of a sample and gives the centers and spreads of the three components in
the order `o`, in which they are coded. First comes the component that sees most of the along-scan
and least of the across-scan direction.

```
def coding_order(ea, ec):
    f(k) = abs(ea[k]) / (abs(ec[k]) + 0.2)
    a = 0
    for k in 1, 2: if f(k) > f(a): a = k
    i = (a + 1) % 3;  j = (a + 2) % 3
    return (a, i, j) if abs(ec[i]) >= abs(ec[j]) else (a, j, i)

def chain(e):
    o  = coding_order(ea, ec)
    t  = steps(e.al, e.ac, e.rho, s, c)
    for l in 0, 1, 2:
        k    = o[l];  v = U / ulp[k]
        m[l] = t[k]
        G[l] = ((ea[k] + e.kappa * ec[k]) * v * e.sal,  ec[k] * v * e.sac,  r[k] * v * e.srho)
    v1 = G[0][0] * G[0][0] + G[0][1] * G[0][1] + G[0][2] * G[0][2]
```

The center and spread of the second component, for a deviation `y1` of the first one from `m[0]`:

```
def second_part(y1):
    a = G[0];  b = G[1]
    cov = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    f = a[0] * b[1] - a[1] * b[0]
    g = a[0] * b[2] - a[2] * b[0]
    h = a[1] * b[2] - a[2] * b[1]
    return m[1] + cov / v1 * y1,  sqrt((f * f + g * g + h * h) / v1)
```

The center of the third component, for deviations `y1` and `y2` of the first two:

```
def third_part(y1, y2):
    a = G[0];  b = G[1];  d = G[2]
    X(x, y) = (x[1] * y[2] - x[2] * y[1],  x[2] * y[0] - x[0] * y[2],  x[0] * y[1] - x[1] * y[0])
    D(x, y) = x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
    c1 = X(b, d);  c2 = X(d, a);  c3 = X(a, b)
    return m[2] - (D(c3, c1) * y1 + D(c3, c2) * y2) / D(c3, c3)
```

## 10.7 The two networks

### 10.7.1 Parameters

Both networks are the `Net` of 9.3 with these parameters:

| Parameter | First network | Second network |
| --- | --- | --- |
| Features | 74 | 87 |
| Context sizes | 1, 40, 28 | 1, 40, 28 |
| Groups | 160, 81920 | 160, 81920 |
| Rate, decay | f32 0.0012, f32 7e-7 | the same |
| Hidden layers | 48, 16 | 48, 16 |
| Limit of the adaptive model | 1000 | 1000 |

A network keeps its weights, running means, past values, step count and adaptive model from one
detector to the next. Every blob has its own `RangeDecoder`. A network starts afresh twice:

- The first network at the first detector that has samples, and at slot 0.
- The second network at the first detector that has measured samples, and at slot 0.

### 10.7.2 Integers around a real center

The networks of this chapter code integers, unlike those of Chapter 9. Every sample comes with a
center `mid` and a unit `unit`, both f64.

```
def net_int(net, dec, mid, unit, f, grp, ctx):
    mu, ls = net.predict(f, grp)                                  # f32
    base   = i64(rint(mid + f64(mu) * unit))
    scale  = i32(rint((f64(ls) * 1.4426950408889634 + log2(unit)) * 256.0))
    v      = base + net.model.value(dec, scale, ctx)
    r      = f32(clip((f64(v) - mid) / unit, -60.0, 60.0))
    net.learn(r, r - mu, grp)                                     # f32 subtraction
    return v
```

The samples are decoded one after the other, and the network learns from each before the next one.

### 10.7.3 Centers and units

First network. For a sample that is not measured, `n1` is component `o[0]` of the vector. For a
measured sample, `n1` is the along-scan coordinate in steps of `BIN`.

```
if seen: mid = tame(e.al / BIN - 0.5);   unit = max(e.sal / BIN, 0.01)
else:    mid = tame(chain(e).m[0]);      unit = max(sqrt(chain(e).v1), 0.01)
```

Second network, measured samples only. `n2` is component `b` of the vector, the one that sees most
of the across-scan direction:

```
def widest(ec):
    k = 1 if abs(ec[1]) > abs(ec[0]) else 0
    return 2 if abs(ec[2]) > abs(ec[k]) else k

b    = widest(ec)
al   = (f64(n1) + 0.5) * BIN
t    = steps(al, e.ac + e.kappa * (al - e.al), e.rho, s, c)
mid  = tame(t[b])
unit = max(abs(ec[b]) * U / ulp[b] * e.sac, 0.01)
```

### 10.7.4 Contexts and groups

Both networks use the same contexts and groups for a sample:

```
fr   = (c2[i] >> 12) & 15
ctx  = (0,  g * 10 + c,  trunc(clip((m30 - 8) * 2, 0, 27)))       # m30: c30[i], 0 if NaN
cell = fr * 10 + c
grp  = (cell,  cell * 512 + (trunc(clip(c36[i,c], 0, 2047)) >> 2))
```

`g` is the group of 10.4.3, 0 to 3. A NaN in `c36` counts as 0.

### 10.7.5 Features of the first network

All features are calculated in f64 and then rounded to f32. Truth values become 0 or 1. The first 28
features depend on the row only:

| Index | Value |
| --- | --- |
| 0 | `(G - 14) / 3`, with `G = num(f64(c30[i]), 18.0)` |
| 1 | `((G - 14) / 3) * ((G - 14) / 3)` |
| 2 | `clip(G - 13, -3, 0)` |
| 3 | `(num(f64(c14[i]), 1.45) - 1.45) * 4` |
| 4 | `f64(ref[i] - lo) / f64(max(hi - lo, 1)) * 2.0 - 1.0`, with `lo` and `hi` the smallest and largest `ref` of all rows |
| 5 | `rate = num(f64(c34[i]))` |
| 6 | `zeta * 2`, with `zeta = num(f64(c9[i]))`, 0 in rows without a present slot |
| 7, 8, 9 | `c31[i] == 0`, `c31[i] == 1`, `c31[i] == 2` |
| 10 | `c31[i] >= 3` |
| 11 | `(number of present slots of the row - 9) * 0.5` |
| 12 to 27 | 1 at index `12 + fr`, else 0 |

The next 14 mark detector and group:

| Index | Value |
| --- | --- |
| 28 to 37 | 1 at index `28 + c`, else 0 |
| 38 to 41 | 1 at index `38 + g`, else 0 |

Then follow 11 features of the image, with `m = num(f64(c36[i,c]))`, `Q =
clip(abs(num(f64(c33[i,c]), 2000.0)), 0.0, 2000.0)` and `sp, cp = sincos(6.283185307179586 *
num(f64(c35[i,c])))`:

| Index | Value |
| --- | --- |
| 42 | `m * 0.001 - 1.0` |
| 43 | Square of the f64 value of feature 42 |
| 44 | `1.0 / (1.0 + Q / 20.0)` |
| 45 | `1.0 / (1.0 + Q / 150.0)` |
| 46 | `Q * 0.001 - 1.0` |
| 47, 48 | `sp`, `cp` |
| 49 | `clip(dx + rate * (f64(c6[i,c] - c6[i,5]) * 1e-9) - m, -4, 4)`, with `dx = zeta * 3600.0 / 0.1768 * 1.00048` |
| 50 | `fmod_floor(m + 113.0, 250.0) / 125.0 - 1.0`, with `fmod_floor` of 5.2 |
| 51 | `clip(log2(max(num(f64(c28[i,c]), 1.0), 1e-3)), -8, 6) * 0.5` |
| 52 | `f64(c32[i,c]) * 0.1` |

The last 21 look back at the detectors that are already decoded:

```
tot = dev = num_seen = 0.0
j = 53
for k in 5, 4, 3, 2, 1, 6, 7, 8, 9:
    h = hist[k][i] if detector k is decoded else 0.0
    feature[j]     = clip(h, -3, 3)
    feature[j + 1] = clip(h * 0.1, -3, 3)
    j = j + 2
    if detector k is decoded:
        x = clip(h, -10, 10)
        tot = tot + x;  dev = dev + abs(x);  num_seen = num_seen + (1 if h != 0 else 0)
w = max(num_seen, 1.0)
feature[71] = clip(tot / w, -3, 3)
feature[72] = log2(dev / w + 0.05) * 0.5
feature[73] = num_seen > 0
```

### 10.7.6 Features of the second network

The first 74 are the features of the first network for the same sample. `mid` and `unit` are here
those of the *first* network:

| Index | Value |
| --- | --- |
| 74 | `y1 = clip((f64(n1) - mid) / unit, -4, 4)` |
| 75 | `abs(y1)` |
| 76 | `clip(log2(clip(num(f64(c29[i,c]), 1.0), 1e-3, 64.0)), -8, 6) * 0.5` |
| 77 | `c29[i,c]` is finite |
| 78 to 86 | `clip(side[k][i], -3, 3)` for k in 5, 4, 3, 2, 1, 6, 7, 8, 9, or 0 if detector k is not decoded |

## 10.8 The direction coder

Stream C codes binary decisions, integers and slots with the `RangeDecoder` of 2.10. Every blob
starts a new `RangeDecoder`. The tables of this section are created once per file and live through
all ten detectors.

### 10.8.1 State

`exp` and `erfc` are those of 3.2.

| Name | Type | Size | Start |
| --- | --- | --- | --- |
| `cell[t][step][k]` | `p`: f32, `n`: integer | 12 x 48 x 24 | `p = 0.5`, `n = 0` |
| `weight[step]` | 3 f32 | 48 | 1, 0, 0 |
| `odd[k]` | `p`: f32, `n`: integer | 44 | `p = 0.05`, `n = 0` |
| `dens_ac[class][64]` | f32 | 40 x 64 | `density(1.3)` in every class |
| `dens_rad[class][64]` | f32 | 40 x 64 | `density(0.9)` in every class |
| `var_ac[class]` | f64 | 40 | 900.0 |
| `var_rad[class]` | f64 | 40 | 1.0 |

`density(w)` has 64 values for `k` = 0 to 63, calculated in f64 and rounded once:

```
z = (f64(k) + 0.5 - 32.0) / 4.0 / w
density(w)[k] = f32(20.0 * exp(-0.5 * z * z) / w + 0.02)
```

The fixed table `CDF` has 2049 f64 values for `i` = 0 to 2048:

```
z      = (f64(i) - 1024.0) / 128.0
CDF[i] = (1.0 - 0.01) * (0.5 * erfc(-z * 0.7071067811865476)) + 0.01 / (1.0 + exp(-z * 0.5))
```

It is the base of the distribution function `phi`:

```
def phi(z):                                             # f64
    if abs(z) < 8.0:
        x = (z + 8.0) * 128.0;  i = trunc(x)
        return CDF[i] + (CDF[i + 1] - CDF[i]) * (x - f64(i))
    t = CDF[0] * 8.0 / abs(z)
    return 1.0 - t if z > 0 else t
```

### 10.8.2 One decision

`STRETCH` and `SQUASH` are the tables of 2.11. `decide` reads one answer whose expected probability
of "yes" is `p` (f64). Everything else in it is f32.

```
def squash(t):
    x = clip(t, -12.0, 12.0) * 170.0 + 2048.0
    j = trunc(x)
    return SQUASH[j] + (SQUASH[j + 1] - SQUASH[j]) * (x - f32(j))

def adapt(q, y):                                        # q: a cell, y: 0.0 or 1.0
    q.p = q.p + (y - q.p) / (f32(q.n) + 2.0)
    q.p = clip(q.p, 0.0002, 0.9998)
    if q.n < 1000: q.n = q.n + 1

def decide(dec, set, step, p):
    s0 = STRETCH[trunc(clip(p * 4096.0, 0.0, 4095.0))]              # index calculated in f64
    k  = trunc(clip((s0 + 6.0) * 2.0, 0.0, 23.0))
    q  = (cell[0][step][k], cell[set + 1][step][k])
    w  = weight[step]
    x  = [s0, 0.0, 0.0]
    t  = s0 * w[0]
    for j in 0, 1:
        if q[j].n >= 4: x[j + 1] = STRETCH[trunc(q[j].p * 4096.0) & 4095] - s0
        t = t + x[j + 1] * w[j + 1]
    pr = squash(t)
    yes = dec.bit(min(max(trunc(pr * 65536.0), 16), 65520))
    y  = 1.0 if yes else 0.0
    d  = (y - pr) * 0.002
    for j in 0, 1, 2: w[j] = w[j] + d * x[j]
    adapt(q[0], y);  adapt(q[1], y)
    return yes
```

The sets are 0 to 10, so table 0 of `cell` is shared by all sets and table `set + 1` belongs to one
set. The weights are shared by all sets.

`flag` reads a rare event with its own probability:

```
def flag(dec, k):
    yes = dec.bit(min(max(trunc(odd[k].p * 65536.0), 16), 65520))   # f32
    adapt(odd[k], 1.0 if yes else 0.0)
    return yes
```

| Flag | Meaning of "yes" |
| --- | --- |
| 0 | No vector gives the stored positions: corrections follow |
| 1 | A neighbor of the radians was used |
| 2 | The correction is a small step of the word |
| 3 | Not used |
| 4 + class | The other two components lie in the window of 10.9.2 |

### 10.8.3 Uniform integers

`uniform(dec, width)` reads an integer from 0 to `width - 1`. Widths above 2^24 are split, the upper
part first:

```
def uniform(dec, width):
    if width <= 2^24: return dec.uniform(width)
    top = uniform(dec, (width + 2^24 - 1) >> 24)
    return (top << 24) | dec.uniform(2^24)
```

### 10.8.4 An integer with a real center

`coded_int` reads an integer with the center `m` and the spread `w`, both f64. First it learns the
side of the center, then the distance in growing strides, then it halves the last stride.

```
def coded_int(dec, set, m, w):
    w      = clip(w, 0.05, 1e16)
    origin = floor(m)
    m      = m - origin
    half   = phi((0.5 - m) / w)
    up     = decide(dec, set, 0, 1.0 - half)            # the value is above origin
    def mass(k):                                        # probability to lie k steps out or more
        z = 0.5 + f64(k) - m if up else m - 0.5 + f64(k)
        return phi(-z / w)
    ratio(a, b) = a / b if b > 1e-300 else 0.5

    stride = max(trunc(0.7 * w), 1)
    near = 0;  pn = 1.0 - half if up else half
    step = 1
    loop:
        far = near + stride;  pf = mass(far)
        if near > 2^58: break
        if not decide(dec, set, step + (12 if up else 0), ratio(pf, pn)): break
        near = far;  pn = pf
        if step >= 2: stride = stride * 2
        step = min(step + 1, 12)

    depth = 0
    while far - near > 1 and f64(far - near) > 0.1 * w:
        mid = near + (far - near) // 2;  pm = mass(mid)
        if decide(dec, set, 25 + depth, ratio(pm - pf, pn - pf)): near = mid;  pn = pm
        else:                                                     far = mid;   pf = pm
        depth = min(depth + 1, 22)
    if far - near > 1: near = near + uniform(dec, far - near)
    return i64(origin) + 1 + near if up else i64(origin) - near
```

## 10.9 Decoding one sample in stream C

The inputs are the star of the run, `s, c` of 10.5.4, the guess `e`, `kind` and `class`, `n1` and,
for measured samples, `n2`. Here `c` is the cosine.

### 10.9.1 Overview

```
n = measured(...) if kind > 0 else plane(...)           # 10.9.3, 10.9.2
u[k] = r[k] + f64(n[k]) * ulp[k]
al, ac = forward(u, s, c)
al, ac = corrections(...)                               # 10.9.5
x = coords(n, s, c)
learn(x)                                                # 10.9.6
c16[i, slot] = al;  c18[i, slot] = ac
```

`x` is also kept for the state of 10.10. It always uses `s, c` of 10.5.4, whatever the corrections
were.

Both branches end with the last component `d`, which follows from the radial coordinate:

```
def last(dec, set, n, d):                               # n[d] holds a first estimate
    x     = coords(n, s, c)
    slope = r[d] * ulp[d] / U
    if not abs(slope) > 1e-9: slope = 1e-9
    m     = f64(n[d]) + (e.rho - x[2]) / slope
    w     = e.srho * sqrt(var_rad[class]) / abs(slope)
    n[d]  = coded_int(dec, set, tame(m), w)
```

### 10.9.2 Calculated across-scan position (kind 0)

The first component is known. The other two are chosen among the lattice points of a plane.

```
o, m, G = chain(e)
n[o[0]] = n1
y1      = f64(n1) - m[0]
n[o[1]] = i64(rint(tame(second_part(y1).center)))
n[o[2]] = i64(rint(tame(third_part(y1, f64(n[o[1]]) - m[1]))))
x  = coords(n, s, c)
a0 = x[1] - (e.ac + e.kappa * (x[0] - e.al))
r0 = x[2] - e.rho
A(k) = (ec[k] - e.kappa * ea[k]) * ulp[k] / U
R(k) = r[k] * ulp[k] / U
a2 = A(o[1]);  r2 = R(o[1]);  a3 = A(o[2]);  r3 = R(o[2])
det = a2 * r3 - a3 * r2
usual = 126.0 < 3000.0 * abs(det) and abs(a0) < 50.0 and abs(r0) < 50.0
```

If `usual` holds, the reader lists the points `(i, j)` of a window: 7.0 across the scan and 4.5 in
radius on both sides. A point stands for `n[o[1]] + i` and `n[o[2]] + j`.

```
mi = (a3 * r0 - r3 * a0) / det
wi = (abs(r3) * 7.0 + abs(a3) * 4.5) / abs(det)
bin(v) = min(trunc(v * 4.0 + 32.0), 63), but 0 if v * 4.0 + 32.0 is negative
sum = 0.0;  grid = []
for i from ceil(mi - wi) to floor(mi + wi), both included:
    a = a0 + f64(i) * a2;  q = r0 + f64(i) * r2
    lo = -1e6;  hi = 1e6
    for (v, g, w) in (a, a3, 7.0), (q, r3, 4.5):
        if abs(g) > 1e-6:
            t = -v / g;  h = w / abs(g)
            lo = max(lo, t - h);  hi = min(hi, t + h)
        elif abs(v) > w: hi = -1e6 - 1.0
    for j from ceil(lo) to floor(hi), both included:
        sum = sum + f64(dens_ac[class][bin(a + f64(j) * a3)] * dens_rad[class][bin(q + f64(j) * r3)])
        append (i, j, sum) to grid
```

The product of the two densities is in f32 and the sum in f64. If the grid is not empty, the reader
calls `flag(dec, 4 + class)`. On "yes", one point follows:

```
one     = 268435456.0 / sum                             # 2^28
edge(0) = 0
edge(l) = trunc(grid[l - 1].sum * one) + l              for l = 1 .. count
at      = dec.seek(edge(count))
l       = the smallest index with edge(l + 1) > at
dec.take(edge(l), edge(l + 1) - edge(l))
n[o[1]] = n[o[1]] + grid[l].i
n[o[2]] = n[o[2]] + grid[l].j
```

and the vector is complete. In all other cases (not `usual`, an empty grid without a flag, or "no")
the two components are read one after the other:

```
G', v1' = G and v1 of chain(e) with e.sac replaced by sqrt(var_ac[class])    # o and m stay the same
center, spread = second_part(y1) with G' and v1'
n[o[1]] = coded_int(dec, 0, tame(center), spread)
n[o[2]] = i64(rint(tame(third_part(y1, f64(n[o[1]]) - m[1]))))               # with G'
last(dec, 1, n, o[2])
```

### 10.9.3 Measured across-scan position (kinds 1 to 4)

`n1` is a step of the along-scan position and `n2` the component `b = widest(ec)`. The vector lies
near a line segment, whose ends are

```
def end(al):
    ac = e.ac + e.kappa * (al - e.al)
    repeat twice:
        ac = ac + (f64(n2) - steps(al, ac, e.rho, s, c)[b]) * ulp[b] / (ec[b] * U)
    return steps(al, ac, e.rho, s, c)

l = end(f64(n1) * BIN)
h = end((f64(n1) + 1.0) * BIN)
```

The longer of the other two components is uniform along the segment, the last one follows from the
radius:

```
i = (b + 1) % 3;  j = (b + 2) % 3
if not abs(h[i] - l[i]) >= abs(h[j] - l[j]): swap i and j
n[b]  = n2
slack = i64(ceil(min(25.0 * U / ulp[i], 1e9)))
lo    = i64(floor(tame(min(l[i], h[i])))) - slack
width = i64(ceil(tame(max(l[i], h[i])))) + slack - lo + 1,  at least 1 and at most 2^50
v     = uniform(dec, width + 1)
if v < width: n[i] = lo + v
else:         n[i] = coded_int(dec, 2 * kind, f64(lo + width // 2), f64(width))
f     = (f64(n[i]) - l[i]) / (h[i] - l[i])
n[j]  = i64(rint(tame(l[j] + f * (h[j] - l[j]))))
last(dec, 2 * kind + 1, n, j)
```

### 10.9.4 Sets of the integer coder

| Set | Use |
| --- | --- |
| 0, 1 | Kind 0: second and third component |
| 2 kind, 2 kind + 1 | Kinds 1 to 4: component outside the segment, last component |
| 10 | Corrections of the last digits |

### 10.9.5 Corrections

```
def corrections(dec, u, al, ac):
    for j in 1, 2:
        if candidate t_j of 10.5.4 is not valid: continue
        a, b = forward(u, *sincos87(t_j))
        if a != al or b != ac:                          # comparison of values, not of words
            if flag(dec, 1): return a, b
    if flag(dec, 0):
        al = patch(dec, al)
        ac = patch(dec, ac)
    return al, ac

def patch(dec, x):
    if flag(dec, 2): return the f64 with word bits(x) + coded_int(dec, 10, 0.0, 1.0), wrapping
    hi = uniform(dec, 2^32)
    lo = uniform(dec, 2^32)
    return the f64 with word (hi << 32) | lo
```

No flag 1 is read for a candidate that changes nothing. After a "yes" for flag 1, flag 0 is not
read. A patched word can be anything, including NaN and infinity.

### 10.9.6 Learning

After each sample the densities and variances of its class change:

```
da = x[1] - (e.ac + e.kappa * (x[0] - e.al))
dr = x[2] - e.rho
if kind == 0 and abs(da) < 7.0: bump(dens_ac[class], da)
if not abs(da) < 7.0:           spread(var_ac, class, da)
if kind == 0 and abs(dr) < 4.5: bump(dens_rad[class], dr)
if abs(dr) < 4.5:               spread(var_rad, class, dr)

def bump(t, v):                                         # f32
    k = min(max(bin(v), 1), 62)
    t[k] += 0.5;  t[k - 1] += 0.25;  t[k + 1] += 0.25

def spread(var, class, v):
    q = min(v * v, var[class] * 16.0)
    if q is finite: var[class] = max(var[class] + (q - var[class]) * 0.005, 1e-3)
```

`var_ac` learns only from the outliers and `var_rad` only from the other values, for all kinds.

## 10.10 The main loop

```
c16, c18 = NaN (word 0x7ff8000000000000) in all slots
for c in ORDER:
    rows = samples of detector c (10.4.1);  if empty: continue
    A, B, C = three blobs
    e, kind, class, g, ... = guess of every sample            # 10.4.3, 10.4.4
    n1 = net_int(first network, RangeDecoder(A), ...)         # all samples in order
    n2 = net_int(second network, RangeDecoder(B), ...)        # measured samples in order
    for every sample in order: vector, positions and x from C # 10.9
    update of the state for every sample
read odd16 into c16, then odd18 into c18
```

If no sample of the detector is measured, blob B is read and ignored. The update after a detector is

```
for every sample i:
    k    = cnt[i]
    base = across(i, c, x[0] / PER_MAS) * PER_MAS
    if c > 0:
        d       = clip(num(x[1] - base), -1e12, 1e12)
        mac[i]  = (mac[i] * k + d) / (k + 1.0)
        q       = clip(num(x[2] - rho0[i]), -50.0, 50.0)
        mrad[i] = (mrad[i] * k + q) / (k + 1.0)
        cnt[i]  = k + 1.0
    last[i] = num(c16[i,c]);  have[i] = c

hist[c] = 0.0 for all rows;  side[c] = 0.0 for all rows
for every sample i:
    if model:    hist[c][i] = clip((x[0] - e.al) / e.sal, -60.0, 60.0)
    if measured: side[c][i] = clip((x[1] - e.ac) / e.sac, -60.0, 60.0)
```

Rows without a sample in detector `c` keep 0.0 in `hist[c]` and `side[c]`. After slot 0 no state is
needed.

The two `oddnans` lists hold positions in the arrays of `n` rows and 10 slots, row by row. They
replace words of absent slots only.

## 10.11 Check values

All words are f64 in hex unless stated.

`sincos87`, sine and cosine:

| x | Result |
| --- | --- |
| 0.5 | 3fdeaee8744b05f0, 3fec1528065b7d50 |
| -0.7 | bfe49d6e694619b8, 3fe87996529f9d93 |
| 0.7853981633974484 | 3fe6a09e667f3bcd, 3fe6a09e667f3bcc |
| 1.5707963267948966 | 3ff0000000000000, 3c91a62633145c07 |
| 2.0 | 3fed18f6ead1b446, bfdaa22657537205 |
| -3.0 | bfc210386db6d55b, bfefae04be85e5d2 |
| 4.71238898038469 | bff0000000000000, bcaa79394c9e8a0a |
| 6.0 | bfd1e1f18ab0a2c0, 3feeb9b7097822f6 |

Tables, with the SHA-256 of all entries as little-endian bytes:

| Table | Entries | SHA-256 |
| --- | --- | --- |
| `CDF` | [0] 3f27932babdc3355, [1] 3f27aa5d76efbef8, [896] 3fc4968a2bfaad8e, [1024] 3fe0000000000000, [1152] 3feada5d7501549d, [2048] 3feffe86cd45423c | 09e6c9aa2bc2096cbe625394d94c267205a949d5c4ac04a44819072cc805abf4 |
| `density(1.3)`, f32 | [0] 3ca3d763, [20] 3fad4449, [31] 417556ac, [32] 417556ac | e69f62bf6f18f7c4f10c8452c27c5421d133d7303ffb196f38795c80abea79ee |
| `density(0.9)`, f32 | [0] 3ca3d70a, [20] 3e1ee79e, [31] 41b03b39, [32] 41b03b39 | 1f9f3d904700c400e071ed10923bb029124a5fb376d48ad54cde45bac9095f16 |

`phi(-9.5)` = 3f23da3fb92538b3, `phi(0.3)` = 3fe3bf549c4cff8c, `phi(10.0)` = 3feffed23dd101ca.

**A star.** `c3 = 210.25`, `c4 = -37.5`, `nudge` 1 and -1:

| Name | Components |
| --- | --- |
| `p` | 3fe01eea9a7f9084, bfeba48a5b7f3fa0, 0000000000000000 |
| `q` | bfe0d3ecc511b29b, bfd3a09d75847c64, 3fe963268b572493 |
| `r` | bfe5ee326f48c7f7, bfd99434b2d4d91f, bfe37af93f9513e9 |
| `ulp` | 3ca0000000000000, 3c90000000000000, 3ca0000000000000 |
| `dot` | bc73de3caa7d84b0, bc41d7d4a82da6e0, 3c9ec75401c7bed2 |

For the scan angle 123.456, `s, c` are 3feab2a9b25a9ab8, bfe1a43870d371fa. Neither neighbor of the
radians is valid. With this star and angle:

| Call | Result |
| --- | --- |
| `coords((1000000, -2000000, 3000000))` | c0e88bb7131bf986, 414381bb89eeb2e5, c1401ce1aba2d13d |
| `forward` of the same vector | bf52dc62f99e26dc, 3fadfa54573d1620 |
| `steps(1e6, -2e6, 3.0)` | 412f804d7539990a, 413bd94ec0ea1cc8, c13adf9a742f1165 |

**The direction coder.** The data are the 64 bytes `(37 * k + 11) mod 256` for `k` = 0 to 63:
`0b30557a9fc4e90e...`. With fresh tables and one `RangeDecoder` for all calls:

| Calls, in this order | Results |
| --- | --- |
| 6 times `coded_int(dec, 0, 0.3, 2.5)` | 5, -1, -1, 1, 3, 2 |
| 4 times `coded_int(dec, 3, -1234.5, 900.0)` | -1840, -597, -1770, -2165 |
| `uniform(dec, 2^32)` | 2255758001 |

**Samples.** The same data, with fresh tables and a new `RangeDecoder`, give four samples of the
star and scan angle above. The guess is `al = 1.5e7`, `ac = -2.5e7`, `rho = -8.0`, `kappa = 1e-5`,
`sal = 4.0e5`, `srho = 1.0`, with `sac = 1.0` in samples 1, 2 and 4 and `sac = 5.0e6` in sample 3:

| Kind, class | n1, n2 | Vector `n` | c16 | c18 |
| --- | --- | --- | --- | --- |
| 0, 8 | 14678441 | 14678441, 20055640, -23108141 | 3fd5fbe6ee216851 | bfe251eb3199d439 |
| 0, 8 | 14678691 | 14678691, 20055249, -23108297 | 3fd5fc08ec0eea00 | bfe251eb3770f4e3 |
| 1, 36 | 918, 20001920 | 14719631, 20001920, -23136874 | 3fd61126fa9d6789 | bfe2530aabdde33f |
| 0, 8 | 14678401 | 14678401, 20055699, -23108116 | 3fd5fbe193751149 | bfe251eb2646c526 |

In samples 1, 2 and 4, `chain` gives the order `o` = 0, 1, 2, the center `m[0]` = 14678440.693046281
and `sqrt(v1)` = 284084.755 (rounded).

**A real packet.** The values belong to the public file and the packet of 7.14 and 8.13,
`EpochAstrometryGoldenSample_71230_001_005.parquet`, packed as Max by Novasaur 0.1.0. Another writer
may choose other parameters for the same file. Rows count from 0. The stream has 8958 bytes and two
runs. All values of `offset` and `nudge` are 0.

| Run | `coef[s,0]` | `coef[s,1]` | `coef[s,2]` | `radial[s]` | `rad[s]` |
| --- | --- | --- | --- | --- | --- |
| 0 | 3ff4992d80000000 | c01ec7466c800000 | 3fb65d1600000000 | 0 | 0000000000000000 |
| 1 | 3ffc71c1fc000000 | c00c48a7e9800000 | 3fc54360e0000000 | 18 | 3e42000000000000 |

Slot 5 is decoded first. Its three blobs have 540, 0 and 155 bytes. Its first six samples are the
rows 68, 156, 70, 158, 65 and 153, with `n1` = 7369506199, 3378716012, 7553860796, 3486282015,
459711853 and 708322986. In the first sample, row 68, `spin_al` is NaN. Row 65 is the first sample
with a finite `spin_al`, and row 153 the first such sample of run 1. In slot 5:

| Quantity | Row 68 | Row 65 | Row 153 |
| --- | --- | --- | --- |
| Run, `model`, `g` | 0, false, 3 | 0, true, 0 | 1, true, 0 |
| `fac_al[i]` | 3fe56d29a2037569 | bfdb5ae66e611f6a | bfdb5bbab12a8baa |
| `fac_ac[i]` | 3fe6ed18022df3f5 | 3fe673e8bcb0b3df | 3fe6744942ef61c9 |
| `bend[i,5]` | be81dd91c6872314 | 3e9350624397e78a | 3e92e8a24bbbed61 |
| `curve[i]` | bdb1fe70ffea78f2 | 3da70a1a727c76b0 | 3da69ae0d222f2a4 |
| `base[i,5]` | c03070b8193f6b15 | c0267dfcf9a74fd9 | c0097fbae42d786e |
| `pal[i,5]` | 402c68f4a39b1701 | c02d152e4a047668 | c0219703cb3ea1e0 |
| `pac[i,5]` | c03070b8193f6b15 | c0267dfcf9a74fd9 | c0097fbaeca168f1 |
| `rho0[i]` | bfef27163a315d36 | c01910ae20d31bbc | c0190edd74e166cd |
| `e.al` | 41c27c8e20f14a57 | c1c2b70c495717c0 | c1b6b4d9607d0b28 |
| `e.ac` | c1c56546dd1b2625 | c1bd45838a24b71d | c1a097a1ef8edc06 |
| `e.rho` | bfef27163a315d36 | c01910ae20d31bbc | c0190edd74e166cd |
| `e.kappa` | be81dd91c6872314 | 3e935071157379cf | 3e92e8a8bb543aeb |
| `e.sal` | 41f044848f32d94a | 411aa7255ef16a90 | 411aa7255ef16a90 |
| `e.sac` | 4008000000000000 | 4008000000000000 | 4008000000000000 |
| `e.srho` | 3ff0000000000000 | 3ff0000000000000 | 3ff0000000000000 |
| Kind, `class` | 0, 2 | 0, 3 | 0, 3 |
| `mid` | 41fbcf38cc613445 | 41bb7027953f4515 | 41c51a13f2ac0006 |
| `unit` | 4218dfc03ff91cee | 4132f6012da91252 | 4132f61f4a7fc60a |
| `ctx` | 0, 35, 15 | 0, 5, 15 | 0, 5, 12 |
| `grp` | 75, 38505 | 15, 7990 | 15, 7966 |
| `n1` | 7369506199 | 459711853 | 708322986 |
| `c16` | 402bb1ce7ca34182 | c02cc047856baeca | c02173a68396228f |
| `c18` | c03070b8183dfc21 | c0267dfcf818cd66 | c0097fbaea2652b1 |

The features of the first network for these samples, as f32 words. The features that are not in the
table are 0 in all three:

| Index | Row 68 | Row 65 | Row 153 |
| --- | --- | --- | --- |
| 0 | 3f221970 | 3f221970 | 3dae3555 |
| 1 | 3ecd4869 | 3ecd4869 | 3bed1916 |
| 3 | bf47ae3d | bf47ae3d | bf5b64c5 |
| 4 | bf800000 | bf55ac04 | bf55ac04 |
| 5 | 3f6ebee2 | bf267a58 | bf267ea7 |
| 6 | bf460ca4 | 3efd9546 | 3ef8cd14 |
| 9 | 0 | 0 | 3f800000 |
| 10 | 3f800000 | 3f800000 | 0 |
| 11 | 0 | 3f000000 | 3f000000 |
| 13 | 0 | 3f800000 | 3f800000 |
| 19 | 3f800000 | 0 | 0 |
| 33 | 3f800000 | 3f800000 | 3f800000 |
| 38 | 0 | 3f800000 | 3f800000 |
| 41 | 3f800000 | 0 | 0 |
| 42 | bf147ae1 | 3e76c8b4 | 3e147ae1 |
| 43 | 3eac3c9f | 3d6de658 | 3cac3c9f |
| 44 | 3c3782cf | 3e160013 | 3d3469cf |
| 45 | 3da05dc1 | 3f10127a | 3e837dce |
| 46 | 3f43ff5e | bf622ae4 | bf10e0e3 |
| 47 | bdf92fcd | bf18b73e | 3ecf36da |
| 48 | 3f7e1915 | 3f4d75cf | bf6a18eb |
| 49 | c0800000 | 40800000 | 40800000 |
| 50 | bf3c6a7f | be2c0831 | bf6f9db2 |
| 51 | bf08102c | bf495eca | bfb06d69 |
| 72 | c00a4d3c | c00a4d3c | c00a4d3c |

Slot 4 comes second. For row 65 in slot 4, features 53 and 54 are 3f00609b and 3d4d675e, features 55
to 70 are 0, features 71 to 73 are 3f00609b, bedbcf82 and 3f800000, and `n1` is 437478921.

## 10.12 Checks a reader should make

- `coarse` and `lower` hold 3 S values, `offset` and `nudge` 2 S, `radial` S.
- Every value of `nudge` is -1, 0 or 1.
- The three blobs of each detector lie inside the stream. Blob B is empty if no sample is measured.
- Contexts stay in range: `g * 10 + c` below 40, the magnitude context below 28, `class` below 40,
  the groups below 160 and 81920.
- The positions in `odd16` and `odd18` are below 10 n and belong to absent slots.
- Nothing follows `odd18` in the blob.
- A wrong bit in a prediction usually shows as nonsense from the next sample on. The digest of the
  restored file (Chapter 1) is the final proof.

## 10.13 Source files

| Sections | Source |
| --- | --- |
| 10.1 to 10.4, 10.7.3 to 10.7.6, 10.10 | `python/novasaur/gaia/max/directions.py` |
| 10.5, 10.6, 10.8, 10.9 | `crates/novasaur-py/src/directions.rs` |
| 10.7.2 | `crates/novasaur-py/src/residual_net.rs` |
