# 7. Max: attitude

Max stores the motion of the spin axis of the spacecraft and derives columns from it. This
chapter defines five streams and the objects that Chapters 8, 9 and 10 build on.

| Stream | Contents | Gives | Needs |
| --- | --- | --- | --- |
| `attitude` | Passages, knots and control points of the spin axis | `Spline`, `bad` | c3, c4 |
| `motion` | Velocity and position of the spacecraft, motions of the sources | `qv`, `qr`, `qb` | |
| `angles` | Corrections of the scan angle | c8 | mask, c3, c4, c6, `attitude` |
| `observer` | Corrections of the parallax factors and the time correction | c10, c11, c7 | c8, `motion` |
| `zeta` | Corrections of the across-scan field angle | c9 | c1, c7, c11, `motion` |

`attitude` and `motion` directly follow the mask in the packet and can be read before any
time is known. The other three follow the times. Chapter 1 gives the position of every stream.

The decoding order is: `attitude`, `motion`, then the times (Chapter 8), then `angles`,
`observer`, the object `Field` (7.10), `zeta`, and the object `track` (7.12). `zeta` and `track`
do not depend on each other.

The vocabulary of this chapter:

- The **mask** is the array `m` of `n` rows and 10 slots (5.4) that says which slots have a
  scan angle. A set entry is a **sample**. A row with at least one sample is a **valid row**
  (`valid` in 1.9).
- A **passage** is a stretch of time without a gap of more than 30 s between successive
  samples of the file. Passages are numbered from 0 in time order. `nv` is their number, at
  least 1. (5.2 uses the same letters for the number of valid rows.)
- A **bad passage** is a passage without a usable spline. The stream `attitude` marks it in `bad`.
- c7, c9, c10 and c11 have one value per valid row, in row order. All other columns
  have a value for every row.

## 7.1 Constants and helpers

All constants are f64 unless a type is given. Where a constant is defined by an expression,
the decimal value is the result of the f64 evaluation from left to right.

| Name | Value | Meaning |
| --- | --- | --- |
| `STEP` | 30000000000 (i64) | Knot spacing in ns |
| `GAP` | 30000000000 (i64) | Longest gap inside a passage in ns |
| `HALF` | `59.95565 / 3600.0 * 0.017453292519943295 * 30.0 / 2.0` = 0.004360097906972243 | Half the nominal rotation in one knot interval, radians |
| `MASRAD` | `3.6e6 * RAD2DEG` = 206264806.24709636 | Milliarcseconds per radian, word 0x41A896B3CC7E836A |
| `BEND` | `4.072 / MASRAD` = 1.9741613094780305e-08 | Light deflection by the Sun |
| `PULL` | 2.0e-11 | Acceleration by the Sun |
| `LIGHT` | 499.004783836156412 (nearest f64: 499.00478383615643) | Light time per astronomical unit, s |
| `UNITS` | 1.0, 1.0, 499004783836.156412 (nearest f64: 499004783836.15643) | Units of the observer columns |
| `EPOCH` | 236682000000000000 (exact in f64) | Reference epoch in ns, as in 5.1 |
| `YEAR` | 31557600000000000 (exact in f64) | Julian year in ns, as in 5.1 |
| `QV` | 2^42, 2^35, 2^30, 2^50 | Steps of the four velocity terms |
| `QR` | 2^34 | Steps of the position |
| `QB` | 256.0 | Steps of the source motions |
| `PRIORITY` | 5, 4, 6, 3, 7, 2, 8, 1, 9, 0 | Order of preference of the slots |

Three of these constants have a neighbor in another chapter that differs by one unit in the last
place. They are not the same constant. Do not exchange them and do not merge them:

| Here | Value | Word | Elsewhere | Value | Word |
| --- | --- | --- | --- | --- | --- |
| `LIGHT` | 499.00478383615643 | 0x407F301398373D76 | `AU_S` of 6.4.2 and 10.2 | 499.0047838361564 | 0x407F301398373D75 |
| `UNITS[2]` | 499004783836.15643 | 0x425D0BC02F370A03 | `U[0]` of 5.15 | 499004783836.1564 | 0x425D0BC02F370A02 |
| `MASRAD` | 206264806.24709636 | 0x41A896B3CC7E836A | `MAS` of 5.1 | 206264806.2470964 | 0x41A896B3CC7E836B |

A wrong choice changes few values, so a test on some files can miss it.

Helpers:

```
clip(x, lo, hi)   # min(max(x, lo), hi); NaN stays NaN

ulp64(x)          # x >= 0, f64: the next larger f64 minus x. ulp64(0.0) = 2^-1074
ulp32(x)          # x >= 0, f32: the next larger f32 minus x, as f32. ulp32(0) = 2^-149

expo(x)           # f64: the integer e with |x| = m * 2^e and 0.5 <= m < 1
                  # expo(0) = 0, and expo of NaN and of infinities = 0

last_not_after(a, x)   # a ascending: the largest index i with a[i] <= x
```

`ulp64` and `ulp32` are the `spacing` of 3.3 for the two types. For a power of two they give the
distance to the next larger number, which is twice the distance to the next smaller one.

`f64(i)` converts an integer to the nearest f64, ties to even. `f32(x)` rounds an f64 to the
nearest f32, ties to even. `bits(x)` is the word of an f64 as i64, and `from_bits` its
inverse. An addition to such a word wraps modulo 2^64.

```
reference_slot(r)  # r: a valid row
    for s in PRIORITY:
        if mask[r][s]: return s
```

## 7.2 Directions of the stars

Every row has three unit vectors: `P` points east, `Q` north, and `S` to the star. All are
f64 and come from ra0 (c3) and dec0 (c4) in degrees. `P` and `Q` are the `tangent_axes` of 5.2.

```
s, c   = sincos(ra0 * DEG2RAD)
sd, cd = sincos(dec0 * DEG2RAD)
P = (-s, c, 0.0)
Q = (-c * sd, -s * sd, cd)        # (-c) * sd and (-s) * sd
S = cross(P, Q)
```

`P`, `Q` and `S` are arrays of `n` rows and 3 components, for all rows of the file.

## 7.3 Stream `attitude`

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `nv` | u32 | 1 | Number of passages |
| `d_start` | `array(i64)` | nv | First differences of `start` |
| `length` | `array(i64)` | nv | `stop - start` |
| `file_row` | `array(i32)` | nv | File row of the first sample of the passage |
| `d_phase` | `array(i64)` | nv | Knot phase minus its forecast |
| `zq` | `array(i64)` | 3 nv | Axis of the local frame, three components per passage |
| `bad` | raw bits | (nv + 7) // 8 bytes | Bad passages |
| `x_re` | `array(i64)` | off[nv] | Second differences |
| `x_im` | `array(i64)` | off[nv] | Second differences |
| `e_re` | `array(i64)` | off[nv] | Values |
| `e_im` | `array(i64)` | off[nv] | Values |

`bad` has no length prefix. Bit 7 of the first byte is passage 0, bit 6 is passage 1, and so on.
A set bit marks a bad passage. Unused bits at the end are ignored.

`zq` is stored passage by passage: x, y, z of passage 0, then of passage 1.

The integers per passage are

```
start[v] = d_start[0] + ... + d_start[v]          # time of the first sample, ns
stop[v]  = start[v] + length[v]                    # time of the last sample, ns
phase[v] = d_phase[v] + phase_forecast(start[v])
k0[v]    = (start[v] - phase[v]) // STEP
nk[v]    = (stop[v] - phase[v]) // STEP - k0[v] + 4
off[0]   = 0
off[v+1] = off[v] + nk[v]
```

All are i64. `//` rounds toward minus infinity. The forecast of the knot phase is

```
phase_forecast(t):
    y = f64(t) * 1e-15 - 241.505
    g = 25.0717971 + 0.0139514624 * y - 3.03884836e-06 * y * y
    return trunc(g * 1e9)            # as i64
```

The last product is `(3.03884836e-06 * y) * y`.

`nk[v]` is the number of control points of passage `v`. Those of all passages are joined. Passage
`v` has the indexes `off[v]` to `off[v+1] - 1`. This holds for bad passages too.

The four arrays of control points are stored with differences inside each passage.
To restore `x_re` and `x_im`, replace the values of each passage by their running sum, and do
so twice. The sum starts anew at the first value of each passage. `e_re` and `e_im` are stored as
they are. The sums are i64 and wrap.

In a bad passage all four arrays are zero.

## 7.4 The spline

Each passage has a local frame of three unit vectors:

```
unit(a) = a / sqrt(dot3(a, a))          # each component divided by the root

z0[v] = unit((f64(zq[v][0]), f64(zq[v][1]), f64(zq[v][2])))
f     = S[file_row[v]]
e1[v] = unit(f - z0[v] * dot3(f, z0[v]))
e2[v] = cross(z0[v], e1[v])
```

The control points are two complex numbers `a` and `c`, kept as four f64 arrays of length
`off[nv]`. For control point `k` of passage `v`, with `m = k - off[v]`:

```
sn, cs = sincos(f64(m) * HALF)
wr, wi = cs, -sn
x = f64(x_re[k]) / 2^49
y = f64(x_im[k]) / 2^54
e = 1.0 + f64(e_re[k]) / 2^41
f = f64(e_im[k]) / 2^41
ar[k] = wr * e - wi * f
ai[k] = wr * f + wi * e
cr[k] = ar[k] * x - ai[k] * y
ci[k] = ar[k] * y + ai[k] * x
```

The scales of `x_re` and `x_im` differ. Do not use a complex type unless its product is
known to be computed as written, without fused operations.

## 7.5 Evaluation of the spline

`t` is a time in ns (i64) and `v` a passage. Evaluation is defined for any time, also a
little outside the passage. The fraction `u` is then below 0 or above 1.

```
locate(t, v):
    d = t - (k0[v] * STEP + phase[v])              # i64
    j = clip(d // STEP, 0, nk[v] - 4)              # i64
    u = f64(d - j * STEP) / 30000000000.0
    return off[v] + j, u

bspline(u):
    v = 1.0 - u
    b0 = v * v * v / 6.0
    b1 = ((3.0 * u - 6.0) * u * u + 4.0) / 6.0
    b2 = ((3.0 * v - 6.0) * v * v + 4.0) / 6.0
    b3 = u * u * u / 6.0
    return b0, b1, b2, b3
```

In `b1` the products associate to the left: `(((3.0 * u - 6.0) * u) * u + 4.0) / 6.0`. The
same holds for `b2`.

```
mix(g, k, b) = b0 * g[k] + b1 * g[k+1] + b2 * g[k+2] + b3 * g[k+3]     # left to right

spin_axis(t, v):                                   # not of unit length
    k, u = locate(t, v)
    b = bspline(u)
    Ar, Ai, Cr, Ci = mix(ar, k, b), mix(ai, k, b), mix(cr, k, b), mix(ci, k, b)
    u0 = (Ar * Ar + Ai * Ai) - (Cr * Cr + Ci * Ci)
    u1 = 2.0 * (Ar * Cr + Ai * Ci)
    u2 = 2.0 * (Ar * Ci - Ai * Cr)
    return (z0[v] * u0 + e1[v] * u1) + e2[v] * u2   # per component

unit_axis(t, v) = unit(spin_axis(t, v))
```

Bad passages use the same functions. Their control points come from the formulas of 7.4 with four
zeros, so the axis is close to `z0[v]`. Only c8 takes another path for them (7.8). c7, c9, c10, c11 and
`track` use the formulas below in every passage.

## 7.6 Stream `motion`

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `qv` | `array(i64)` | 4 nv | Velocity and drift, one term after the other |
| `qr` | `array(i64)` | 3 nv | Position, one component after the other |
| `qb` | `array(i32)` | 3 ns | Motions of the sources, one term after the other |

The arrays are stored transposed. `qv[v][j]` is element `j * nv + v` of the first array,
`qr[v][j]` is element `j * nv + v` of the second, and `qb[s][j]` is element `j * ns + s` of the
third. `ns` is the number of distinct values of source_id (c1) among the valid rows. A
reader gets it as a third of the length of the array.

The velocity in units of the speed of light and the drift along the axis per second are

```
b0, b1, b2, b3 = f64(qv[v][0]) / 2^42, f64(qv[v][1]) / 2^35, f64(qv[v][2]) / 2^30, f64(qv[v][3]) / 2^50
beta[v]  = (z0[v] * b0 + e1[v] * b1) + e2[v] * b2       # per component
drift[v] = b3
```

## 7.7 Samples in time order

The object `Samples` lists all samples of the mask. It needs the times (c6).

1. List the set entries of the mask row by row, and by slot within a row.
2. Sort them by time (i64), with a stable sort. Equal times keep the order of step 1.
3. A new passage begins at the first sample and at every sample whose time exceeds that of
   the sample before it by more than `GAP`.

With `N` samples:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `t` | i64 | N | Time, ascending |
| `i` | i64 | N | Row |
| `c` | i64 | N | Slot |
| `v` | i64 | N | Passage |
| `cut` | i64 | nv + 1 | Index of the first sample of each passage, then N |

The number of passages is `nv`, and the time of the first sample of passage `v` is `start[v]`. A
reader should treat any difference as an error.

## 7.8 Stream `angles` (c8)

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `d` | `adaptive(128, ctx0, ctx1, ctx2)` | samples in good passages | Difference of f64 words |
| `at` | `array(i64)` | any | Exceptions: index into `Samples`, 0 to N - 1 |
| `word` | `array(i64)` | as `at` | Exceptions: f64 word of the angle in degrees |
| plain angles | `plain_angles` of 5.13 | | Only if any passage is bad |

The values of `d` follow the order of `Samples`, without the samples of bad passages. The blob of
`d` is present even if no value is coded.

The prediction of a sample with row `i`, slot `c`, time `t` and passage `v` is an angle in
radians:

```
z = spin_axis(t, v)
g = cross(z, S[i])
pred = atan2(dot3(g, P[i]), dot3(g, Q[i]))
deg  = pred * RAD2DEG
coarse = ulp64(|pred|) * RAD2DEG > ulp64(|deg|)
```

The contexts are integers:

```
e = 2 * expo(pred)          if coarse
    2 * expo(deg) - 12      otherwise
key  = clip(e + (1 if coarse else 0), -24, 5) + 24
size = clip(expo(f64(cut[v+1] - cut[v])), 0, 23)
ctx0 = key
ctx1 = key * 10 + c
ctx2 = key * 24 + size
```

The angle in degrees is

```
y = from_bits(bits(pred) + d) * RAD2DEG      if coarse
    from_bits(bits(deg) + d)                 otherwise
```

`y` is an array of `N` entries, one for each entry of `Samples`. The entries of samples in bad passages
get no value from `d` and stay unused. Then every exception replaces its value:
`y[at[j]] = from_bits(word[j])`.

`at` counts all `N` samples, those of bad passages included. It is not an index into `d`. An exception can
name a sample of a bad passage. It has no effect, because step 2 below gives that value.

c8 is an array of `n` rows and 10 slots. Build it as follows:

1. Fill it with the canonical NaN, word 0x7FF8000000000000.
2. If any passage is bad, let `sub` be the mask of the samples that lie in bad passages. Read
   `plain_angles(c6, c3, c4, sub)` of 5.13 from the rest of the stream, and take its values for
   these samples.
3. For every sample of a good passage set `c8[i][c] = y`.

`plain_angles` interpolates in time and does not use the spline. It sees only the
samples of `sub`, so its grid is counted over these samples and may cross from one
bad passage to the next. If no passage is bad, nothing follows the exceptions.

## 7.9 Stream `observer` (c10, c11, c7)

Three columns are projections of the position of the spacecraft. The object
`Sight` holds the directions, one entry per valid row in row order:

| Field | Type | Meaning |
| --- | --- | --- |
| `file_row` | i64 | File row `i` |
| `v` | i64 | Passage |
| `dt` | f64 | Time since the start of the passage, in units of the light time |
| `axis[0..2]` | f64 [3] each | Three directions |

```
s  = reference_slot(i)
T  = c6[i][s]
v  = last_not_after(start, T)
dt = f64(T - start[v]) * 1e-9 / LIGHT
sn, cs = sincos(c8[i][s] * DEG2RAD)
along  = P[i] * sn + Q[i] * cs                 # per component
across = P[i] * cs - Q[i] * sn
axis[0], axis[1], axis[2] = -along, across, S[i]
```

The predictions of the three columns are

```
r  = (f64(qr[v][j]) / 2^34 for j = 0, 1, 2) + beta[v] * dt        # per component
pred[k] = dot3(axis[k], r) * UNITS[k]                             # k = 0, 1, 2
pred[k] = 0 if it is NaN, else clip(pred[k], -1e30, 1e30)
```

The stream holds the following three fields for `k = 0`, then for `k = 1`, then for `k = 2`. The
columns are c10 (`k = 0`), c11 (`k = 1`) and c7 (`k = 2`).

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `at` | `array(i64)` | any | Exceptions: index among the valid rows |
| `word` | `array(i64)` | as `at` | Exceptions: f32 word, 0 to 2^32 - 1 |
| `d` | `adaptive(0, ctx0, ctx1)` | valid rows | Difference in `float_order` |

```
f    = f32(pred[k])
off  = (pred[k] - f64(f)) / f64(ulp32(|f|))
near = clip(-expo(0.5 - |off|), 0, 9)
ctx0 = near + (10 if off < 0 else 0)
ctx1 = k
value = from_float_order(float_order(f) + d)          # f32
```

`near` grows as the prediction approaches the middle between two f32 numbers. In the exact middle
the argument is 0, and `near` is 0.

Then every exception replaces the word of its value: `word` holds the unsigned 32-bit word. Negative
zero needs an exception, because `from_float_order` never returns it.

## 7.10 Field angle

The field angle is the angle of a star above the plane normal to the spin axis, as seen from
the moving spacecraft. Chapters 8 and 9 use the same function.

```
sun(t):                                   # t in ns, i64
    m = f64(t) * 1e-9 / 86400.0 + 3652.5
    g = (357.528 + 0.9856003 * m) * DEG2RAD
    sg, cg = sincos(g)
    l = (280.460 + 0.9856474 * m + 1.915 * sg + 0.040 * sg * cg) * DEG2RAD
    sl, cl = sincos(l)
    direction = (cl, 0.917482 * sl, 0.397777 * sl)
    distance  = 1.0101 - 0.0169 * cg
    return direction, distance

field_angle(t, u, v, move):               # u: direction of the star, move: radians
    z = unit_axis(t, v)
    w, dist = sun(t)
    zu = dot3(z, u)
    us = dot3(u, w)
    zu = zu + BEND / (dist * (1.0 - us)) * (zu * us - dot3(z, w))
    dt = f64(t - start[v]) * 1e-9
    b  = beta[v] + (PULL / (dist * dist) * dt) * w          # per component
    ub = dot3(u, b)
    zb = dot3(z, b)
    h  = sqrt(1.0 - zu * zu)
    ub = ub + move * (zb - zu * ub) / h
    zu = zu + move * h
    zb = zb + drift[v] * dt
    g  = sqrt(1.0 - dot3(b, b))
    s  = (g * zu + zb + ub * zb / (1.0 + g)) / (1.0 + ub)
    return asin(clip(s, -1.0, 1.0))                         # radians, f64
```

The statements run in the order given. The second line for `ub` uses `zu` before `move * h` is
added and `zb` before the drift is added. `0.040 * sg * cg` is `(0.040 * sg) * cg`.
`move * (...) / h` is `(move * (...)) / h`. The numerator of `s` is
`((g * zu) + zb) + ((ub * zb) / (1.0 + g))`.

The object `Field` holds one entry per valid row, in row order. It needs c6, c7 and c11.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `file_row` | i64 | valid rows | File row `i` |
| `t` | i64 | valid rows | Time at the reference slot |
| `v` | i64 | valid rows | Passage |
| `U` | f64 | valid rows × 3 | Factors of the source motion |
| `k` | i64 | valid rows | Source number |
| `move` | f64 | valid rows | Across-scan displacement in radians |

```
t = c6[i][reference_slot(i)]
v = last_not_after(start, t)
z = unit_axis(t, v)
when = f64(t) + f64(c7 of this row)
dt = (when - f64(EPOCH)) / f64(YEAR)
p, q = dot3(z, P[i]), dot3(z, Q[i])
h = sqrt(p * p + q * q)
U = (p / h * dt, q / h * dt, f64(c11 of this row))        # (p / h) * dt
k = rank of c1[i] among the distinct values of c1 in the valid rows, ascending, from 0
B = (f64(qb[k][0]) / 256.0, f64(qb[k][1]) / 256.0, f64(qb[k][2]) / 256.0)
move = (U[0] * B[0] + U[1] * B[1] + U[2] * B[2]) / MASRAD
```

The ranks compare source_id as i64.

## 7.11 Stream `zeta` (c9)

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `cls` | `array(i16)` | ns | Class of each source, 0 to 7 |
| `at` | `array(i64)` | any | Exceptions: index among the valid rows |
| `word` | `array(i64)` | as `at` | Exceptions: f32 word, 0 to 2^32 - 1 |
| `d` | `adaptive(128, ctx0, ctx1, ctx2)` | valid rows | Difference in `float_order` |

For every entry of `Field`:

```
pred = field_angle(t, S[i], v, move)                      # radians
f    = f32(pred)
frac = (pred - f64(f)) / f64(ulp32(|f|))
q    = cls[k]
ctx0 = q
ctx1 = clip(floor((frac + 0.5) * 12.0), 0, 11) + 12 * min(q, 3)
ctx2 = clip(expo(|pred| * RAD2DEG) + 8, 0, 9) + 10 * min(q, 3)
r    = from_float_order(float_order(f) + d)               # f32, radians
value = f32(f64(r) * RAD2DEG)                             # f32, degrees
```

Then every exception replaces the word of its value.

A row whose c7 or c11 is NaN has a NaN as `pred`. The NaN passes through all operations with its
sign and payload, so the usual one gives `f` the word 0x7FC00000. In that case the formula for `ctx1`
does not apply: the whole `ctx1` is 0 for every `q`, without the term `12 * min(q, 3)`. `ctx0` is `q` as
usual, and `ctx2` is `8 + 10 * min(q, 3)`.

## 7.12 The object `track`

`track` is the geometry of all ten slots of every row. It exists before the measured
positions are decoded.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `x` | f64 | n × 10 | Across-scan field angle in pixels of 176.8 mas |
| `v` | i64 | n | Passage, or -1 in rows that are not valid |

For a valid row `i` with the entry `j` of `Field`:

```
v[i] = Field.v[j]
for s in 0..9:
    a = field_angle(c6[i][s], S[i], v[i], Field.move[j]) * (MASRAD / 176.8)
    x[i][s] = a if |a| < 1e6 else 0.0          # NaN gives 0.0
```

`MASRAD / 176.8` = 1166656.1439315404 is one f64 factor. All ten slots are computed, also those
outside the mask. They all use the passage of the reference slot. A row that is not valid has
`x = 0.0` in all slots and `v = -1`.

`v` holds the number of a bad passage for rows in bad passages. Chapters that must skip
them test `bad[v]`. The array `passage` of 8.1.3 differs: it is -1 for these rows too.

## 7.13 Objects for later chapters

| Object | Fields | Available after |
| --- | --- | --- |
| Star directions | `P`, `Q`, `S`: f64 [n, 3] | catalogue columns |
| `Spline` | `start`, `stop`, `phase`, `k0`, `nk`: i64 [nv]. `off`: i64 [nv + 1]. `z0`, `e1`, `e2`: f64 [nv, 3]. `ar`, `ai`, `cr`, `ci`: f64 [off[nv]] | `attitude` |
| `bad` | bool [nv] | `attitude` |
| Velocity | `beta`: f64 [nv, 3]. `drift`: f64 [nv] | `motion` |
| Stored motion | `qv`: i64 [nv, 4]. `qr`: i64 [nv, 3]. `qb`: i32 [ns, 3] | `motion` |
| `Samples` | `t`, `i`, `c`, `v`: i64 [N]. `cut`: i64 [nv + 1] | times |
| `Sight` | `file_row`, `v`: i64. `dt`: f64. `axis`: three f64 [3]. One entry per valid row | `angles` |
| `Field` | `file_row`, `t`, `v`, `k`: i64. `U`: f64 [3]. `move`: f64. One entry per valid row | `observer` |
| `track` | `x`: f64 [n, 10]. `v`: i64 [n] | `observer` |

Functions: `reference_slot`, `locate`, `bspline`, `spin_axis`, `unit_axis`, `sun`,
`field_angle`. The functions of the time `t` accept any time, also a predicted one.

## 7.14 Check values

Floating-point results are given as words in hexadecimal, f64 with 16 digits and f32 with 8.

| Expression | Result |
| --- | --- |
| `HALF` | 3F71DBE4DEAF5313 |
| `phase_forecast(150000000000000000)` | 23769723754 |
| `phase_forecast(250000000000000000)` | 25190095474 |
| `bspline(0.3)` | 3FAD44F3078263A9, 3FE2E2A53490B9AF, 3FD6485CD7B900B0, 3F726E978D4FDF3B |
| `sun(200000000000000000)`, direction | 3FE719E139E8E0EC, 3FE450FD42C21440, 3FD19DCEE5CE1B05 |
| `sun(200000000000000000)`, distance | 3FF04AD6F7C42629 |
| `expo(1.0)`, `expo(0.3)`, `expo(8.0)` | 1, -1, 4 |

The following values belong to the public file
`EpochAstrometryGoldenSample_71230_001_005.parquet` (118010 bytes), packed as Max by Novasaur 0.1.0.
Another writer may choose other parameters for the same file, but the last table row holds for all.

| Quantity | Value |
| --- | --- |
| n, valid rows, N, nv, ns, off[nv] | 175, 172, 1685, 91, 2, 505 |
| Bad passages | 0, 1, 19, 25, 41, 48, 52, 55, 57, 60, 79, 81 |
| Passage 2: `start`, `stop` | 162290571629544321, 162290620728447448 |
| Passage 2: `phase`, `k0`, `nk`, `off` | 23959005208, 5409684, 6, 11 |
| Passage 2: `z0` | 3FE59C7727B37E26, 3FB2633F202BCFE9, BFE77CDBCDB7F6C7 |
| Passage 2: `e1` | 3FC8E36B37944346, BFEF46A66554376E, 3FB550A50C1385B4 |
| Passage 2: `e2` | BFE6C3D250A9EE6C, BFC97723AD3F54A4, BFE591B2FB13506D |
| Passage 2: `beta` | BEF92DA123AD52D8, BF145D2AB81D8EE1, BEED470132ECBBAE |
| Control point 12: `x_re`, `x_im`, `e_re`, `e_im` | 1217364821264, 315462807341, -53285, 436592 |
| Control point 12: `ar`, `ai`, `cr`, `ci` | 3FEFFFEC046253DC, BF71DBABD6B9984B, 3F61B7277DACB9C8, 3EE0F3BD8A796E7A |
| Row 65: entry of `Field`, slot, `t`, `v`, `k` | 64, 5, 162290600980094643, 2, 0 |
| Row 65: `S` | 3FC8E451B8B6B661, BFEF46A043E7B3F6, 3FB54EB00109A1B3 |
| Row 65: `spin_axis(t, 2)` | 3FE5A3409707C57E, 3FB1503B5422CAC8, BFE779DB05834207 |
| Row 65: `U` | BFF982E7F17507DF, 3FFBC7D85BC1E7FA, 3FE673E8C0000000 |
| Row 65: `move` | BE6D453A3497FF20 |
| Row 65: `field_angle(t, S, 2, move)` | 3F71B4149FED13CE |
| Row 65: `track` x in slot 5 | 40B3B2702B446558 |
| Row 65: c8 in slot 5, c9, c10, c11, c7 | C06091F95C403AA4, 3E7D9546, BEDAD733, 3F339F46, D282B800 |

## 7.15 Checks a reader should make

- `d_start`, `length`, `file_row` and `d_phase` have `nv` values, `zq` has `3 nv`, `length` is
  not negative, and `file_row` lies in 0 to `n - 1`.
- The four arrays of control points have `off[nv]` values each, and every `nk[v]` is at least 4.
- `qv` has `4 nv` values, `qr` has `3 nv`, and `qb` has three per distinct source of the valid rows.
- The samples split into `nv` passages, and the first time of each equals `start`.
- `at` and `word` have equal lengths, and every index is in range.
- `cls` has `ns` values.
- `angles`, `observer` and `zeta` end exactly after their last field.

## 7.16 Source files

| Sections | Source |
| --- | --- |
| 7.3 to 7.5, 7.7, 7.8 | `python/novasaur/gaia/max/attitude.py` |
| 7.6, 7.10 to 7.12 | `python/novasaur/gaia/max/field_angle.py` |
| 7.9 | `python/novasaur/gaia/max/barycentre.py` |
