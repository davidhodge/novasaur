# 3. Arithmetic

The decoder repeats calculations of the writer and needs the same bits. This chapter defines
every shared function to the last bit. The rules of the README apply: each `+ - * /` and square root is one
IEEE 754 operation, rounded to nearest, ties to even, in the order written. No fused multiply-add.

Functions of one or two numbers apply to arrays element by element. All values are f64 unless the text says
otherwise. An f32 argument of a function of Section 3.2 is first converted to f64, which is exact.

NaN results carry no information: their sign and payload are never used. Where a chapter stores a NaN,
it says which word.

## 3.1 Constants

| Name | Value |
| --- | --- |
| `DEG2RAD` | 0.017453292519943295 |
| `RAD2DEG` | 57.29577951308232 |

Decimal constants in this chapter are converted to the nearest f64.

## 3.2 Elementary functions

System libraries differ in the last bit. Do not use them here, except for the square root.

### `sincos(x)`, `sin(x)`, `cos(x)`

`sincos` gives the pair (sine, cosine). `sin` and `cos` are its parts.

```
PIO2_1   = 1.5707963267341256        # word 3ff921fb54400000
PIO2_1T  = 6.077100506506192e-11     # word 3dd0b4611a626331
INV_PIO2 = 0.6366197723675814

S1 = -1.66666666666666324348e-01     C1 =  4.16666666666666019037e-02
S2 =  8.33333333332248946124e-03     C2 = -1.38888888888741095749e-03
S3 = -1.98412698298579493134e-04     C3 =  2.48015872894767294178e-05
S4 =  2.75573137070700676789e-06     C4 = -2.75573143513906633035e-07
S5 = -2.50507602534068634195e-08     C5 =  2.08757232129817482790e-09
S6 =  1.58969099521155010221e-10     C6 = -1.13596475577881948265e-11

sincos(x):
    if x is NaN or infinite: return NaN, NaN
    k  = rint(x * INV_PIO2)
    t  = x - k * PIO2_1
    w  = k * PIO2_1T
    y0 = t - w
    y1 = (t - y0) - w
    z  = y0 * y0
    v  = z * y0
    rs = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)))
    s  = y0 - ((z * (0.5 * y1 - v * rs) - y1) - v * S1)
    rc = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))))
    h  = 0.5 * z
    a  = 1.0 - h
    c  = a + (((1.0 - a) - h) + (z * rc - y0 * y1))
    q  = i64(k) & 3
    q = 0: return  s,  c
    q = 1: return  c, -s
    q = 2: return -s, -c
    q = 3: return -c,  s
```

`i64(k)` limits `k` to the range of i64 if it is outside. This matters only for `|x|` above 10^19. There is
no exact reduction of large arguments: the formula holds as it stands for all sizes. `sincos(-0.0)` is (+0.0, 1.0).

Chapter 10 defines a second sine and cosine, `sincos87`, with other last bits. A chapter that needs it names it.

### `atan2(y, x)`

```
PI   = 3.141592653589793     PI_2 = 1.5707963267948966
PI_4 = 0.7853981633974483    TAN_PI_8 = 0.41421356237309503
A[i] = (+1.0 if i is even else -1.0) / (2 i + 1)     for i = 0 .. 20, one f64 division

atan2(y, x):
    if x or y is NaN or infinite: return NaN
    if x == 0 and y == 0: return +0.0
    ay = |y|; ax = |x|
    swap = ay > ax
    t = ax / ay if swap else ay / ax
    high = t > TAN_PI_8
    u = (t - 1.0) / (t + 1.0) if high else t
    u2 = u * u
    p = A[20]
    for i in 19, 18, .., 0: p = A[i] + u2 * p
    r = u * p
    if high:    r = PI_4 + r
    if swap:    r = PI_2 - r
    if x < 0.0: r = PI - r
    if y < 0.0: r = -r
    return r
```

A zero `y` of either sign counts as not negative: `atan2(-0.0, -1.0)` is `+PI`.

### Functions from `libm`

These are the functions of the Rust crate `libm`, version 0.2.16, in its portable f64 form. They use only
`+ - * /`, square roots and bit operations, so any faithful translation gives the same bits. The third column
names the C source that the crate follows. Current C libraries, recent versions of musl included, use other
algorithms for most of these functions and give other last bits.

| Name here | Crate function | Origin |
| --- | --- | --- |
| `asin(x)` | `asin(x)` | FreeBSD `e_asin.c` |
| `exp2(x)` | `exp2(x)` | FreeBSD `s_exp2.c`, table of 256 pairs |
| `log2(x)` | `log2(x)` | FreeBSD `e_log2.c` |
| `pow10(x)` | `pow(10.0, x)` | FreeBSD `e_pow.c` |
| `hypot(x, y)` | `hypot(x, y)` | musl `hypot.c` |
| `log(x)`, `exp(x)` | `log(x)`, `exp(x)` | FreeBSD `e_log.c`, `e_exp.c` |
| `erfc(x)` | `erfc(x)` | FreeBSD `s_erf.c` |
| `expf(x)` | `expf(x)`, f32 | FreeBSD `e_expf.c` |

There is no step before or after the call. The results for special arguments are those of the crate:

- `asin`: NaN outside -1 .. 1. `asin(x) = x` for normal `|x| < 2^-26`.
- `exp2`: +infinity from 1024 on, +0.0 from -1075 down.
- `log2`: -infinity for zero of either sign, NaN below zero, `log2(1) = +0.0`.
- `pow10`: the shortcuts of `pow` apply: exponent 0 gives 1, 1 gives 10, -1 gives `1.0 / 10.0`, 2 gives 100 and
  0.5 gives the square root of 10.
- `hypot`: an infinite argument gives +infinity, even next to a NaN.

### Check values

Results as f64 words (hex).

| Call | Result |
| --- | --- |
| `sincos(0.5)` | 3fdeaee8744b05f0, 3fec1528065b7d50 |
| `sincos(-3.0)` | bfc210386db6d55b, bfefae04be85e5d2 |
| `sincos(100.0)` | bfe03425b78c4db8, 3feb981dbf665fdf |
| `sincos(1000000.0)` | bfd6664b2568d867, 3fedf9df9906d32c |
| `atan2(1.0, 2.0)` | 3fddac670561bb4f |
| `atan2(2.0, 1.0)` | 3ff1b6e192ebbe44 |
| `atan2(-1.0, -3.0)` | c0068f095fdf593c |
| `asin(0.3)`, `asin(0.7)`, `asin(0.99)` | 3fd380159e14f6ff, 3fe8d00e692afd95, 3ff6de3c6f33d51d |
| `exp2(0.3)`, `exp2(-7.7)` | 3ff3b2c47bff8329, 3f73b2c47bff8328 |
| `log2(3.0)`, `log2(0.1)` | 3ff95c01a39fbd68, c00a934f0979a371 |
| `pow10(0.3)`, `pow10(-2.5)` | 3fffec982d5bb8af, 3f69e7c6e43390b7 |
| `hypot(0.1, 0.7)` | 3fe6a09e667f3bcc |

The rows above find gross errors. Many system libraries pass them. The rows below separate these functions
from others. In all of them but the last, the defined result is not the correctly rounded one.

| Call | Result | Correctly rounded |
| --- | --- | --- |
| `sin(0.369)` | 3fd7156dd4aa80ad | 3fd7156dd4aa80ae |
| `cos(0.258)` | 3feef0dce5366152 | 3feef0dce5366151 |
| `atan2(0.01, 1.0)` | 3f847ab48b1efb5e | 3f847ab48b1efb5d |
| `asin(0.32)` | 3fd4d8c07dd17d7c | 3fd4d8c07dd17d7d |
| `log2(1.3)` | 3fd83988d0c1f60e | 3fd83988d0c1f60d |
| `pow10(-0.038)` | 3fed51ada21ff876 | 3fed51ada21ff877 |
| `hypot(0.4, 1.0)` | 3ff13b86ea20ae5d | 3ff13b86ea20ae5c |
| `exp2(-8.477)` | 3f66fdb4fb890b21 | the same |

`log` and `exp` are checked by the tables of Section 2.11.

## 3.3 Small functions

| Name | Result |
| --- | --- |
| `rint(x)` | nearest integer as a float, ties to even. Keeps the sign of zero |
| `maximum(a, b)` | NaN if one of them is NaN, else `a if a >= b else b` |
| `minimum(a, b)` | NaN if one of them is NaN, else `a if a <= b else b` |
| `clip(x, lo, hi)` | `minimum(maximum(x, lo), hi)`. NaN stays NaN |
| `nan_to_num(x)` | NaN becomes +0.0, plus or minus infinity becomes the largest or smallest finite value of the type of `x`. All else stays |
| `next_up(x)`, `next_down(x)` | the neighboring f64 above or below |
| `spacing(x)` | distance from `x` to the next value of its type (f32 or f64) that is larger in magnitude, with the sign of `x`. The result has the type of `x`. Zero of either sign gives the smallest positive subnormal number. NaN for NaN and infinity |
| `exponent(x)` | the integer `e` with `abs(x) = m * 2^e` and `0.5 <= m < 1`. 0 for zero, NaN and infinity |
| `to_i64(x)` | the integer part of `x` (toward zero). NaN and values outside the i64 range give -2^63 |
| `to_i32(x)` | the integer part of `x`. NaN and values whose integer part is outside the i32 range give -2^31 |
| `to_i16(x)` | the low 16 bits of `to_i32(x)`, read as i16 |

If `a` and `b` are zeros of different sign, the sign of the result of `maximum`, `minimum` and `clip` is open. A reader may
return either zero.

`floor_divide(a, b)` for f64 is not simply `floor(a / b)`:

```
floor_divide(a, b):
    if b == 0: return a / b
    m = fmod(a, b)                                # exact remainder with the sign of a
    d = (a - m) / b
    if m != 0 and (b < 0) != (m < 0): d = d - 1.0
    if d == 0: return zero with the sign of a / b
    f = floor(d)
    if d - f > 0.5: f = f + 1.0
    return f
```

## 3.4 Sums

The order of the additions is part of the definition. "Starting from zero" means that the first operation is
`0.0 + first term`.

- **`fsum_mean(x)`**: the exact sum of all values as real numbers, rounded once to the nearest f64 (ties to even),
  then divided by the number of values. This is `math.fsum(x) / len(x)` in Python.
- **`row_sum(x)`**: for each row, `((x[0] + x[1]) + x[2]) + ...` from the first column to the last, in the type of `x`.
  There is no zero at the start.
- **`cumsum(x)`**: the running sum. `out[0] = x[0]`, `out[i] = out[i-1] + x[i]`. Sums of integers wrap in 64 bits.
- **`group_sum(group, values, count)`**: an array `out` with `max(count, max(group) + 1)` entries, all +0.0 at the start.
  Then for each `i` in increasing order `out[group[i]] = out[group[i]] + values[i]`. Without `count`, it is 0.

### `pairwise(x)`

An inner function that adds `n` values in the order of NumPy's float sums.

```
pairwise(x):                                       # n = len(x)
    if n < 8:
        r = -0.0
        for v in x: r = r + v
        return r
    if n <= 128:
        r[0..7] = x[0..7]
        i = 8
        while i < n - (n % 8):
            for k in 0 .. 7: r[k] = r[k] + x[i + k]
            i = i + 8
        s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        while i < n: s = s + x[i]; i = i + 1
        return s
    h = n // 2
    h = h - (h % 8)
    return pairwise(x[0:h]) + pairwise(x[h:n])
```

- **`pairwise_sum(x)`** = `0.0 + pairwise(x)`.
- **`pairwise_mean(x)`** = `pairwise_sum(x) / n`.
- **`segment_sum(x, starts)`**: one sum per entry of `starts`. Segment `j` runs from `starts[j]` to `starts[j+1]`, the
  last one to the end of `x`. No segment is empty. The first value stays apart:

```
segment_sum of the values s[0:n] = s[0] + pairwise(s[1:n])
```

  So the blocks of eight begin at the second value of the segment. For a segment of one value the result is that value.

Check: for `x[i] = 1.0 / (i + 1)` with 300 values, `pairwise_sum(x)` is 40192172a3e6965a, `segment_sum(x, [0])` is
40192172a3e69659 and the plain sum from left to right is 40192172a3e69658.

## 3.5 Vectors

Vectors have three components, numbered 0 to 2.

```
cross(a, b) = (a1 * b2 - a2 * b1,  a2 * b0 - a0 * b2,  a0 * b1 - a1 * b0)
dot3(a, b)  = (a0 * b0 + a1 * b1) + a2 * b2
```

Both work in the type of their arguments: f64, or f32 if both arguments are f32. If only one side is f32, it is converted to f64
first. `dot3` has no `0.0 +` at the start, so its result can be -0.0.

## 3.6 Order and groups

### Comparison

Sorting uses the numerical order. -0.0 and 0.0 are equal. All NaN are equal to each other and come after +infinity.

- **`argsort(x)`**: the positions of the elements in increasing order. The sort is stable: equal elements keep their order.
- **`lexsort(minor, major)`**: the positions sorted by `major`, and by `minor` where `major` is equal. Stable. The *second*
  argument is the main key.
- **`rank(x)`**: for each element, the number of distinct values below it. This numbers the distinct values from 0 in
  increasing order.
- **`runs(x)`**: two arrays for the runs of equal neighbors: the position where each run starts (the first is 0), and for every
  element the number of its run, from 0. Equal values that are not next to each other are in different runs.
- **`search_left(a, x)`**: the number of elements of the increasing array `a` that are smaller than `x`.
- **`search_right(a, x)`**: the number of elements of `a` that are smaller than or equal to `x`.

### Medians

- **`median(x)`**, f64: NaN if `x` is empty or holds a NaN. Otherwise sort. With an odd number of values it is the middle one,
  with an even number `(lo + hi) / 2.0` of the two middle ones. A result of -0.0 becomes +0.0.

### `quantiles_f32(x, shares)`

`x` is an f32 array of `n` values, `shares` are f64 numbers from 0 to 1. The results are f64.

```
y = x sorted, NaN last
for each share:
    at = (n - 1) * share                 # f64
    low = floor(at)
    t = at - low
    a = y[low]; b = y[min(low + 1, n - 1)]
    step = b - a                         # rounded to f32, then converted to f64
    if t >= 0.5: q = f64(b) - step * (1.0 - t)
    else:        q = f64(a) + step * t
```

Check: for the values 1, 2, 4, 8 and the shares 0.1 and 0.7, the results are 1.3 and 4.399999999999999.

## 3.7 `solve(A, b)`

Solves `A x = b` for an `m` by `m` matrix by elimination with row pivots. For a stack of systems, each is solved
on its own. Inputs of other types are converted to f64.

```
solve(A, b):                                       # works on copies
    for c in 0 .. m-1:
        # pivot: the first NaN in column c from row c down, if there is one,
        #        else the first row with the largest |A[r][c]|
        p = pivot row, c <= p < m
        swap rows c and p of A and of b
        for r in c+1 .. m-1:
            f = A[r][c] / A[c][c]
            for k in c+1 .. m-1: A[r][k] = A[r][k] - f * A[c][k]
            b[r] = b[r] - f * b[c]
    for r in m-1 .. 0, downwards:
        s = b[r]
        for c in r+1 .. m-1: s = s - A[r][c] * x[c]
        x[r] = s / A[r][r]
    return x
```

There is no test for a singular matrix. A zero pivot is divided by, and the result holds infinities or NaN. A factor `f` of zero
gets no special treatment.

## 3.8 Evaluating stored fits

### `predict(x, coef)`

For each row of `x`: `v = 0.0`, then for each column `j` in increasing order `v = v + x[j] * coef[j]`.

### `group_predict(blocks, start)`

Adds the contributions of several fitted terms to a number. Every block has a group number per value, a table of coefficients per
group, and one of three forms. For each value `i`:

```
v = start
for each block in order:
    c = coefficients of group[i] in this block
    constant block: v = v + c[0]
    slope block:    v = v + x[i] * c[0]
    row block:      v = v + (((x[i][0] * c[0] + x[i][1] * c[1]) + x[i][2] * c[2]) + ...)
```

The inner sum of a row block starts with its first product and is complete before it is added to `v`.

### `time_step(state, last, plane, group, x, tm, var, good, z, ridge)`

One step of a running line fit per row. `state` holds five f64 sums per row, `sw sx sxx sy sxy`. `last` is absent in the
first step. Afterwards it holds the results of the step before: variance `last.var`, value `last.d` (i64), `last.geom` (i64) and position `last.z`.
`plane` holds three coefficients per group. For each row:

```
if last is present:
    wt  = 1.0 / last.var
    y   = f64(last.d - last.geom)                 # i64 difference, wraps
    sw  = sw + wt
    sx  = sx + wt * last.z
    sxx = sxx + wt * (last.z * last.z)
    sy  = sy + wt * y
    sxy = sxy + wt * y * last.z
geom = to_i64(rint((plane[0][group] + plane[1][group] * x) + plane[2][group] * tm))
xm  = sx / sw
ym  = sy / sw
den = (sxx - sx * xm) + ridge
if den <= 1e-8: den = 1e-8                        # NaN stays
gain   = (sxy - sx * ym) / den
center = geom + to_i64(rint(ym + (z - xm) * gain))    # wraps
zone   = 6 if not good, else clip(floor(0.5 * log2(var + 1.0 / sw)), -2.0, 5.0) as an integer (NaN gives 0)
```

The results are `geom`, `center`, `zone` and the changed `state`.

## Checks a reader should make

- The check values of Section 3.2 come out bit for bit, on every platform on which the reader runs.
- The compiler does not contract `a * b + c` into a fused multiply-add and does not reorder sums. On arm64, C compilers
  contract by default (`-ffp-contract=off` stops them).
- The results do not depend on the number of threads or on the width of vector registers.
