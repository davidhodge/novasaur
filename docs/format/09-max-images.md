# 9. Max: images

This chapter defines five streams of Max and two objects that other chapters use.

| Stream | Restores | Needs |
| --- | --- | --- |
| `error_mask` | which image errors are missing, a magnitude law, the *rough errors* | `m`, `f`, `row`, kept rows, quality flags, c14, c30, c31, c32 |
| `error_al` | c28 | `error_mask`, `track`, c1, c6, c33, c34, c35, c36 |
| `error_ac` | c29 | as `error_al`, and c28 |
| `color_al` | c12 | `start`, `Field`, `S`, velocity, c2, c6, c18, c28, c30, c31, c32, c36 |
| `color_ac` | c13 | `color_al`, c29 |

| Object | Section | Used by |
| --- | --- | --- |
| The error grid | 9.2 | `error_al`, `error_ac`, and `centroid_error` (5.12) |
| The residual network `Net` | 9.3 | `error_al`, `error_ac`, and the positions (Chapter 10) |

Each of the five streams is the content of one `blob`. Positions in this text count from the first byte
inside that blob.

**Rows.** `error_mask`, `error_al` and `error_ac` work on the *kept rows* only (8.8,
`duplicates`). `K` is their number. In 9.4 to 9.10 a row `i` runs from 0 to K-1 over the kept rows in
file order, and every column (`m`, `f`, `row`, `track.x`, c1, c6 and so on) is first reduced
to these rows. The results c28 and c29 are spread to all n rows with `spread` of 8.8.
The color factors (9.11 to 9.15) work on all n rows.

**Cells.** A cell is a pair of row and slot. The *cell number* is `10*i + c`.

**Slot order.** The slots are decoded in this order everywhere in 9.8 to 9.10:

```
ORDER = 4, 3, 2, 1, 5, 6, 7, 8, 9, 0
```

## 9.1 Helpers

`clip`, `spacing` and `exponent` are those of 3.3, and the elementary functions those of 3.2. `argsort` is that of 3.6 and
`group_sum` that of 3.4. `trunc(x)` is the integer part of x, toward zero. `f32(x)` rounds an f64 to the
nearest f32, ties to even. `f64(x)` converts an f32 exactly, and an integer to the nearest f64. An f32 that meets an f64 in an
expression becomes an f64 first.

```
bits(x)        # x: f32. Its word as u32. from_bits(w) is the inverse

num(x, v)      # x: f32. f64(x), but v for NaN, 1.7976931348623157e308 for +infinity and
               # -1.7976931348623157e308 for -infinity

log_word(w)    # w: u32 word of an f32. Result f64
    v = f64(from_bits(w))
    return log2(v) if v > 1e-30 and v < 1e30 else 0.0        # NaN gives 0.0

bit(a, b)      # a: i32. (a >> b) & 1
```

`UNFITTED` is the word 0x4D44B59E, and `NAN32` the word 0x7FC00000.

Constants with a decimal point are f64 unless the text says f32. An f32 constant is the
f32 nearest to the decimal number.

## 9.2 The error grid

The catalogue computed c28 and c29 as the product of an f32 and a fixed scale, rounded to f32. For
such a scale only some of the words can occur. The grid numbers these words consecutively.

`H = 8388608` (2^23). A grid has one parameter `m`, the scale divided by the power of two that
brings it between 1 and 2, and three integers that follow from it.

| Grid | Scale | `m` (f64) | `first` | `dense` | `size` |
| --- | --- | --- | --- | --- | --- |
| Along scan (AL) | 58.932801784649996 | 1.8416500557703124 | 15448880 | 7060272 | 7781547 |
| Across scan (AC) | 176.798 | 1.381234375 | 11586634 | 3198026 | 6955956 |

```
first = rint(H * m)
dense = first - H
p     = the smallest integer with rint(p * m) >= 2 * H
size  = dense + p - H                              # words per power of two
```

Two functions map between words and numbers. All integers are i64. Products and quotients are f64.

```
ord(w):                                            # w: u32
    y = (w & (H - 1)) + H
    if y >= first: k = dense + max(rint(y / m), H)
    else:          k = y
    return (w >> 23) * size + k - H

word(o):
    e = o // size                                  # rounds toward minus infinity
    k = o - e * size
    if k >= dense: y = rint(f64(k - dense + H) * m)
    else:          y = k + H
    return u32(e * H + y - H)                      # the low 32 bits
```

`word(ord(w))` is w for a word that can occur, and a neighbor of w for any other word.

**`refine`.** Section 5.12 needs the value before its last rounding. `refine(a)` takes an f32 `a` with
the word w and returns an f64 value and a flag `ambiguous`.

```
refine(a):
    y    = (w & (H - 1)) + H
    half = m if y >= first else m * 0.5
    p    = rint(f64(y) / half)
    hits = 0; total = 0.0
    for d in -1.0, 0.0, 1.0:
        v = (p + d) * half
        if rint(v) == y: hits += 1; total = total + v
    val = total / hits if hits > 0 else f64(y)
    ambiguous = (hits != 1)
    if a is finite and a > 0: value = f64(a) * (val / f64(y))
    else:                     value = f64(a)
    return value, ambiguous
```

The flag is computed for every word, also for NaN, zero and negative numbers. NaN has y = 12582912.

## 9.3 The residual network

A small neural network predicts the center and the spread of a residual. It starts from fixed weights
and learns from every value after that value is decoded. The packet holds no weights.

**All arithmetic of this section is f32 unless the text says otherwise.** Every operation is rounded
to f32 on its own. There is no fused multiply-add.

### 9.3.1 State

`Net(features, contexts, groups, rate, decay, hidden)` creates a network. `features` is the number F of
inputs per value that the caller supplies. `contexts` lists the sizes of the context sets of the adaptive model. A
reader that makes its cells on first use only needs their number.
`groups` lists the sizes of g >= 1 *group sets*. Every value belongs to one group of each set. `rate` and `decay` are f32.
`hidden` is a pair (n1, n2).

| State | Type | Shape | Initial value |
| --- | --- | --- | --- |
| `W[l]`, l = 0, 1, 2 | f32 | (NI[l] + 1, NO[l]) | See 9.3.2 |
| `rx[l]` | f32 | NI[l] | 0.0 |
| `rd[l]` | f32 | NO[l] | 0.0 |
| `mean[s]`, one per group set s | f32 | (groups[s], 2) | 0.0 |
| `past` | f32 | (size of the last group set, 6) | 0.0 |
| `step` | integer | 1 | 0 |
| `model` | | | `AdaptiveModel(len(contexts), 1000)` of 2.11, in its start state |

The number of network inputs is `N = F + 2 * g + 6`. The layers have these sizes:

| Layer | Inputs NI | Outputs NO |
| --- | --- | --- |
| 0 | N | n1 |
| 1 | n1 | n2 |
| 2 | n2 | 2 |

`W[l][i][j]` is the weight from input i to output j. Row NI[l] holds the biases.

The networks of the format:

| Use | F | `contexts` | `groups` | `rate` | `decay` | `hidden` | N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `error_al` | 111 | 1, 10, 21, 8 | 16, number of sources | 0.0006 | 7e-7 | 128, 48 | 121 |
| `error_ac` | 113 | 1, 10, 21, 8 | 16, number of sources | 0.0006 | 7e-7 | 128, 48 | 123 |
| Positions | See 10.7.1 | | | | | | |

### 9.3.2 Initial weights

The weights come from a linear congruential generator on u32. One sequence runs through all
three layers. It has the same start for every network of the format.

```
seed = 12345
for l in 0, 1, 2:
    gain = (0.35, 0.5, 0.1)[l]                     # f32
    for i in 0 .. NI[l]:                           # NI[l] + 1 rows, the last one is the bias
        for j in 0 .. NO[l]-1:
            seed = (seed * 1664525 + 1013904223) mod 2^32
            u = f32(seed >> 8) / 16777216.0 - 0.5
            W[l][i][j] = u * gain if i < NI[l] else 0.0
```

The generator also advances for each bias, whose value is not used. `f32(seed >> 8)`, the quotient and
the difference are exact. Only the product rounds. Section 9.16 has check values.

### 9.3.3 Prediction

`predict(f, grp)` takes the F features (f32) and one group number per set. It returns two f32:
`mu`, the expected residual, and `ls`, the natural logarithm of its spread.

```
x[0 .. F-1] = f
at = F
for s in 0 .. g-1:
    x[at]     = clip(mean[s][grp[s]][0], -4.0, 4.0)
    x[at + 1] = clip(mean[s][grp[s]][1], -4.0, 4.0)
    at += 2
x[at .. at+5] = past[grp[g-1]][0 .. 5]

h1 = bend(forward(0, x))
h2 = bend(forward(1, h1))
o  = forward(2, h2)
o0 = clip(o[0], -60.0, 60.0)
o1 = clip(o[1], -6.0, 6.0)
return mu = o0, ls = o1
```

```
forward(l, a):                                     # one layer
    y[j] = W[l][NI[l]][j]                          # for all j: start from the bias
    for i in 0 .. NI[l]-1, ascending:
        if a[i] != 0.0:
            y[j] = y[j] + a[i] * W[l][i][j]        # for all j: one product, one sum
    return y

bend(y):  each element q becomes q if q > 0.0, else 0.1 * q       # 0.1 as f32
```

The sum for one output runs over the inputs in ascending order. The outputs are independent of
each other, so an implementation may compute them side by side.

`x`, `h1`, `h2`, `o0` and `o1` are kept for the learning step.

### 9.3.4 Learning

After each value the caller computes its residual `r` (f32) and `e = r - mu` (f32), and calls
`learn(r, e, grp)`. There is exactly one `learn` after each `predict`, and before the next one.
The function first updates the running values:

```
near = clip(r, -6.0, 6.0)
for s in 0 .. g-1:
    q = mean[s][grp[s]]
    q[0] = q[0] + (near - q[0]) * 0.125
    q[1] = q[1] + (near - q[1]) * 0.015625
p = past[grp[g-1]]
v = clip(e, -4.0, 4.0)
p[2] = p[1];  p[1] = p[0];  p[0] = v
p[3] = p[3] + (v - p[3]) * 0.125
p[4] = p[4] + (v - p[4]) * 0.03
p[5] = p[5] + (|v| - p[5]) * 0.06
```

Then it computes the step size and the gradient at the output. The likelihood is that of a
Student-t distribution with 5 degrees of freedom.

```
step = step + 1
lr = rate / (1.0 + f32(step) * decay)
k  = max(0.0005, 1.0 / f32(step))
e  = r - o0
t  = 6.0 / (expf(2.0 * o1) * 5.0 + e * e)
g2 = (clip((-e) * t, -8.0, 8.0),  1.0 - (e * e) * t)
```

Then it goes back through the layers. The gradient for a layer's input is taken from the weights
before that layer is updated.

```
d2 = unbend(back(2, g2), h2)
update(2, h2, g2)
d1 = unbend(back(1, d2), h1)
update(1, h1, d2)
update(0, x, d1)
```

```
unbend(d, h):  d[i] becomes 0.1 * d[i] if h[i] <= 0.0, else stays        # h after bend

back(l, dy):                                       # for every input i of the layer
    cut = NO[l] // 8 * 8
    s[0 .. 7] = 0.0
    for j in 0 .. cut-1, ascending:
        s[j mod 8] = s[j mod 8] + W[l][i][j] * dy[j]
    total = 0.0
    for q in 0 .. 7: total = total + s[q]
    for j in cut .. NO[l]-1: total = total + W[l][i][j] * dy[j]
    dx[i] = total
```

The order of additions in `back` matters. There are eight partial sums, one for each value of
`j mod 8`. They are added from first to last, and the terms behind the last full block of eight follow one
by one. For layer 2, which has two outputs, all terms are of the last kind.

```
update(l, a, dy):
    for every input i:
        rx[l][i] = rx[l][i] + (a[i] * a[i] - rx[l][i]) * k
        q[i] = a[i] / (sqrt(rx[l][i]) + 0.01)
    for every output j:
        rd[l][j] = rd[l][j] + (dy[j] * dy[j] - rd[l][j]) * k
        v[j] = (dy[j] * (1.0 / (sqrt(rd[l][j]) + 1e-6))) * lr
    for every input i with a[i] != 0.0, and every j:
        W[l][i][j] = W[l][i][j] - q[i] * v[j]
    b = 1.0 / (1.0 + 0.01)
    for every j:
        W[l][NI[l]][j] = W[l][NI[l]][j] - b * v[j]
```

`rx` changes for all inputs, also for those that are zero. `sqrt` is the correctly rounded f32 root.

`expf` is the f32 exponential of 3.2. Its argument lies between -12 and 12.

### 9.3.5 Decoding with the network

The values of a network arrive in one or more blobs. **Every blob gets a new `RangeDecoder` (2.10). The state of 9.3.1,
including `model`, passes from one blob to the next.** `model.value(decoder, scale, ctx)` is that of 2.11 and gives one signed integer.

For the f32 words of this chapter, one value is decoded as follows. `z` (f64) is an estimate of the
logarithm to base 2 of the value, and `grid` is one of the grids of 9.2. Residuals are measured in units
of 0.05. Here f64 and f32 are mixed: an f32 is converted to f64 where it meets an f64.

```
decode_word(decoder, net, grid, z, f, grp, ctx):
    mu, ls = net.predict(f, grp)
    val  = f32(exp2(clip(z + f64(mu) * 0.05, -100.0, 100.0)))
    pw   = bits(val)                                                   # u32
    mant = f64(pw & 0x7FFFFF) / 8388608.0 + 1.0
    s    = f64(ls) * 1.4426950408889634
           + log2(mant * 0.05 * 0.6931471805599453 * 8388608.0)        # products from left to right
    scale = i32(rint(s * 256.0))
    w = grid.word(grid.ord(pw) + net.model.value(decoder, scale, ctx))
    v = f64(from_bits(w))
    if v > 1e-30 and v < 1e30: r = f32(clip((log2(v) - z) / 0.05, -60.0, 60.0))
    else:                      r = mu
    e = r - mu                                                         # f32
    net.learn(r, e, grp)
    return w, e
```

Chapter 10 uses the same network for integers. Section 10.7 defines its own version of this function and its own
parameters.

## 9.4 Row quantities

These f64 values exist for each kept row before the times are known. They come from c30 (`g`), c14 (`nu`), c31
(`class`), c32 (`gate`), `m`, `f` and `row`.

```
G     = clip(num(g, 18.0), 8.0, 22.0)
x     = clip(G - 18.0, -5.0, 4.0)
b     = pow10(0.4 * (x - 0.5))
prior = 0.6643856 * x + 0.5 * log2(1.0 + b) - 0.8
sky   = b / (1.0 + b)
NU    = clip(num(nu, 1.45), 0.9, 2.2)
wide  = 1.45 / NU - 1.0
off   = max(0.0, 13.0 - G)
group = 8 * f + row                                # integer, 0 to 15
count = number of slots with m[i][c] true          # integer, 0 to 10
```

`group` uses the field of view `f` and the detector row `row` that the stream `rows` restores.

## 9.5 Stream `error_mask`

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `mode` | u8 | 1 | 1 if the networks see the quality flags, 0 if not. Any other value is an error |
| `empty_miss` | `bools` | 10 E | Differences from the expected mask in the E rows without a scan angle |
| `other_miss` | `array(u64)` | any | Cell numbers of the differences in all other rows |
| `hold` | `bools` | K | Rows whose sky mapper image has no fit |
| `law` | `array(i16)` | 300 | Coefficients of the magnitude law, 30 for each of the slots 0 to 9 |

An *empty* row has no true value in `m`. E is the number of empty kept rows.

`miss[i][c]` is true if c28 holds the word `NAN32`. It starts from an expectation and then changes where
the stream says so:

```
for every kept row i and slot c:
    if row i is empty: miss[i][c] = (c == 9 and row[i] == 4)
    else:              miss[i][c] = not m[i][c]
for the empty rows in ascending order, and c = 0 .. 9:
    miss[i][c] = miss[i][c] xor (next value of empty_miss)
for each cell number p in other_miss:
    miss[p // 10][p mod 10] = not miss[p // 10][p mod 10]
```

With E = 0, `empty_miss` is the empty `bools`. `hold[i]` is true if c28 holds the word `UNFITTED` in
slot 0 of row i. Other NaN words are not marked as missing. They are restored by the escapes of 9.8.

**Quality flags.** With mode 1 the features of 9.9 use the columns c23 (`acq`), c24 (`proc`) and c25 (`ccd`, 10 slots) as
i32. Section 4.10 reads them from the layout stream. They are reduced to the kept rows. With mode 0 the
reader does not look for them.

## 9.6 The magnitude law

The *base terms* of a row are eight f64 values:

| Term | Value |
| --- | --- |
| 0 | 1.0 |
| 1 | `x` |
| 2 | `x * x` |
| 3 | `x * x * x` |
| 4 | `off` |
| 5 | `off * off` |
| 6 | 1.0 if `G < 13.0`, else 0.0 |
| 7 | `wide` |

The *law terms* of slot c are 30 values: the base terms, then 7 indicators (1.0 or 0.0) of `gate[i][c]` equal to
4, 7, 8, 9, 10, 11, 12, then 15 indicators of `group[i]` equal to 1, 2, ..., 15.

```
law_sum(terms, coef):                              # coef: i16
    y = 0.0
    for q in 0 .. len(coef)-1:
        y = y + terms[q] * (f64(coef[q]) / 2048.0)
    return y

z_law[i][c] = prior[i] + law_sum(law terms of row i and slot c, law[30*c .. 30*c + 29])
```

`z_law` estimates the logarithm to base 2 of c28. It exists for all cells, also for missing ones.

**Rough errors.** The times (Chapter 8) and the injection distances (5.11) need a stand-in for c28 before
c28 is known. It is an f32 for every kept row and slot:

```
rough[i][c] = f32(exp2(clip(z_law[i][c], -20.0, 20.0)))
rough[i][c] = the NaN with the word NAN32          # where miss[i][c]
rough[i][0] = the f32 with the word UNFITTED       # where hold[i]
```

The three lines apply in this order.

## 9.7 Geometry of the images

These values need c6 (`t`, i64), c33 (`charge`), c34 (`rate`), c35 (`phase`), c36 (`mu`), c1 and `track` (7.12). They are f64 unless
stated.

```
src[i]      = rank of c1[i] among the distinct values of c1 in the kept rows, ascending, from 0
when[i]     = clip(f64(t[i][5] - 232000000000000000) / 85e15, -2.0, 2.0)
ph[i][c]    = num(phase[i][c], 0.0)
u[i][c]     = num(mu[i][c], 0.0) / 1000.0 - 1.0
rt[i]       = clip(num(rate[i], 0.0), -1.5, 1.5)
q[i][c]     = clip(num(charge[i][c], 2000.0), 0.0, 2000.0)
X[i][c]     = track.x[i][c]
```

**Coding order.** `sequence` lists the kept rows by `t[i][5]`, with a stable `argsort`.

**Position in the window.** For every slot c, with `ok[i]` true where `|X[i][c]| > 0`:

```
raw[i]     = X[i][c] - num(mu[i][c], 0.0)
mean[j]    = (sum of raw[i] over the rows with ok[i] and group[i] == j)
             / f64(max(number of these rows, 1))                       # j = 0 .. 15
fine[i][c] = clip(raw[i] - mean[group[i]], -2.0, 2.0)  if ok[i], else 0.0
```

The sums start at 0.0 and add in ascending order of i, as `group_sum` does.

**Parity of the sky mapper.** A sample of the sky mapper spans two pixel periods. `pair[i]` says
which of the two an image falls on, relative to the first image of the passage. Let
`s[i] = track.v[i] + 1`, so that rows without a scan angle have s = 0, and `n_parity = max(track.v) + 2`.

```
first[a]  = minimum of t[i][0] over the rows with s[i] == a             # i64
turn[i]   = f64(t[i][0] - first[s[i]]) / PIXEL_TIME - ph[i][0]
turn0[a]  = turn[i] of the lowest row i with s[i] == a and t[i][0] == first[a]
pair[i]   = i64(rint(turn[i] - turn0[s[i]])) & 1
```

`PIXEL_TIME` is 982800.01378 (5.1). `& 1` acts on the two's complement, so that -1 gives 1.

## 9.8 Decoding image errors with the network

`error_al` and `error_ac` share this procedure. It decodes the words of all cells that are not skipped.

| Input | Type | Meaning |
| --- | --- | --- |
| `z` | f64 [K, 10] | Estimate of the logarithm to base 2 of each value |
| `skip` | bool [K, 10] | Cells without a value |
| `grid` | | AL or AC grid (9.2) |
| `extra(c)` | f64 [K, 2] or nothing | Additional features of slot c |

It reads these fields:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `odd` | `array(u32)` | any | Cell numbers of the escapes |
| `true` | `array(u32)` | as `odd` | Words of the escapes |
| for each slot c in `ORDER` with a cell that is not skipped: | | | |
| `flip` | `zbytes` | `n_parity` bits | Only for c = 0. Parity of each passage |
| `values` | `blob` | | Range coded residuals of the slot |

Slots 4, 3, 2, 1, 5, 6, 7, 8 and 9 share one network. It is created before the first of them that has a cell. **Slot 0 gets
a new network**, with fresh weights and a fresh adaptive model. A slot without cells reads nothing.

`flip` holds one bit per passage number `s` (9.7), from the most significant bit of the first byte on. The
plain length is `(n_parity + 7) // 8`. Until it is read, `flip` is 0 everywhere. It is only used for slot 0.

```
out[i][c] = NAN32 for all cells
D = empty list                                     # slots decoded so far, in the order of decoding
for c in ORDER:
    cells = the rows i of sequence with skip[i][c] false, in the order of sequence
    if cells is empty: continue
    if c == 0: read flip; net = none
    f = features of slot c for all rows (9.9)
    if net is none: net = Net(...)                 # parameters in 9.3.1
    decoder = RangeDecoder(the data of the next blob)
    late[c][i] = 0.0 (f32) for all rows i
    for i in cells:
        out[i][c], late[c][i] = decode_word(decoder, net, grid, z[i][c], f[i],
                                          (group[i], src[i]), ctx(i, c))
    for all rows i:
        dev[c][i] = 0.0 if skip[i][c]
                    else clip((log_word(out[i][c]) - z[i][c]) / 0.05, -60.0, 60.0)       # f64
    append c to D
out[cell number odd[p]] = true[p]  for all p         # after the last slot
```

The escapes are applied at the very end. `dev` and the networks see the words of the grid, not the escapes.

The contexts of a value are

| Context | Size | Value |
| --- | --- | --- |
| 0 | 1 | 0 |
| 1 | 10 | c |
| 2 | 21 | `trunc(clip((G[i] - 8.0) * 2.0, 0.0, 20.0))` |
| 3 | 8 | `(1 if gate[i][c] > 0 else 0) + 2 * clip(class[i], 0, 3)` |

The second group set has as many groups as there are distinct sources in the kept rows.

## 9.9 The features

The features of row i and slot c are F values of f32, in the order of the table. Values are computed in f64 and rounded to
f32 at the end, except those of the block *late*, which are computed in f32. Booleans count as 1.0 and 0.0.

`D` is the list of decoded slots. `near` holds up to four slots of `D`: those with the smallest `abs(a - c)`. Of two slots
with the same distance the one decoded earlier comes first.

| Index | Count | Value |
| --- | --- | --- |
| 0 | 1 | `(G - 13.0) / 2.0` |
| 1 | 1 | `clip(G - 13.0, -3.0, 0.0)` |
| 2 | 1 | `(NU - 1.45) * 5.0` |
| 3 | 1 | `when` |
| 4 | 1 | `f64(count - 9) / 2.0` |
| 5 | 16 | Indicator of `group` equal to 0 .. 15 |
| 21 | 4 | Indicator of `clip(class, 0, 3)` equal to 0 .. 3 |
| 25 | 10 | Indicator of c equal to 0 .. 9 |
| 35 | 1 | `gate[c] > 0` |
| 36 | 1 | `f64(gate[c]) * 0.1` |
| 37 | 1 | `z[c] - 0.33 * G + 4.0` |
| 38 | 16 | Four values for each j = 0 .. 3, see below |
| 54 | 2 | Mean and size of the deviations, see below |
| 56 | 1 | `rt` |
| 57 | 2 | `u[c]`, `u[c] * u[c]` |
| 59 | 6 | `s1`, `c1`, `s2`, `c2`, `s1 * g3`, `c1 * g3` |
| 65 | 4 | `fine[c]`, `abs(fine[c])`, `s3`, `c3` |
| 69 | 8 | Slot 0: `s4`, `c4`, `s5`, `c5`, `s4 * g3`, `c4 * g3`, `s6`, `c6`. Other slots: 0.0 |
| 77 | 0 or 2 | `extra(c)`. Nothing in `error_al`, two values in `error_ac` |
| next | 6 | Block *late*, see below |
| next | 28 | Quality flags, see below |

F is 111 in `error_al` and 113 in `error_ac`.

```
g3     = (G - 13.0) * 0.3
s1, c1 = sincos(6.283185307179586 * ph[c])
s2, c2 = sincos(12.566370614359172 * ph[c])
s3, c3 = sincos(6.283185307179586 * fine[c])
half   = (f64(pair xor flip[s]) + ph[0]) * 0.5                          # slot 0 only
s4, c4 = sincos(6.283185307179586 * half)
s5, c5 = sincos(12.566370614359172 * half)
s6, c6 = sincos(3.141592653589793 * X[0])
```

**Index 38.** For j below the length of `near`, with `a = near[j]` and `d = dev[a]`: `clip(d, -2.0, 2.0)`, `clip(d / 8.0, -3.0, 3.0)`,
`|clip(d, -3.0, 3.0)|`, `skip[a]`. For the other j: 0.0, 0.0, 0.0, 1.0.

**Index 54.** If `D` is empty, both values are 0.0. Otherwise

```
tot = 0.0; mag = 0.0; cnt = 0.0
for a in D, in the order of decoding:
    v = clip(dev[a], -10.0, 10.0)
    tot = tot + v
    mag = mag + |v|
    cnt = cnt + (0.0 if skip[a] else 1.0)
cnt = max(cnt, 1.0)
values: tot / cnt,  log2(mag / cnt + 0.1) * 0.5
```

**Block late.** All in f32:

```
value j (j = 0 .. 3) = clip(late[near[j]], -4.0, 4.0) if j < length of near, else 0.0
tot = 0.0; mag = 0.0; cnt = 0.0
for a in D, in the order of decoding:
    tot = tot + clip(late[a], -4.0, 4.0)
    mag = mag + min(|late[a]|, 8.0)
    cnt = cnt + (0.0 if skip[a] else 1.0)
cnt = max(cnt, 1.0)
value 4 = tot / cnt
value 5 = min(mag / cnt, 4.0)
```

**Quality flags.** With mode 0 all 28 values are 0.0. With mode 1, let `rest` be the bitwise OR of `ccd[a]` over the nine
slots a other than c. The values are the bits

| Count | Column | Bits, in this order |
| --- | --- | --- |
| 10 | `ccd[c]` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| 4 | `rest` | 1, 6, 8, 9 |
| 9 | `acq` | 0, 1, 2, 3, 4, 5, 6, 7, 8 |
| 5 | `proc` | 2, 7, 12, 13, 15 |

## 9.10 Streams `error_al` and `error_ac`

### 9.10.1 Stream `error_al` (c28)

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `response` | `zbytes` of i16 | 10 × 52 × 16 | Response of the image fit to the sampling |
| then | | | The fields of 9.8 |

The plain length of `response` is 16640 bytes. The value for slot `ORDER[p]`, term q and group g has the index
`(p * 52 + q) * 16 + g`. The first index follows `ORDER`, not the slot number.

`skip[i][c]` is `miss[i][c]`, and also true for c = 0 where `hold[i]`.

For every cell that is not skipped, 52 *sampling terms* correct the magnitude law. All values are f64.

```
s1, c1 = sincos(6.283185307179586 * ph[i][c])
s2 = 2.0 * s1 * c1;          c2 = c1 * c1 - s1 * s1
s3 = s2 * c1 + c2 * s1;      c3 = c2 * c1 - s2 * s1
u = u[i][c];  r = rt[i];  y = sky[i];  w = wide[i];  u2 = u * u;  r2 = r * r
```

| Index | Terms |
| --- | --- |
| 0 | `h * 1.0`, `h * u`, `h * u2`, `h * (u2 * u)`, `h * y`, `h * w`, `h * r2` for h = `c1` |
| 7 | The same seven for h = `s1` |
| 14 | The same seven for h = `c2` |
| 21 | The same seven for h = `s2` |
| 28 | `c3`, `s3`, `c3 * u`, `s3 * u` |
| 32 | `u`, `u2`, `u2 * u`, `u2 * u2` |
| 36 | `r2`, `r2 * r2`, `r`, `r * u`, `r2 * y`, `u * y`, `u * w` |
| 43 | `h`, `h * y`, `h * y * y` for h = `1.0 / (1.0 + q[i][c] / 20.0)` |
| 46 | The same three for h = `1.0 / (1.0 + q[i][c] / 150.0)` |
| 49 | The same three for h = `q[i][c] / 2000.0` |

```
a = 0.0
for q in 0 .. 51:
    a = a + term[q] * (f64(response[(p * 52 + q) * 16 + group[i]]) / 8192.0)       # ORDER[p] == c
z[i][c] = z_law[i][c] + a
```

Skipped cells keep `z = z_law`. Their z enters feature 37, but skipped cells are never decoded.

Run 9.8 with this `z`, this `skip`, the AL grid and no `extra`. The words of c28 are the result `out`. Finally set the
word of slot 0 to `UNFITTED` in the rows with `hold`.

### 9.10.2 Stream `error_ac` (c29)

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `plain` | `array(i64)` | any | Cell numbers whose word is not the expected special one |
| `ratio` | `array(i16)` | 310 | Coefficients of the ratio, 31 for each of the slots 0 to 9 |
| then | | | The fields of 9.8 |

`E = expected_kind(c28, c31)` of 6.5.1 gives a word for each cell: 0 where an ordinary value is expected, otherwise the expected special
word. Set `E` to 0 in the cells listed in `plain`. Then `skip` is true where `E != 0`.

```
v  = c28[i][c] if it is finite, else 1.0
al = log_word(bits(v)) - prior[i]
terms = the 30 law terms of row i and slot c (9.6), then clip(al, -6.0, 6.0)
z[i][c] = (al + prior[i]) + law_sum(terms, ratio[31*c .. 31*c + 30])
```

`al + prior[i]` is evaluated as written. It can differ from the logarithm in the last bits.

The additional features come from the deviation of c28 from the *magnitude law* of 9.6, without the sampling terms:

```
extra(c):
    d = (log_word(bits(c28[i][c])) - z_law[i][c]) / 0.05
    if c28[i][c] is not finite or not |d| < 60.0: d = 0.0
    return clip(d, -2.0, 2.0), clip(d / 8.0, -3.0, 3.0)
```

Run 9.8 with this `z`, `skip` and `extra`, and the AC grid. The network, the adaptive model, `D`, `dev`, `late` and
`flip` all start anew. The word of c29 is `out` where `skip` is false and `E` where it is true.

## 9.11 Position of an image for the color factors

Within one passage, detector, gate and window type, both color factors are a quadratic in the
across-scan position of the star. Sections 9.11 to 9.15 use all n rows. Values are f64 unless stated.

```
two[i]   = 1 if c31[i] < 2 else 0                  # two-dimensional window
place[i] = (c2[i] >> 12) & 15                      # bits 12 to 15 of transit_id
shift[i] = ((1250.0 if place[i] < 8 else -1250.0) + 996.5)
           + f64((place[i] & 7) - 4) * 2016.6666666666667
v0[i]    = Field.v for a valid row, else -1        # 7.10
```

The pixel coordinate of a cell comes from the field angle at the time of its own slot, displaced by c18 (f64, in mas). `S` is that
of 7.2, `field_angle` that of 7.10, and `MASRAD` that of 7.1 (206264806.24709636, not the `MAS` of 5.1).

```
if v0[i] >= 0 and c18[i][c] is finite:
    a = field_angle(c6[i][c], S[i], v0[i], c18[i][c] / MASRAD)
    raw[i][c] = clip(a / 8.571428571428571e-07 + shift[i], -1e6, 1e6)       # a NaN gives 0.0
else:
    raw[i][c] = NaN
```

**Rows without a scan angle.** Let `out[i]` be true where `v0[i] < 0`. For these rows the catalogue used
the whole pixel number: `raw[i][c] = f64(c36[i][c])` in all ten slots.

**Units.** The coordinate was rounded to f32 before use:

```
x[i][c] = (f64(f32(raw[i][c])) - 996.5) * 1.767984e-4
```

**Passage numbers.** Rows with `out` form additional passages, and all passages are numbered again in order of time. Take the times
`c6[i][5]` of the rows with `out` in ascending order. The first of them, and every one that exceeds the one before it by more than
30000000000 ns, is the beginning of an additional passage. `begin` is the ascending list of all `start[v]` (7.3) and
these beginnings.

```
v[i] = (number of entries of begin that are <= c6[i][5]) - 1            # where out[i]
v[i] = number of entries of begin that are < start[v0[i]]               # all other rows
```

If no row has `out`, then `v = v0`. `n_color = max(v) + 2`. It is not the `nv` of Chapter 7.

## 9.12 Streams `color_al` and `color_ac`

Both streams have the same form. Calibration tables occur only in `color_al`.

| Field | Type | Count | Present in | Meaning |
| --- | --- | --- | --- | --- |
| `hole` | `array(i64)` | any | both | Cell numbers `10*i + c` that the model leaves out |
| `hole_word` | `array(i64)` | as `hole` | both | Their words, 0 to 2^32 - 1 |
| `table` | `array(i32)` | 128 | `color_al` | Position offset by magnitude: 64 values for slot 0, then 64 for slots 1 to 9 |
| `spread` | `array(i32)` | 128 | `color_al` | Position noise by magnitude, in the same layout |
| `bend` | `array(i32)` | 272 | `color_al` | Position offset of slot 0: 16 places times 17 nodes |
| `part_af` | `blob` | 1 | both | Slots 1 to 9 (9.14) |
| `part_sm` | `blob` | 1 | both | Slot 0 (9.14) |
| `rest` | `array(i64)` | any | both | Cell numbers of the exceptions |
| `rest_word` | `array(i64)` | as `rest` | both | Their words |

The stream ends after `rest_word`.

A reader fills an array of n × 10 words in this order:

1. Every cell gets its blank word. In `color_al` this is 0. In `color_ac` it is 0 in slot 0, 0 in
   the other slots where `two[i]` = 1, and `NAN32` in the other slots where `two[i]` = 0.
2. The cells of `hole` get their words.
3. `part_af`, then `part_sm`, set the words of the modeled cells.
4. The cells of `rest` get their words.

A cell is *modeled* if it is not in `hole`, its `x` is finite, and its image has an error estimate: c28 is finite for
`color_al`, c29 is finite for `color_ac`. The f32 of the word `UNFITTED` is finite.

**Position and noise in `color_al`.** The catalogue evaluated two-dimensional windows, and all images of slot 0, at the observed position,
which differs a little from the calculated one. The three tables describe the difference. `sx[i][c]` is the uncertainty of the position.
Let `g = num(c30[i], 15.0)`.

```
p  = clip((g - 6.0) / 0.25, 0.0, 64 - 1.001)
k  = trunc(p);  h = p - k
kk = clip(rint((g - 6.0) / 0.25), 0, 63)
offset(row, k, h) = (f64(table[64*row + k]) * 1e-8) * (1.0 - h) + (f64(table[64*row + k + 1]) * 1e-8) * h
noise(row)        = exp2(f64(spread[64*row + kk]) / 8.0) * 1e-8

if not out[i]:
    x[i][0] = x[i][0] + offset(0, k, h)
    sx[i][0] = noise(0)
    if two[i]:
        for c in 1 .. 9:
            x[i][c] = x[i][c] + offset(1, k, h)
            sx[i][c] = noise(1)
```

All other `sx` are 0.0. After that, slot 0 gets the smooth offset from `bend`:

```
p = clip(num(raw[i][0], 0.0) * 0.008, 0.0, 17 - 1.001)                  # raw is f64 here
k = trunc(p);  h = p - k
if not out[i]:
    x[i][0] = x[i][0] + ((f64(bend[17*place[i] + k]) * 1e-8) * (1.0 - h)
                         + (f64(bend[17*place[i] + k + 1]) * 1e-8) * h)
```

`64 - 1.001` is the f64 62.999, and `17 - 1.001` is 15.999.

**Position and noise in `color_ac`.** The along-scan factor reveals where the image was observed. `color_ac` uses the
arrays `seen` and `left` that 9.15 computes from c12 in place of `x` and `sx`. `raw`, `v`, `out` and `two` are the same as before.

## 9.13 Groups

Each part first sorts its modeled cells into groups. Let `cells` be the modeled cells of the slots of the part, by ascending row, then slot. For
each cell

```
cfg = (((c * 16 + place[i]) * 16 + clip(c32[i][c], 0, 15)) * 2) + two[i]
key = cfg * n_color + v[i]                                              # i64
```

A stable `argsort` by `key` gives the *cell order* of the part. A *group* is a run of equal keys. Groups are numbered from 0 in
this order. Every group j has

| Name | Value |
| --- | --- |
| `cfg[j]`, `v[j]` | Of its cells |
| `size[j]` | Number of cells |
| `lo`, `hi` | Smallest and largest `x` of its cells |
| `mid[j]` | `(lo + hi) / 2.0` |
| `half[j]` | `(hi - lo) / 2.0` if that is greater than 1e-3, else 1.0 |
| `fit[j]` | True if `size[j] >= 4` and `(hi - lo) / 2.0 > 1e-3` |
| `out[j]` | `out` of its first cell |
| `wide[j]` | True if not `out[j]` and (`cfg[j] & 1` = 1 or the slot `cfg[j] >> 9` is 0) |
| `step[j]` | From the table below |

| `size[j]` | `step` if `wide[j]` | `step` if not `wide[j]` |
| --- | --- | --- |
| 1 to 7 | 2^-19 | 2^-26 |
| 8 to 29 | 2^-22 | 2^-27 |
| 30 and more | 2^-23 | 2^-28 |

Each cell has `t = (x - mid[j]) / half[j]`, its position inside the group.

A *fitted* group is one with `fit[j]`. It has its own quadratic. `prev[j]` of a fitted group is the fitted group before it in the order of
groups, if that one has the same `cfg`. Otherwise it has none. `gap[j] = v[j] - v[prev[j]]`, or `n_color` without a predecessor.

A *small* group is any other one. It borrows the quadratic of `near[j]`: the fitted group with the same `cfg` and the smallest
`|v - v[j]|`. Of two at the same distance it is the one with the smaller v. `dist[j]` is that distance, but at most `n_color`. Without
such a group, `near[j]` is none and `dist[j]` is `n_color`.

The quadratic of a fitted group has the coefficients `C[j] = (C0, C1, C2)`. For small groups `C[j]` is (0.0, 0.0, 0.0).

```
eval(C, t)  = (C2 * t + C1) * t + C0
slope(j, t) = (C1 + 2.0 * t * C2) / half[j]                             # (2.0 * t) * C2
```

## 9.14 One part of a color stream

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `d1` | `adaptive(4608, n0, n1, n2)` | fitted groups | Middle node |
| `d0` | `adaptive(4608, n0, n1, n2)` | fitted groups | Left node less middle node |
| `d2` | `adaptive(4608, n0, n1, n2)` | fitted groups | Right node less middle node |
| `diff` | `adaptive(scale, a0, a1, a2, a3, a4)` | cells of fitted groups | Residuals in `float_order` |
| `small[r]`, r = 0, 1, ... | `adaptive(4352, b0, b1, b2, b3)` | small groups with more than r cells | Residuals of the cells with rank r |

The first four fields are always present, also with no values. There is one field `small[r]` for each r below the largest size of a small
group. Without small groups there is none. Fitted groups appear in the order of groups, and cells in the cell order.

**Nodes.** A quadratic is stored by its values at t = -1, 0 and 1, in units of `step[j]`. The prediction is the
quadratic of `prev[j]` at the same positions. Go through the fitted groups in order:

```
d0 = d0 + d1;  d2 = d2 + d1                        # i64
for z, d in (-1.0, d0), (0.0, d1), (1.0, d2):
    if j has a predecessor k:
        t = (((mid[j] + z * half[j]) - mid[k]) / half[k])
        seed = i64(rint(clip(eval(C[k], clip(t, -8.0, 8.0)) / step[j], -2^50, 2^50)))
    else: seed = 0
    node(z) = f64(d + seed) * step[j]
a, b, c = node(-1.0), node(0.0), node(1.0)
C[j] = (b,  (c - a) * 0.5,  (c + a) * 0.5 - b)
```

The contexts of the nodes of group j, with `gate = (cfg[j] >> 1) & 15`:

```
n0 = clip(exponent(f64(gap[j])), 0, 11)
n1 = (cfg[j] & 1) + 2 * (1 if gate > 0 else 0) + 4 * min(n0, 5)
n2 = clip(exponent(half[j]) + 12, 0, 15)
```

**Cells of fitted groups.** For a cell with group j and position t:

```
pred  = eval(C[j], t)
f     = f32(pred)
value = from_float_order(float_order(f) + diff)
```

The word of the cell is that of `value`. Scale and contexts are

```
ulp  = f64(spacing(|f|))                             # 2^-149 for f = 0
frac = clip(floor(((pred - f64(f)) / ulp + 0.5) * 12.0), 0, 11)
sens = clip(exponent(|C1 + 2.0 * t * C2| / half[j] * 1e-8 / ulp) + 6, 0, 15)
kind = 4 if out[j] else (cfg[j] & 1) + 2 * (1 if gate > 0 else 0)
k    = 2 if kind == 4 else min(kind, 1)
slot = cfg[j] >> 9

near = f32(raw)                                    # raw of the cell, 9.11
grid = f64(spacing(|near|))
off  = raw - f64(near)
tie  = clip(exponent((0.5 * grid - |off|) * 1.768e5) + 4, 0, 9)
hop  = ((slope(j, t) * 1.767984e-4) * (-grid if off < 0 else grid)) / ulp
jump = clip(exponent(hop) + 3, 0, 7)
err  = (slope(j, t) * sx) / ulp                    # sx of the cell

scale = i32(rint(128.0 * log2(1.0 + min(err * err, 1e12)))) + 128
a0 = frac + 12 * k
a1 = clip(exponent(f64(size[j])), 0, 9) + 10 * kind
a2 = sens + 16 * k
a3 = slot + 10 * k  if slot > 0,  else 30 + ((cfg[j] >> 5) & 15)
a4 = 160 if wide[j], else tie * 16 + jump * 2 + (1 if hop * f64(f) < 0 else 0)
```

`exponent(0.0)` is 0. The products and quotients in `sens` go from left to right.

**Cells of small groups.** The cell with rank r of a group is its cell number r, counted from 0 in the cell order. `carry[j]` starts at 0.0. For
r = 0, 1, ... take all small groups with more than r cells in the order of groups:

```
base = eval(C[near[j]], clip((x - mid[near[j]]) / half[near[j]], -8.0, 8.0))     # 0.0 without near[j]
pred = base + carry[j]
f    = f32(clip(pred, -1e6, 1e6))                  # NaN counts as 0.0
gapx = |x - x of the cell before it in the group|  # 0.0 for r = 0
q    = min(r, 3)
b0 = q + 4 * (1 if near[j] exists else 0)
b1 = clip(exponent(f64(dist[j])), 0, 11) + 12 * q
b2 = clip(exponent(gapx) + 14, 0, 15) + 16 * q
b3 = (cfg[j] & 1) + 2 * q
value = from_float_order(float_order(f) + small[r])
if value is finite and |value| < 1e6: carry[j] = f64(value) - base
```

`carry` is the last observed offset from the borrowed curve. It keeps its old value after a value that is not finite or too large.

## 9.15 Observed position

After each part of `color_al`, the decoded factors give a better position for the cells of that part. `seen` and `left` start as copies of the final `x` and `sx`
of 9.12, for all n × 10 cells. For every cell whose group is both fitted and wide, and whose decoded `value` is finite, they are replaced:

```
y    = f64(value)
var  = sx * sx
fuzz = 0.3 * f64(spacing(f32(|y|)))
dx   = 0.0
repeat 4 times:
    t   = t0 + dx / half[j]                        # t0: the t of 9.13
    sl  = (C1 + 2.0 * t * C2) / half[j]
    top = sl * var
    den = top * sl + fuzz * fuzz
    dx  = clip((top * ((y - eval(C[j], t)) + sl * dx)) / den, -20.0 * sx, 20.0 * sx)
    gain = (fuzz * fuzz) / den
seen = x + dx
left = sqrt(var * gain)
```

`color_ac` needs the result. The same step after the parts of `color_ac` has no use.

## 9.16 Check values

All words are hexadecimal. Eight digits are an f32, sixteen an f64.

**Initial weights** (9.3.2). `N = F + 10` with two group sets.

| Weight | F = 111, hidden 128, 48 | F = 113, hidden 128, 48 | F = 74, hidden 48, 16 | F = 87, hidden 48, 16 |
| --- | --- | --- | --- | --- |
| `W[0][0][0]` | BE2BE33F | BE2BE33F | BE2BE33F | BE2BE33F |
| `W[0][0][1]` | BE2D44EF | BE2D44EF | BE2D44EF | BE2D44EF |
| `W[0][1][0]` | 3E107658 | 3E107658 | BC7631E6 | BC7631E6 |
| `W[0][N-1][n1-1]` | BDE83B2D | BE0811CA | BD4DC6EA | 3E1DA504 |
| `W[1][0][0]` | BE683386 | 3D7BE790 | 3D0AF950 | BE6A1EFC |
| `W[1][n1-1][n2-1]` | 3E4202DA | 3E4F256C | BA31D000 | BE23BA20 |
| `W[2][0][0]` | BD23814B | BD353D5D | 3D1D2745 | 3C852EFA |
| `W[2][n2-1][1]` | 3CF86B80 | 3D3F5E9B | 3CB5AA8D | 3D2C655A |

**Four steps of a network.** The same four networks, with rate 0.0006 for hidden 128, 48 and rate 0.0012 for hidden 48, 16, and
decay 7e-7. The features are `f[i] = ((7 * i) mod 11 - 5) / 4` for i = 0 .. F-1, and `grp` is (3, 5) in every step. Each step is
one `predict` and one `learn(r, r - mu, grp)`.

| Step | `r` | Result | F = 111 | F = 113 | F = 74 | F = 87 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.5 | `mu` | BCED73A7 | BDE5AA2C | BD4E671C | 3D900FCE |
| | | `ls` | BE178A68 | BDEC24A4 | 3C870841 | BD795C90 |
| 2 | -0.75 | `mu` | 3D4A7403 | BD35876C | BD2F4739 | 3DCD4E84 |
| | | `ls` | BDFECBF7 | BD162A64 | 3CAC5A9D | BCDA70CA |
| 3 | 12.0 | `mu` | BC9D6E7E | BD6928C1 | BD2A1786 | 3D9E2FDC |
| | | `ls` | BD5A4451 | BDEAACF5 | 3CC19C5C | BD081FBB |
| 4 | 0.25 | `mu` | 3B9422EE | BDCBC2F0 | BDD79502 | 3D9D16F7 |
| | | `ls` | BDC610D5 | 3DC632C4 | 3B0337AC | BC7FA13F |

After the fourth step:

| Weight | F = 111 | F = 113 | F = 74 | F = 87 |
| --- | --- | --- | --- | --- |
| `W[0][0][0]` | BE29BE62 | BE2D1246 | BE2C4C9A | BE2BAA18 |
| `W[2][n2-1][1]` | 3CEE9328 | 3D374743 | 3CC805F6 | 3D277006 |
| `W[0][N][0]` (bias) | BB08F16F | 3A9736CB | 39D249E0 | B96429B0 |
| `W[2][n2][0]` (bias) | 3A1A96C5 | 3A35C04A | 3AD1B0B2 | 3A916F65 |

**Error grid** (9.2).

| Grid | Word w | `ord(w)` | `word(ord(w))` | `value` of `refine` | `ambiguous` |
| --- | --- | --- | --- | --- | --- |
| AL | 3DCCCCCD | 962163446 | 3DCCCCCD | 3FB99999AD308728 | false |
| AL | 3E99999A | 974371097 | 3E99999A | 3FD3333349423EE1 | false |
| AL | 3F800000 | 988256469 | 3F800000 | 3FF00000088F67B7 | false |
| AL | 3FD9999A | 994128495 | 3FD9999A | 3FFB33333ECE3FB6 | false |
| AC | 3DCCCCCD | 860109237 | 3DCCCCCD | 3FB99999AF95A1CA | false |
| AC | 3E99999A | 871172222 | 3E99999A | 3FD3333343B03958 | true |
| AC | 3F800000 | 883406412 | 3F800000 | 3FEFFFFFFA54BC6B | false |
| AC | 3FD9999A | 888540388 | 3FD9999A | 3FFB33334D522D0E | false |

**Row quantities** (9.4).

| g, nu | `b` | `prior` | `sky` | `wide` |
| --- | --- | --- | --- | --- |
| 12.5, 1.6 (f64) | 3F79D811398DDCC0 | C0107835522BF022 | 3F79AE959F3B49D9 | BFB8000000000008 |
| 20.0, 1.45 (f64) | 400FD93C1F526DE1 | 3FFAFDF2F7A1F63F | 3FE9935FBEEBF434 | 0000000000000000 |

**A real packet.** The next three tables belong to the public file `EpochAstrometryGoldenSample_71230_001_005.parquet` (118010 bytes), packed
as Max by Novasaur 0.1.0, as in 7.14 and 8.13. Another writer may choose other parameters for the same file. The file has no linked
rows, so kept rows and file rows have the same numbers. `mode` is 1. Values for ten slots go from slot 0 to slot 9.

| Quantity | Value |
| --- | --- |
| Values per slot of `error_al`, in the order of `ORDER` | 174, 174, 174, 173, 173, 173, 170, 171, 153, 175 |
| First four rows of `sequence` | 68, 156, 70, 158 |
| `n_parity`, `n_color` | 92, 94 |
| `pair` of the rows 0 to 11 | 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1 |
| `flip` of the passages s = 0 to 11, `error_al` | 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1 |
| `flip` of the passages s = 0 to 11, `error_ac` | 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0 |
| Row 65: `group`, `src`, s, `pair` | 1, 0, 3, 0 |
| Row 65: `prior`, `sky`, `wide` | C0010F6FFF4E2199, 3FB563918DE1ECBB, 3FC3E375D9E0A340 |
| Row 65: `when` | BFEA3E5889419F30 |
| Row 65: `z_law` | BFE41DFE45CAFD2C, BFF85A63501BE768, BFF99562F9C078C4, BFFA1EC33A383C40, BFF9CC08E0BA731A, BFF975759282AB8E, BFFA35DC163DE4D0, BFFAA2664C322B8A, BFFAAFDC163DE4D0, BFFADD78EB8F9FB4 |
| Row 65: `rough` | 3F259322, 3EB24584, 3EA9047A, 3EA52231, 3EA7762E, 3EA9EEE2, 3EA47D48, 3EA17EE4, 3EA120D4, 3E9FE3A9 |
| Row 65: `fine` | BFE32F0F0AAE5000, BFF2EF71B9AA5000, BFE0145D09B1B000, BFE4F6DE4B3D9000, BFE9CD1B0DE2F000, BFEE9EDD5D58F000, BFF1B891C7CDE800, BFF17A4F18738000, BFE27CF8B32CA000, BFE1FD57A604B000 |
| Row 65: `z` of `error_al` | The same words as `z_law`. All values of `response` are 0 in this packet |
| Row 65: `z` of `error_ac` | 3FFCE71437EE2D16, BFF786E48668A6AE, BFF9E78EE43A08A4, BFF9DD7E15EF2725, BFFA0BF2FFB27ADD, BFF92BD93CA6F9B5, BFFA5EF737857BA6, BFFB125B8C086D57, BFFB53C96B63257D, BFFB2827FF04F511 |
| Row 65: c28 | 3F512A3B, 3EB8C47B, 3EA6AEF8, 3EA6F7B7, 3EA5A8FF, 3EAC102E, 3EA35961, 3E9E76FA, 3E9CB849, 3E9DE19B |
| Row 65: c29 | 404DC384 in slot 0, 7FC00000 in the others |

The features of two cells of `error_al`. Row 68 in slot 4 is the first cell that is decoded. Row 65 in slot 0 has all the other slots
before it. A `0` stands for 0.0.

| Index | Row 68, slot 4 | Row 65, slot 0 |
| --- | --- | --- |
| 0 .. 4 | 3FB99314, 0, BF7999CC, BF7AB4F1, 0 | 3FB99314, 0, BF7999CC, BF51F2C4, 3F000000 |
| 5 .. 34, the indices with 1.0 | 12, 24, 29 | 6, 24, 25 |
| 35 .. 37 | 0, 0, C029D4D6 | 3F800000, 3F99999A, BFF0115D |
| 38 .. 41 | 0, 0, 0, 3F800000 | 3F842F3E, 3E042F3E, 3F842F3E, 0 |
| 42 .. 45 | 0, 0, 0, 3F800000 | BECD6DCA, BD4D6DCA, 3ECD6DCA, 0 |
| 46 .. 49 | 0, 0, 0, 3F800000 | 3EA32CDB, 3D232CDB, 3EA32CDB, 0 |
| 50 .. 53 | 0, 0, 0, 3F800000 | BE9FC94D, BD1FC94D, 3E9FC94D, 0 |
| 54 .. 55 | 0, 0 | BDD0349F, BEC802CD |
| 56 .. 58 | 3F6EBEE2, BF158106, 3EAE9EE4 | BF267A58, 3E851EB8, 3D8A71DE |
| 59 .. 64 | 3F00925B, 3F5D5F17, 3F5E5C35, 3EFDB546, 3EDFAF1E, 3F409115 | BF6A39EE, BECEA16D, 3F3D0E4F, BF2C9BE8, BF4BBFB8, BEB3BE71 |
| 65 .. 68 | 40000000, 40000000, A60D3132, 3F800000 | BF197878, 3F197878, 3F15D07E, BF4F95D3 |
| 69 .. 72 | 0, 0, 0, 0 | BF567552, 3F0BCC70, BF6A39EE, BECEA16D |
| 73 .. 76 | 0, 0, 0, 0 | BF3A8D98, 3EF33755, BF7F7F27, 3D805C1C |
| 77 .. 80 | 0, 0, 0, 0 | 3F8E2AFE, BF33CDEE, 3DA0CCD4, BEDDAC39 |
| 81 .. 82 | 0, 0 | BE255463, 3F01F048 |
| 83 .. 110, the indices with 1.0 | 93, 94, 96, 101, 102, 105, 106 | 91, 101, 102, 106 |

Feature 67 of the first cell is not exactly 0: it is the sine of an angle near 4 pi. In `error_ac` slot 0 is
the only slot of this file with values. There the features of row 65 are the same up to index 36 and from 56 to 76. Feature 37 is 3F0F3E7B, the
features 38 to 55 are those of row 68 above, the two values of `extra` are 40000000 and 3F57C814, and the block *late* is 0.

Four steps of `decode_word`:

| Quantity | `error_al`, row 68, slot 4 | `error_al`, row 65, slot 4 | `error_al`, row 65, slot 0 | `error_ac`, row 65, slot 0 |
| --- | --- | --- | --- | --- |
| Place in the coding order of the slot, from 0 | 0 | 5 | 5 | 5 |
| `z` | BFF68208E0BA731A | BFF9CC08E0BA731A | BFE41DFE45CAFD2C | 3FFCE71437EE2D16 |
| `mu` | BD077503 | 3DF78BAF | 3DC9F184 | 3D6BB0D4 |
| `ls` | BB8CA0CC | 3CE0F9B3 | 3D17EEC4 | 3D83268E |
| `scale` | 4796 | 4757 | 4756 | 4877 |
| Contexts 0 to 3 | 0, 4, 15, 6 | 0, 4, 15, 6 | 0, 0, 15, 7 | 0, 0, 15, 7 |
| `grp` | (7, 0) | (1, 0) | (1, 0) | (1, 0) |
| Word | 3F076298 | 3EA5A8FF | 3F512A3B | 404DC384 |
| `e` | 411C9591 | BEDDAC39 | 40D4A04E | C01F4B1A |

**A packet with a response and position tables.** `EpochAstrometryGoldenSample_A01233_001_009.parquet` (2494089 bytes), packed as Max by Novasaur 0.1.0.
It has no linked rows either.

| Quantity | Value |
| --- | --- |
| Row 0: `group` | 9 |
| Row 0: `z_law` | BFE8810840503CD4, BFF97FA95A503A98, BFFC1AFD40E6386A, BFFC5D6A37C019C0, BFFBE49BF088E5FA, BFFB41A29DB2A87B, BFFB7C4A25C3CACA, BFFBBC73A5EF972E, BFFB84FE3EDE7552, BFFADB7D339753F8 |
| Row 0: `z` of `error_al` | BFE8124A9D1FCFB4, BFFA09B4C6564BE9, BFFC1CD334879A82, BFFC058F1E9680D7, BFFC3118DA802D2E, BFFBEF5B0AE216B8, BFFC27B471011B27, BFFC7D8B47033F65, BFFC248CBEC6BCF0, BFFB6E656353EBCD |
| Row 0, slot 0: `raw` | 407565D86406D9B0 |
| Row 0, slot 0: `x` of 9.11 | BFBD9B3C6C228A66 |
| Row 0, slot 0: `x` and `sx` of 9.12, `color_al` | BFBD9B2342C469DB, 3EBE5EB8A5CD53ED |

**Color factors, small groups.** Four cells of slot 5 in `color_al`. The first two belong to 71230_001_005. It has no fitted groups, so `base` is 0.0 there. The
other two belong to `EpochAstrometryGoldenSample_701311_001_004.parquet` (265041 bytes), packed as Max by Novasaur 0.1.0. Its `n_color` is 84.

| Quantity | 71230, row 65 | 71230, row 153 | 701311, row 139 | 701311, row 216 |
| --- | --- | --- | --- | --- |
| `raw` | 40935BEF3EE6F19C | 4091DF9332C695B8 | 409D53587288B298 | 40993C9820D5E028 |
| `x` | 3FA5F326A900FD9D | 3F9AAF351184B7B6 | 3FC3EC14539299E4 | 3FBC00120B36872A |
| `cfg` | 2592 | 2592 | 2592 | 2592 |
| `v` | 3 | 3 | 3 | 3 |
| Rows of the group | 65, 153 | 65, 153 | 139, 216, 294 | 139, 216, 294 |
| Rank r | 0 | 1 | 0 | 1 |
| `near` | none | none | v = 24 | v = 24 |
| `dist` | 94 | 94 | 21 | 21 |
| `b0` to `b3` | 0, 7, 14, 0 | 1, 19, 25, 2 | 4, 5, 14, 0 | 5, 17, 26, 2 |
| `small[r]` | 1072413643 | -273909 | 6964347 | -217584 |
| Word of c12 | 3FEBBBCB | 3FE78DD6 | 4015C95B | 40084AC0 |

The borrowed group has `mid` 3F73747E32C9A190, `half` 3FA9671B610988AA and
C = (3FEFA7FE08000000, 3FA2513480000000, 3F9AC8C700000000).

**Color factors, fitted groups.** Row 71 of 701311_001_004. Its groups consist of the rows 0, 71, 150, 226, 305, 383.

| Quantity | c12, slot 0 | c12, slot 5 | c13, slot 0 |
| --- | --- | --- | --- |
| `cfg` | 88 | 2624 | 88 |
| `v` of the group and of `prev` | 25, 19 | 25, 19 | 25, 19 |
| `mid` of `prev` | BF9115286DF0A6FA | BF962208FDD58356 | BF911528D8F83D9B |
| `half` of `prev` | 3FA375DC55305E17 | 3FA37753D01EAC62 | 3FA375DC1FAC92C6 |
| C of `prev` | 401069AC00000000<br>BFB33CA000000000<br>BF80680000000000 | 4001522D3E000000<br>BF8DC8B500000000<br>3F74D86600000000 | 400F1D4100000000<br>BF86798000000000<br>3FB46A1000000000 |
| `raw` | 40782DBF6F627890 | 4076CBA83A55AF30 | 40782DBF6F627890 |
| `x` | BFBB97B34BE70E61 | BFBC981EE27F254A | BFBB97B28E0E2497 |
| `sx` | 3E508F3263F202F9 | 0000000000000000 | 3E473B7312EB40C5 |
| `mid` | BFBBE693E7211639 | BFBCE6E8D0CE84CC | BFBBE69150C1369B |
| `half` | 3FA40DB6078BFF42 | 3FA40F347AD2C8D5 | 3FA40DBB344BBE7E |
| `step` | 2^-19 | 2^-26 | 2^-19 |
| `n0`, `n1`, `n2` | 3, 14, 8 | 3, 12, 8 | 3, 14, 8 |
| `d1`, `d0`, `d2` as stored | -471779, 87648, -67412 | -67084346, -290776, 894014 | 195912, -205003, 160506 |
| C0, C1, C2 | 400AB56F00000000<br>BFC7B52800000000<br>3F861A8000000000 | 3FF3AD0950000000<br>BFA00C0000000000<br>3F8445B800000000 | 40130A2600000000<br>BFAFABA000000000<br>3FA5A12000000000 |
| `t` | 3F9F77787111F21E | 3F9F6C1568E7C867 | 3F9F76B3D10247F3 |
| `pred` | 400AA9CC57098843 | 3FF3A922A130915B | 4013083E38AC7864 |
| `scale` | 144 | 128 | 128 |
| `a0` to `a4` | 14, 23, 20, 32, 160 | 6, 3, 3, 5, 80 | 15, 23, 18, 32, 160 |
| `diff` | -2 | 0 | -2 |
| Word | 40554E61 | 3F9D4915 | 409841F0 |
| `seen` | BFBB97B28E0E2497 | as x | not used |
| `left` | 3E473B7312EB40C5 | as sx | not used |

## 9.17 Checks a reader should make

- `mode` is 0 or 1. `empty_miss` has 10 E values, `hold` has K, `law` has 300.
- No cell has both `miss` and `hold`. All cell numbers are below 10 K, or below 10 n for the color factors.
- `response` has 16640 bytes and `ratio` 310 values.
- `odd` and `true` have equal lengths. So have `hole` and `hole_word`, and `rest` and `rest_word`.
- `flip` has `(n_parity + 7) // 8` bytes.
- The network has 121 inputs in `error_al` and 123 in `error_ac`.
- `table` and `spread` have 128 values and `bend` has 272.
- The blobs of the parts, and all five streams, end after their last field.

## 9.18 Where the sections come from

| Sections | Source file of version 0.1.0 |
| --- | --- |
| 9.2 | `python/novasaur/gaia/max/error_grid.py`, `crates/novasaur-py/src/residual_net.rs` |
| 9.3 | `crates/novasaur-py/src/residual_net.rs`, `crates/novasaur-py/src/adaptive_coder.rs` |
| 9.4 to 9.10 | `python/novasaur/gaia/max/image_errors.py` |
| 9.11 to 9.15 | `python/novasaur/gaia/max/colours.py` |
