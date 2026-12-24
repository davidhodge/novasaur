# 8. Max: transits

This chapter covers four streams of a Max packet: the spin phase, the list of transits,
the links between repeated transits, and the observation times (c6). It also defines the
position model that the spin phase stream holds. That model serves twice: with
predicted inputs it predicts the times, and with the decoded columns it predicts the
along-scan positions for Chapter 10.

## 8.1 Overview

### 8.1.1 Streams

Chapter 1 gives the full order of the streams. The ones of this chapter are:

| Stream | Type | Section | Yields |
| --- | --- | --- | --- |
| `spin` | `blob` | 8.3 | The stored integers of the position model |
| `rows` | several fields | 8.7 | Passage, field of view and detector row of every transit |
| `duplicates` | two arrays | 8.8 | The links between repeated transits |
| `times` | several fields | 8.9 to 8.12 | c6 |

The stream `gates` (c32) lies between `rows` and `duplicates`, and `error_mask` (Chapter 9)
between `duplicates` and `times`. The streams `rows`, `duplicates` and `times` have no
length of their own. A reader finds the end of each by reading it.

The blob `spin` is used three times. The transit list reads the flag and the first three arrays, the
times read all of it, and the decoding of the positions reads all of it again. Each use starts anew at byte 0 of
the blob, that is, at the flag. No use continues where another one stopped. In the pseudocode, `open_spin()` returns a new reader at byte 0.

### 8.1.2 Inputs

| Name | Type | Source |
| --- | --- | --- |
| `n` | | Number of rows |
| `mask` | bool [n, 10] | The array `m` of the stream `mask`, 5.4. `valid[i]` is true if any slot of row `i` is set |
| `source`, `ra`, `dec` | i64, f64, f64 [n] | c1, c3, c4 |
| `g_mag`, `g_class`, `color` | f32, i32, f32 [n] | c30, c31, c14 |
| `nv` | | Number of passages, `V` in Chapter 1. In 5.2 the same letters count valid rows |
| `start`, `stop` | i64 [nv] | First and last sample of each passage, Chapter 7 |
| `bad` | bool [nv] | Bad passages, 7.3 |
| `z0`, `e1`, `e2` | f64 [nv, 3] | Frame of each passage, Chapter 7 |
| `ar`, `ai`, `cr`, `ci` | f64 | Control points of all passages, Chapter 7 |
| `P`, `Q`, `S` | f64 [n, 3] | East, north and star direction of each row, Chapter 7 |
| `qb` | i32 [ns, 3] | Stored motions of the sources, stream `motion`, Chapter 7 |
| `gates` | i32 [n, 10] | c32, Chapter 5 |
| `rough` | f32 [nkeep, 10] | Expected image errors of the kept rows, NaN where missing, Chapter 9 |

Functions of Chapter 7 (7.1, 7.5, 7.10): `locate(t, v)` gives the index `k` of the first of four control
points and the fraction `u`, `bspline(u)` gives four weights, `unit_axis(t, v)` gives
the normalized spin axis, `field_angle(t, u, v, move)` gives the across-scan field angle in
radians with light deflection and aberration, and `reference_slot` gives the first
set slot of a row in the order 5, 4, 6, 3, 7, 2, 8, 1, 9, 0. Here its argument is the row of the mask.

`ns` is the number of distinct values of `source` among the valid rows. `source_index[i]` is the
index of `source[i]` in the ascending list of these values. It is the same numbering as in
the stream `motion`.

### 8.1.3 Results for later chapters

| Name | Type | Meaning |
| --- | --- | --- |
| `passage` | i64 [n] | Passage of every row, -1 for a **row without a passage** |
| `f` | bool [n] | Field of view. True is the one with the shorter way from SM to AF1 |
| `row` | i32 [n] | Detector row, 0 to 7 |
| `group` | i64 [n] | `8 * f + row`, 0 to 15 |
| `link_row`, `link_root` | i64 [nlinks] | Row `link_row[j]` repeats the transit of row `link_root[j]` |
| `keep` | i64 [nkeep] | All rows that are not in `link_row`, ascending |
| `spread(part)` | function | Expands values of the kept rows to all rows, 8.8 |
| c6 | i64 [n, 10] | Observation times |
| `spin_al` | f64 [n, 10] | Predicted along-scan position in mas, NaN where the model gives none, 8.6 |
| `mapper_shift` | f64 [n] | Predicted across-scan shift of the sky mapper in mas, else 0, 8.6 |

A passage with `bad[v]` is a **bad passage**. A row has the `passage` -1 if it is not valid, if it lies in a bad passage, or if the flag of `spin` is 0. So
`passage` differs from `v` of `track` (7.12), which holds the number of a bad passage too.

### 8.1.4 Conventions of the pseudocode

`read(stream, type)` reads the next field of a stream. `packet` is the body of the packet, read
in one pass. `spin` is always a reader that `open_spin()` has returned (8.1.1). The field types are those of
Chapter 2. `raw(T, count)` stands for `count` plain little-endian values without a length.
Lists returned by `read` are flat.

All scalar floating-point numbers are f64 unless a conversion `f32()` stands in the text. Integers
are i64. One that meets a floating-point number is first converted to f64, rounded to nearest. Differences of times
are formed in i64 and converted afterwards, as `f64()` in the text shows. The order matters, because times exceed
2^53. `i64(x)` converts an integral f64 to an integer.

The names `clip`, `rint`, `cumsum`, `dot3`, `sincos`, `atan2`, `log2`, `exp2`, `hypot`, `group_sum`, `search_left` and
`search_right` are those of Chapter 3. `floor(x)` and `trunc(x)` give integers. `Record()` is an empty record,
whose fields the text then sets. Lists, sets and sorting are those of Python, and all sorts are stable.

```python
def num(x, other):
    # f64. Replaces NaN by other, and infinities by the largest finite numbers.
    if x != x:
        return other
    return clip(f64(x), -1.7976931348623157e308, 1.7976931348623157e308)
```

### 8.1.5 Constants

| Name | Value | Meaning |
| --- | --- | --- |
| `MAS` | 206264806.2470964 | mas per radian in `longitude`, as in 5.1 |
| `MASRAD` | 206264806.24709636 | mas per radian in `across`, as in 7.1 |
| `TURN` | 1.296e9 | mas in a full turn |
| `NS` | 1e9 / 59955.65 = 16678.995223969716 | ns per mas at the nominal scan rate |
| `YEAR` | 31557600000000000 | Julian year in ns, as in 5.1 |
| `EPOCH` | 236682000000000000 | Reference epoch in ns, as in 5.1 |
| `KNOT` | 1.2 | Knot distance of the spin phase in s |
| `LEAD` | 3.0 | Time from the first knot to the start of a passage in s |

`MAS` and `MASRAD` are two different f64 numbers, one unit in the last place apart. Do not exchange
them.

## 8.2 Geometry

`longitude` is the angle in mas from the rotating reference meridian of passage `v` to
the direction `s` at the time `t` (ns). It falls with time by about 59955.65 mas per second.

```python
def longitude(s, t, v):
    k, u = locate(t, v)
    b = bspline(u)
    A = b[0] * ar[k] + b[1] * ar[k + 1] + b[2] * ar[k + 2] + b[3] * ar[k + 3]
    B = b[0] * ai[k] + b[1] * ai[k + 1] + b[2] * ai[k + 2] + b[3] * ai[k + 3]
    C = b[0] * cr[k] + b[1] * cr[k + 1] + b[2] * cr[k + 2] + b[3] * cr[k + 3]
    D = b[0] * ci[k] + b[1] * ci[k + 1] + b[2] * ci[k + 2] + b[3] * ci[k + 3]
    sz, s1, s2 = dot3(s, z0[v]), dot3(s, e1[v]), dot3(s, e2[v])
    a2, a2i = A * A - B * B, 2.0 * (A * B)
    c2, c2i = C * C - D * D, 2.0 * (C * D)
    ac, aci = A * C - B * D, A * D + B * C
    re = ((a2 - c2) * s1 - (a2i + c2i) * s2) - 2.0 * (ac * sz)
    im = ((a2i - c2i) * s1 + (a2 + c2) * s2) - 2.0 * (aci * sz)
    return atan2(im, re) * MAS

def wrap(x):
    return x - rint(x / TURN) * TURN

def across(s, t, v):
    # Across-scan field angle in mas, with aberration, without the motion of the source.
    return field_angle(t, s, v, 0.0) * MASRAD
```

`locate` clamps the knot interval to the ones of the passage, so `longitude` is defined
outside `[start, stop]` too. There the fraction `u` lies outside 0 to 1.

## 8.3 The stream `spin`

The first byte of the blob is a flag. If it is 0, the blob ends there and the file has no position
model: `passage` is -1 for all rows, `spin_al` is all NaN and `mapper_shift` is all 0. If it is 1, these
fields follow:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `dx0` | `array(i32)` | 160 | Across-scan window offset of each cell, 1/64 pixel |
| `nominal` | `array(i64)` | 160 | Nominal along-scan position of each cell, mas |
| `side_offset` | `array(i64)` | 2 nv | Offset of each passage and field of view, mas. Index `2 * v + f` |
| `cube` | `array(i32)` | 480 | Quadratic across-scan calibration, 1/512 mas. All 160 constant terms, then 160 linear, then 160 quadratic ones |
| `tab[0]` to `tab[14]` | 15 times `array(i32)` | varies | Calibration tables of 8.5.2, 1/512 mas |
| `knot_values` | `array(i64)` | `knot_start[nv]` | Spin phase of every knot, 1/256 mas, second differences per passage |
| `cells[0]` to `cells[2]` | 3 times `array(i64)` | `len(seen)` | Quadratic calibration of each cell in each passage, differences |
| `smooth[0]` to `smooth[27]` | 28 times `array(i32)` | nv | Smooth terms, 1/256 mas. First the 14 terms of field of view 0, then the 14 of field of view 1 |
| `bright` | `Stack` with 10 tables | | Only if a sample in slots 1 to 9 is irregular (8.5.4) |
| `mapper_dx0` | `array(i32)` | 160 | As `dx0`, for the sky mapper. This field and the next two only if there is a sample in slot 0 |
| `mapper_al` | `Stack` with 9 tables | | Along-scan calibration of the sky mapper (8.5.5) |
| `mapper_ac` | `Stack` with 6 tables | | Across-scan calibration of the sky mapper (8.5.5) |

A **cell** is a detector in one field of view: `cell = group * 10 + slot`, 0 to 159.

A **`Stack`** with `m` tables is one `array(i64)`, the medians, followed by `m` times `array(i32)`, the
tables.

The lengths of the tables are the lengths of the stored arrays. `knot_start` and `seen` come from the samples, see
8.4.2.

**Undoing the differences.** The values of `knot_values` are second differences that start
again in each passage. Passage `v` owns the entries `knot_start[v]` to `knot_start[v + 1] - 1`:

```python
def undo_knots(d, knot_start):
    out = []
    for v in range(nv):
        part = d[knot_start[v]:knot_start[v + 1]]
        out += cumsum(cumsum(part))
    return out                                  # qk, in units of 1/256 mas
```

`cells[j]` has one value for every pair of passage and cell that occurs in `seen`, in the order of rising
cell and, within a cell, rising passage. The values are the differences of one
sequence that does not start again between cells:

```python
def undo_cells(d, seen):
    # seen: ascending list of 160 * v + cell. Returns values in the order of seen.
    order = sorted(range(len(seen)), key=lambda h: (seen[h] % 160, seen[h] // 160))
    out = [0] * len(seen)
    for h, x in zip(order, cumsum(d)):
        out[h] = x
    return out
```

```python
def read_common(spin):
    # The fields up to `smooth`. The caller has read the flag.
    M = Record()
    M.dx0 = read(spin, array(i32))
    M.nominal = read(spin, array(i64))
    M.side_offset = read(spin, array(i64))
    q = read(spin, array(i32))
    M.cube = [[q[h] / 512.0, q[160 + h] / 512.0, q[320 + h] / 512.0] for h in range(160)]
    M.tab = [read(spin, array(i32)) for _ in range(15)]
    M.knot_values = read(spin, array(i64))
    M.cells = [read(spin, array(i64)) for _ in range(3)]
    q = [read(spin, array(i32)) for _ in range(28)]
    # qs[2 * v + f][j]
    M.qs = [[q[14 * f + j][v] / 256.0 for j in range(14)] for v in range(nv) for f in (0, 1)]
    return M
```

## 8.4 Samples of the position model

### 8.4.1 Inputs

The model is evaluated for a list of transits. Each transit `i` has these inputs. The exact
use is that of 8.6, the predicted use that of 8.10.

| Field | Type | Exact use | Predicted use |
| --- | --- | --- | --- |
| `s` | f64 [3] | `S` of the row | The same |
| `v` | i64 | Number of passages with `start <= tr`, less 1 | `passage` of the row |
| `mask` | bool [10] | `mask` of the row | The same |
| `t` | i64 [10] | c6 | `guess` |
| `tr` | i64 | `t[reference_slot(mask)]` | The same rule |
| `group` | 0 to 15 | `(c2 >> 12) & 15` | `group` of the row |
| `zeta` | f64 | c9, NaN as 0 | See 8.10.3 |
| `rate` | f64 | c34, NaN as 0 | See 8.10.3 |
| `mu` | f64 [10] | c36 | See 8.10.3 |
| `charge` | f64 [10] | `clip(num(abs(c33), 0.0), 0.0, 2000.0)` | 600.0 |
| `phase` | f64 [10] | c35, NaN as 0 | 0.5 |
| `gate` | [10] | c32 | c32 |
| `nu` | f64 | c14, NaN as 1.45 | The same |
| `mag` | f64 | c30, NaN as 18.0 | The same |
| `gclass` | i32 | c31 | c31 |

The f32 columns are converted to f64 first, and the replacement of NaN follows. "NaN as d" stands for
`num(x, d)`.

### 8.4.2 Order and covariates

Transits without a set slot, with `v < 0` or in a bad passage take no part. The others are sorted by `v`. The
sort is stable, so transits of one passage stay in row order. `slots` is either 1 to 9 or only 0. Every
set slot of these transits is a **sample**, transit by transit and with rising slots within a transit.

```python
def samples(T, slots, dx0, knots=None):
    # T: list of transits with the fields of 8.4.1. knots: knots per passage, if known.
    use = [i for i in range(len(T)) if any(T[i].mask) and T[i].v >= 0 and not bad[T[i].v]]
    use.sort(key=lambda i: T[i].v)
    out = []
    for i in use:
        a, v = T[i], T[i].v
        S = smooth_terms(f64(a.tr - start[v]), a.zeta, a.nu, a.mag)
        for c in slots:
            if not a.mask[c]:
                continue
            q = Record()
            q.i, q.c, q.v, q.a, q.S = i, c, v, a, S
            q.f = a.group >> 3
            q.cell = a.group * 10 + c
            q.H = longitude(a.s, a.t[c], v)
            y = max(f64(a.t[c] - start[v]) * 1e-9 + LEAD, 0.0) / KNOT
            q.knot = floor(y)
            q.frac = y - q.knot
            if knots is not None:
                q.knot = min(q.knot, knots[v] - 4)
            q.mu = trunc(a.mu[c])
            q.x = a.mu[c] * 0.001 - 1.0
            dx = ((a.zeta * 3600.0 / 0.1768) * 1.00048 + a.rate * (f64(a.t[c] - a.tr) * 1e-9)) - a.mu[c]
            dx = dx - dx0[q.cell] / 64.0
            q.dx = dx if abs(dx) < 4.0 else 0.0
            out.append(q)
    return out

def smooth_terms(elapsed, zeta, nu, mag):
    T5 = elapsed * 1e-9 / 120.0 - 1.0
    zz = zeta * 3.0
    S = []
    for p in range(4):
        for q in range(4 - p):
            g = 1.0
            for _ in range(p):
                g = g * T5
            for _ in range(q):
                g = g * zz
            S.append(g)
    n4 = (nu - 1.45) * 4.0
    m4 = (mag - 14.5) * 0.5
    return S + [n4, n4 * n4, m4, m4 * m4]
```

The fraction `frac` belongs to the knot before the limit by `knots` is applied.

**Knots per passage.** `knots` and `knot_start` belong to the spin phase, whose knots are 1.2 s apart. They are not `nk` and `off` of 7.3, which belong to
the spline of the axis and which `locate` uses. In the exact use, `knots[v]` is the largest `knot + 4` among the samples of slots 1 to 9 in
passage `v`, and at least 4. A passage without a sample has 4. In the predicted use, `knots` is read from the
packet (8.9). In both, `knot_start` has `nv + 1` entries: `knot_start[0] = 0` and `knot_start[v + 1] = knot_start[v] + knots[v]`.

**Cells per passage.** `seen` is the ascending list of the distinct numbers `160 * v + cell` of the samples of slots 1 to
9.

## 8.5 Value of the position model

### 8.5.1 Table keys

The calibration tables have one entry for each combination of a few small integers that occurs. A
combination is packed into one integer:

```python
def key(*parts):
    # parts: pairs of value and size, the most significant first
    k = 0
    for x, size in parts:
        k = k * size + clip(x, 0, size - 1)
    return k
```

`index(keys)` turns the keys of all samples of one table into positions in the table. In the exact use, position
`h` belongs to the `h`-th smallest distinct key:

```python
def index_exact(keys):
    at = {x: h for h, x in enumerate(sorted(set(keys)))}
    return [at[x] for x in keys]
```

In the predicted use, the samples can have other keys than the exact ones. The stream
`times` then holds the list of the exact keys. **Each call** of `index` reads a flag
byte from it, and an array if the flag is not 0:

```python
def index_stored(keys):
    distinct = sorted(set(keys))
    known = distinct
    if read(packet, u8) != 0:
        known = cumsum(read(packet, array(i64)))       # ascending
    at = {}
    for x in distinct:
        hi = min(search_left(known, x), len(known) - 1)
        lo = max(hi - 1, 0)
        at[x] = lo if abs(known[lo] - x) < abs(known[hi] - x) else hi
    return [at[x] for x in keys]
```

So the order in which the tables ask for their positions is part of the format. It is: the 15 common tables; then, if
there are irregular samples, the medians and 9 of the 10 tables of 8.5.4; then, if there are samples in slot 0, the medians
and 9 tables of `mapper_al`, and the medians and 6 tables of `mapper_ac`. The largest number of
calls is 15 + 10 + 10 + 7 = 42. The keys of `mapper_ac` are read here although
the times do not use their values.

Some keys contain an era, a fraction of a Julian year. `first` is the smallest `start[v]` of all samples in the list at hand:

```python
def era(q, first, k):
    return (start[q.v] - first) * k // YEAR
```

### 8.5.2 Common tables

Each entry is a key and a factor. A factor of 1.0 stands for a plain table.

```python
def common_tables(q, first):
    a, C = q.a, (q.cell, 160)
    cf = q.c * 2 + q.f
    cb = floor(sqrt(a.charge[q.c] + 1.0) * 1.5)
    pb = clip(floor(16.0 * a.phase[q.c]), 0, 31)
    m2, m4, m8 = floor(a.mag * 2), floor(a.mag * 4), floor(a.mag * 8)
    nb = clip(floor((a.nu - 1.0) * 20.0), 0, 31)
    nu = (a.nu - 1.45) * 4.0
    e1, e2, e4 = era(q, first, 1), era(q, first, 2), era(q, first, 4)
    wide = (q.mu + 113) // 250
    return [
        (key(C, (q.mu >> 2, 600)), 1.0),
        (key(C), q.dx),
        (key((e4, 99), (q.c, 10), (cb, 128)), 1.0),
        (key((e4, 99), (q.f, 2), (m4, 128)), 1.0),
        (key(C, (nb, 32)), 1.0),
        (key(C, (m8, 256)), 1.0),
        (key(C, (pb, 32)), 1.0),
        (key((e1, 99), C, (wide, 9)), 1.0),
        (key((e1, 99), C, (m2, 64)), 1.0),
        (key((e4, 99), (cf, 20), (pb, 32)), 1.0),
        (key((e2, 99), C), nu),
        (key((e4, 99), C), q.dx),
        (key(C, (cb, 128)), 1.0),
        (key((e1, 99), C, (nb, 32)), 1.0),
        (key(C, (wide, 9)), q.dx),
    ]
```

### 8.5.3 The common model

The value of a sample is a sum of the calibration, the spin phase, the calibration of its cell in this passage
and the smooth terms, in this order:

```python
def spline_value(qk, k, frac):
    b = bspline(frac)
    return b[0] * qk[k] + b[1] * qk[k + 1] + b[2] * qk[k + 2] + b[3] * qk[k + 3]

def smooth_value(S, w):
    total = S[0] * w[0]
    for j in range(1, 14):
        total = total + S[j] * w[j]
    return total

def common_model(M, Z, knot_start, index):
    # Z: samples of slots 1 to 9
    seen = sorted(set(160 * q.v + q.cell for q in Z))
    place = {x: h for h, x in enumerate(seen)}
    qk = [x / 256.0 for x in undo_knots(M.knot_values, knot_start)]
    qc = [undo_cells(d, seen) for d in M.cells]
    first = min(start[q.v] for q in Z)
    tables = [common_tables(q, first) for q in Z]
    at = [index([row[j][0] for row in tables]) for j in range(15)]
    out = []
    for h, q in enumerate(Z):
        w = M.cube[q.cell]
        total = w[0] + q.x * (w[1] + q.x * w[2])
        for j in range(15):
            total = total + (M.tab[j][at[j][h]] / 512.0) * tables[h][j][1]
        total = total + spline_value(qk, knot_start[q.v] + q.knot, q.frac)
        e = place[160 * q.v + q.cell]
        total = total + (qc[0][e] / 256.0 + q.x * (qc[1][e] / 256.0 + q.x * (qc[2][e] / 128.0)))
        side = 2 * q.v + q.f
        total = total + smooth_value(q.S, M.qs[side])
        out.append((f64(M.nominal[q.cell] + M.side_offset[side]) - q.H) + total)
    return out, qk
```

The steps of `cells` are 1/256, 1/256 and 1/128 mas.

### 8.5.4 Bright and gated samples

A sample is **irregular** if its gate is not 0 or `gclass < 2`. A `Stack` adds a correction to the
irregular samples of slots 1 to 9. The list of irregular samples keeps the order of `Z`. A table with the key `None` has the same
positions as the medians. It does not call `index`, so it takes nothing from the stream `times`.

```python
def stack_value(stream, keys, tables, step, index):
    # keys: key of the median for every sample. tables: list of (key, factor) for every sample.
    count = len(tables[0])
    at0 = index(keys)
    at = []
    for j in range(count):
        if tables[0][j][0] is None:
            at.append(at0)                               # no call of index
        else:
            at.append(index([row[j][0] for row in tables]))
    med = read(stream, array(i64))
    tab = [read(stream, array(i32)) for _ in range(count)]
    out = []
    for h in range(len(keys)):
        total = f64(med[at0[h]])
        for j in range(count):
            total = total + (tab[j][at[j][h]] / step) * tables[h][j][1]
        out.append(total)
    return out
```

A gate moves the effective line of the exposure. `GATE_LINES` holds the nominal offsets in units of 100 arcsec:

| Gate | 4 | 7 | 8 | 9 | 10 | 11 | 12 | Others |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `GATE_LINES` | 1.3197 | 1.2863 | 1.24859 | 1.17315 | 1.02232 | 0.72063 | 0.46963 | 0.0 |

The table has 16 entries, for gates 0 to 15. `first` is the smallest `start[v]` of all samples of slots 1 to 9, not only of the irregular
ones. The step is 128.0.

```python
def bright_tables(q, first):
    a, x = q.a, q.x
    g = a.gate[q.c]
    G, C, B = (clip(g, 0, 15), 16), (q.cell, 160), (a.gclass, 8)
    gated = 1 if g > 0 else 0
    br = 1 if a.gclass < 2 else 0
    m4 = floor(a.mag * 4)
    pb = clip(floor(16.0 * a.phase[q.c]), 0, 31)
    wide = (q.mu + 113) // 250
    median = key(G, B, C)
    return median, [
        (key((2 * q.v + q.f, 2 * nv)), GATE_LINES[clip(g, 0, 15)]),
        (None, 1.0),                                     # the positions of the medians
        (key(G, B, (q.v + 1 if gated else 0, nv + 1)), 1.0),
        (key(C, (br, 2), (gated, 2), (era(q, first, 1), 99), (wide, 9)), 1.0),
        (key(G, B, C), x),
        (key(G, B, C), x * x),
        (key((0 if gated else era(q, first, 20) + 1, 2000), G, B, C), 1.0),
        (key((era(q, first, 4), 99), G, B, (m4, 128)), 1.0),
        (key(C), q.dx),
        (key((q.c, 10), (br, 2), (pb, 32)), 1.0),
    ]
```

### 8.5.5 Sky mapper

The samples of slot 0 use `mapper_dx0` as `dx0`. `first` is the smallest `start[v]` among them. The step is
256.0 for `mapper_al` and 16.0 for `mapper_ac`.

```python
def mapper_tables(q, first, across_scan):
    a, x = q.a, q.x
    C, B, V = (q.cell, 160), (1 if a.gclass < 2 else 0, 2), (q.v, nv)
    m4, m8 = floor(a.mag * 4), floor(a.mag * 8)
    nu = (a.nu - 1.45) * 4.0
    pb = clip(floor(16.0 * a.phase[0]), 0, 31)
    e4 = era(q, first, 4)
    median = key(C, B)
    if across_scan:
        rate = i64(clip(rint(a.rate * 20.0) + 50.0, 0.0, 100.0))
        return median, [
            (key(C, (q.mu >> 4, 160)), 1.0),
            (key(C, B, V), 1.0),
            (key(C, B, V), x),
            (key(C, (e4, 99), (m4, 128)), 1.0),
            (key((rate, 128)), 1.0),
            (key(C, (e4, 99)), nu),
        ]
    return median, [
        (key(V), 1.0),
        (key(C, (q.mu >> 4, 160)), 1.0),
        (key(C, B, V), 1.0),
        (key(C, B, V), x),
        (key(C, (m8, 256)), 1.0),
        (key(C, B, (pb, 32)), 1.0),
        (key(C, B, (e4, 99)), nu),
        (key(C, (q.mu >> 2, 600)), 1.0),
        (key(C, B), q.dx),
    ]
```

Along the scan, the correction comes on top of the offset, the spin phase and the smooth terms. The nominal
position, `cube` and the common tables do not enter:

```python
def mapper_base(M, q, qk, knot_start):
    k = min(knot_start[q.v] + q.knot, knot_start[q.v + 1] - 4)
    side = 2 * q.v + q.f
    turn = spline_value(qk, k, q.frac)
    return (f64(M.side_offset[side]) - q.H) + (turn + smooth_value(q.S, M.qs[side]))
```

### 8.5.6 The whole model

```python
def spin_model(T, index, knots=None):
    # Returns al (mas, NaN where absent) and the across-scan shift for the transits T.
    spin = open_spin()
    al = [[NAN] * 10 for _ in T]
    shift = [0.0] * len(T)
    if read(spin, u8) == 0:
        return al, shift
    M = read_common(spin)
    Z = samples(T, range(1, 10), M.dx0, knots)
    if knots is None:
        knots = [4] * nv
        for q in Z:
            knots[q.v] = max(knots[q.v], q.knot + 4)
    knot_start = [0] + cumsum(knots)
    p, qk = common_model(M, Z, knot_start, index)
    first = min(start[q.v] for q in Z)
    odd = [h for h, q in enumerate(Z) if q.a.gate[q.c] != 0 or q.a.gclass < 2]
    if odd:
        tables = [bright_tables(Z[h], first) for h in odd]
        more = stack_value(spin, [x[0] for x in tables], [x[1] for x in tables], 128.0, index)
        for h, x in zip(odd, more):
            p[h] = p[h] + x
    for q, x in zip(Z, p):
        al[q.i][q.c] = x
    if any(a.mask[0] and a.v >= 0 and not bad[a.v] for a in T):
        Z = samples(T, [0], read(spin, array(i32)), knots)
        first = min(start[q.v] for q in Z)
        tables = [mapper_tables(q, first, False) for q in Z]
        more = stack_value(spin, [x[0] for x in tables], [x[1] for x in tables], 256.0, index)
        for q, x in zip(Z, more):
            al[q.i][0] = mapper_base(M, q, qk, knot_start) + x
        tables = [mapper_tables(q, first, True) for q in Z]
        more = stack_value(spin, [x[0] for x in tables], [x[1] for x in tables], 16.0, index)
        for q, x in zip(Z, more):
            shift[q.i] = x if q.a.gclass >= 2 else 0.0
    return al, shift
```

The samples of slot 0 do not change `knots`, because `knots` in the exact use comes from slots 1 to 9 alone. A set flag implies that slots 1 to
9 have at least one sample.

## 8.6 Exact use: `spin_al` and `mapper_shift`

After the columns c2, c6, c9, c33, c34, c35 and c36 are known, the model is evaluated with the inputs of the
column "exact use" of 8.4.1 for all `n` rows:

```python
def exact_positions(T):
    return spin_model(T, index_exact)                # spin_al, mapper_shift
```

The linked rows of 8.8 are included. This use reads the blob `spin` from byte 0 to its end.

## 8.7 The stream `rows`

### 8.7.1 Fields

The spline, the spin phase and the star positions give every possible crossing of the focal plane. The stream says
how often each crossing occurs in the file and in which order.

A **star** is a run of consecutive rows with equal `source`. `first_row[j]` is the first row of star `j`, and
`star_of[i]` the star of row `i`. A source that comes back later in the file starts a new star.

If no row is valid, or if the flag of `spin` is 0, the stream consists of the field `rest` alone, for all rows. Else:

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `fov` | `raw(u8)` | `(2 * nv + 7) // 8` | One bit per passage and field of view, the most significant bit of each byte first. Bit `2 * v + f` tells whether passage `v` has transits in field of view `f` |
| `centre` | `raw(f32)` | 16 | Center of each group across the scan in pixels, 1e9 for an unused group |
| `odd_row` | `array(i64)` | m | Valid rows that are given one by one, ascending, as differences. The first one is the row itself |
| `odd_passage` | `array(i64)` | m | Their passages, -1 for a row without a passage |
| `odd_group` | `array(i64)` | m | Their groups |
| `count` | `adaptive(0, ...)` | crossings | Number of rows of each crossing, less 1. Contexts in 8.7.3 |
| `block_count` | `array(i32)` | cells | Data blocks of each sky cell. This field and the next five only if there is a crossing row |
| `block_rank` | `array(i32)` | | Rank of the first block of every sky cell that has one |
| `rank_step` | `array(i32)` | | Change of the rank from the block before, for the other blocks |
| `cut_step` | `array(i32)` | | Change of the cut from the block before, for the other blocks |
| `move_from` | `array(i64)` | k | Position of each element to move, as differences |
| `move_by` | `array(i64)` | k | Distance of each move |
| `rest` | `smaller(u8)` | | Groups of all rows that are not valid, in row order |

A **crossing row** is a valid row that is not in `odd_row`. It takes its passage and group from a crossing.

### 8.7.2 Crossings

`good` is the ascending list of the passages that are not bad.

```python
def crossings(first_row, fov, centre, nominal, side_offset):
    good = [v for v in range(nv) if not bad[v]]
    mid = [unit_axis((start[v] + stop[v]) // 2, v) for v in good]
    found = []
    for f in (0, 1):
        eta0 = nominal[(f * 8 + 4) * 10 + 5]
        for j, i in enumerate(first_row):
            for v, a in zip(good, mid):
                if not abs(dot3(S[i], a)) < 0.0105 or not fov[2 * v + f]:
                    continue
                eta = f64(eta0 + side_offset[2 * v + f])
                t = start[v] - 60 * 10**9
                for it in range(4):
                    x = wrap(eta - longitude(S[i], t, v))
                    if it == 0 and x > 0:
                        x = x - TURN
                    t = t - i64(rint(x * NS))
                if not (start[v] - 40 * 10**9 < t < stop[v] + 40 * 10**9):
                    continue
                x = across(S[i], t, v) / 176.8
                best = 0
                for r in range(1, 8):
                    if abs(x - centre[8 * f + r]) < abs(x - centre[8 * f + best]):
                        best = r
                d = x - centre[8 * f + best]
                if abs(d) < 1060.0:
                    found.append((j, v, t, 8 * f + best, d))
    found.sort(key=lambda c: (c[0], c[1], c[2]))         # stable: field of view 0 first
    return found
```

`centre` is converted from f32 to f64. The final order is by star, then passage, then time.

### 8.7.3 Contexts of `count`

The number of rows of a crossing is the coded value plus 1. The scale is 0. For the crossing `(j, v, t, g, d)`:

```python
def count_contexts(j, v, t, d):
    edge = clip(floor((1060.0 - abs(d)) / 5.0), 0, 23)
    wide = min(edge // 4, 5)
    late = clip((t - start[v]) // (10 * 10**9) + 4, 0, 63)
    inner = v + 1 if edge > 20 else 0
    mag = f32(num(g_mag[first_row[j]], 18.0))
    bright = clip(floor(f32(mag * f32(1.5))), 0, 31)            # the product is rounded to f32
    return (
        edge + (24 if d > 0 else 0),
        min(v, 9000) * 6 + wide,
        (inner % 1000) * 64 + late if inner > 0 else 0,
        wide * 32 + bright,
        min(j, 60000) + 1 if inner > 0 else 0,
    )
```

### 8.7.4 Data blocks and order

The rows of a star are not in time order. They follow a ranking of data blocks. A block is a stretch of time in one **sky
cell**, a passage and a tile of the sky.

`tiles` is the ascending list of the distinct values `source[first_row[j]] >> 49` of all stars, and `tile[j]` the
index of star `j` in it. For each crossing:

```python
def sky_cell(j, v, t):
    return v * len(tiles) + tile[j], (t - start[v]) + 40 * 10**9
```

`block_count` has one value for every cell number from 0 to the largest one of all crossings, whether the crossing occurs or
not. The blocks are numbered through, cell by cell. The first block of a cell has the cut 0 and its rank from
`block_rank`. The others add their steps to the block before:

```python
def read_blocks():
    counts = read(packet, array(i32))
    ranks = read(packet, array(i32))
    steps = read(packet, array(i32))
    cuts = read(packet, array(i32))
    blocks, a, b = [], 0, 0                              # (cell, cut, rank)
    for cell, count in enumerate(counts):
        for h in range(count):
            if h == 0:
                cut, rank = 0, ranks[a]
                a = a + 1
            else:
                cut, rank = cut + cuts[b], rank + steps[b]
                b = b + 1
            blocks.append((cell, cut, rank))
    return blocks
```

A crossing lies in the last block for which `(block_cell << 40) + (cut << 26) <= (cell << 40) + time`. Here
`cell` and `time` are the two results of `sky_cell`. These i64 numbers ascend over the blocks. In other words, cuts count steps of
2^26 ns, and the block is the last one of the same cell that starts no later than the crossing. The combined
numbers also define the result if a time exceeds 2^40 ns.

### 8.7.5 Reading the stream

```python
def read_rows():
    spin = open_spin()
    passage, group = [-1] * n, [0] * n
    rest = list(range(n))
    if any(valid) and read(spin, u8) == 1:
        read(spin, array(i32))                           # dx0
        nominal, side_offset = read(spin, array(i64)), read(spin, array(i64))
        bits = read(packet, raw(u8, (2 * nv + 7) // 8))
        fov = [(bits[h >> 3] >> (7 - (h & 7))) & 1 for h in range(2 * nv)]
        centre = [f64(x) for x in read(packet, raw(f32, 16))]
        found = crossings(first_row, fov, centre, nominal, side_offset)
        odd = cumsum(read(packet, array(i64)))
        odd_passage, odd_group = read(packet, array(i64)), read(packet, array(i64))
        for i, v, g in zip(odd, odd_passage, odd_group):
            passage[i], group[i] = v, g
        ctx = [count_contexts(j, v, t, d) for j, v, t, g, d in found]
        count = [x + 1 for x in read(packet, adaptive([0] * len(found), ctx))]
        taken = set(odd)
        crossing_rows = [i for i in range(n) if valid[i] and i not in taken]
        if crossing_rows:
            blocks = read_blocks()
            starts = [(cell << 40) + (cut << 26) for cell, cut, rank in blocks]
            seq = []
            for h, (j, v, t, g, d) in enumerate(found):
                if count[h] > 0:
                    cell, time = sky_cell(j, v, t)
                    b = search_right(starts, (cell << 40) + time) - 1
                    seq += [(j, blocks[b][2], h)] * count[h]
            seq.sort()                                   # by star, rank of the block, crossing
            seq = [h for j, rank, h in seq]
            at = cumsum(read(packet, array(i64)))
            by = read(packet, array(i64))
            for a, d in zip(at, by):
                x = seq.pop(a)                           # take the element at position a out ...
                seq.insert(a + d, x)                     # ... so that it ends at position a + d
            for i, h in zip(crossing_rows, seq):
                passage[i], group[i] = found[h][1], found[h][3]
        rest = [i for i in range(n) if not valid[i]]
    for i, g in zip(rest, read(packet, smaller(u8))):
        group[i] = g
    return passage, group
```

The moves are applied one after the other, each to the result of the ones before. The crossing rows take the crossings of
`seq` in ascending row order. Only passage and group of a crossing are used. Its time is not.

Then `f = group >> 3 != 0` and `row = group & 7`.

## 8.8 The stream `duplicates`

Two close sources can share one physical transit. The second row is then stored as a link to the first.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `link_row` | `array(i64)` | nlinks | Linked rows, ascending, as differences. The first one is the row itself |
| `link_back` | `array(i64)` | nlinks | `link_row - link_root` |

```python
def read_links():
    link_row = cumsum(read(packet, array(i64)))
    link_root = [a - b for a, b in zip(link_row, read(packet, array(i64)))]
    linked = set(link_row)
    keep = [i for i in range(n) if i not in linked]
    return link_row, link_root, keep

def spread(part):
    # part: one entry per kept row. Returns one entry per row.
    out = [None] * n
    for h, i in enumerate(keep):
        out[i] = part[h]
    for i, j in zip(link_row, link_root):
        out[i] = out[j]
    return out
```

Every root is a kept row. `spread` copies the bits, so NaN words stay as they are. Chapters 5 and 9 use `keep` and `spread` for c28, c29 and
c34, and for `rough`.

## 8.9 The stream `times`

The stream holds the times of the kept rows and then those of the linked rows. Let `A` be the kept rows with
`passage >= 0` and `B` the kept rows with `passage < 0`, both in ascending row order.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| | | | **If `A` is not empty** |
| `knots_more` | `array(i32)` | nv | Knots of each passage less the expected number, 8.10.1 |
| `cal` | `raw(f32)` | 320 | Offset and slope of the window positions for each cell: `cal[cell][0]`, `cal[cell][1]` |
| `lead` | `raw(i64)` | 16 | Time from AF5 to the sky mapper for each group, ns |
| `dq` | `array(i32)` | 5 ns | Corrections of the source parameters. All sources for the first parameter, then for the second, and so on |
| `qe` | `array(i32)` | ns | Scatter of each source, quarter octaves of a mas |
| keys | | up to 42 | For each call of `index_stored`: `u8` flag, then `array(i64)` if the flag is not 0 |
| residuals | 10 times `adaptive` | | Residuals of the slots 5, 4, 6, 3, 7, 2, 8, 1, 9, 0, see 8.11 |
| `clock` | `blob` | nv | Two f64 per passage: origin and drift of the detector clock |
| lost images | | | Fields of `unpack_lost`. Only if a row of `A` has a slot that is not in `mask`, 8.11.2 |
| | | | **If `B` is not empty** |
| chain | | | The times of `B`, 8.12 |
| | | | **Always** |
| `moved` | `array(i16)` | nlinks | 1 if the times of the linked row differ from those of its root, else 0 |
| `shift` | `array(i64)` | k | For each moved row, its time in slot 5 less that of the root |
| `shift_rest` | `array(i32)` | 10 k | For each moved row and slot, the difference of the times less `shift` |

The times of the kept rows form an array `part` (i64 [nkeep, 10]). The column is `t = spread(part)`. For the `h`-th
moved row `i` and every slot `c`, `t[i][c]` then grows by `shift[h] + shift_rest[10 * h + c]`.

## 8.10 Predicted times

All of this section concerns the rows of `A`.

### 8.10.1 Parameters

The expected number of knots contains two roundings down, one before and one after the division:

```python
def expected_knots(v):
    return floor(floor(f64(stop[v] - start[v]) * 1e-9 + 3.0) / 1.2) + 4
```

`knots[v] = expected_knots(v) + knots_more[v]`, and `knot_start` follows from `knots` as in 8.4.2.

Every source `k` has five parameters in mas: two offsets, two proper motions per year and a parallax. The across-scan solution
of Chapter 7 gives the start values of the last three:

```python
def source_parameters(qb, dq):
    # qb[k][0..2]: stored motions. dq: flat list of 5 * ns values.
    step = [16.0, 16.0, 64.0, 64.0, 32.0]
    out = []
    for k in range(ns):
        base = [0.0, 0.0, qb[k][0] / 256.0, qb[k][1] / 256.0, qb[k][2] / 256.0]
        out.append([base[h] + dq[h * ns + k] / step[h] for h in range(5)])
    return out
```

`displacement` is the along-scan displacement of a source in mas at the time `t`:

```python
def sun_terms(t):
    # t: f64, ns
    y = t / YEAR
    s1, c1 = sincos(2 * PI * (y + 357.529 / 360.0))
    s2, c2 = 2 * s1 * c1, c1 * c1 - s1 * s1
    lam = 2 * PI * (y + 280.459 / 360.0) + 0.0334 * s1 + 0.00035 * s2
    r = 1.01 * (1.00014 - 0.01671 * c1 - 0.00014 * c2)
    sl, cl = sincos(lam)
    return r * cl, r * sl * 0.9174821, r * sl * 0.3977772

def displacement(i, v, t, par):
    z = unit_axis(t, v)
    zp, zq = dot3(z, P[i]), dot3(z, Q[i])
    r = sqrt(zp * zp + zq * zq)
    p, q = zq / r, -zp / r
    dt = f64(t - EPOCH) / YEAR
    x, y, w = sun_terms(f64(t))
    d = [P[i][h] * p + Q[i][h] * q for h in range(3)]
    X = [p, q, p * dt, q * dt, (d[0] * x + d[1] * y) + d[2] * w]
    total = X[0] * par[0]
    for h in range(1, 5):
        total = total + X[h] * par[h]
    return total
```

`PI` is the f64 number 3.141592653589793, and `2 * PI` is evaluated first.

### 8.10.2 Crossing of AF5

The model of a transit without the tables fixes its time at AF5. The search starts one minute before the passage.
`M` holds the fields of `read_common`, `qk` the spin phase from `undo_knots(M.knot_values, knot_start)` over 256.0.

```python
def solve_af5(M, qk, knot_start, i, v, g, par, nu, mag):
    c5, side = 10 * g + 5, 2 * v + (g >> 3)
    eta = f64(M.nominal[c5] + M.side_offset[side]) + M.cube[c5][0]
    t = start[v] - 60 * 10**9
    x = wrap(eta - longitude(S[i], t, v))
    t = t + i64(rint((TURN - x if x > 0 else -x) * NS))
    extra, move = 0.0, 0.0
    for it in range(5):
        if it > 1:
            zeta = across(S[i], t, v) / 3.6e6
            w = smooth_terms(f64(t - start[v]), zeta, nu, mag)
            extra = smooth_value(w, M.qs[side])
            y = max(f64(t - start[v]) * 1e-9 + LEAD, 0.0) / KNOT
            k = floor(y)
            at = clip(knot_start[v] + k, knot_start[v], knot_start[v + 1] - 4)
            extra = extra + spline_value(qk, at, y - k)
        if it == 2:
            move = displacement(i, v, t, par)
        x = wrap(eta - longitude(S[i], t, v))
        t = t - i64(rint((x + extra - move) * NS))
    return t, move
```

`move` is computed once, at the time that the first two steps give, and stays.

### 8.10.3 All CCDs

`nu` and `mag` of a row are those of 8.4.1. `delay[c]` is `gate_delay(c, gates[i][c])` of 5.1 in ns, which is 0 in slot
0. `cal` is converted from f32 to f64.

```python
def first_guess(M, i, v, g, t, delay, cal, lead):
    c5 = 10 * g + 5
    H0 = longitude(S[i], t - 15 * 10**9, v)
    H1 = longitude(S[i], t + 15 * 10**9, v)
    slope = -30e9 / wrap(H1 - H0)                        # ns per mas
    guess = []
    for c in range(10):
        step = (M.nominal[10 * g + c] + M.cube[10 * g + c][0]) - (M.nominal[c5] + M.cube[c5][0])
        guess.append(t - i64(rint(step * slope)) + delay[c])
    guess[0] = t + lead[g]
    # Across-scan pixels: a parabola through slots 1, 5 and 9.
    x1, x5, x9 = [across(S[i], guess[c], v) / 176.8 for c in (1, 5, 9)]
    span = f64(guess[9] - guess[1])
    mu = []
    for c in range(10):
        u = f64(guess[c] - guess[1]) / span
        x = x1 + u * ((4 * x5 - 3 * x1 - x9) + u * (2 * x1 + 2 * x9 - 4 * x5))
        b0, b1 = cal[10 * g + c]
        mu.append(clip(rint(b0 + (1.0 + b1) * x), 0.0, 1999.0))
    zeta = f64(f32(across(S[i], guess[5], v) / 3.6e6))
    rate = (x9 - x1) / (span * 1e-9)
    return guess, slope, mu, zeta, rate
```

The rows of `A` then go through the position model with the inputs of the column "predicted use" of 8.4.1: the times are
`guess`, and `mu`, `zeta` and `rate` are the results of `first_guess`. `rate` stays f64. The model
moves each guess:

```python
def predict_times(A, knots, par, cal, lead):
    # par: parameters per source. Returns the predicted times of the rows A.
    spin = open_spin()
    read(spin, u8)                                       # the flag, 1
    M = read_common(spin)
    knot_start = [0] + cumsum(knots)
    qk = [x / 256.0 for x in undo_knots(M.knot_values, knot_start)]
    T, state = [], []
    for i in A:
        a = Record()
        a.s, a.v, a.mask, a.group = S[i], passage[i], mask[i], group[i]
        a.gate, a.gclass = gates[i], g_class[i]
        a.nu, a.mag = num(f64(color[i]), 1.45), num(f64(g_mag[i]), 18.0)
        a.charge, a.phase = [600.0] * 10, [0.5] * 10
        t, move = solve_af5(M, qk, knot_start, i, a.v, a.group, par[source_index[i]], a.nu, a.mag)
        delay = [gate_delay(c, gates[i][c]) for c in range(10)]
        a.t, slope, a.mu, a.zeta, a.rate = first_guess(M, i, a.v, a.group, t, delay, cal, lead)
        a.tr = a.t[reference_slot(a.mask)]
        T.append(a)
        state.append((move, slope))
    al, _ = spin_model(T, index_stored, knots)           # opens its own reader at byte 0
    out = []
    for a, (move, slope), row_al in zip(T, state, al):
        p = list(a.t)
        for c in range(10):
            if isfinite(row_al[c]):
                d = (row_al[c] - move) * slope
                p[c] = p[c] - i64(rint(clip(d, -1e15, 1e15)))
        out.append(p)
    return out
```

Slots that are not in `mask` keep their guess.

## 8.11 Residuals of the times

### 8.11.1 Measured images

The slots are coded one after the other. The errors of the slots that are already known give one shift per
transit. `sigma` is the expected noise of each image, `ex` the scatter of the source, both in mas. `of_source[k]` is
the number of rows of `A` that belong to source `k`.

```python
def coder_scale(sigma):
    # Scale of the adaptive coder for a noise of sigma mas, in 1/256 octaves of a ns.
    return i64(rint(log2(clip(sigma, 1e-3, 1e9) * 16667) * 256))

def read_residuals(A, qe):
    # Returns the residuals in ns and the common shift of every row of A.
    rows = range(len(A))
    var, sw, sy, seen = [], [], [], [0.0] * len(A)
    for i in A:
        e = [num(f64(x), 1000.0) for x in rough_of(i)]
        sigma = [sqrt(x * x + 0.02 * 0.02) for x in e]
        var.append([x * x for x in sigma])
        ex = exp2(qe[source_index[i]] / 4.0)
        sw.append(1.0 / (ex * ex))
        sy.append(0.0)
    of_source = [0] * ns
    for i in A:
        of_source[source_index[i]] += 1
    d = [[0] * 10 for _ in A]
    for h, c in enumerate((5, 4, 6, 3, 7, 2, 8, 1, 9, 0)):
        use = [a for a in rows if mask[A[a]][c]]
        s = {a: sqrt(var[a][c] + 1.0 / sw[a]) for a in use}
        ctx = [(
            c,
            clip(floor(log2(s[a]) * 2), -10, 6) + 10,
            clip(floor(log2(seen[a] / (h + 1) + 0.02) * 2) + 12, 0, 20),
            min(of_source[source_index[A[a]]], 15),
        ) for a in use]
        e = read(packet, adaptive([coder_scale(s[a]) for a in use], ctx))
        for a in rows:
            seen[a] = seen[a] + 0.7
        for a, x in zip(use, e):
            d[a][c] = i64(rint(sy[a] / sw[a] * NS)) + x
            z = x / (NS * s[a])
            w = 1.0 / (var[a][c] * (1.0 + (z / 4.0) * (z / 4.0)))
            sw[a] = sw[a] + w
            sy[a] = sy[a] + w * (d[a][c] / NS)
            seen[a] = seen[a] + (min(abs(z), 8.0) - 0.7)
    return d, [i64(rint(sy[a] / sw[a] * NS)) for a in rows]
```

`rough_of(i)` is the row of `rough` that belongs to the kept row `i`. `x` is an integer, converted to f64 for `z`. The scale
constant 16667 in `coder_scale` is not `NS`. The two additions to `seen` round separately. The time of a measured image is
`predicted + d`.

### 8.11.2 Lost images

After the residuals comes the blob `clock` with `nv` pairs of f64. If a row of `A` has slots that are not in `mask`, their times follow. The
list goes through the rows of `A` in order, and through the slots of each row in rising order:

```python
def read_lost(A, predicted, common, clock):
    # Returns a list of (index in A, slot, time).
    lost = [(a, c) for a in range(len(A)) for c in range(10) if not mask[A[a]][c]]
    if not lost:
        return []                                        # no bytes in the stream
    base = [predicted[a][c] + common[a] for a, c in lost]
    t0 = [start[passage[A[a]]] for a, c in lost]
    gate = [gates[A[a]][c] for a, c in lost]
    pair = [clock[passage[A[a]]] for a, c in lost]
    times = unpack_lost(packet, base, t0, gate, pair)
    return [(a, c, x) for (a, c), x in zip(lost, times)]
```

`unpack_lost` is defined in Section 6.3.6. Here its argument `t5` is the start of the passage and not a
time at AF5, and the clock is that of the passage. The returned value is the time itself.

### 8.11.3 Reading the stream

```python
def read_times():
    A = [i for i in keep if passage[i] >= 0]
    B = [i for i in keep if passage[i] < 0]
    part = {}
    if A:
        more = read(packet, array(i32))
        knots = [expected_knots(v) + more[v] for v in range(nv)]
        q = read(packet, raw(f32, 320))
        cal = [(f64(q[2 * h]), f64(q[2 * h + 1])) for h in range(160)]
        lead = read(packet, raw(i64, 16))
        par = source_parameters(qb, read(packet, array(i32)))
        qe = read(packet, array(i32))
        predicted = predict_times(A, knots, par, cal, lead)
        d, common = read_residuals(A, qe)
        q = f64_list(read(packet, blob))
        clock = [(q[2 * v], q[2 * v + 1]) for v in range(nv)]
        for a, i in enumerate(A):
            part[i] = [x + y for x, y in zip(predicted[a], d[a])]
        for a, c, x in read_lost(A, predicted, common, clock):
            part[A[a]][c] = x
    if B:
        for i, x in zip(B, read_chain(B)):
            part[i] = x
    t = [list(x) for x in spread([part[i] for i in keep])]
    moved = read(packet, array(i16))
    shift = read(packet, array(i64))
    rest = read(packet, array(i32))
    h = 0
    for i, m in zip(link_row, moved):
        if m:
            for c in range(10):
                t[i][c] = t[i][c] + (shift[h] + rest[10 * h + c])
            h = h + 1
    return t
```

`read_chain(B)` returns the times of the rows of `B`, see the next section.

## 8.12 Rows without a passage

The rows of `B` use the times stream of Standard (Section 6.3) with two parts replaced. Its inputs are
these rows alone, in ascending row order: `gates`, `f`, `row`, `ra`, `dec`, and `rough` in place of the image errors. All means, medians, slots and segments
of that chapter are formed over these rows only. The byte order is:

| Field | Defined in |
| --- | --- |
| Frame of the AF5 times: slot count, `slots`, `coef`, `offset`, slot stream | 6.3.2 |
| Residuals of the AF5 times | 8.12.1 instead of the Standard ones |
| `centre`, `gate_centre` | 6.3 |
| The times of the other CCDs | 8.12.2 instead of the Standard ones |

`F` stands for the frame of 6.3.2: `slots`, `slot`, `offset`, `group`, `x` and `y` as defined there, `coef[s]` with the six coefficients of
slot `s`, and `poly[i] = to_i64(rint(P))` with the sum `P` of row `i`. `error` stands for `rough` of the rows of `B` (f32), and `source` for their c1. The
brightness classes of Standard are not used.

### 8.12.1 AF5

`scan` groups the rows by slot and detector group: it is the index of `slot * 16 + group` in the ascending list of its distinct values.
`star` is the index of `source` in the ascending list of its distinct values. `size` and `transits` are the numbers of rows of each `scan` and of each row's `star`.
`group_sum(scan, z)` adds in row order. `coder_scale` is that of 8.11.1.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `by_scan` | `array(i64)` | 7 per scan | Coefficients of each scan, 1/32 |
| `by_star` | `array(i32)` | 3 per star | Coefficients of each star, 1/8 |
| `af5` | `adaptive` | rows of `B` | Residuals in ns |

```python
def read_lead(F, error, source, ra, dec):
    count = len(source)
    rows = range(count)
    scan = index_exact([F.slot[i] * 16 + F.group[i] for i in rows])
    star = index_exact(source)
    size = [scan.count(s) for s in range(max(scan) + 1)]
    transits = [star.count(star[i]) for i in rows]

    def centered(z):
        total = group_sum(scan, z)
        return [z[i] - total[scan[i]] / size[scan[i]] for i in rows]

    a, b, within = [], [], []
    for i in rows:
        w = F.coef[F.slot[i]]
        norm = max(hypot(f64(w[0]), f64(w[1])), 1.0)
        a.append(w[0] / norm)
        b.append(w[1] / norm)
        within.append(F.poly[i] + F.offset[F.group[i]])                      # i64
    u = [x * 20 for x in centered([-b[i] * F.x[i] + a[i] * F.y[i] for i in rows])]
    v = centered([within[i] * 1.0e-11 for i in rows])
    ctx, scale, shift = [], [], []
    for i in rows:
        near = f32(num(error[i][5], 1e5))
        zone = clip(floor(log2(f64(f32(near + f32(0.2))))), -2, 5)       # the sum is rounded to f32
        ctx.append((zone + 2, min(transits[i], 15)))
        scale.append(coder_scale(f64(near) * 0.7 + 0.3))
    by_scan = read(packet, array(i64))
    by_star = read(packet, array(i32))
    lead = read(packet, adaptive(scale, ctx))
    t5 = []
    for i in rows:
        t = (F.slots[F.slot[i]] << 39) + within[i]
        east, north = tangent_axes(ra[i], dec[i])
        z = [east[h] * a[i] + north[h] * b[i] for h in range(3)]
        s, c = sincos(2 * PI * (f64(t) / YEAR + 100.0 / 360.0))
        years = f64(t - EPOCH) / YEAR
        parallax = z[0] * c + (z[1] * 0.91748 + z[2] * 0.39778) * s
        X = [1.0, u[i], v[i], v[i] * v[i], v[i] * v[i] * v[i], u[i] * v[i], u[i] * u[i]]
        Y = [a[i] * years, b[i] * years, parallax]
        p = X[0] * by_scan[7 * scan[i]]
        for h in range(1, 7):
            p = p + X[h] * by_scan[7 * scan[i] + h]
        q = Y[0] * by_star[3 * star[i]]
        for h in range(1, 3):
            q = q + Y[h] * by_star[3 * star[i] + h]
        t5.append(t + i64(rint((p / 32 + q / 8) / 0.00006)) + lead[i])
    return t5, lead, transits
```

`tangent_axes` (5.2) gives the unit vectors to the east and to the north, as `P` and `Q` in
7.2. The results `t5` are the AF5 times less the gate delay, in the row order of `B`. They define the order and the segments
of 6.3.3. The integers `lead` are the decoded residuals. They and the numbers `transits` are used again below, in the order of the frame:
place `p` has the values of row `order[p]`.

### 8.12.2 The other CCDs

The inputs `x`, `dt`, `base`, `seen`, `variance` and `t5` are those of 6.3.4, with `rough` in place of c28. `gates` are the gates of the
same places. All are in the order of the frame. `R` stands for them. The CCDs come in the order `CCD_ORDER` = 4, 6, 3, 7, 2, 8, 1, 9, 0. `CCD_POSITION` of the slots 0 to 9 is
-5.5, -4, -3, -2, -1, 0, 1, 2, 3, 4.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| `planes` | `array(i64)` | 27 M | As in 6.3.5, for the M segments of 6.3.3 |
| `clock` | `blob` | 16 L bytes | As in 6.3.5 |
| `waves` | `array(i64)` | 9 x windows | Shift of each window of 8 s, 2048 ns. CCD by CCD |
| `bends` | `array(i64)` | 9 x groups | Curvature of each group, 1024 ns. CCD by CCD. The number of groups is the largest `group` of the rows plus 1 |
| For each CCD | | | |
| residuals | `adaptive` | seen rows | Residuals of the rows with an image error |
| lost images | | the other rows | Fields of `unpack_lost`, 6.3.6. Present even if there is no such row |

The planes give a field in ns for every place `p` and every slot `c`. With `plane` and the segment `s` of 6.3.5, and with `c` as
number `q` of `CCD_ORDER`:

`plane_field[p][c] = to_i64(rint((plane[q][0][s] + plane[q][1][s] * x[p]) + plane[q][2][s] * dt[p]))`

It is 0 in slot 5. The windows add a smooth motion:

```python
def window_motion(R, group, waves, bends):
    # R: inputs of 6.3.4. group: in the order of the frame. Returns ns for every row and slot.
    count = len(R.t5)
    window = [t // 8000000000 for t in R.t5]
    names = sorted(set(window))
    ng = max(group) + 1
    out = [[0] * 10 for _ in range(count)]
    for i in range(count):
        at = names.index(window[i])
        w = f64(R.t5[i]) / 8000000000.0 - f64(window[i]) - 0.5
        left = at - 1 if at > 0 and names[at - 1] == window[i] - 1 else at
        right = at + 1 if at + 1 < len(names) and names[at + 1] == window[i] + 1 else at
        side = right if w > 0 else left
        bend = (20 * R.x[i]) * (20 * R.x[i])
        for h, c in enumerate(CCD_ORDER):
            wave = waves[h * len(names):(h + 1) * len(names)]
            smooth = wave[at] + abs(w) * (wave[side] - wave[at])
            shift = smooth + bend * bends[h * ng + group[i]] * 0.5
            out[i][c] = i64(rint(2048 * shift))
    return out
```

The chain estimates a common shift and a drift of the image from the CCDs that are already known:

```python
def read_ccds(R, field, clock, lead, transits):
    # field: plane_field + window_motion (i64). clock: pair of each place, 6.3.5.
    # lead, transits: in the order of the frame.
    # Returns d of 6.3.5, the times less those of AF5 and less the calibration.
    rows = range(len(R.t5))
    d = [[0] * 10 for _ in rows]
    sw, sx, sy, sxx, sxy, surprise = [], [], [], [], [], []
    for i in rows:
        v5 = R.variance[i][5]
        g = 0.2 * lead[i] / 16667.0
        prior = 0.0 if transits[i] < 5 else 1 / (0.5625 + 0.04 * v5 + g * g)
        sw.append(1 / v5 + prior)
        sx.append(0.0)
        sy.append(-lead[i] * prior)
        sxx.append(0.0)
        sxy.append(0.0)
        surprise.append(min(abs(lead[i]) / (16667 * sqrt(v5 + 0.3)), 8.0))
    for h, c in enumerate(CCD_ORDER):
        z = CCD_POSITION[c]
        expected, sigma, scale, ctx = [], [], [], []
        for i in rows:
            xm, ym = sx[i] / sw[i], sy[i] / sw[i]
            room = sxx[i] - sx[i] * xm + 40.0
            gain = (sxy[i] - sx[i] * ym) / max(room, 1e-8)
            expected.append(field[i][c] + i64(rint(ym + (z - xm) * gain)))
            sigma.append(sqrt(R.variance[i][c] + 1 / sw[i] + (z - xm) * (z - xm) / room))
            if R.seen[i][c]:
                scale.append(coder_scale(sigma[i]))
                ctx.append((
                    c,
                    clip(floor(log2(sigma[i])), -2, 5) + 2,
                    clip(floor(log2(surprise[i] / (h + 1) + 0.02) * 2) + 12, 0, 20),
                    min(transits[i], 15),
                ))
        seen = [i for i in rows if R.seen[i][c]]
        lost = [i for i in rows if not R.seen[i][c]]
        for i, e in zip(seen, read(packet, adaptive(scale, ctx))):
            d[i][c] = expected[i] + e
        base = [R.base[i][c] + expected[i] for i in lost]
        times = unpack_lost(
            packet, base, [R.t5[i] for i in lost], [R.gates[i][c] for i in lost], [clock[i] for i in lost])
        for i, b, t in zip(lost, base, times):
            d[i][c] = expected[i] + (t - b)
        for i in rows:
            e = d[i][c] - expected[i]
            surprise[i] = surprise[i] + (min(abs(e) / (16667 * sigma[i]), 8.0) if R.seen[i][c] else 0.7)
            g = e / (66668 * sigma[i])
            w = 1 / (R.variance[i][c] * (1 + g * g))
            y = d[i][c] - field[i][c]
            sw[i] = sw[i] + w
            sx[i] = sx[i] + w * z
            sxx[i] = sxx[i] + w * (z * z)
            sy[i] = sy[i] + w * y
            sxy[i] = sxy[i] + w * y * z
    return d
```

Rows without an image error take part in the sums with their large variance. Their residuals from the lattice enter as the others
do. The times follow from `t5` and `d` as in Section 6.3.7.

## 8.13 Check values

The values belong to the public file `EpochAstrometryGoldenSample_71230_001_005.parquet` (118010 bytes), packed as Max by Novasaur
0.1.0, as in 7.14. Another writer may choose other parameters for the same file, but c6 is the same for all. Words are f64 in
hexadecimal. The row is number 65, with `g_class` 3 and all ten slots in `mask`. Its gate is 12 in slot 0 and 0 in the other slots.

| Quantity | Value |
| --- | --- |
| Length of the blob `spin`, of the stream `rows`, of the stream `times` | 23267, 472, 15774 bytes |
| Stars: `first_row` | 0, 86. Both lie in one tile, 7603 |
| `centre` of the groups 0 to 7 | 1e9, 4719, 2798, 790, -1067, -3490, -4332, -7501 |
| Rows given one by one (`odd_row`) | 23, 24, 34, 54, 58, 68, 70, 111, 114, 118, 119, 134, 139, 144, 156, 158, 172, 174 |
| Their passages | -1, except 76 for the rows 24 and 111, 29 for row 118 and 28 for row 172 |
| Crossings | 158, of which 154 occur once and 4 do not occur |
| First crossing `(j, v, t, g, d)` | 0, 2, 162290600980347817, 1, 407438068B66C300 |
| Its `count_contexts` | 47, 17, 198, 183, 1 |
| Blocks | 78. The first ones `(cell, cut, rank)`: (2, 0, 59), (3, 0, 2), (4, 0, 66), (5, 0, 0) |
| Moves: position, distance | (8, 22), (32, 1) |
| Row 65: passage, group | 2, 1 |
| `longitude(S, 162290600980094643, 2)` | C153E72A348B394E |
| `across(S, 162290600980094643, 2)` | 412B34F49F86FA08 |
| `link_row` | None |
| Rows in `A` and `B`, samples of slots 1 to 9 in the predicted use | 158, 17, 1391 |
| `expected_knots(2)`, `knots[2]`, `knot_start[91]` | 47, 47, 3571 |
| Flags of the 42 calls of `index_stored`, counted from 0 | 1 for the calls 0, 2, 6, 7, 9, 12, 14, 24, 27, 31, 33 and 36, else 0 |
| Row 65: `solve_af5`, `t` and `move` | 162290600980098983, C02D171F64EC105C |
| Row 65: `slope` | 40D049CD3DD33AC8 |
| Row 65: `guess` in slots 0, 1, 5, 9 | 162290571629636614, 162290581544396799, 162290600980098983, 162290620416140354 |
| Row 65: `mu` | 1259, 1253, 1249, 1246, 1243, 1240, 1237, 1234, 1230, 1227 |
| Row 65: `zeta`, `rate` | 3FCFB2C2E0000000, BFE4CD8FC8823945 |
| Row 65: `knot`, `frac`, `dx`, `x` of the sample in slot 5, predicted use | 26, 3FEEAE74023EAD00, 3FE0819B9E1E0000, 3FCEB851EB851EB8 |
| Row 65: predicted times in slots 0, 1, 5, 9 | 162290571629569316, 162290581544381391, 162290600980093181, 162290620416365489 |
| Row 65: residuals `d` | -24995, -13335, -4975, 10235, 7577, 1462, -1114, 11759, -7116, 3203 |
| Row 65: common shift | 363 |
| Row 65: c6 in slots 0, 1, 5, 9 | 162290571629544321, 162290581544368056, 162290600980094643, 162290620416368692 |
| `B` | 23, 32, 34, 54, 58, 68, 70, 110, 114, 119, 121, 134, 139, 144, 156, 158, 174 |
| Its first three `t5` | 296424149314116607, 292171518573824738, 272654504193569423 |
| Its first three `lead` | 0, 12, 160 |
| Row 23: c6 in slots 0, 1, 5, 9 | 296424119963408705, 296424129878477043, 296424149314116607, 296424168751502175 |
| Row 65: `spin_al` in slots 0, 1, 5, 9 | C02CB3ACCB7E0000, C02E6A86F663D9AC, C02CC2D8D03D807C, C02C872EA40A23B3 |
| Row 65: `mapper_shift` | C05865D715947AE2 |

## 8.14 Checks a reader should make

- The flag of `spin` is 0 or 1. After the exact use its blob is read to the end.
- `dx0`, `nominal` and `mapper_dx0` have 160 values, `cube` 480 and `side_offset` `2 * nv`.
- `knot_values` has `knot_start[nv]` values, both with the knots of the packet and with those of the exact times.
- `cells` have as many values as `seen`, and every table has an entry for every position.
- The counts of all crossings add up to the number of crossing rows.
- `odd_row` and `link_row` ascend and stay below `n`. Every `link_root` is a kept row.
- Passages lie between -1 and `nv - 1`, and none is a bad passage.
- Groups lie between 0 and 15, gates between 0 and 12.
- `clock` in the part for `A` has `16 * nv` bytes.
- `moved` has `nlinks` values, `shift` as many as `moved` has ones, and `shift_rest` ten times as many.
- After c6 is known, the passages formed again from the times (Chapter 7) start at the stored `start`.

## 8.15 Source files

| Sections | File |
| --- | --- |
| 8.2 to 8.6 | `python/novasaur/gaia/max/spin_phase.py` |
| 8.7 | `python/novasaur/gaia/max/transit_list.py` |
| 8.8, end of 8.9 | `python/novasaur/gaia/max/duplicates.py` |
| 8.9 to 8.11 | `python/novasaur/gaia/max/ccd_times.py` |
| 8.12 | `python/novasaur/gaia/max/times.py`, `python/novasaur/gaia/times.py` |
