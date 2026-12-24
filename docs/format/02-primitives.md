# 2. Primitives

This chapter defines the building blocks of all streams: byte blocks, number arrays,
short lists of exceptions, integer mappings and the adaptive coder. Other chapters use
them by the names given here.

A reader keeps a position in a byte string. Every primitive is read at that position
and moves it past its last byte. If fewer bytes are left than a primitive needs, the packet is
damaged.

`T` stands for a number type: `u8 i8 u16 i16 u32 i32 u64 i64 f32 f64` or `bool`.

## 2.1 `blob`

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| size | u32 | 1 | number of bytes that follow |
| data | bytes | size | |

A `blob` can be empty (size 0).

## 2.2 `zbytes`

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| plain | u32 | 1 | length of the bytes after decompression |
| frame | `blob` | 1 | one Zstandard frame |

The frame is a standard frame (RFC 8878) without a dictionary. Its decompressed
length must equal `plain`. A frame is also present if `plain` is 0.

## 2.3 `array(T)`

One `blob`. If it is empty, the array has no values. Otherwise the blob is a complete
Pcodec file in the *standalone* format, and the array is the list of all its numbers.

The array does not store its shape. The chapter that uses it gives the expected number of values
and their order. The number of values comes from the Pcodec file, and a reader should compare
the two.

### Number types

| T | Type inside the Pcodec file | Pcodec number type byte |
| --- | --- | --- |
| u32 | u32 | 1 |
| u64 | u64 | 2 |
| i32 | i32 | 3 |
| i64 | i64 | 4 |
| f32 | f32 | 5 |
| f64 | f64 | 6 |
| u16 | u16 | 7 |
| i16 | i16 | 8 |
| u8, bool | u16 | 7 |
| i8 | i16 | 8 |

- One-byte types travel as two-byte types. The reader converts each value to `T`. A `bool`
  is true if the value is not 0.
- Floating-point arrays are stored as Pcodec floats, not as integers of the same width.
  Pcodec keeps every bit of a float, including the sign of zero and the payload of a NaN.
- The type byte in the file always agrees with this table. The chapters give `T` for every array,
  so a reader can treat another type as damage.

### Layout of the Pcodec file

The published `pco` library reads this with its standalone "simple decompress" function.
For a reader that parses the file itself, this is the outer layout. Everything inside a
chunk is as in the published Pcodec format specification. Fields that are not whole
bytes are packed from the least significant bit up.

| Field | Size | Value |
| --- | --- | --- |
| magic | 4 bytes | `70 63 6f 21` ("pco!") |
| standalone version | 1 byte | 3 |
| uniform type | 1 byte | 0: every chunk names its own type |
| count hint | 6 bits `p - 1`, then `p` bits | number of values in the whole file. Then zero bits up to a whole byte |
| format version | 2 bytes | 4, then 1 (version 4.1) |
| chunks | | one or more, see below |
| end | 1 byte | 0 |

Every chunk is:

| Field | Size | Value |
| --- | --- | --- |
| number type | 1 byte | as in the table above, never 0 |
| count | 24 bits | number of values in the chunk, less one |
| chunk metadata and page | | Pcodec chunk metadata, then exactly one page with all values of the chunk |

The numbers of all chunks are joined in file order. Writers cut arrays into chunks of at most
2^18 values, and some arrays into smaller ones. A reader needs no other limit than the 2^24 values
that a chunk can have. All chunks of a file have the same type.

The packets use Pcodec 1.1.0. The writer has its own copy of that version with
a faster search for the best bins. That copy changes nothing in the format: its output
and its reader are those of the published version 1.1.0. Any `pco` library that reads format
version 4.1 will do.

Example: `array(i16)` with the values 0, 1, 2, 3, 4 (27 bytes).

```
17 00 00 00  70 63 6f 21  03  00  42 01  04 01  08  04 00 00  00 10 00 00 00 1c 88 46  00
```

## 2.4 `smaller(T)`

One byte says how the array is stored.

| Tag | ASCII | What follows |
| --- | --- | --- |
| 30 (hex) | `0` | nothing. The array is empty |
| 70 (hex) | `p` | `array(T)`, with its rules for one-byte types |
| 7a (hex) | `z` | `zbytes` with the shuffled bytes of the values |

Any other tag is damage. With `z`, let `w` be the size of `T` in bytes and `count = plain / w`.
The bytes are sorted by their place in the value: first byte 0 (the least significant one) of all
values, then byte 1 of all values, and so on. So

```
byte b of value i = data[b * count + i]
```

One-byte types are thus stored as they are. The values are little-endian.

## 2.5 `bools`

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| count | u32 | 1 | number of truth values |
| bits | `zbytes` | 1, only if count > 0 | `(count + 7) // 8` bytes |

The values are `unpack_bits(bits, count)`.

**`unpack_bits(data, count)`** gives `count` truth values, the most significant bit of each byte first:

```
value[i] = (data[i >> 3] >> (7 - (i & 7))) & 1
```

The unused low bits of the last byte are 0. Other chapters apply `unpack_bits` to
bytes whose count they know, without the count field of `bools`.

## 2.6 `exceptions`

Corrects an array of 32-bit words that the reader has already computed.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| flag | u8 | 1 | 0: nothing follows and nothing changes. 1: the two arrays follow |
| at | `array(u64)` | k | positions, increasing |
| words | `array(u32)` | k | the new words |

The positions count the elements of the array row by row (for rows and slots:
`10 * row + slot`). For each `i`, the reader replaces the word at `at[i]` by `words[i]`. The words are
the bits of the final value. So an exception can hold any f32, including odd NaN words and negative
zero.

## 2.7 `oddnans`

Corrects an f64 array whose absent values the reader has already filled with the usual NaN,
the word `7ff8000000000000` (hex).

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| k | u32 | 1 | number of corrections. If it is 0, nothing follows |
| at | `array(u32)` | k | positions, increasing, counted row by row |
| words | `array(u64)` | k | the new 64-bit words |

The usual f32 NaN is the word `7fc00000` (hex). Chapters that say "the usual NaN" mean these two words.

## 2.8 `lzma2(data)`

A raw LZMA2 stream, as in an xz block but without any xz header, index or checksum.
It ends with the LZMA2 control byte 0. The dictionary size is 32 MiB (2^25 bytes). No other filter is
applied. The properties `lc`, `lp` and `pb` are in the LZMA2 chunk headers (the writer uses
`lc = 4`, `lp = 0`, `pb = 0`). Libraries that ask for the filter chain in advance get
exactly these values. The stream does not contain the plain length.

Example: `01 00 02 61 62 63 00` is the text "abc".

## 2.9 Integer mappings

All of these work on single values. Integers wrap in the stated width.

| Name | Input | Output | Formula |
| --- | --- | --- | --- |
| `unzigzag64(u)` | u64 | i64 | `(u >> 1) ^ (0 - (u & 1))`, bits read as i64 |
| `unzigzag16(u)` | u16 | i16 | the same in 16 bits |
| `float_order(x)` | f32 | i64 | see below |
| `from_float_order(i)` | i64 | f32 | see below |

`>>` is a logical shift here. The unsigned values 0, 1, 2, 3, 4 stand for 0, -1, 1, -2, 2.

`float_order` numbers the f32 words so that they increase with the value. Let `w` be the
word of `x` as u32.

```
float_order(x):       if w < 2^31: return w
                      else:        return -(w - 2^31)

from_float_order(i):  if i < 0:    word = (-i) | 0x80000000
                      else:        word = i
                      return the f32 with the low 32 bits of word
```

Negative zero and zero both have number 0. `from_float_order(0)` is positive zero.
Where a column can hold negative zero, its chapter has a way to restore it.

## 2.10 The range decoder

`RangeDecoder(data)` reads decisions from a byte string. It has three values: the position `at` in
`data`, and the unsigned 64-bit integers `code` and `range`.

```
RangeDecoder(data):
    at = 0
    range = 2^56
    code = 0
    repeat 7 times: code = (code << 8) | next()

next():
    b = data[at] if at < len(data) else 0
    at = at + 1
    return b

normalize():
    while range < 2^48:
        code = (code << 8) | next()
        range = range << 8
```

**Bytes past the end of the data are 0.** The writer drops all zero bytes at the end, so
this happens in normal packets, and `data` can even be empty. There is no end mark and no count in the
data. A stream ends when the reader has all the values it expects. In a sound packet,
all bytes have been read by then.

In a sound packet `code < range` holds before and after every call below, except between `seek` and `take`. `//` divides
unsigned integers.

```
bit(p):                       # p in 1 .. 65535: chance of "yes" in units of 1/65536
    bound = (range >> 16) * p
    if code < bound:
        range = bound
        answer = yes
    else:
        code = code - bound
        range = range - bound
        answer = no
    normalize()
    return answer

uniform(width):               # one of 0 .. width-1, all equally likely. 1 <= width <= 2^48
    range = range // width
    v = min(code // range, width - 1)
    code = code - range * v
    normalize()
    return v

seek(total):                  # position in 0 .. total-1. Must be followed by take
    range = range // total
    return min(code // range, total - 1)

take(lo, size):               # the slot [lo, lo + size) that holds the position from seek
    code = code - range * lo
    range = range * size
    normalize()
```

`seek` and `take` together choose one of several slots that fill `[0, total)`.
The caller finds the slot that contains the position and passes its start and size to `take`.
Only Chapter 10 uses this pair.

## 2.11 The adaptive model

`AdaptiveModel(m, limit)` decodes signed 64-bit integers from a `RangeDecoder`. Every value comes with a
*scale*, its expected size, and with `m` *contexts* (1 to 16 small integers). The model
turns a value into yes/no decisions and learns the chance of each decision.

The arithmetic of this section is f32 unless stated. Each operation rounds to f32. In particular
constants such as 0.002 are first rounded to f32:

| Constant | f32 word (hex) |
| --- | --- |
| 0.002 | 3b03126f |
| 0.02 | 3ca3d70a |
| 0.01 | 3c23d70a |
| 0.0002 | 3951b717 |
| 0.9998 | 3f7ff2e5 |
| 0.05 | 3d4ccccd |

### Tables

The tables are computed once in f64, with `log`, `exp` and `exp2` of Section 3.2, and then converted
as shown.

```
STRETCH[i] = f32(log(q / (1.0 - q)))   with q = (i + 0.5) / 4096.0         for i = 0 .. 4095
SQUASH[i]  = f32(1.0 / (1.0 + exp(-(i - 2048.0) / 170.0)))                 for i = 0 .. 4096
RATE[n]    = f32(1.0 / (n + 1.6))                                          for n = 0 .. limit
POW2[i]    = u64(trunc(exp2(i / 256.0) * 2^52))                            for i = 0 .. 255
```

Check values (hex words) and the SHA-256 of the whole table as little-endian bytes, with `limit = 1000`:

| Table | Entries | SHA-256 |
| --- | --- | --- |
| STRETCH | [0] c1102c33, [1] c0fd2e92, [128] c05b8482, [1000] bf9091ce, [2047] ba000000, [2048] 3a000000, [4095] 41102c33 | 33dc3af254eda16a974daa4d75943c7258552ecffcf772bfc1bfd0c27eeb23e3 |
| SQUASH | [0] 36c4afef, [1] 36c5d8fe, [1000] 3b097d5c, [2047] 3eff3f3f, [2048] 3f000000, [4095] 3f7fff9d, [4096] 3f7fff9e | 9698488a482a878df03544cb5fe907642b8c35190b1f809ec22bd3f0f1c3b553 |
| RATE | [0] 3f200000, [1] 3ec4ec4f, [2] 3e8e38e4, [128] 3bfcd6ea, [1000] 3a82dcd5 | abcdc226438e245b153823d868208b8907f1e2fe3793e53a72de24e8e81558ee |
| POW2 | [0] 10000000000000, [1] 100b1afa5abcbf, [128] 16a09e667f3bcd, [255] 1fe9d96b2a23d9 | 8858f5182c2d81621495b2eacf94aacc00b752e61124c7abbe50b0a7c44de138 |

`threshold(x)` is the integer part of 2^(x/256). `x` is an i32, the result a u64.

```
threshold(x):
    if x < 0: return 0
    e = x >> 8
    if e >= 60: return 2^60
    if e >= 52: return POW2[x & 255] << (e - 52)
    return POW2[x & 255] >> (52 - e)
```

### State

A decision belongs to a *node*, a number from 1 to 131. The model keeps:

| State | Type | One per | Start value |
| --- | --- | --- | --- |
| `p` | f32 | set `i`, context value of that set, node | 0.5 |
| `n` | integer | the same | 0 |
| `weight` | f32 | node, set `i` | 1.0 if m = 1, else `f32(1.0 / m) + 0.05` |
| `seen` | u32 | node | 0 |

Set `i` is the `i`-th context of a value, with `i` from 0 to `m - 1`. Every set has its own cells `(p, n)`. The
weights and `seen` do not depend on the context values. Sets have no fixed size: a cell exists for
every context value that occurs. So a reader can make the cells on first use.

### One decision

```
decide(decoder, ctx, node):
    dot = 0.0
    for i in 0 .. m-1:                                    # in this order
        c = cell[i][ctx[i]][node]
        st[i] = 0.0 if c.n == 0 else STRETCH[trunc(c.p * 4096.0)]
        dot = dot + st[i] * weight[node][i]
    x = clamp(dot, -12.0, 12.0) * 170.0 + 2048.0
    j = trunc(x)
    f = x - f32(j)
    prob = SQUASH[j] + (SQUASH[j + 1] - SQUASH[j]) * f
    answer = decoder.bit(clamp(trunc(prob * 65536.0), 24, 65512))

    y = 1.0 if answer else 0.0
    rate = 0.002 + 0.02 / (1.0 + f32(seen[node]) * 0.01)
    seen[node] = seen[node] + 1                           # stays at 2^32 - 1
    g = (y - prob) * rate
    for i in 0 .. m-1:
        weight[node][i] = weight[node][i] + g * st[i]
        c = cell[i][ctx[i]][node]
        c.p = c.p + (y - c.p) * RATE[c.n]
        c.p = clamp(c.p, 0.0002, 0.9998)
        c.n = min(c.n + 1, limit)
    return answer
```

`y - prob` uses the interpolated probability, not the clamped integer. The stretched values `st[i]`
of the weight update are those from before the update of the cells. `clamp(v, a, b)` is `v`
limited to the range from `a` to `b`.

### One value

The size of the value is found by a binary search over 127 thresholds. They are an eighth of an
octave apart and run from about 1/15 of the scale to about 3756 times the scale. `scale` is an i32 in steps
of 1/256 octave: a scale of `s` expects a size near 2^(s/256).

```
value(decoder, scale, ctx):
    lo = 0; hi = 2^60                                     # u64: lo <= size < hi
    node = 1
    for level in 0 .. 6:
        half = 64 >> level
        mid = (node << (7 - level)) - 128 + half          # 1 .. 127
        t = threshold(scale + (mid - 32) * 32)
        if t <= lo:   up = 1                              # nothing to decide
        elif t >= hi: up = 0                              # nothing to decide
        else:         up = decide(decoder, ctx, node)     # yes = 1: size >= t
        if up: lo = max(lo, t)
        else:  hi = min(hi, t)
        node = 2 * node + up
    # now 128 <= node <= 255

    if hi == 2^60 and lo > 0:                             # far above the scale
        e = decoder.uniform(64)
        lo = lo << min(e, 60)
        hi = lo << 1

    width = hi - lo
    if width > 2^32:
        low  = decoder.uniform(2^24)
        high = decoder.uniform((width + 2^24 - 1) >> 24)
        r = (high << 24) | low
    elif width > 1:
        r = decoder.uniform(width)
    else:
        r = 0

    size = lo + r
    if size == 0: return 0                                # no sign
    negative = decide(decoder, ctx, 128 + ((node - 128) >> 5))
    return -size if negative else size
```

- The nodes 1 to 127 are the inner nodes of the search tree. The nodes 128 to 131 hold the sign, one for each
  quarter of the 128 final intervals.
- A step with `t <= lo` or `t >= hi` reads nothing and updates nothing. This happens for small
  scales, where several thresholds are equal after rounding down.
- The sizes that a writer can store are below 2^60.

## 2.12 `adaptive(scale, contexts...)`

One `blob`. Its data go to a new `RangeDecoder`, and a new `AdaptiveModel` with `limit = 1000` decodes
one i64 per value:

```
adaptive(scale, c_0, ..., c_(m-1)):
    decoder = RangeDecoder(data of the blob)
    model = AdaptiveModel(m, 1000)
    for k in 0 .. count-1:
        out[k] = model.value(decoder, scale[k], (c_0[k], ..., c_(m-1)[k]))
```

- The number of values, `count`, is the length of the context arrays. It is not stored.
- An empty blob does not mean that there are no values. It is a stream of zero bytes.
- If there are no values, the blob is still there (with size 0).
- `scale` is one number for all values or an array with one entry per value. It is an i32.
- The order of the contexts matters, because the sum in `decide` runs over them in that order.
- The contexts are integers from 0 to 65535. A chapter that forms a context from a larger or a negative number
  keeps its low 16 bits.

Chapters 9 and 10 use `RangeDecoder` and `AdaptiveModel` directly. There a model can live
longer than one blob.

### Example

Ten values with two contexts each:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scale | 0 | 0 | 256 | 512 | 512 | 768 | 768 | -300 | 300 | 300 |
| c_0 | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| c_1 | 1 | 0 | 0 | 1 | 1 | 0 | 1 | 0 | 1 | 0 |
| value | 0 | 1 | -1 | 3 | -7 | 250 | -100000 | 0 | 2 | 5 |

The data of the blob are the 17 bytes `ef3ccbf9fba2081e3195bd0d938b0f3e1e`. With one context set
that is always 0, the same scales and values give `d54ad8e7592e9c5aeefb4a7cb9a5d435e3`.

## Checks a reader should make

- Every length lies inside the packet, and a section ends exactly where its last field ends.
- A Zstandard frame gives exactly `plain` bytes, and `plain` is a multiple of the value size in `smaller`.
- Every array has the number of values that its chapter expects.
- Positions of `exceptions` and `oddnans` lie inside the array, and both arrays have the same length.
- Tags and flags have one of the listed values.
- After an `adaptive` stream, no unread byte is left in the blob.
