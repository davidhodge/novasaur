# 4. Parquet pages

The files are written by parquet-mr. Each page is one Zstandard frame. The layout stream (1.4)
holds the file with every frame replaced by its content, and with the values of 19 columns taken
out. This chapter puts the values back, compresses each page again, and joins the pieces.

A reader does not need a Parquet library. It needs to parse page headers only for the
columns of 4.4 and 4.10.

## 4.1 Measurement columns

These 19 columns are taken out of the layout. `k` is the position in this list. Every
row group has them in this order, which is the order of the file.

| k | Column | Type | Width | Values in a row group | | k | Column | Type | Width | Values in a row group |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | c2 | `i64` | 8 | rows | | 10 | c18 | `f64` | 8 | 10 * rows |
| 1 | c6 | `i64` | 8 | 10 * rows | | 11 | c19 | `f32` | 4 | 10 * rows |
| 2 | c7 | `f32` | 4 | valid rows | | 12 | c28 | `f32` | 4 | 10 * rows |
| 3 | c8 | `f64` | 8 | 10 * rows | | 13 | c29 | `f32` | 4 | 10 * rows |
| 4 | c9 | `f32` | 4 | valid rows | | 14 | c32 | `i32` | 4 | 10 * rows |
| 5 | c10 | `f32` | 4 | valid rows | | 15 | c33 | `f32` | 4 | 10 * rows |
| 6 | c11 | `f32` | 4 | valid rows | | 16 | c34 | `f32` | 4 | rows |
| 7 | c12 | `f32` | 4 | 10 * rows | | 17 | c35 | `f32` | 4 | 10 * rows |
| 8 | c13 | `f32` | 4 | 10 * rows | | 18 | c36 | `f32` | 4 | 10 * rows |
| 9 | c16 | `f64` | 8 | 10 * rows | | | | | | |

For a row group, `raw` of a column is the memory of these values in row order, and in slot order
inside a row, as little-endian words. *Valid rows* are the rows with a true `valid`
(1.9). Null values have no entry in `raw`. Values are compared and copied as bit patterns: every NaN
payload and the sign of zero matter.

## 4.2 Control of a row group

C is the number of catalogue places: 6 for codec letters `S` and `M`, 5 for `C`.

| Field | Type | Count | Meaning |
| --- | --- | --- | --- |
| places | 4 `u16` each | C | Where the pages of a catalogue column are (4.4) |
| for k = 0 .. 18: passed[k] | B | 1 | Passed part in front of measurement column k (4.3) |
| for k = 0 .. 18: recipe[k] | B | 1 | Recipe of measurement column k (4.5) |
| tail | passed part | 1 | What follows column k = 18, without a length: all remaining bytes of the control |

`passed[k]` and `recipe[k]` alternate: passed[0], recipe[0], passed[1], recipe[1], and so on to recipe[18].

The file is the concatenation of these pieces, for each row group in order:

```
for j in 0 .. G-1:
    for k in 0 .. 18:
        write rebuild_passed(passed[j][k])
        write rebuild_column(recipe[j][k], raw values of column k in group j)
    write rebuild_passed(tail[j])
```

No byte lies outside these pieces. `passed[0]` of the first row group starts with the magic `PAR1`
at offset 0. The tail of a row group runs up to the first column chunk of the next row group. The tail of the
last row group runs to the end of the file. It contains whatever follows the last pages, such as
page indexes, and the footer with its length and the final `PAR1`. Statistics, offsets, sizes and
key-value metadata are all in these bytes and are copied.

## 4.3 Passed parts

A passed part describes a range of bytes of the file as plain bytes and pages in turn.

| Field | Type | Meaning |
| --- | --- | --- |
| repeat: prefix | B | Bytes copied to the file as they are. May be empty |
| op | `u8` | `Z`, `P` or `E` (ASCII) |
| after `Z`: page | B | Plain content of one Zstandard frame. May be empty |
| after `P`: index | `u32` | Entry of the number table (1.5) |
| after `P`: type | `u8` | Type of that entry: 0 is `i64`, 1 is `f64`, 2 is `f32` |
| after `E` | | End of the part. Nothing follows |

```
def rebuild_passed(part):
    out = empty
    loop:
        out += read blob                       # prefix
        op = read u8
        if op == 'E': return out
        if op == 'Z': page = read blob
        if op == 'P': page = number_page(read u32); read u8
        out += zstd_frame(page)                # 4.9
```

The index counts from 0 through the number table of the whole file. The last prefix, in front of `E`, holds the bytes
after the last frame. A part without frames is one blob and `E`.

An entry `P` stands for a dictionary page of c1, c3, c4, c5, c14, c15 or c30. All other pages
are stored with `Z`, including the dictionary pages of c0 and of integer flags.

The prefix of a page holds its page header, and for a page of version 2 also its levels (4.7).
A passed part covers all columns between two measurement columns, so it can hold several column
chunks. There is no mark between them.

## 4.4 Catalogue columns

The catalogue columns are predictors of other streams. A reader takes them from the passed parts.

| Place | Column | Type | In codec letters |
| --- | --- | --- | --- |
| 0 | c1 | `i64` | `S`, `M`, `C` |
| 1 | c3 | `f64` | `S`, `M`, `C` |
| 2 | c4 | `f64` | `S`, `M`, `C` |
| 3 | c30 | `f32` | `S`, `M`, `C` |
| 4 | c31 | `i32` | `S`, `M`, `C` |
| 5 | c14 | `f32` | `S`, `M` |

Each place has four `u16`:

| Field | Meaning |
| --- | --- |
| part | The pages are in `passed[part]`, 0 to 18 |
| low | Number of the first page of the column in that part |
| high | Number of its last page plus 1 |
| has_dictionary | 1 if page `low` is a dictionary page, else 0 |

The pages of a part are numbered from 0 in their order, `Z` and `P` alike. A page is the pair of its
prefix and its plain content.

The columns are optional, not repeated, and without nulls. Each has `rows` values in a row group:

```
def catalogue_column(pages[low:high], T, has_dictionary, rows):
    if has_dictionary:
        dictionary = content of the first page as an array of T
        drop the first page                         # its header is not needed
    values = empty
    for prefix, content in the other pages:
        h = page header at offset 0 of prefix        # 4.7
        if h.type == 0:                              # data page, version 1
            L = u32 at offset 0 of content           # length of the definition levels
            data = content[4 + L :]
        if h.type == 3:                              # data page, version 2
            data = content                           # the levels are in the prefix
        count = num_values of h
        if has_dictionary and encoding of h != 0:
            values += dictionary[x] for x in hybrid(data, count)     # 4.6
        else:
            values += data as an array of T          # must be count values
    return values                                    # must be `rows` values
```

Encoding 0 is PLAIN. The dictionary encodings are 2 (PLAIN_DICTIONARY) and 8
(RLE_DICTIONARY), with the same content. A chunk can start with data pages of
dictionary indices and go on with plain pages. Decide by the encoding of the page and not by its size.

The columns of the file are those of all row groups joined in order.

## 4.5 Recipe of a measurement column

A recipe describes one column chunk. It has the grammar of a passed part with other page
operations. The values come from `raw` (4.1) of the same row group.

| Field | Type | Meaning |
| --- | --- | --- |
| repeat: prefix | B | Bytes copied to the file as they are: page header, and levels of a version 2 page |
| op | `u8` | `D`, `P`, `I` or `E` (ASCII) |
| after `D`: size | `u32` | Bytes of the dictionary page |
| after `P`: levels | B | Levels at the start of the page. Empty for version 2 |
| after `P`: size | `u32` | Bytes of values that follow the levels |
| after `I`: levels | B | Levels at the start of the page. Empty for version 2 |
| after `I`: tape | B | Bit width and runs of the indices (4.6) |
| after `I`: used | `u32` | Number of indices taken from the column |
| after `E` | | End of the recipe. Nothing follows |

`E` = 0x45, `D` = 0x44, `P` = 0x50, `I` = 0x49. In a recipe, `P` means plain values. In a passed
part, `P` means a page of the number table.

```
def rebuild_column(recipe, raw):
    W = width of the column                        # 4 or 8
    dictionary, ix = first_appearance(raw, W)      # only needed if D or I occurs
    out = empty
    cursor = 0                                     # values used so far
    loop:
        out += read blob                           # prefix
        op = read u8
        if op == 'E': return out
        if op == 'D':
            size = read u32
            page = dictionary[0 : size]
        if op == 'P':
            levels = read blob; size = read u32
            page = levels + raw[cursor * W : cursor * W + size]
            cursor += size // W
        if op == 'I':
            levels = read blob; tape = read blob; used = read u32
            page = levels + index_page(tape, ix[cursor : cursor + used])
            cursor += used
        out += zstd_frame(page)                    # 4.9
```

A `D` is the first page of its chunk if it occurs. `D` does not move the cursor. Plain and index
pages can follow each other in one chunk, and share the cursor.

**Dictionary.** `first_appearance` lists the distinct values of the whole column chunk in the order of
their first appearance:

```
def first_appearance(raw, W):
    words = raw as unsigned integers of W bytes
    dictionary = empty; number = empty map
    for i in 0 .. len(words)-1:
        if words[i] not in number:
            number[words[i]] = len(number)
            dictionary += words[i] as W little-endian bytes
        ix[i] = number[words[i]]
    return dictionary, ix
```

Two values are equal if their words are equal. So 0.0 and -0.0 are two entries, and NaN words with
different payloads are different entries. For list columns the order
is row by row, slot 0 to 9. The dictionary page can be shorter than the complete dictionary. That happens when the writer
gave up on the dictionary and wrote the rest of the chunk as plain pages. The page is then the
first `size` bytes. An index page never refers to an entry beyond the page.

## 4.6 Index pages

Dictionary indices use Parquet's hybrid of run-length and bit-packed runs. The data of a page is one byte with
the bit width w, then runs until the end of the page. There is no length in front of the runs.

A run starts with an unsigned LEB128 varint x: 7 bits per byte, the lowest first, and bit 7 set
on all bytes but the last.

| x | Run | Bytes after x | Values |
| --- | --- | --- | --- |
| odd | bit-packed | (x >> 1) * w | (x >> 1) * 8 values of w bits |
| even | repeated value | (w + 7) // 8 | x >> 1 times the same value, little-endian |

In a bit-packed run, each group of 8 values takes w bytes. Read as a little-endian integer of 8 * w bits, value number i of the
group has bits i * w to i * w + w - 1.

**Reading**, for the columns of 4.4 and 4.10:

```
def hybrid(data, count):
    w = data[0]
    if w == 0: return count zeros
    out = values of the runs in order, until count values are known
    return the first count values
```

The last bit-packed run can hold up to 7 values more than the page needs. They are ignored.

**Writing.** The `tape` of an operation `I` is a copy of the page data without the bytes
of the bit-packed values. It keeps the width byte, every varint as it was written, and the value of every
repeated run.

| Field | Type | Meaning |
| --- | --- | --- |
| w | `u8` | Bit width, 0 to 25 |
| repeat to the end of the tape: x | varint | As in the table above |
| after an even x: value | (w + 7) // 8 bytes | The repeated index |

```
def index_page(tape, ix):                   # ix: the `used` indices of this page
    out = [w]                               # first byte of the tape
    t = 0
    while the tape has bytes left:
        x = read varint; out += the bytes of x as they are
        if x is odd:
            repeat (x >> 1) times:
                g = ix[t], ..., ix[t + 7], with 0 for every position >= len(ix)
                out += the w bytes of the bit-packed group g
                t += 8
        else:
            out += the (w + 7) // 8 value bytes, copied from the tape
            t += x >> 1                     # these indices are passed over
    return out
```

At the end, `len(ix) <= t < len(ix) + 8`.

Some writers use w = 0 for a dictionary with one entry. Every index is then 0, and neither kind of run has
bytes after x. Version 0.1.0 of Novasaur could not restore such a file, and later versions can.

A reader does not have to know how parquet-mr divides indices into runs, because the tape records
the division. For orientation: 8 or more equal values in a row become a repeated run, other values go to
bit-packed runs of at most 63 groups, and the last group is filled with zeros. The varint of a bit-packed run is
one byte. The width w is the number of bits of the largest index that the dictionary had when the page was written.

## 4.7 Page headers and levels

A page header is a Thrift structure in the compact protocol. It stands at the start of a
prefix. In the first part of a file, the prefix of the first page has the four bytes `PAR1` in front of it.
A reader copies headers. It parses them only for 4.4 and 4.10. It needs these fields.

| Structure | Field | Type | Name |
| --- | --- | --- | --- |
| PageHeader | 1 | `i32` | type: 0 data page (version 1), 2 dictionary page, 3 data page version 2 |
| | 2 | `i32` | uncompressed_page_size |
| | 3 | `i32` | compressed_page_size |
| | 4 | `i32` | crc, optional |
| | 5 | struct | data_page_header: 1 num_values `i32`, 2 encoding `i32`, 3 and 4 encodings of the levels, 5 statistics |
| | 7 | struct | dictionary_page_header: 1 num_values `i32`, 2 encoding `i32`, 3 is_sorted `bool` |
| | 8 | struct | data_page_header_v2: 1 num_values `i32`, 2 num_nulls `i32`, 3 num_rows `i32`, 4 encoding `i32`, 5 definition_levels_byte_length `i32`, 6 repetition_levels_byte_length `i32`, 7 is_compressed `bool`, 8 statistics |

Unknown fields are skipped by the rules of the protocol. The length of the header is where the
structure ends.

**Version 1.** The frame holds levels and values together. The plain content of a page is:

1. For a list column, the repetition levels: `u32` length, then that many bytes.
2. For an optional or list column, the definition levels: `u32` length, then that many bytes.
3. The values: plain words, or an index page (4.6).

In a recipe, items 1 and 2 are the field `levels`, with their length words. c2, c7, c9, c10, c11 and c34 have item 2 only. The other
measurement columns have both.

**Version 2.** The levels stand uncompressed between header and frame, repetition levels first,
without length words. They are part of the prefix. The frame holds the values only, and `levels` is
empty. The compressed size in the header counts the levels and the frame.

A reader never writes levels from the values. It copies them. Level data uses the hybrid of 4.6
without the width byte: the width is 1 for repetition levels, and 1 or 2 for definition
levels, by the largest level of the column. For c7, c9, c10 and c11, a definition level of 0 marks a null.

**CRC.** parquet-mr writes a CRC in field 4 of the header. It is part of the copied prefix, so a reader does not
compute it. It covers the bytes of the page as stored after the header: the frame, and in version 2
the levels and the frame. The method is CRC-32 of gzip (polynomial 0x04C11DB7, reflected), stored as a
signed `i32`. It is a useful test of a new reader: it finds the page that was not regenerated
correctly.

## 4.8 From values to pages

The path of a value from an array to the file, in short:

1. Take the rows of row group j from the column: `cuts[j]` to `cuts[j+1]`, or the slice of valid rows
   for c7, c9, c10 and c11 (1.9).
2. Lay them out as little-endian words, row by row and slot by slot. This is `raw`.
3. Walk through the recipe. Plain pages take the next words. Index pages take the next indices.
4. Put the levels in front, compress the page, and write prefix and frame.

After the last page, the cursor equals the number of values of the column in the row group.

## 4.9 Zstandard frames

Each page is compressed by itself into one frame. A frame must be equal, byte for byte, to the frame that the
reference library **libzstd 1.5.7** gives for these calls:

```
ctx = ZSTD_createCStream()                                 # a new context for every page
ZSTD_initCStream(ctx, 5)                                   # compression level 5
if writer letter is 'n':
    ZSTD_CCtx_setParameter(ctx, 1017, 1)                   # ZSTD_c_blockSplitterLevel = 1
ZSTD_compressStream2(ctx, out, page, ZSTD_e_continue)      # all bytes of the page
ZSTD_compressStream2(ctx, out, empty, ZSTD_e_flush)
ZSTD_compressStream2(ctx, out, empty, ZSTD_e_end)
```

The output buffer has room for `ZSTD_compressBound(size) + 1024` bytes, so each call finishes its
work. Whether the page goes in with one call or with several calls of `ZSTD_e_continue` makes no
difference.

Other versions of the library can give other frames. The Zstandard format does not fix what a
compressor writes, so a reader needs this version or an exact copy of its behavior.

**Writer letter.** The original writer used either a release of libzstd with the block
pre-splitter or an older one without it.

| Letter | Files | Parameter 1017 |
| --- | --- | --- |
| `v` | written with the pre-splitter (parquet-mr 1.17.0 and others) | default, 0 = automatic. Strategy greedy then uses splitter level 2 of the internal scale from 0 to 4 |
| `n` | written by parquet-mr 1.14.0 | 1 = no splitting: every block but the last has 128 KiB |

The letter applies to every frame of the packet, in passed parts, tails and recipes. The two settings differ only for
pages of 256 KiB or more. The first block of a frame is never split, and a block with less than 128 KiB is never split.

**Parameters.** No other parameter is set. These values follow from level 5 and an unknown content
size. They are listed for a reader that implements the compressor itself.

| Parameter | Value |
| --- | --- |
| windowLog, chainLog, hashLog, searchLog | 21, 18, 19, 3 |
| minMatch, targetLength, strategy | 5, 2, greedy (3) |
| Match finder | Row based, 16 entries per row |
| Long distance matching, splitting after the sequences | Off |
| Compression of literals | Automatic |
| Workers | 0, one thread |
| Input buffer | Internal, the default. Blocks start at multiples of 128 KiB unless the pre-splitter divides them |
| Dictionary | None |
| Checksum flag | 0 |
| Content size | Not pledged. It is not known when the frame starts, and not in the frame |

**What the frame looks like.**

| Bytes | Value |
| --- | --- |
| 0 to 3 | 28 B5 2F FD |
| 4 | 00: no content size, no single segment, no checksum, no dictionary number |
| 5 | 58: window of 2 MiB |
| then | Blocks of at most 128 KiB of content, none of them marked as last |
| last 3 | 01 00 00: an empty raw block, marked as last |

The empty block comes from the flush before the end. One-shot functions such as `ZSTD_compress` or
`ZSTD_compress2` do not write it. They also write the content size and choose other parameters for small
pages. Their frames do not match. A page of 0 bytes gives the 9 bytes 28 B5 2F FD 00 58 01 00 00.

**A new context for every page.** A used context can give another result, even after a reset: the
library derives a salt for the hash of its match finder from state that a reset keeps. Differences are rare, so a test with a few
pages does not show them. Memory can be reused through a custom allocator. The content of the memory does not matter.

## 4.10 Quality flags

Max uses three of the passed columns as predictors: `acq` (c23), `proc` (c24) and `ccd` (c25). All are
`i32`. A reader extracts them only if the mode byte of `error_mask` is 1 (Chapter 9). With mode 0 the
pages may have any other form, and a reader must not try, or must ignore a failure.

The flags are in `passed[12]` of each row group, the part in front of the recipe of c28. In the control, this is the blob that
follows the places and 24 other blobs. The part covers c20 to c27. With mode 1, c23, c24 and
c25 are the only columns in it with a dictionary, so the part has exactly three dictionary pages.

```
def quality_flags(passed[12] of a row group, rows):
    size = (rows, rows, 10 * rows)
    c = -1                                     # 0, 1, 2 for acq, proc, ccd
    for prefix, content in the pages of the part:
        h = page header at offset 0 of prefix
        if h.type == 2:
            c += 1
            dictionary = content as an array of i32
            values[c] = empty
        else if c >= 0 and len(values[c]) < size[c]:
            at = 0
            if h.type == 0:                    # version 1: skip the levels
                repeat (1 if c < 2 else 2) times:
                    at += 4 + (u32 at offset `at` of content)
            values[c] += dictionary[x] for x in hybrid(content[at:], num_values of h)
    return values[0], values[1], values[2] as rows of 10
```

Pages in front of the first dictionary, and pages after a column is complete, belong to other
columns and are passed over. The encoding in the page header is not looked at: every page that is used holds
indices. In version 2 the frame holds only the values, so nothing is skipped. The lengths of the three results are exactly `rows`, `rows` and
`10 * rows`. `acq`, `proc` and `ccd` of the file are those of all row groups joined in order.

## 4.11 Checks a reader should make

- Every blob lies inside the control, and the control is used up exactly: the tail ends with its `E`.
- Unknown operations are errors.
- `index` is below the number of entries in the number table.
- `size` of a `D` is not larger than the dictionary of the column.
- Plain pages do not read past `raw`, and index pages do not read past the values.
- The width byte of a tape is 0 to 25.
- After an index page, `len(ix) <= t < len(ix) + 8`.
- A catalogue column gives exactly `rows` values in each row group.
- libzstd reports version 1.5.7 (`ZSTD_versionNumber()` is 10507).
- SHA-256 of the file equals the source digest. A wrong value anywhere in a column, or a different
  frame, shows up here. The CRC of the page headers (4.7) then tells which page is wrong.
