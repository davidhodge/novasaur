# Overview

Novasaur compresses one Parquet file into one **packet**, without loss. This is the short version of the packet format. It says what a
packet holds, in which order a reader restores the file, and what each step is based on.

You can't write a reader from this page alone. It leaves out the constants, the order of the arithmetic and the
rare cases. The [twelve chapters](README.md) have those, and every section here says which chapter to open.

## The data

A Gaia epoch astrometry file is a Parquet table. One row is one **transit**: one star crossing the
focal plane once. Up to ten detectors see it, one after the other, in less than a minute. The first is
the Sky Mapper. The other nine are the astrometric detectors, AF1 to AF9. Gaia has seven rows of such detectors and looks in
two directions at once, so each transit also has a detector row and a field of view.

Gaia turns slowly, and the star images move across the detectors as it does. Positions are given **along** this scan and **across** it.
The scan angle is the direction of the scan on the sky, `zeta` is the star's angle across the scan, and `mu` is its pixel across the scan. For
bright stars a **gate** shortens the exposure, which shifts the recorded time.

The table has 37 columns. Some hold one value per transit, such as the star's brightness. Others hold a list
of ten, one for each detector, such as the time of the crossing. The chapters number the columns from `c0` to `c36`. This page uses
ESA's names.

The format treats the columns in two ways:

- **19 columns are modeled.** Their values are taken out of the file. All but `gates` are stored as differences from a prediction.
  These columns make up almost all of the file.
- **18 columns are not.** They stay in the pages of the file, which are stored without a model. Six of them help to predict the
  others: `source_id`, `ra0`, `dec0`, `nu_eff_used_in_astrometry` (the star's color), `g_mag` and `g_class` (its brightness).
  These are the *catalogue columns*. Max can also use three columns of quality flags.

A user can choose between two levels. **Standard** is fast. **Max** is slower and makes full-size files smaller.

## The idea, on one transit

A packet never stores an approximate value. It stores what a reader needs to calculate a prediction, and
then the exact difference. Here is how a Standard packet stores the time at which one star crossed AF5, the middle detector.
It is row 37, counted from 0, of a small public ESA file. Times count nanoseconds from the start of 2010:

| Part | Nanoseconds | Where it comes from |
| --- | ---: | --- |
| Start of the time slot | 241,108,606,320,115,712 | Time slot 438,574. Each lasts 2^39 ns, about nine minutes |
| Position of the star | 412,228,553,042 | A quadratic in the star's coordinates. Its six coefficients for this time slot are in the packet |
| Detector | 41 | One number for each detector row and field of view |
| **Difference** | **6,351** | Stored for this transit |
| Time at AF5 | 241,109,018,548,675,146 | The sum, equal to ESA's value |

The other nine times follow from the one at AF5. For AF4, the detector before it:

| Part | Nanoseconds | Where it comes from |
| --- | ---: | --- |
| Time at AF5 | 241,109,018,548,675,146 | Just restored |
| Usual delay | −4,860,111,668 | One number for this detector, row and field of view |
| Fit | 231,787 | A flat fit in place and time. Its three coefficients for this time slot, detector, row and field of view are in the packet |
| **Difference** | **−1,143** | Stored for this transit |
| Time at AF4 | 241,109,013,688,794,122 | The sum, equal to ESA's value |

The reader now knows that this star reached AF4 earlier than predicted. AF6 comes next, and the reader moves its prediction there by
−470 ns. Each restored detector helps to predict the ones that follow.

So two 64-bit times became two small numbers. The coefficients cost space too, but many transits share them.
The whole format works like this. What changes from column to column is where the prediction comes from.

Two rules follow from it:

- **A bad prediction costs bytes, never correctness.** The writer stores whatever difference is left.
- **The reader must calculate the same prediction as the writer, to the last bit.** If its prediction is off by one, so is
  the result. That is why the chapters are long.

## A packet from the outside

*[Chapter 1](01-container.md)*

```
header | digest of the original | layout | numbers | stream | stream | ... | seal
  12               32                                                         32
```

The numbers are lengths in bytes. The **header** is 12 characters, such as `NVSR-GAIA1vS`. The last letter names the method:

| Letter | Method | Used for |
| --- | --- | --- |
| `S` | Standard | Ordinary Gaia files |
| `M` | Max | Ordinary Gaia files |
| `R` | Missing readings | Gaia files with gaps in the times and gates |
| `C` | Missing colors | Gaia files in which a star has no color |

The letter before it says how ESA's software compressed the pages (see [below](#the-parquet-file-around-the-numbers)). A few older
headers mean the same as these.

The **digest** is the SHA-256 of ESA's file. A reader checks its result against it at the end. The **seal** is the SHA-256 of everything
before it in the packet. A reader checks that first, so damage shows up before any decoding.

Between them are the **streams** in a fixed order, 20 in a Standard packet and 25 in a Max packet. Most restore one or a few columns.
There is no table of contents. In a Standard packet, a reader can find where every stream starts without decoding any of them.
In a Max packet, the first eleven have to be read in order.

## How the numbers are stored

*[Chapter 2](02-primitives.md)*

| Method | Used for |
| --- | --- |
| Zstandard | Bit masks, small codes, and the layout in Standard |
| Pcodec, a published compressor for arrays of numbers | Most arrays, including nearly all differences in Standard |
| Adaptive coder | Most differences in Max |
| LZMA2 | The layout in Max |
| List of exceptions | Values that the prediction can't reach. It gives their place and their exact bits |

The adaptive coder was made for this format. Each number comes with an expected size, which
the reader works out for itself. The coder turns the number into a series of yes/no decisions, and learns as it goes how likely each answer is.
Chapter 10 adds a second coder of this kind for the positions.

Differences are always whole numbers. For a time that is simple. For most floating-point values, the difference counts
the steps between the predicted and the true value, where one step leads to the next number that the type can hold.
Some columns have a coarser grid of their own. `mu`, for example, only holds whole pixels. Adding the difference back gives every bit.

## The Parquet file around the numbers

*[Chapter 4](04-parquet.md)*

This section holds for `S`, `M` and `C`. Packets with missing readings (`R`) store the rest of the file in a simpler way.

Restoring the values isn't enough. The restored file has to equal ESA's byte for byte, and
a Parquet file holds much more than values: page headers, dictionaries, statistics, a footer. Every
page is compressed with Zstandard.

The first stream, the **layout**, holds the whole file with three changes:

- Every compressed page is replaced by its uncompressed content.
- The values of the 19 modeled columns are taken out. What remains of each is a **recipe**: for
  every page, its header, whether its values are plain or point into a dictionary, and how many there are.
- The dictionaries of seven other columns, such as `source_id` and `ra0`, are moved to the second stream.

To rebuild the file, a reader goes through the layout from front to back. It copies the headers and the
footer, fills in the values where a recipe asks for them, and compresses each page again.

The new page has to match the old one exactly. The Zstandard standard doesn't fix what a compressor writes, so this only works with
the same library and settings: **libzstd 1.5.7**, level 5, in streaming mode. ESA's files were written with two versions of that
library, which split large pages in different ways. That is the letter `v` or `n` in the header.

The second stream, the **numbers**, holds these dictionaries as arrays, because they compress better as numbers.

After these two streams, the reader knows the catalogue columns: which star each transit belongs to, where it is, its
brightness and its color. Everything else builds on them.

## Standard

*[Chapter 5](05-shared-columns.md) and [Chapter 6](06-standard.md)*

Standard predicts from **neighbors**: nearby transits, other detectors of the same transit, and columns that are already
restored. This is one order that works:

| | Restores | Predicted from | Section |
| ---: | --- | --- | --- |
| 1 | Which detectors have a scan angle, field of view, detector row, `gates` | Nothing. They are stored | 5.4 to 5.6 |
| 2 | `ipd_error_al` | The star's brightness and color, and the other detectors of the transit | 6.2 |
| 3 | `obs_time_tcb` | The star's position, as in the example. The errors of step 2 say how far to trust each image | 6.3 |
| 4 | `scan_pos_angle` | Angles close in time | 5.13 |
| 5 | `zeta` | The direction of the spin axis, taken from transits close in time | 5.14 |
| 6 | `ac_rate` | Transits close in time | 5.7 |
| 7 | `mu` and the low digits of `transit_id` | `zeta` and `ac_rate`, then other transits | 5.8 |
| 8 | The rest of `transit_id` | The time at the Sky Mapper, because it counts the on-board clock | 5.9 |
| 9 | `obs_time_bary_corr`, both parallax factors | Gaia's own position, taken from transits close in time | 5.15 |
| 10 | `sub_pixel_coord` | The time, through a fitted pixel clock | 5.10 |
| 11 | `source_dist_to_last_ci` | The pixel clock. Charge is injected every 2,000 pixels | 5.11 |
| 12 | `centroid_pos_al`, `calculated_pos_ac` | The star's motion and the detector next to it | 6.4 |
| 13 | `ipd_error_ac` | `ipd_error_al`, and where the image fell on the detector | 6.5 |
| 14 | `centroid_pos_error_al` | `ipd_error_al`, with an extra error for each group of similar images close in time | 5.12 |
| 15 | Both color factors | The star's place across the detector, through a quadratic for each group of similar images close in time | 6.6 |

Two of these need more explanation.

**Angles are filled in from coarse to fine.** Neighbors can only help if they are already known. So
the reader sorts all scan angles by time and first restores every 512th. Then it restores the ones halfway between, and halves
the distance until none are missing. For each new angle it takes twelve known ones around it, works out how the spin axis was moving, and
calculates the angle from that. `zeta`, `ac_rate` and Gaia's position also go from coarse to fine, starting with every 128th transit.

**Positions are whole numbers of steps.** The two published coordinates of a star come from a point on a flat map of the sky
around the star's reference position. That point was turned by the scan angle to give one coordinate along the scan and one across it.
Before the turn, both numbers were multiples of a power of two, as a result of how computers round. So
the packet stores the point as two whole numbers. The reader predicts them from the star's motion and the neighboring
detectors, adds the differences, and repeats the turn. Here is one of the two numbers of row 37 at AF5:

| Predicted steps | Difference in the packet | Restored steps |
| ---: | ---: | ---: |
| −150,779,180 | 12 | −150,779,168 |

Small extra codes say how ESA's calculation rounded, and a last correction catches any bit that is still wrong.

## Max

*[Chapters 7](07-max-attitude.md) to [10](10-max-positions.md), most of Chapter 5 and parts of Chapter 6*

Max replaces neighbors with a **model of the spacecraft**. ESA calculated many of the columns from how Gaia was
turning and where it was. Max stores that motion once and repeats the calculation.

It works on **passages**: stretches of time in which the file has no gap of more than 30 seconds between scan angles. These are
the stored models:

| Model | What is stored | Section |
| --- | --- | --- |
| Spin axis, and the turn about it | A smooth curve for each passage, with a control point every 30 seconds | 7.3 to 7.5 |
| Spacecraft | One velocity and one position for each passage | 7.6 |
| Spin phase, a small correction to that turn | A smooth curve with a knot every 1.2 seconds, and calibration tables for the detectors | 8.3 to 8.5 |
| Motion of each star | Proper motion and parallax. The positions have finer values of their own | 7.6, 8.10, 10.3 |
| Image errors | How the error depends on brightness, color, gate and detector | 9.6 |

Which detectors have a scan angle, and `gates`, are stored as in Standard (5.4, 5.6). Then the other columns follow:

1. **The list of transits (8.7).** The first three models and the star positions give every possible crossing of the detectors. The packet
   says how often each one occurs in the file, and in what order. Rows that don't fit are listed one by one.
2. **Repeated transits (8.8).** Two close stars can share one transit. The second row is stored as a link to the first.
3. **The times (8.9 to 8.12).** The models give the moment when the star reaches each detector. What is left is the noise of each image and a
   shift that all images of the transit share. The reader starts at AF5 and works outward, as in Standard.
4. **The scan angles (7.8).** They follow from the spin axis and the star's position. In the file [measured
   below](#where-the-bytes-go), each 64-bit angle takes 3.0 bits
   including the model of the spin axis, against 5.4 bits in Standard.
5. **Parallax factors and `obs_time_bary_corr` (7.9).** They follow from Gaia's position.
6. **`zeta` (7.11).** It follows from the spin axis, after light deflection by the Sun, the effect of Gaia's velocity and the star's motion.
7. **`ac_rate`, `mu`, `transit_id`, `sub_pixel_coord`, `source_dist_to_last_ci` (5.7 to 5.11).** As in Standard.
8. **The image errors (9.7 to 9.10).** The stored image-error model gives a first estimate. Terms for where the image fell on the pixels improve it,
   and a small neural network predicts what is left.
9. **The positions (Chapter 10).** ESA appears to have calculated both coordinates from one direction in space, held as three numbers. The writer looks for three
   numbers that give both coordinates exactly, and stores how they differ from a prediction. One of the three carries most of the
   measurement. Except for bright stars and in the Sky Mapper, the other two hold little more than rounding. A few values have no such numbers and become exceptions.
10. **The color factors (9.11 to 9.15).** Within one passage, detector and gate, they are a quadratic in the star's place across the scan.
11. **`centroid_pos_error_al` (5.12).** As in Standard, but from a value of `ipd_error_al` with more digits.

### Three things that look circular

- **The times use the spin phase, and the writer fitted that to positions that are restored later.** The reader never needs those positions. The
  fitted curve is in the packet.
- **The detector calibration uses columns that depend on the times.** For the times, the reader uses predicted or fixed values
  instead. It evaluates the calibration again with the real ones when it gets to the positions.
- **The times need the size of each image's error, which is restored after them.** The stored image-error model gives a
  rough one first.

### The networks

*[Section 9.3](09-max-images.md#93-the-residual-network) and [Section 10.7](10-max-positions.md#107-the-two-networks)*

The networks are small: two hidden layers, with 128 and 48 units at most. They start from the same fixed weights in every file.
For each value, a network gives a prediction and says how sure it is. The reader decodes the value, and the network
learns from it before the next one. The writer did exactly the same, so both always have the same weights and none are stored.

Each value depends on the ones before it, so a reader can't decode one of these streams in parallel.

### When a model doesn't fit

Some passages have too few scan angles to fit a spin axis, and some transits have none at all. Their times are stored much as in Standard
(8.12), and so are the angles of such passages (5.13). If a whole file doesn't work with Max, the writer uses Standard, and the header says so.

## Where the bytes go

This is one full-size public file, `EpochAstrometryGoldenSample_2030_001_001.parquet`, packed with Novasaur 0.1.1. It has
625,082 transits. Sizes are in millions of bytes:

| | ESA's file | Standard | Max |
| --- | ---: | ---: | ---: |
| Both positions | 88.09 | 28.66 | 23.48 |
| `ipd_error_al` | 21.58 | 15.87 | 13.79 |
| `obs_time_tcb` | 45.11 | 13.56 | 11.35 |
| Both color factors | 29.29 | 8.52 | 4.87 |
| `ipd_error_ac` | 6.27 | 3.90 | 3.50 |
| `scan_pos_angle` | 43.22 | 3.81 | 1.96 |
| `centroid_pos_error_al` | 20.25 | 0.84 | 0.63 |
| `zeta` | 2.18 | 0.97 | 0.04 |
| `ac_rate` | 2.29 | 0.74 | 0.74 |
| `mu`, `transit_id` | 12.70 | 0.30 | 0.30 |
| `obs_time_bary_corr`, both parallax factors | 6.13 | 0.48 | 0.01 |
| `sub_pixel_coord`, `source_dist_to_last_ci` | 35.14 | 0.19 | 0.19 |
| Which readings exist and in what order, `gates` | 0.15 | 0.44 | 0.61 |
| Models of Max | – | – | 0.73 |
| The other 18 columns, page headers, footer | 1.78 | 1.38 | 1.29 |
| **Total** | **314.18** | **79.66** | **63.49** |

Three rows make up 77% of the Max packet: the positions, `ipd_error_al` and the times. These hold most of the measurement noise,
which no model can predict. Columns that ESA calculated from others have almost disappeared.

Other files divide up differently. Max is 20% smaller than Standard here, and 13.5% smaller over the
[288 files of the benchmark](../benchmarks.md#size).

## Gaia files with gaps

*[Chapter 11](11-gaps.md)*

Standard and Max need a time and a gate for every detector, and a color for every star. Files without them have two methods of
their own. It makes no difference which level was asked for.

- **Missing readings (`R`).** Each row group is stored by itself, with simpler predictions. The writer fills the gaps with plausible numbers so that
  the predictions still work. The packet lists the gaps, and the reader takes those numbers out again at the end.
- **Missing colors (`C`).** This is close to Standard. The columns that Standard predicts from the color have other models, and so do a few more.

A file with both kinds of gaps uses `R`. In rare files with absurd values, these packets can depend on the kind of processor that
wrote them. Section 11.2.1 says what a reader can do then.

## Other Parquet files

*[Chapter 12](12-other-parquet.md). It needs only a few parts of Chapters 2 and 4*

Any other Parquet file goes into a simpler kind of packet, with the header `NVSR-GEN-v2` or `NVSR-TLM-v2`. So does a Gaia file that
none of the methods above can store. These packets know nothing about what the columns mean. Each row group is stored by itself: the numeric columns as compressed arrays, and all else as it is.

`NVSR-TLM-v2` is for tables with a time or an entity such as a vehicle. A value there can be predicted from the points before and
after it in time, or from the last values of the same entity.

The pages are rebuilt as in a Gaia file, but these files come from many programs. For each page, the
writer tries a list of settings for Zstandard and one version of Snappy. If none gives the same bytes, it stores the page
as it was. The packet is then larger, but it still restores the file exactly.

## Why the chapters spell out every operation

*[Chapter 3](03-arithmetic.md)*

Computers don't agree on the last digit of a sine. Two math libraries can differ there, and so can two processors if a compiler joins a
multiplication and an addition into one step. Adding the same numbers in another order can change the result too. In most software
nobody notices. Here, one wrong bit in a prediction gives a wrong value, and often spoils the values after it.

So the format fixes all of it:

- Every operation is rounded by itself, in the order written.
- The sine, logarithm and similar functions are defined step by step, or by one version of a public library.
- Each sum says in which order it adds.

There are two safeguards. The seal shows whether the packet is damaged. The SHA-256 of the original file shows whether the result is
right. **A reader with a mistake reports an error. It doesn't hand out a wrong file**, as long as it makes this last check.

## If you want to write a reader

You need libraries for SHA-256, Zstandard (exactly version 1.5.7) and Pcodec, and one for LZMA2 if you want to
read Max. You don't need a Parquet library.

This order lets you test as you go:

1. **Header, digest and seal** (Chapter 1).
2. **Primitives and arithmetic** (Chapters 2 and 3). Both have test values.
3. **Standard** (Chapters 4 to 6). Chapter 6 follows single rows of the public file `EpochAstrometryGoldenSample_71230_001_005.parquet` through
   its main streams. It has 175 transits and 118,010 bytes, so it is easy to debug.
4. **Max** (Chapters 7 to 10), if you need it. These chapters follow the same file.

For a sense of the work: a test reader for Standard and for files with gaps took about 4,800 lines of Rust, and one for Max about 2,500
densely written lines. Both use libraries for SHA-256, Zstandard, Pcodec and the elementary functions. AI agents wrote them from these chapters, without seeing
Novasaur's code. They aren't part of this repository. [How this text was tested](README.md#how-this-text-was-tested) has the
results and the limits of that test.
