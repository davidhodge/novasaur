# How it works

These are the main ideas. The [format overview](format/00-overview.md) goes through a packet step by step, and the
[packet format](format/README.md) describes every byte.

Gaia spins slowly and scans the sky. As a star crosses the focal plane, up to
ten detectors record when it passed and where its image fell. One such passage
is one row of the epoch astrometry table, with 37 columns.

Most of those columns are connected. The crossing times, scan angle, parallax
factors and colour terms all follow from where the spacecraft was, how it was
pointing and where the star is. Only a few columns hold new measurements, and
those contain noise that nothing can predict.

Novasaur does three things with a file:

1. **It separates the values from the Parquet layout.** The layout is stored as
   a recipe: page sizes, dictionaries, encodings, metadata.
2. **It predicts each column from what the decoder already knows** and stores the
   difference. A wrong prediction costs a few more bits. It never changes a value.
3. **It replays the recipe when it restores a file.** The Zstandard pages are
   compressed again with the same library version and settings, which gives the
   original bytes. A SHA-256 digest inside the packet confirms it.

## The two levels

Both levels restore the same bytes. They differ in how well they predict.

| Column group | `standard` | `max` |
| --- | --- | --- |
| Scan angle | Interpolated between neighbours in time | Calculated from a model of the spacecraft's rotation |
| Crossing times | Each detector predicted from one fitted crossing | Calculated for every detector from the rotation and the star's position |
| Positions | Motion fit per star | The original direction vectors, in double precision |
| Colour terms | Fitted per detector group | Exact quadratics in the field angle |
| Image errors | Predicted from similar images | A small neural network that learns while it codes |
| Time correction, parallax factors | Fitted | From one spacecraft position per passage |

### Standard

`standard` works on nearby rows. It fits a crossing time for the middle detector
and stores how far the other nine differ from the times that fit predicts. Scan
angles are stored coarse first, then the gaps are filled from their neighbours.

### Max

`max` rebuilds the calculation behind the catalogue. The scan angle carries no
measurement noise: it comes from ESA's model of how the spacecraft rotated, a
smooth curve with a control point every 30 seconds. Scan angles alone fix only
the direction of the spin axis. Turning Gaia about that axis would leave them
unchanged. So Novasaur fits a local model of the spin axis to the angles, and takes
the spin phase from the positions along the scan. It stores the parameters of
both, and small corrections for whatever they miss.

These models give much more:

- **The times.** Spin axis, spin phase and star position say when a star crosses
  each detector. What remains is the noise of the image and one small shift per passage.
- **Which stars were seen.** The models list every possible crossing, so the
  packet only says which of them are in the file and in what order.
- **The colour terms.** Within one group they are a quadratic in the star's
  height on the detector, up to rounding.
- **The positions.** The catalogue stores positions relative to a reference point.
  Novasaur finds direction vectors that reproduce them exactly. Two of the three
  components hold little more than rounding.

Two columns stay expensive because they are mostly noise: the along-scan position
and the uncertainty of each image. For these, `max` uses small neural networks
that start from fixed weights and learn from the values already decoded. The
decoder repeats the same training, so no network is stored in the packet. They are
a refinement: [without them](benchmarks.md#what-the-networks-add) packets grow only slightly.

## Why every machine gets the same bytes

A prediction only works if the decoder computes exactly what the encoder did, to
the last bit. Ordinary maths libraries differ slightly between processors. The
predictions therefore use their own sine, logarithm and linear algebra, with a
fixed order of operations. Those of `standard` run in the extension, apart from
a few exact integer steps, so that no NumPy version can change their last bits.
The network's arithmetic is fixed in the same way. What remains in
NumPy is plain arithmetic on single values, which IEEE 754 fixes to the last bit.

If a decoder ever computed something else, the digest would not match and
Novasaur would report an error instead of writing a wrong file.

## When a file does not fit the model

- **Missing readings.** Some files have detectors without a time. Neither level can
  model those, so Novasaur uses a simpler method that works row group by row group.
- **Missing source colors.** These files have a method of their own, close to `standard`.
- **Passages with very few stars.** `max` needs six samples to fit the spin
  axis. Below that it falls back to the interpolation of `standard` for that passage.
- **Anything unexpected.** By default, Novasaur restores every new packet and compares
  it with the original. If `max` cannot encode a file, or its packet fails this check, Novasaur
  packs the file as `standard`. If that fails too, it uses the general method for other
  Parquet files. Each step gives a warning, and the receipt says what was used.

## What is left

In `max` packets of twelve full-size files, about 40% of the space goes to the
measured star positions, 28% to their errors and 22% to the observation times.
Most of that looks like measurement noise, which a model cannot predict.
