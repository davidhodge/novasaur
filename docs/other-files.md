# Other files

Gaia DR4 epoch astrometry is the only data with its own model in Novasaur so far.
Any other Parquet file can be packed with a general method and is restored byte
for byte. That usually saves a little more than recompressing the file with a
good general tool. [Early tests on other space data](#would-the-gaia-approach-work-on-other-data)
suggest that a model for each dataset can save much more.

Files with gzip, Brotli or LZ4 pages usually get larger, by 2 to 29% in our tests.
Novasaur cannot rebuild those pages from their values, so it stores both. It also
does this for Snappy pages that its own Snappy version cannot reproduce.

```sh
novasaur pack table.parquet table.nvs
novasaur unpack table.nvs table-restored.parquet
```

Two general methods are built in. `--profile auto`, the default, picks one:

| Profile | For |
| --- | --- |
| `generic` | Any Parquet file |
| `telemetry` | Tables with timestamps, counters and smooth sensor values |

`--level` takes `fast`, `balanced` or `max` for these two, and `standard` or `max`
for Gaia files.

## Would the Gaia approach work on other data?

Yes, where a table holds many values calculated from a few others. It has to be
worked out for each table, because the savings come from repeating the
calculation, not from a general trick. We tried it on other public space data.
These are research scripts and are not part of this package.

| Data | Tested on | Against the delivered files | Against the best general method |
| --- | --- | ---: | ---: |
| NEOWISE single-exposure source table | 5 files, 396 MB | 4.2× smaller | 2.5× smaller |
| TESS target pixel files | 4 files, 172 MB, one detector | 16.9× smaller | 4.6× smaller |
| TESS light curves | 36 files, 64 MB | 3.4× smaller | 1.1× smaller |
| LOLA lunar altimetry records | 8 files, 401 MB | 11.7× smaller | 1.9× smaller |

All of these restored exactly in our tests, on one Mac. They are small samples.
The TESS pixel result comes from a single detector, and when we tried a related
method for full TESS images on a second detector, the gain mostly
disappeared (7.0× fell to 1.9×). Treat them as a reason to look closer, not as
a promise.
