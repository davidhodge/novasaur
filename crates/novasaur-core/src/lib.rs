//! The generic and telemetry profiles: byte-exact recompression of any Parquet file.

mod columns;
mod error;
mod generic;
pub mod pages;
mod telemetry;
pub mod values;

use std::time::Instant;

use md5::Md5;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use error::{NovasaurError, Result};
pub use values::CompressionLevel;

/// Crate version string.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Compression profile selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfileKind {
    Auto,
    Generic,
    Telemetry,
}

impl ProfileKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ProfileKind::Auto => "auto",
            ProfileKind::Generic => "generic",
            ProfileKind::Telemetry => "telemetry",
        }
    }
}

/// Configuration for `pack_bytes`.
#[derive(Debug, Clone)]
pub struct PackOptions {
    pub profile: ProfileKind,
    /// Number of Rayon worker threads. `0` uses the global Rayon pool (all CPU cores).
    pub threads: usize,
    pub time_col: Option<String>,
    pub entity_col: Option<String>,
    /// When `true`, immediately decode and verify byte-exact SHA-256 round-trip before returning.
    pub verify: bool,
    /// Trades encoding time for size.
    pub level: CompressionLevel,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self {
            profile: ProfileKind::Auto,
            threads: 0,
            time_col: None,
            entity_col: None,
            verify: true,
            level: CompressionLevel::Balanced,
        }
    }
}

/// Cryptographic and performance receipt returned by `pack_bytes`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackReceipt {
    pub profile: String,
    pub original_bytes: usize,
    pub packet_bytes: usize,
    pub ratio: f64,
    pub saved_pct: f64,
    pub source_md5: String,
    pub source_sha256: String,
    pub packet_sha256: String,
    pub byte_exact: bool,
    pub threads_used: usize,
    pub encode_ms: f64,
    pub verify_decode_ms: f64,
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

/// Execute `f` inside a dedicated Rayon pool when `threads > 0`, or on the global pool when `0`.
fn run_with_threads<T: Send>(threads: usize, f: impl FnOnce(usize) -> Result<T> + Send) -> Result<T> {
    if threads == 0 {
        let used = rayon::current_num_threads();
        f(used)
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| NovasaurError::Compression(format!("rayon pool build failed: {e}")))?;
        pool.install(|| f(threads))
    }
}

/// Compress a Parquet file's raw bytes into a byte-exact `novasaur` packet and return `(packet, PackReceipt)`.
pub fn pack_bytes(data: &[u8], opts: &PackOptions) -> Result<(Vec<u8>, PackReceipt)> {
    let source_sha256 = hex_lower(&Sha256::digest(data));
    let source_md5 = hex_lower(&Md5::digest(data));

    run_with_threads(opts.threads, |threads_used| {
        let t0 = Instant::now();
        let (chosen_profile, packet) = match opts.profile {
            ProfileKind::Generic => ("generic".to_string(), generic::encode(data, opts.level)?),
            ProfileKind::Telemetry => (
                "telemetry".to_string(),
                telemetry::encode(data, opts.time_col.as_deref(), opts.entity_col.as_deref(), opts.level)?,
            ),
            ProfileKind::Auto => {
                // Single-pass routing: `telemetry` evaluates MODE_ADAPTIVE and MODE_ORDERED as
                // candidates 0 & 1 alongside timeline predictors whenever an eligible integer
                // time or entity anchor exists; otherwise run `generic` in a single pass.
                if telemetry::has_telemetry_anchors(data, opts.time_col.as_deref(), opts.entity_col.as_deref())? {
                    (
                        "telemetry".to_string(),
                        telemetry::encode(data, opts.time_col.as_deref(), opts.entity_col.as_deref(), opts.level)?,
                    )
                } else {
                    ("generic".to_string(), generic::encode(data, opts.level)?)
                }
            }
        };
        let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut byte_exact = false;
        let mut verify_decode_ms = 0.0;
        if opts.verify {
            let td = Instant::now();
            let restored = unpack_bytes_inner(&packet)?;
            verify_decode_ms = td.elapsed().as_secs_f64() * 1000.0;
            if restored != data {
                return Err(NovasaurError::ChecksumMismatch(
                    "in-process round-trip verification failed: restored bytes differ from source".into(),
                ));
            }
            byte_exact = true;
        }

        let packet_sha256 = hex_lower(&Sha256::digest(&packet));
        let original_bytes = data.len();
        let packet_bytes = packet.len();
        let ratio = if packet_bytes > 0 { original_bytes as f64 / packet_bytes as f64 } else { 1.0 };
        let saved_pct =
            if original_bytes > 0 { (1.0 - (packet_bytes as f64 / original_bytes as f64)) * 100.0 } else { 0.0 };

        let receipt = PackReceipt {
            profile: chosen_profile,
            original_bytes,
            packet_bytes,
            ratio,
            saved_pct,
            source_md5,
            source_sha256,
            packet_sha256,
            byte_exact,
            threads_used,
            encode_ms,
            verify_decode_ms,
        };
        Ok((packet, receipt))
    })
}

fn unpack_bytes_inner(packet: &[u8]) -> Result<Vec<u8>> {
    if packet.starts_with(generic::MAGIC) {
        generic::decode(packet)
    } else if packet.starts_with(telemetry::MAGIC) {
        telemetry::decode(packet)
    } else {
        Err(NovasaurError::InvalidPacket("unrecognized novasaur packet magic".into()))
    }
}

/// Restore the exact original Parquet bytes from a `novasaur` packet.
pub fn unpack_bytes(packet: &[u8], threads: usize) -> Result<Vec<u8>> {
    run_with_threads(threads, |_| unpack_bytes_inner(packet))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::builder::{Float32Builder, ListBuilder};
    use arrow_array::{Float32Array, Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

    fn write_pq(schema: Arc<Schema>, batches: &[RecordBatch], compression: Compression) -> Vec<u8> {
        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_dictionary_enabled(false)
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        for b in batches {
            writer.write(b).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        buf
    }

    fn build_ev_fleet_parquet(num_rgs: usize, rows_per_rg: usize, compression: Compression) -> Vec<u8> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("timestamp_ns", DataType::Int64, false),
            Field::new("vehicle_id", DataType::Int64, false),
            Field::new("gps_lat", DataType::Float64, false),
            Field::new("gps_lon", DataType::Float64, false),
            Field::new("speed_mps", DataType::Float64, false),
            Field::new("imu_ax", DataType::Float32, false),
            Field::new("imu_gz", DataType::Float32, false),
            Field::new("soc_pct", DataType::Float64, false),
            Field::new("cell_volts", DataType::List(Arc::new(Field::new("item", DataType::Float32, true))), true),
        ]));
        let n_vehicles = 8i64;
        let mut batches = Vec::with_capacity(num_rgs);
        for rg in 0..num_rgs {
            let mut ts = Vec::with_capacity(rows_per_rg);
            let mut vid = Vec::with_capacity(rows_per_rg);
            let mut lat = Vec::with_capacity(rows_per_rg);
            let mut lon = Vec::with_capacity(rows_per_rg);
            let mut spd = Vec::with_capacity(rows_per_rg);
            let mut ax = Vec::with_capacity(rows_per_rg);
            let mut gz = Vec::with_capacity(rows_per_rg);
            let mut soc = Vec::with_capacity(rows_per_rg);
            let mut cells = ListBuilder::new(Float32Builder::new());

            for r in 0..rows_per_rg {
                let global_r = rg * rows_per_rg + r;
                let v = (global_r as i64) % n_vehicles;
                let step = (global_r as i64) / n_vehicles;
                let t_sec = (step as f64) * 0.1;

                ts.push(1_710_000_000_000_000_000i64 + step * 100_000_000 + v * 1_000_000);
                vid.push(1000 + v);
                let vf = v as f64;
                lat.push(37.7749 + vf * 0.05 + t_sec * 0.00012 + (t_sec * 0.002).sin() * 0.0005);
                lon.push(-122.4194 - vf * 0.04 + t_sec * 0.00009 + (t_sec * 0.0015).cos() * 0.0004);
                spd.push(18.0 + vf * 1.5 + (t_sec * 0.01).sin() * 2.5);
                ax.push(((t_sec * 0.01).cos() * 0.25) as f32);
                gz.push(((t_sec * 0.005).sin() * 0.05) as f32);
                soc.push(95.0 - vf * 2.0 - t_sec * 0.001);

                for c in 0..4 {
                    cells.values().append_value(3.95f32 - (c as f32) * 0.002 - (t_sec as f32) * 0.00001);
                }
                cells.append(true);
            }
            batches.push(
                RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from(ts)),
                        Arc::new(Int64Array::from(vid)),
                        Arc::new(Float64Array::from(lat)),
                        Arc::new(Float64Array::from(lon)),
                        Arc::new(Float64Array::from(spd)),
                        Arc::new(Float32Array::from(ax)),
                        Arc::new(Float32Array::from(gz)),
                        Arc::new(Float64Array::from(soc)),
                        Arc::new(cells.finish()),
                    ],
                )
                .unwrap(),
            );
        }
        write_pq(schema, &batches, compression)
    }

    #[test]
    fn test_single_pass_auto_and_compression_levels() {
        // Non-telemetry table (even with a Utf8 "symbol" column -> must NOT falsely match integer anchor)
        let gen_schema = Arc::new(Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new("score", DataType::Float64, false),
        ]));
        let gen_batch = RecordBatch::try_new(
            gen_schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["A"; 2048])),
                Arc::new(Float64Array::from((0..2048).map(|i| (i as f64) * 0.25).collect::<Vec<_>>())),
            ],
        )
        .unwrap();
        let gen_pq = write_pq(gen_schema, &[gen_batch], Compression::SNAPPY);
        assert!(!telemetry::has_telemetry_anchors(&gen_pq, None, None).unwrap());

        let (auto_gen_pkt, auto_gen_rec) = pack_bytes(&gen_pq, &PackOptions::default()).unwrap();
        assert_eq!(auto_gen_rec.profile, "generic");
        assert!(auto_gen_rec.byte_exact);
        assert_eq!(unpack_bytes(&auto_gen_pkt, 0).unwrap(), gen_pq);

        // EV fleet Snappy 100k rows across Fast / Balanced / Max & Auto
        let pq_snappy = build_ev_fleet_parquet(4, 25_000, Compression::SNAPPY);
        assert!(telemetry::has_telemetry_anchors(&pq_snappy, None, None).unwrap());

        for lvl in [CompressionLevel::Fast, CompressionLevel::Balanced, CompressionLevel::Max] {
            let (pkt, rec) =
                pack_bytes(&pq_snappy, &PackOptions { profile: ProfileKind::Auto, level: lvl, ..Default::default() })
                    .unwrap();
            assert_eq!(rec.profile, "telemetry");
            assert!(rec.byte_exact);
            assert_eq!(unpack_bytes(&pkt, 0).unwrap(), pq_snappy);
            if lvl != CompressionLevel::Fast {
                assert!(
                    rec.ratio > 20.0,
                    "EV fleet Snappy ratio at {:?} should stay ~21x+, got {:.2}x",
                    lvl,
                    rec.ratio
                );
            }
        }
    }
}
