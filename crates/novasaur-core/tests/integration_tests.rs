use std::sync::Arc;

use arrow_array::builder::{Float32Builder, ListBuilder};
use arrow_array::{Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use novasaur_core::values::{
    adaptive_compress_f32, adaptive_compress_f64, adaptive_compress_i32, adaptive_compress_i64, adaptive_compress_u32,
    adaptive_compress_u64, adaptive_decompress_f32, adaptive_decompress_f64, adaptive_decompress_i32,
    adaptive_decompress_i64, adaptive_decompress_u32, adaptive_decompress_u64, dyadic_linear_decode_32,
    dyadic_linear_decode_64, dyadic_linear_encode_32, dyadic_linear_encode_64, entity_lag_decode_32,
    entity_lag_decode_64, entity_lag_encode_32, entity_lag_encode_64, entity_linear_decode_32, entity_linear_decode_64,
    entity_linear_encode_32, entity_linear_encode_64, ieee_order_map32, ieee_order_map64, ieee_order_unmap32,
    ieee_order_unmap64, uz32, uz64, word_decode_32, word_decode_64, word_encode_32, word_encode_64, zz32, zz64,
};
use novasaur_core::CompressionLevel::Balanced;
use novasaur_core::{pack_bytes, unpack_bytes, PackOptions, ProfileKind};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

/// Simple deterministic xorshift64* PRNG for reproducible tests.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

fn write_parquet_bytes(
    schema: Arc<Schema>,
    batches: &[RecordBatch],
    compression: Compression,
    dict_enabled: bool,
    version: WriterVersion,
) -> Vec<u8> {
    let props = WriterProperties::builder()
        .set_compression(compression)
        .set_dictionary_enabled(dict_enabled)
        .set_writer_version(version)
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

#[test]
fn test_kernel_100k_ieee754_bit_exact_roundtrip() {
    // Extreme words
    assert_eq!(zz64(i64::MIN), u64::MAX);
    assert_eq!(uz64(u64::MAX), i64::MIN);
    assert_eq!(zz32(i32::MIN), u32::MAX);
    assert_eq!(uz32(u32::MAX), i32::MIN);

    // Worked example
    let bx = 0x4070_A6AB_5D67_5017u64;
    let bp = 0x4070_A6AB_5D67_4C30u64;
    assert_eq!(word_encode_64(bx, bp, false), 1998);
    assert_eq!(word_decode_64(1998, bp, false), bx);

    // Zero-crossing theorem: -0.0 vs +0.0 collapses to residual 1 under ordered mode
    assert_eq!(word_encode_64(0x8000_0000_0000_0000, 0x0000_0000_0000_0000, true), 1);
    assert_eq!(word_decode_64(1, 0x0000_0000_0000_0000, true), 0x8000_0000_0000_0000);
    assert_eq!(word_encode_32(0x8000_0000, 0x0000_0000, true), 1);
    assert_eq!(word_decode_32(1, 0x0000_0000, true), 0x8000_0000);

    let n = 100_000usize;
    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);

    let mut f64_vals = Vec::with_capacity(n);
    let mut f32_vals = Vec::with_capacity(n);
    let mut u64_vals = Vec::with_capacity(n);
    let mut u32_vals = Vec::with_capacity(n);
    let mut i64_vals = Vec::with_capacity(n);
    let mut i32_vals = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n);
    let mut entities = Vec::with_capacity(n);

    // Seed special IEEE-754 edge cases first
    let special_f64_bits: &[u64] = &[
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x0000_0000_0000_0001, // min positive subnormal
        0x8000_0000_0000_0001, // min negative subnormal
        0x7FF0_0000_0000_0000, // +Inf
        0xFFF0_0000_0000_0000, // -Inf
        0x7FF8_0000_1234_5678, // custom quiet NaN
        0xFFF8_0000_8765_4321, // custom negative quiet NaN
    ];
    let special_f32_bits: &[u32] = &[
        0x0000_0000, // +0.0f
        0x8000_0000, // -0.0f
        0x0000_0001, // min positive subnormal
        0x8000_0001, // min negative subnormal
        0x7F80_0000, // +Inf
        0xFF80_0000, // -Inf
        0x7FC0_1234, // custom NaN payload 1
        0xFFC0_5678, // custom NaN payload 2
    ];

    for i in 0..n {
        let w64 = if i < special_f64_bits.len() { special_f64_bits[i] } else { rng.next_u64() };
        let w32 = if i < special_f32_bits.len() { special_f32_bits[i] } else { rng.next_u32() };

        assert_eq!(uz64(zz64(w64 as i64)), w64 as i64);
        assert_eq!(uz32(zz32(w32 as i32)), w32 as i32);
        assert_eq!(ieee_order_unmap64(ieee_order_map64(w64)), w64);
        assert_eq!(ieee_order_unmap32(ieee_order_map32(w32)), w32);

        f64_vals.push(f64::from_bits(w64));
        f32_vals.push(f32::from_bits(w32));
        u64_vals.push(w64);
        u32_vals.push(w32);
        i64_vals.push(w64 as i64);
        i32_vals.push(w32 as i32);
        times.push((i as i64) * 1000 + ((w32 & 15) as i64));
        entities.push((i % 16) as i64);
    }

    // Adaptive compress/decompress bit-exact roundtrip
    let d_u32 = adaptive_decompress_u32(&adaptive_compress_u32(&u32_vals, Balanced).unwrap()).unwrap();
    assert_eq!(d_u32, u32_vals);
    let d_u64 = adaptive_decompress_u64(&adaptive_compress_u64(&u64_vals, Balanced).unwrap()).unwrap();
    assert_eq!(d_u64, u64_vals);
    let d_i32 = adaptive_decompress_i32(&adaptive_compress_i32(&i32_vals, Balanced).unwrap()).unwrap();
    assert_eq!(d_i32, i32_vals);
    let d_i64 = adaptive_decompress_i64(&adaptive_compress_i64(&i64_vals, Balanced).unwrap()).unwrap();
    assert_eq!(d_i64, i64_vals);

    let d_f32 = adaptive_decompress_f32(&adaptive_compress_f32(&f32_vals, Balanced).unwrap()).unwrap();
    for (a, b) in f32_vals.iter().zip(d_f32.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "f32 bit mismatch");
    }
    let d_f64 = adaptive_decompress_f64(&adaptive_compress_f64(&f64_vals, Balanced).unwrap()).unwrap();
    for (a, b) in f64_vals.iter().zip(d_f64.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "f64 bit mismatch");
    }

    // Timeline predictors 100k bit-exact roundtrip (float & int, 64 & 32)
    for is_float in [false, true] {
        let dy64 = dyadic_linear_encode_64(&u64_vals, &times, 64, is_float);
        assert_eq!(dyadic_linear_decode_64(&dy64, &times, 64, is_float), u64_vals);

        let dy32 = dyadic_linear_encode_32(&u32_vals, &times, 64, is_float);
        assert_eq!(dyadic_linear_decode_32(&dy32, &times, 64, is_float), u32_vals);

        let el64 = entity_lag_encode_64(&u64_vals, &entities, is_float);
        assert_eq!(entity_lag_decode_64(&el64, &entities, is_float), u64_vals);

        let el32 = entity_lag_encode_32(&u32_vals, &entities, is_float);
        assert_eq!(entity_lag_decode_32(&el32, &entities, is_float), u32_vals);

        let elin64 = entity_linear_encode_64(&u64_vals, &times, &entities, is_float);
        assert_eq!(entity_linear_decode_64(&elin64, &times, &entities, is_float), u64_vals);

        let elin32 = entity_linear_encode_32(&u32_vals, &times, &entities, is_float);
        assert_eq!(entity_linear_decode_32(&elin32, &times, &entities, is_float), u32_vals);
    }
}

#[test]
fn test_fintech_l2_orderbook_all_codecs_and_special_floats() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts_ns", DataType::Int64, false),
        Field::new("symbol_id", DataType::Int32, false),
        Field::new("bid_px", DataType::Float64, false),
        Field::new("ask_px", DataType::Float32, false),
        Field::new("qty", DataType::Int64, true),
        Field::new("venue", DataType::Utf8, false),
    ]));

    let n = 10_000usize;
    let mut ts = Vec::with_capacity(n);
    let mut sym = Vec::with_capacity(n);
    let mut bid = Vec::with_capacity(n);
    let mut ask = Vec::with_capacity(n);
    let mut qty: Vec<Option<i64>> = Vec::with_capacity(n);
    let mut venue = Vec::with_capacity(n);

    for i in 0..n {
        ts.push(1_700_000_000_000_000_000i64 + (i as i64) * 500);
        sym.push((i % 8) as i32);
        let b = match i {
            0 => f64::from_bits(0x8000_0000_0000_0000), // -0.0
            1 => f64::from_bits(0x0000_0000_0000_0000), // +0.0
            2 => f64::from_bits(0x0000_0000_0000_0005), // subnormal
            3 => f64::from_bits(0x7FF8_0000_1234_5678), // custom NaN
            4 => f64::from_bits(0xFFF8_0000_8765_4321), // custom neg NaN
            _ => 100.0 + ((i % 200) as f64) * 0.01,
        };
        let a = match i {
            0 => f32::from_bits(0x8000_0000), // -0.0f
            1 => f32::from_bits(0x0000_0000), // +0.0f
            2 => f32::from_bits(0x0000_0007), // subnormal f32
            3 => f32::from_bits(0x7FC0_1234), // custom NaN 1
            4 => f32::from_bits(0xFFC0_5678), // custom NaN 2
            _ => 100.05 + ((i % 200) as f32) * 0.01,
        };
        bid.push(b);
        ask.push(a);
        qty.push(if i % 17 == 0 { None } else { Some((i as i64) * 10) });
        venue.push(if i % 2 == 0 { "NASDAQ" } else { "ARCA" });
    }

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int32Array::from(sym)),
            Arc::new(Float64Array::from(bid)),
            Arc::new(Float32Array::from(ask)),
            Arc::new(Int64Array::from(qty)),
            Arc::new(StringArray::from(venue)),
        ],
    )
    .unwrap();

    let codecs = [Compression::UNCOMPRESSED, Compression::SNAPPY, Compression::ZSTD(ZstdLevel::try_new(3).unwrap())];

    for codec in codecs {
        for dict_enabled in [false, true] {
            for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                let pq_bytes = write_parquet_bytes(schema.clone(), &[batch.clone()], codec, dict_enabled, version);
                let opts = PackOptions {
                    profile: ProfileKind::Generic,
                    threads: 0,
                    time_col: None,
                    entity_col: None,
                    verify: true,
                    ..Default::default()
                };
                let (pkt, receipt) = pack_bytes(&pq_bytes, &opts).unwrap();
                assert!(receipt.byte_exact);
                let restored = unpack_bytes(&pkt, 0).unwrap();
                assert_eq!(
                    restored, pq_bytes,
                    "byte-exact mismatch for codec={codec:?} dict={dict_enabled} ver={version:?}"
                );
            }
        }
    }
}

#[test]
fn test_clinical_1850_thrift_0x1c_leb128_boundary() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("patient_id", DataType::Int64, false),
        Field::new("heart_rate", DataType::Float64, false),
        Field::new("spo2", DataType::Float32, true),
    ]));

    // Test every critical boundary in 1792..=1855 where zz32(num_values) LEB128 contains 0x1c!
    for n in [1792usize, 1800, 1850, 1855] {
        let pids: Vec<i64> = (0..n as i64).collect();
        let hr: Vec<f64> = (0..n).map(|i| 65.0 + (i as f64 * 0.01).sin() * 5.0).collect();
        let spo2: Vec<Option<f32>> =
            (0..n).map(|i| if i % 50 == 0 { None } else { Some(98.5 - (i % 5) as f32 * 0.1) }).collect();

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(pids)),
                Arc::new(Float64Array::from(hr)),
                Arc::new(Float32Array::from(spo2)),
            ],
        )
        .unwrap();

        let pq_bytes = write_parquet_bytes(
            schema.clone(),
            &[batch],
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap()),
            false,
            WriterVersion::PARQUET_1_0,
        );

        let opts = PackOptions {
            profile: ProfileKind::Generic,
            threads: 0,
            time_col: None,
            entity_col: None,
            verify: true,
            ..Default::default()
        };
        let (pkt, receipt) = pack_bytes(&pq_bytes, &opts).unwrap();
        assert!(receipt.byte_exact, "failed at n={n}");
        let restored = unpack_bytes(&pkt, 0).unwrap();
        assert_eq!(restored, pq_bytes, "Thrift 0x1c boundary mismatch at n={n}");
    }
}

fn build_ev_fleet_telemetry_parquet(num_rgs: usize, rows_per_rg: usize, compression: Compression) -> Vec<u8> {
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
            // Smooth per-vehicle GPS trajectory & speed & SOC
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

        let batch = RecordBatch::try_new(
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
        .unwrap();
        batches.push(batch);
    }

    write_parquet_bytes(schema, &batches, compression, false, WriterVersion::PARQUET_1_0)
}

#[test]
fn test_ev_fleet_telemetry_beats_generic_and_snappy_over_3x() {
    let pq_snappy = build_ev_fleet_telemetry_parquet(4, 25_000, Compression::SNAPPY);

    let (pkt_gen, rec_gen) = pack_bytes(
        &pq_snappy,
        &PackOptions {
            profile: ProfileKind::Generic,
            threads: 0,
            time_col: None,
            entity_col: None,
            verify: true,
            ..Default::default()
        },
    )
    .unwrap();

    let (pkt_tlm, rec_tlm) = pack_bytes(
        &pq_snappy,
        &PackOptions {
            profile: ProfileKind::Telemetry,
            threads: 0,
            time_col: Some("timestamp_ns".into()),
            entity_col: Some("vehicle_id".into()),
            verify: true,
            ..Default::default()
        },
    )
    .unwrap();

    println!(
        "\n[EV Fleet Telemetry 100k rows SNAPPY] raw={} B | generic={} B ({:.2}x) | telemetry={} B ({:.2}x)",
        pq_snappy.len(),
        pkt_gen.len(),
        rec_gen.ratio,
        pkt_tlm.len(),
        rec_tlm.ratio
    );

    assert!(rec_gen.byte_exact);
    assert!(rec_tlm.byte_exact);
    assert!(pkt_tlm.len() < pkt_gen.len(), "telemetry ({}) should beat generic ({})", pkt_tlm.len(), pkt_gen.len());
    assert!(rec_tlm.ratio > 3.0, "telemetry ratio ({:.2}x) should beat raw Snappy by >3x", rec_tlm.ratio);
    assert_eq!(unpack_bytes(&pkt_tlm, 0).unwrap(), pq_snappy);
}

#[test]
fn test_same_packet_at_1_and_8_threads() {
    // 8 row groups x 30,000 rows = 240,000 rows (~20+ MiB Parquet)
    let pq_bytes = build_ev_fleet_telemetry_parquet(8, 30_000, Compression::ZSTD(ZstdLevel::try_new(3).unwrap()));

    let opts_1t = PackOptions {
        profile: ProfileKind::Telemetry,
        threads: 1,
        time_col: None,
        entity_col: None,
        verify: false,
        ..Default::default()
    };
    let opts_8t = PackOptions {
        profile: ProfileKind::Telemetry,
        threads: 8,
        time_col: None,
        entity_col: None,
        verify: false,
        ..Default::default()
    };

    let (pkt_1t, _) = pack_bytes(&pq_bytes, &opts_1t).unwrap();
    let restored_1t = unpack_bytes(&pkt_1t, 1).unwrap();

    let (pkt_8t, _) = pack_bytes(&pq_bytes, &opts_8t).unwrap();
    let restored_8t = unpack_bytes(&pkt_8t, 8).unwrap();

    assert_eq!(pkt_1t, pkt_8t, "8-thread packet must be bit-identical to 1-thread packet!");
    assert_eq!(restored_1t, pq_bytes);
    assert_eq!(restored_8t, pq_bytes);
}
