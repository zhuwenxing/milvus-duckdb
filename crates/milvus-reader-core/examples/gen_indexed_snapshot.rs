//! Generates a comprehensive 4-segment Milvus 3.0 StorageV3 Snapshot v6 fixture with:
//! - Real Knowhere FP32 indexes: HNSW (seg 3001), IVF_FLAT (seg 3002), DISKANN (seg 3003), unindexed (seg 3004)
//! - Real Knowhere multi-dtype indexes on seg 3001..3003:
//!   - `i8_vec`   (Int8Vector(16))     -> HNSW (INT8, L2)
//!   - `bin_vec`  (BinaryVector(64))   -> BIN_FLAT (BIN1, HAMMING)
//!   - `fp16_vec` (Float16Vector(16))  -> HNSW (FP16, L2)
//!   - `bf16_vec` (BFloat16Vector(16)) -> HNSW (BF16, L2)
//! - Real Milvus 3.0 V7 Tantivy indexes:
//!   - `_stats/text_index.104/` -> full-text BM25 / Phrase / Fuzzy index on `body` (field 104)
//!   - `_index/<build_id>/1/`   -> scalar INVERTED index on `category` (field 101)
//! - Collection-level L0 tombstone deleting id=10 and id=150

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use apache_avro::{Schema as AvroSchema, Writer as AvroWriter};
use arrow_array::builder::FixedSizeBinaryBuilder;
use arrow_array::{Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use half::{bf16, f16};
use milvus_knowhere::{KnowhereDType, KnowhereIndex, VectorBuffer};
use milvus_reader_core::{
    SNAPSHOT_SEGMENT_OCF_SCHEMA, STORAGE_V3_MANIFEST_WITH_STATS_AVRO_SCHEMA, disassemble_entries,
    encode_milvus_index_binlog,
};
use milvus_tantivy::{build_milvus_inverted_str_index, build_milvus_text_index};
use milvus_vortex_layout::{TOKIO_RT, VORTEX_SESSION, build_row_group_strategy};
use parquet::arrow::ArrowWriter;
use serde::Serialize;
use vortex::array::ArrayRef as VortexArrayRef;
use vortex::array::arrow::FromArrowArray;
use vortex::expr::stats::Stat;
use vortex::file::VortexWriteOptions;

#[derive(Serialize)]
struct MRec<'a> {
    column_groups: Vec<CgRec<'a>>,
    delta_logs: Vec<DRec<'a>>,
    stats: HashMap<String, StatRec>,
    indexes: Vec<IdxRec>,
}
#[derive(Serialize)]
struct StatRec {
    paths: Vec<String>,
    metadata: HashMap<String, String>,
}
#[derive(Serialize)]
struct CgRec<'a> {
    columns: Vec<&'a str>,
    format: &'a str,
    files: Vec<FRec<'a>>,
}
#[derive(Serialize)]
struct FRec<'a> {
    path: &'a str,
    start_index: Option<i64>,
    end_index: Option<i64>,
    properties: HashMap<String, String>,
}
#[derive(Serialize)]
struct DRec<'a> {
    path: &'a str,
    num_entries: i64,
}
#[derive(Serialize)]
struct IdxRec {
    column_name: String,
    index_name: String,
    index_type: String,
    path: String,
    field_id: i64,
    index_id: i64,
    build_id: i64,
    index_version: i64,
    num_rows: i64,
    serialized_size: i64,
    mem_size: i64,
    current_index_version: i32,
    current_scalar_index_version: i32,
    index_store_path_version: i32,
    index_file_keys: Vec<String>,
    properties: HashMap<String, String>,
}
#[derive(Serialize)]
struct SegDesc<'a> {
    segment_id: i64,
    partition_id: i64,
    segment_level: i64,
    num_of_rows: i64,
    storage_version: i64,
    deltalog_files: Vec<FbRec<'a>>,
}
#[derive(Serialize)]
struct FbRec<'a> {
    field_id: i64,
    binlogs: Vec<BlRec<'a>>,
}
#[derive(Serialize)]
struct BlRec<'a> {
    log_path: &'a str,
}

fn write_vortex_v2(path: &Path, batch: &RecordBatch) {
    let v_arr = VortexArrayRef::from_arrow(batch.clone(), false).unwrap();
    let stats = Arc::from([Stat::Min, Stat::Max, Stat::NullCount]);
    let mut buf = Vec::new();
    TOKIO_RT.block_on(async {
        VortexWriteOptions::new(VORTEX_SESSION.clone())
            .with_strategy(build_row_group_strategy(16, true, stats, false))
            .write(&mut buf, v_arr.to_array_stream())
            .await
            .unwrap();
    });
    std::fs::write(path, buf).unwrap();
}

fn write_mem_knowhere_index(
    seg_dir: &Path,
    build_id: i64,
    column_name: &str,
    field_id: i64,
    index_id: i64,
    index_type: &str,
    dtype: KnowhereDType,
    metric_type: &str,
    build_params: &str,
    base_buf: &VectorBuffer,
) -> IdxRec {
    let rel_dir = format!("{build_id}/1");
    let idx_dir = seg_dir.join("_index").join(&rel_dir);
    std::fs::create_dir_all(&idx_dir).unwrap();

    let builder = KnowhereIndex::create(index_type, dtype, 0).unwrap();
    builder.build(base_buf, build_params).unwrap();
    let entries = builder.serialize().unwrap().to_entries().unwrap();
    let sliced = disassemble_entries(entries, 4096);
    let mut file_keys = Vec::new();
    let mut total_bytes = 0i64;
    for (name, payload) in sliced {
        let binlog = encode_milvus_index_binlog(&payload, build_id);
        total_bytes += binlog.len() as i64;
        std::fs::write(idx_dir.join(&name), binlog).unwrap();
        file_keys.push(name);
    }
    file_keys.sort();
    let mut props = HashMap::new();
    props.insert("metric_type".to_string(), metric_type.to_string());

    IdxRec {
        column_name: column_name.to_string(),
        index_name: format!("idx_{column_name}_{}", index_type.to_ascii_lowercase()),
        index_type: index_type.to_string(),
        path: rel_dir,
        field_id,
        index_id,
        build_id,
        index_version: 1,
        num_rows: base_buf.rows() as i64,
        serialized_size: total_bytes,
        mem_size: total_bytes,
        current_index_version: milvus_knowhere::index_version_current(),
        current_scalar_index_version: 0,
        index_store_path_version: 2,
        index_file_keys: file_keys,
        properties: props,
    }
}

fn write_segment(
    root: &Path,
    seg_id: i64,
    id_offset: i64,
    num_rows: usize,
    dim: usize,
    index_kind: Option<&str>,
) {
    let seg_dir = root.join(format!("files/insert_log/200/20/{seg_id}"));
    std::fs::create_dir_all(seg_dir.join("_metadata")).unwrap();
    std::fs::create_dir_all(seg_dir.join("_data")).unwrap();

    let ids: Vec<i64> = (0..num_rows as i64).map(|i| id_offset + i).collect();
    let cats: Vec<String> = ids
        .iter()
        .map(|&id| if id % 2 == 0 { "even" } else { "odd" }.to_string())
        .collect();
    let titles: Vec<String> = ids.iter().map(|&id| format!("doc_{id}")).collect();
    let bodies: Vec<String> = ids
        .iter()
        .map(|&id| match id {
            10 => "milvus milvus vortex hybrid search deleted row".to_string(),
            12 => "milvus milvus vortex columnar database hybrid search engine".to_string(),
            8 => "milvus vector search with duckdb extension".to_string(),
            80 => "ivf flat quantized vector index guide".to_string(),
            149 => "diskann vamana graph ssd streaming search".to_string(),
            280 => "bruteforce simd openblas fallback guide".to_string(),
            _ => format!("generic document number {id} in category {}", if id % 2 == 0 { "even" } else { "odd" }),
        })
        .collect();

    // Group 0 (Vortex v2): system "0", "1" + "100"(id) + "101"(category)
    let scalar_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("0", DataType::Int64, false),
            Field::new("1", DataType::Int64, false),
            Field::new("100", DataType::Int64, false),
            Field::new("101", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(Int64Array::from(
                ids.iter().map(|i| 10_000 + i).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(vec![100i64; num_rows])),
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(StringArray::from(cats.clone())),
        ],
    )
    .unwrap();
    write_vortex_v2(&seg_dir.join("_data/scalars.vortex"), &scalar_batch);

    // Group 1 (Parquet):
    // "102" = embedding (FloatVector(16))
    // "103" = title (VarChar)
    // "104" = body (VarChar, full-text indexed)
    // "105" = i8_vec (Int8Vector(16))
    // "106" = bin_vec (BinaryVector(64) = 8 bytes)
    // "107" = fp16_vec (Float16Vector(16) = 32 bytes)
    // "108" = bf16_vec (BFloat16Vector(16) = 32 bytes)
    let mut fp32_flat = Vec::with_capacity(num_rows * dim);
    let mut i8_flat = Vec::with_capacity(num_rows * dim);
    let mut bin_flat = Vec::with_capacity(num_rows * 8);
    let mut fp16_flat = Vec::with_capacity(num_rows * dim);
    let mut bf16_flat = Vec::with_capacity(num_rows * dim);

    let mut fb_fp32 = FixedSizeBinaryBuilder::with_capacity(num_rows, (dim * 4) as i32);
    let mut fb_i8 = FixedSizeBinaryBuilder::with_capacity(num_rows, dim as i32);
    let mut fb_bin = FixedSizeBinaryBuilder::with_capacity(num_rows, 8);
    let mut fb_fp16 = FixedSizeBinaryBuilder::with_capacity(num_rows, (dim * 2) as i32);
    let mut fb_bf16 = FixedSizeBinaryBuilder::with_capacity(num_rows, (dim * 2) as i32);

    for &id in &ids {
        let mut r_fp32 = Vec::with_capacity(dim * 4);
        let mut r_i8 = Vec::with_capacity(dim);
        let mut r_fp16 = Vec::with_capacity(dim * 2);
        let mut r_bf16 = Vec::with_capacity(dim * 2);

        for d in 0..dim {
            let v = (id as f32) + (d as f32) * 0.05;
            fp32_flat.push(v);
            r_fp32.extend_from_slice(&v.to_le_bytes());

            let iv = ((id % 120) as i8).saturating_sub(60);
            i8_flat.push(iv);
            r_i8.push(iv as u8);

            let h16 = f16::from_f32((id as f32) * 0.25 + (d as f32) * 0.05).to_bits();
            fp16_flat.push(h16);
            r_fp16.extend_from_slice(&h16.to_le_bytes());

            let b16 = bf16::from_f32((id as f32) * 0.25 + (d as f32) * 0.05).to_bits();
            bf16_flat.push(b16);
            r_bf16.extend_from_slice(&b16.to_le_bytes());
        }
        // Encode unique 64-bit binary vector per id: exact bit-pattern of (id as u64)
        let bin_bytes = (id as u64).to_le_bytes();
        bin_flat.extend_from_slice(&bin_bytes);

        fb_fp32.append_value(&r_fp32).unwrap();
        fb_i8.append_value(&r_i8).unwrap();
        fb_bin.append_value(&bin_bytes).unwrap();
        fb_fp16.append_value(&r_fp16).unwrap();
        fb_bf16.append_value(&r_bf16).unwrap();
    }

    let wide_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("102", DataType::FixedSizeBinary((dim * 4) as i32), false),
            Field::new("103", DataType::Utf8, false),
            Field::new("104", DataType::Utf8, false),
            Field::new("105", DataType::FixedSizeBinary(dim as i32), false),
            Field::new("106", DataType::FixedSizeBinary(8), false),
            Field::new("107", DataType::FixedSizeBinary((dim * 2) as i32), false),
            Field::new("108", DataType::FixedSizeBinary((dim * 2) as i32), false),
        ])),
        vec![
            Arc::new(fb_fp32.finish()),
            Arc::new(StringArray::from(titles)),
            Arc::new(StringArray::from(bodies.clone())),
            Arc::new(fb_i8.finish()),
            Arc::new(fb_bin.finish()),
            Arc::new(fb_fp16.finish()),
            Arc::new(fb_bf16.finish()),
        ],
    )
    .unwrap();
    let f = File::create(seg_dir.join("_data/wide.parquet")).unwrap();
    let mut pw = ArrowWriter::try_new(f, wide_batch.schema(), None).unwrap();
    pw.write(&wide_batch).unwrap();
    pw.close().unwrap();

    // 1. Build real Milvus V7 Tantivy full-text index in `_stats/text_index.104/`
    let text_stat_dir = seg_dir.join("_stats/text_index.104");
    let body_refs: Vec<Option<&str>> = bodies.iter().map(|s| Some(s.as_str())).collect();
    build_milvus_text_index(&text_stat_dir, "body", &body_refs).unwrap();
    let mut text_stat_paths = Vec::new();
    for entry in std::fs::read_dir(&text_stat_dir).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            text_stat_paths.push(format!("text_index.104/{name}"));
        }
    }
    text_stat_paths.sort();
    let mut stats = HashMap::new();
    stats.insert(
        "text_index.104".to_string(),
        StatRec {
            paths: text_stat_paths,
            metadata: HashMap::new(),
        },
    );

    // 2. Build real Milvus V7 Tantivy scalar INVERTED index on `category` (field 101)
    let mut indexes = Vec::new();
    {
        let inv_build_id = 9500 + seg_id;
        let inv_rel = format!("{inv_build_id}/1");
        let inv_tmp = seg_dir.join("_tmp_inv_build");
        let cat_refs: Vec<Option<&str>> = cats.iter().map(|s| Some(s.as_str())).collect();
        build_milvus_inverted_str_index(&inv_tmp, "category", &cat_refs).unwrap();

        let inv_dir = seg_dir.join("_index").join(&inv_rel);
        std::fs::create_dir_all(&inv_dir).unwrap();
        let mut inv_keys = Vec::new();
        let mut inv_bytes = 0i64;
        for entry in std::fs::read_dir(&inv_tmp).unwrap() {
            let entry = entry.unwrap();
            if entry.path().is_file() {
                let name = entry.file_name().to_string_lossy().to_string();
                let raw = std::fs::read(entry.path()).unwrap();
                let binlog = encode_milvus_index_binlog(&raw, inv_build_id);
                inv_bytes += binlog.len() as i64;
                std::fs::write(inv_dir.join(&name), binlog).unwrap();
                inv_keys.push(name);
            }
        }
        inv_keys.sort();
        let _ = std::fs::remove_dir_all(&inv_tmp);
        indexes.push(IdxRec {
            column_name: "category".into(),
            index_name: "idx_category_inverted".into(),
            index_type: "INVERTED".into(),
            path: inv_rel,
            field_id: 101,
            index_id: 9101,
            build_id: inv_build_id,
            index_version: 1,
            num_rows: num_rows as i64,
            serialized_size: inv_bytes,
            mem_size: inv_bytes,
            current_index_version: 0,
            current_scalar_index_version: 3,
            index_store_path_version: 2,
            index_file_keys: inv_keys,
            properties: HashMap::new(),
        });
    }

    // 3. Build real Knowhere vector indexes into `_index/<build_id>/1/`
    if let Some(kind) = index_kind {
        let base_fp32 = VectorBuffer::Fp32 {
            data: fp32_flat,
            rows: num_rows,
            dim,
        };
        if kind == "DISKANN" {
            let build_id = 8000 + seg_id;
            let rel_dir = format!("{build_id}/1");
            let idx_dir = seg_dir.join("_index").join(&rel_dir);
            std::fs::create_dir_all(&idx_dir).unwrap();

            let stage = seg_dir.join("_tmp_diskann_build");
            std::fs::create_dir_all(&stage).unwrap();
            let data_file = stage.join("raw.bin");
            let prefix = stage.join("seg");
            base_fp32.write_diskann_data_file(&data_file).unwrap();
            let build_params = serde_json::json!({
                "metric_type": "L2",
                "data_path": data_file.to_string_lossy(),
                "index_prefix": prefix.to_string_lossy(),
                "max_degree": 16,
                "search_list_size": 32,
                "pq_code_budget_gb": 0.001,
                "build_dram_budget_gb": 0.5
            })
            .to_string();
            let builder = KnowhereIndex::create("DISKANN", KnowhereDType::Fp32, 0).unwrap();
            builder.build_diskann(&build_params).unwrap();
            let _ = builder.serialize().unwrap();
            drop(builder);

            let mut file_keys = Vec::new();
            let mut total_bytes = 0i64;
            for entry in std::fs::read_dir(&stage).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name().to_string_lossy().to_string();
                if name == "raw.bin" {
                    continue;
                }
                let raw_bytes = std::fs::read(entry.path()).unwrap();
                total_bytes += raw_bytes.len() as i64;
                std::fs::write(idx_dir.join(&name), raw_bytes).unwrap();
                file_keys.push(name);
            }
            file_keys.sort();
            let _ = std::fs::remove_dir_all(&stage);

            let mut props = HashMap::new();
            props.insert("metric_type".to_string(), "L2".to_string());
            indexes.push(IdxRec {
                column_name: "embedding".into(),
                index_name: "idx_diskann".into(),
                index_type: "DISKANN".into(),
                path: rel_dir,
                field_id: 102,
                index_id: 9200,
                build_id,
                index_version: 1,
                num_rows: num_rows as i64,
                serialized_size: total_bytes,
                mem_size: total_bytes,
                current_index_version: milvus_knowhere::index_version_current(),
                current_scalar_index_version: 0,
                index_store_path_version: 2,
                index_file_keys: file_keys,
                properties: props,
            });
        } else {
            let build_params = match kind {
                "HNSW" => r#"{"metric_type":"L2","M":16,"efConstruction":64}"#,
                "IVF_FLAT" => r#"{"metric_type":"L2","nlist":4}"#,
                _ => r#"{"metric_type":"L2"}"#,
            };
            indexes.push(write_mem_knowhere_index(
                &seg_dir,
                8000 + seg_id,
                "embedding",
                102,
                9200,
                kind,
                KnowhereDType::Fp32,
                "L2",
                build_params,
                &base_fp32,
            ));
        }

        // Also build real Knowhere INT8, BIN1, FP16, and BF16 indexes on indexed segments!
        indexes.push(write_mem_knowhere_index(
            &seg_dir,
            8100 + seg_id,
            "i8_vec",
            105,
            9205,
            "HNSW",
            KnowhereDType::Int8,
            "L2",
            r#"{"metric_type":"L2","M":16,"efConstruction":64}"#,
            &VectorBuffer::Int8 {
                data: i8_flat,
                rows: num_rows,
                dim,
            },
        ));
        indexes.push(write_mem_knowhere_index(
            &seg_dir,
            8200 + seg_id,
            "bin_vec",
            106,
            9206,
            "BIN_FLAT",
            KnowhereDType::Bin1,
            "HAMMING",
            r#"{"metric_type":"HAMMING"}"#,
            &VectorBuffer::Bin1 {
                data: bin_flat,
                rows: num_rows,
                dim_bits: 64,
            },
        ));
        indexes.push(write_mem_knowhere_index(
            &seg_dir,
            8300 + seg_id,
            "fp16_vec",
            107,
            9207,
            "HNSW",
            KnowhereDType::Fp16,
            "L2",
            r#"{"metric_type":"L2","M":16,"efConstruction":64}"#,
            &VectorBuffer::Fp16 {
                data: fp16_flat,
                rows: num_rows,
                dim,
            },
        ));
        indexes.push(write_mem_knowhere_index(
            &seg_dir,
            8400 + seg_id,
            "bf16_vec",
            108,
            9208,
            "HNSW",
            KnowhereDType::Bf16,
            "L2",
            r#"{"metric_type":"L2","M":16,"efConstruction":64}"#,
            &VectorBuffer::Bf16 {
                data: bf16_flat,
                rows: num_rows,
                dim,
            },
        ));
    }

    let m_schema = AvroSchema::parse_str(STORAGE_V3_MANIFEST_WITH_STATS_AVRO_SCHEMA).unwrap();
    let mut mw = AvroWriter::new(&m_schema, Vec::new());
    mw.append_ser(MRec {
        column_groups: vec![
            CgRec {
                columns: vec!["0", "1", "100", "101"],
                format: "vortex",
                files: vec![FRec {
                    path: "scalars.vortex",
                    start_index: Some(0),
                    end_index: Some(num_rows as i64),
                    properties: HashMap::new(),
                }],
            },
            CgRec {
                columns: vec!["102", "103", "104", "105", "106", "107", "108"],
                format: "parquet",
                files: vec![FRec {
                    path: "wide.parquet",
                    start_index: Some(0),
                    end_index: Some(num_rows as i64),
                    properties: HashMap::new(),
                }],
            },
        ],
        delta_logs: vec![],
        stats,
        indexes,
    })
    .unwrap();
    std::fs::write(
        seg_dir.join("_metadata/manifest-1.avro"),
        mw.into_inner().unwrap(),
    )
    .unwrap();
}

fn main() {
    let root = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/demo_indexed_snap".to_string()),
    );
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("snapshots/200/metadata")).unwrap();
    std::fs::create_dir_all(root.join("snapshots/200/manifests/1")).unwrap();
    std::fs::create_dir_all(root.join("files/delta_log/200")).unwrap();

    let dim = 16;
    write_segment(&root, 3001, 0, 64, dim, Some("HNSW"));
    write_segment(&root, 3002, 64, 64, dim, Some("IVF_FLAT"));
    write_segment(&root, 3003, 128, 128, dim, Some("DISKANN"));
    write_segment(&root, 3004, 256, 44, dim, None);

    // Collection-level L0 tombstone deleting id=10 and id=150 (ts=200 > 100)
    let delta_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("pk", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![10i64, 150i64])),
            Arc::new(Int64Array::from(vec![200i64, 200i64])),
        ],
    )
    .unwrap();
    let df = File::create(root.join("files/delta_log/200/l0_0.parquet")).unwrap();
    let mut dw = ArrowWriter::try_new(df, delta_batch.schema(), None).unwrap();
    dw.write(&delta_batch).unwrap();
    dw.close().unwrap();

    let s_schema = AvroSchema::parse_str(SNAPSHOT_SEGMENT_OCF_SCHEMA).unwrap();
    for (seg_id, level, rows, deltas) in [
        (3001i64, 2i64, 64i64, vec![]),
        (3002, 2, 64, vec![]),
        (3003, 2, 128, vec![]),
        (3004, 2, 44, vec![]),
        (
            4001,
            1,
            0,
            vec![FbRec {
                field_id: 100,
                binlogs: vec![BlRec {
                    log_path: "files/delta_log/200/l0_0.parquet",
                }],
            }],
        ),
    ] {
        let mut sw = AvroWriter::new(&s_schema, Vec::new());
        sw.append_ser(SegDesc {
            segment_id: seg_id,
            partition_id: if level == 1 { -1 } else { 20 },
            segment_level: level,
            num_of_rows: rows,
            storage_version: 3,
            deltalog_files: deltas,
        })
        .unwrap();
        std::fs::write(
            root.join(format!("snapshots/200/manifests/1/{seg_id}.avro")),
            sw.into_inner().unwrap(),
        )
        .unwrap();
    }

    let meta_path = root.join("snapshots/200/metadata/1.json");
    let meta = serde_json::json!({
        "format_version": 6,
        "manifest_list": [
            "snapshots/200/manifests/1/3001.avro",
            "snapshots/200/manifests/1/3002.avro",
            "snapshots/200/manifests/1/3003.avro",
            "snapshots/200/manifests/1/3004.avro",
            "snapshots/200/manifests/1/4001.avro"
        ],
        "storagev2_manifest_list": [
            { "segment_id": "3001", "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/200/20/3001\"}" },
            { "segment_id": "3002", "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/200/20/3002\"}" },
            { "segment_id": "3003", "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/200/20/3003\"}" },
            { "segment_id": "3004", "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/200/20/3004\"}" }
        ],
        "collection": {
            "db_name": "default",
            "collection_name": "indexed_docs",
            "collection_id": "200",
            "schema": {
                "fields": [
                    { "field_id": "100", "name": "id", "data_type": "Int64", "is_primary_key": true },
                    { "field_id": "101", "name": "category", "data_type": "VarChar" },
                    { "field_id": "102", "name": "embedding", "data_type": "FloatVector", "type_params": [{"key": "dim", "value": "16"}] },
                    { "field_id": "103", "name": "title", "data_type": "VarChar" },
                    { "field_id": "104", "name": "body", "data_type": "VarChar" },
                    { "field_id": "105", "name": "i8_vec", "data_type": "Int8Vector", "type_params": [{"key": "dim", "value": "16"}] },
                    { "field_id": "106", "name": "bin_vec", "data_type": "BinaryVector", "type_params": [{"key": "dim", "value": "64"}] },
                    { "field_id": "107", "name": "fp16_vec", "data_type": "Float16Vector", "type_params": [{"key": "dim", "value": "16"}] },
                    { "field_id": "108", "name": "bf16_vec", "data_type": "BFloat16Vector", "type_params": [{"key": "dim", "value": "16"}] }
                ]
            }
        }
    });
    std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    println!("Generated indexed StorageV3 snapshot at {}", meta_path.display());
}
