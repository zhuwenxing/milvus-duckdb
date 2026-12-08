//! Generates an authentic Milvus 3.0 StorageV3 Snapshot v6 OCF fixture using
//! real Milvus physical `field_id` column names (`"0"`, `"1"`, `"100"`..`"107"`):
//! - Vortex v2 (`milvus.v2_zoned_row_group`) scalar + `List<Utf8>` + `Timestamptz`
//! - Parquet `FixedSizeBinary` FloatVector(4) + `SparseFloatVector` + `TEXT` inline/external `.vx` LOB + `$meta` JSON
//! - Schema evolution column (`evolved_col`, field 106) absent on disk with `default_value`
//! - Collection-level L0 Parquet tombstone

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use apache_avro::{Schema as AvroSchema, Writer as AvroWriter};
use arrow_array::builder::{FixedSizeBinaryBuilder, ListBuilder, StringBuilder};
use arrow_array::{BinaryArray, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use milvus_reader_core::manifest::STORAGE_V3_MANIFEST_AVRO_SCHEMA;
use milvus_reader_core::{
    SNAPSHOT_SEGMENT_OCF_SCHEMA, encode_external_lob_ref, encode_inline_lob,
};
use milvus_vortex_layout::{VORTEX_SESSION, build_row_group_strategy};
use parquet::arrow::ArrowWriter;
use serde::Serialize;
use uuid::Uuid;
use vortex::array::ArrayRef as VortexArrayRef;
use vortex::array::arrow::FromArrowArray;
use vortex::expr::stats::Stat;
use vortex::file::VortexWriteOptions;

#[derive(Serialize)]
struct MRec<'a> {
    column_groups: Vec<CgRec<'a>>,
    delta_logs: Vec<DRec<'a>>,
    indexes: Vec<()>,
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

async fn write_vortex_v2(path: &Path, batch: &RecordBatch) {
    let v_arr = VortexArrayRef::from_arrow(batch.clone(), false).unwrap();
    let stats = Arc::from([Stat::Min, Stat::Max, Stat::NullCount]);
    let mut buf = Vec::new();
    VortexWriteOptions::new(VORTEX_SESSION.clone())
        .with_strategy(build_row_group_strategy(2, true, stats, false))
        .write(&mut buf, v_arr.to_array_stream())
        .await
        .unwrap();
    std::fs::write(path, buf).unwrap();
}

async fn write_segment(root: &Path, seg_id: i64, ids: Vec<i64>, cats: Vec<&str>, lob_uuid: Uuid) {
    let seg_dir = root.join(format!("files/insert_log/100/10/{seg_id}"));
    std::fs::create_dir_all(seg_dir.join("_metadata")).unwrap();
    std::fs::create_dir_all(seg_dir.join("_data")).unwrap();
    let n = ids.len();

    // Column group 0 (Vortex v2): system "0", "1" + "100"(id), "108"(category), "103"(timestamptz us)
    let scalar_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("0", DataType::Int64, false),
            Field::new("1", DataType::Int64, false),
            Field::new("100", DataType::Int64, false),
            Field::new("108", DataType::Utf8, false),
            Field::new("103", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(ids.iter().map(|i| 5000 + i).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(vec![100i64; n])),
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(StringArray::from(cats)),
            Arc::new(Int64Array::from(
                ids.iter()
                    .map(|&i| 1_700_000_000_000_000i64 + i * 1_000_000)
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    write_vortex_v2(&seg_dir.join("_data/scalars.vortex"), &scalar_batch).await;

    // Column group 1 (Parquet):
    // "101" = FloatVector(4) as FixedSizeBinary(16)
    // "102" = SparseFloatVector as Binary (u32 LE, f32 LE)
    // "104" = TEXT LOB (even ids inline, odd ids external .vx reference)
    // "105" = $meta JSON
    // "107" = tags List<Utf8>
    let mut vec_fb = FixedSizeBinaryBuilder::with_capacity(n, 16);
    let mut sparse_rows: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut lob_rows: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut json_rows: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut tags_builder = ListBuilder::new(StringBuilder::new());

    for &id in &ids {
        let mut vb = Vec::with_capacity(16);
        for val in [id as f32, 1.0f32, 2.0f32, 3.0f32] {
            vb.extend_from_slice(&val.to_le_bytes());
        }
        vec_fb.append_value(&vb).unwrap();

        let mut sp = Vec::new();
        sp.extend_from_slice(&1u32.to_le_bytes());
        sp.extend_from_slice(&(id as f32).to_le_bytes());
        sp.extend_from_slice(&5u32.to_le_bytes());
        sp.extend_from_slice(&2.0f32.to_le_bytes());
        sparse_rows.push(sp);

        if id % 2 == 0 {
            lob_rows.push(encode_inline_lob(&format!("inline_doc_{id}")));
        } else {
            lob_rows.push(encode_external_lob_ref(lob_uuid, (id % 2) as i32).to_vec());
        }

        json_rows.push(format!(r#"{{"src":"seg_{seg_id}","rank_hint":{id}}}"#).into_bytes());

        tags_builder.values().append_value(format!("t{id}"));
        tags_builder.values().append_value("milvus3");
        tags_builder.append(true);
    }

    let wide_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("101", DataType::FixedSizeBinary(16), false),
            Field::new("102", DataType::Binary, false),
            Field::new("104", DataType::Binary, false),
            Field::new("105", DataType::Binary, false),
            Field::new(
                "107",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
        ])),
        vec![
            Arc::new(vec_fb.finish()),
            Arc::new(BinaryArray::from(
                sparse_rows.iter().map(|v| v.as_slice()).collect::<Vec<_>>(),
            )),
            Arc::new(BinaryArray::from(
                lob_rows.iter().map(|v| v.as_slice()).collect::<Vec<_>>(),
            )),
            Arc::new(BinaryArray::from(
                json_rows.iter().map(|v| v.as_slice()).collect::<Vec<_>>(),
            )),
            Arc::new(tags_builder.finish()),
        ],
    )
    .unwrap();
    let f = File::create(seg_dir.join("_data/wide.parquet")).unwrap();
    let mut pw = ArrowWriter::try_new(f, wide_batch.schema(), None).unwrap();
    pw.write(&wide_batch).unwrap();
    pw.close().unwrap();

    let m_schema = AvroSchema::parse_str(STORAGE_V3_MANIFEST_AVRO_SCHEMA).unwrap();
    let mut mw = AvroWriter::new(&m_schema, Vec::new());
    mw.append_ser(MRec {
        column_groups: vec![
            CgRec {
                columns: vec!["0", "1", "100", "108", "103"],
                format: "vortex",
                files: vec![FRec {
                    path: "scalars.vortex",
                    start_index: Some(0),
                    end_index: Some(n as i64),
                    properties: HashMap::new(),
                }],
            },
            CgRec {
                columns: vec!["101", "102", "104", "105", "107"],
                format: "parquet",
                files: vec![FRec {
                    path: "wide.parquet",
                    start_index: Some(0),
                    end_index: Some(n as i64),
                    properties: HashMap::new(),
                }],
            },
        ],
        delta_logs: vec![],
        indexes: vec![],
    })
    .unwrap();
    std::fs::write(
        seg_dir.join("_metadata/manifest-1.avro"),
        mw.into_inner().unwrap(),
    )
    .unwrap();
}

#[tokio::main]
async fn main() {
    let root = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/demo_snap".to_string()),
    );
    std::fs::create_dir_all(root.join("snapshots/100/metadata")).unwrap();
    std::fs::create_dir_all(root.join("snapshots/100/manifests/1")).unwrap();
    std::fs::create_dir_all(root.join("files/delta_log/100")).unwrap();
    std::fs::create_dir_all(root.join("files/insert_log/100/10/lobs/104/_data")).unwrap();

    // Shared external Vortex LOB file for TEXT field 104
    let lob_uuid = Uuid::new_v4();
    let lob_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("val", DataType::Utf8, false)])),
        vec![Arc::new(StringArray::from(vec![
            "ext_lob_payload_0",
            "ext_lob_payload_1_from_vortex",
        ]))],
    )
    .unwrap();
    write_vortex_v2(
        &root.join(format!("files/insert_log/100/10/lobs/104/_data/{lob_uuid}.vx")),
        &lob_batch,
    )
    .await;

    // Two sealed segments: 1001 (ids 0..4) and 1002 (ids 4..8)
    write_segment(&root, 1001, vec![0, 1, 2, 3], vec!["a", "a", "b", "b"], lob_uuid).await;
    write_segment(&root, 1002, vec![4, 5, 6, 7], vec!["b", "c", "c", "c"], lob_uuid).await;

    // Collection-level L0 tombstone deleting pk=5 (ts=105 > 100) and keeping pk=6 (ts=100 == 100)
    let delta_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("pk", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![5i64, 6i64])),
            Arc::new(Int64Array::from(vec![105i64, 100i64])),
        ],
    )
    .unwrap();
    let df = File::create(root.join("files/delta_log/100/l0_0.parquet")).unwrap();
    let mut dw = ArrowWriter::try_new(df, delta_batch.schema(), None).unwrap();
    dw.write(&delta_batch).unwrap();
    dw.close().unwrap();

    let s_schema = AvroSchema::parse_str(SNAPSHOT_SEGMENT_OCF_SCHEMA).unwrap();
    for (seg_id, level, rows, deltas) in [
        (1001i64, 2i64, 4i64, vec![]),
        (1002, 2, 4, vec![]),
        (
            2001,
            1,
            0,
            vec![FbRec {
                field_id: 100,
                binlogs: vec![BlRec {
                    log_path: "files/delta_log/100/l0_0.parquet",
                }],
            }],
        ),
    ] {
        let mut sw = AvroWriter::new(&s_schema, Vec::new());
        sw.append_ser(SegDesc {
            segment_id: seg_id,
            partition_id: if level == 1 { -1 } else { 10 },
            segment_level: level,
            num_of_rows: rows,
            storage_version: 3,
            deltalog_files: deltas,
        })
        .unwrap();
        std::fs::write(
            root.join(format!("snapshots/100/manifests/1/{seg_id}.avro")),
            sw.into_inner().unwrap(),
        )
        .unwrap();
    }

    let meta_path = root.join("snapshots/100/metadata/1.json");
    let meta = serde_json::json!({
        "format_version": 6,
        "manifest_list": [
            "snapshots/100/manifests/1/1001.avro",
            "snapshots/100/manifests/1/1002.avro",
            "snapshots/100/manifests/1/2001.avro"
        ],
        "storagev2_manifest_list": [
            { "segment_id": "1001", "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/100/10/1001\"}" },
            { "segment_id": "1002", "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/100/10/1002\"}" }
        ],
        "collection": {
            "db_name": "default",
            "collection_name": "docs",
            "collection_id": "100",
            "schema": {
                "fields": [
                    { "field_id": "100", "name": "id", "data_type": "Int64", "is_primary_key": true },
                    { "field_id": "108", "name": "category", "data_type": "VarChar" },
                    { "field_id": "101", "name": "vec", "data_type": "FloatVector", "type_params": [{"key": "dim", "value": "4"}] },
                    { "field_id": "102", "name": "sparse", "data_type": "SparseFloatVector" },
                    { "field_id": "103", "name": "created_at", "data_type": "Timestamptz" },
                    { "field_id": "104", "name": "doc_text", "data_type": "Text" },
                    { "field_id": "105", "name": "$meta", "data_type": "JSON", "is_dynamic": true },
                    { "field_id": "107", "name": "tags", "data_type": "Array", "element_type": "VarChar" },
                    { "field_id": "106", "name": "evolved_col", "data_type": "VarChar", "nullable": true, "default_value": { "string_data": "v3_default" } }
                ]
            }
        }
    });
    std::fs::write(&meta_path, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    println!("Generated full Milvus 3.0 Snapshot v6 OCF fixture at {}", meta_path.display());
}
