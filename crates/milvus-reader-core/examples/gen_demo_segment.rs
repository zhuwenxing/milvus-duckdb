//! Generates a realistic Milvus 3.0 StorageV3 mixed segment (Vortex v2
//! `milvus.v2_zoned_row_group` scalar column group + Parquet `FLOAT[4]` vector
//! column group + `_delta/` tombstone) for end-to-end DuckDB 2.0.1 SQL smoke testing.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use apache_avro::{Schema as AvroSchema, Writer as AvroWriter};
use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use milvus_reader_core::manifest::STORAGE_V3_MANIFEST_AVRO_SCHEMA;
use milvus_vortex_layout::{VORTEX_SESSION, build_row_group_strategy};
use parquet::arrow::ArrowWriter;
use serde::Serialize;
use vortex::array::ArrayRef as VortexArrayRef;
use vortex::array::arrow::FromArrowArray;
use vortex::expr::stats::Stat;
use vortex::file::VortexWriteOptions;

#[derive(Serialize)]
struct ManifestRec<'a> {
    column_groups: Vec<CgRec<'a>>,
    delta_logs: Vec<DeltaRec<'a>>,
    indexes: Vec<()>,
}
#[derive(Serialize)]
struct CgRec<'a> {
    columns: Vec<&'a str>,
    format: &'a str,
    files: Vec<FileRec<'a>>,
}
#[derive(Serialize)]
struct FileRec<'a> {
    path: &'a str,
    start_index: Option<i64>,
    end_index: Option<i64>,
    properties: HashMap<String, String>,
}
#[derive(Serialize)]
struct DeltaRec<'a> {
    path: &'a str,
    num_entries: i64,
}

#[tokio::main]
async fn main() {
    let out_dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "/tmp/milvus_demo_seg".to_string()),
    );
    std::fs::create_dir_all(out_dir.join("_metadata")).unwrap();
    std::fs::create_dir_all(out_dir.join("_data")).unwrap();
    std::fs::create_dir_all(out_dir.join("_delta")).unwrap();

    // 1. Vortex v2 scalar column group (milvus.v2_zoned_row_group)
    let scalar_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let scalar_batch = RecordBatch::try_new(
        scalar_schema,
        vec![
            Arc::new(Int64Array::from((0..12i64).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(vec![100i64; 12])),
            Arc::new(StringArray::from(vec![
                "a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c",
            ])),
        ],
    )
    .unwrap();
    let vortex_arr = VortexArrayRef::from_arrow(scalar_batch, false).unwrap();
    let stats = Arc::from([
        Stat::Min,
        Stat::Max,
        Stat::NullCount,
        Stat::UncompressedSizeInBytes,
    ]);
    let strategy = build_row_group_strategy(4, true, stats, false);
    let mut buf = Vec::new();
    VortexWriteOptions::new(VORTEX_SESSION.clone())
        .with_strategy(strategy)
        .write(&mut buf, vortex_arr.to_array_stream())
        .await
        .unwrap();
    std::fs::write(out_dir.join("_data/scalars.vortex"), buf).unwrap();

    // 2. Parquet vector column group (FLOAT[4])
    let values: Vec<f32> = (0..12).flat_map(|i| [i as f32, 1.0, 2.0, 3.0]).collect();
    let vec_arr = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        4,
        Arc::new(Float32Array::from(values)),
        None,
    )
    .unwrap();
    let vec_schema = Arc::new(Schema::new(vec![Field::new(
        "vec",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 4),
        false,
    )]));
    let vec_batch = RecordBatch::try_new(vec_schema, vec![Arc::new(vec_arr)]).unwrap();
    let f = File::create(out_dir.join("_data/vectors.parquet")).unwrap();
    let mut pw = ArrowWriter::try_new(f, vec_batch.schema(), None).unwrap();
    pw.write(&vec_batch).unwrap();
    pw.close().unwrap();

    // 3. StorageV3 _delta tombstone (pk=9 deleted at ts=101; pk=10 kept at ts=100)
    let delta_schema = Arc::new(Schema::new(vec![
        Field::new("pk", DataType::Int64, false),
        Field::new("ts", DataType::Int64, false),
    ]));
    let delta_batch = RecordBatch::try_new(
        delta_schema,
        vec![
            Arc::new(Int64Array::from(vec![9i64, 10i64])),
            Arc::new(Int64Array::from(vec![101i64, 100i64])),
        ],
    )
    .unwrap();
    let df = File::create(out_dir.join("_delta/delta_0.parquet")).unwrap();
    let mut dw = ArrowWriter::try_new(df, delta_batch.schema(), None).unwrap();
    dw.write(&delta_batch).unwrap();
    dw.close().unwrap();

    // 4. StorageV3 Avro OCF manifest
    let schema = AvroSchema::parse_str(STORAGE_V3_MANIFEST_AVRO_SCHEMA).unwrap();
    let mut aw = AvroWriter::new(&schema, Vec::new());
    aw.append_ser(ManifestRec {
        column_groups: vec![
            CgRec {
                columns: vec!["id", "ts", "category"],
                format: "vortex",
                files: vec![FileRec {
                    path: "scalars.vortex",
                    start_index: Some(0),
                    end_index: Some(12),
                    properties: HashMap::new(),
                }],
            },
            CgRec {
                columns: vec!["vec"],
                format: "parquet",
                files: vec![FileRec {
                    path: "vectors.parquet",
                    start_index: Some(0),
                    end_index: Some(12),
                    properties: HashMap::new(),
                }],
            },
        ],
        delta_logs: vec![DeltaRec {
            path: "delta_0.parquet",
            num_entries: 2,
        }],
        indexes: vec![],
    })
    .unwrap();
    std::fs::write(
        out_dir.join("_metadata/manifest-1.avro"),
        aw.into_inner().unwrap(),
    )
    .unwrap();
    println!("Generated StorageV3 demo segment at {}", out_dir.display());
}
