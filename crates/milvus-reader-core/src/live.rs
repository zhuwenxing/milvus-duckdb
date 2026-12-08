//! Live Milvus 3.0 Control Plane integration (`LiveMilvusResolver` & RAII `SnapshotLease`).
//!
//! Speaks Milvus 3.0 RESTful v2 Snapshot APIs (verified against `handler_v2.go` &
//! `snapshot_handler_v2.go`):
//! - `POST /v2/vectordb/snapshots/create`   (ephemeral on-demand snapshot if none specified)
//! - `POST /v2/vectordb/snapshots/pin`      (acquire GC/compaction protection lease)
//! - `POST /v2/vectordb/snapshots/describe` (resolve authoritative `s3Location` metadata URI)
//! - `POST /v2/vectordb/snapshots/unpin`    (released automatically on `SnapshotLease::drop`)
//! - `POST /v2/vectordb/snapshots/drop`     (drops ephemeral snapshot automatically on `drop`)

use std::sync::atomic::{AtomicBool, Ordering};

use reqwest::Client;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::catalog::{CollectionSnapshot, SnapshotOcfResolver};
use crate::error::{Error, Result};
use crate::io::{StorageClient, StorageOptions};

/// Connection & lease configuration for live Milvus 3.0 On-Demand cold scans.
#[derive(Debug, Clone)]
pub struct LiveMilvusConfig {
    /// Milvus REST v2 endpoint (e.g. `http://127.0.0.1:19530`).
    pub endpoint: String,
    pub db_name: String,
    pub collection_name: String,
    /// Optional existing snapshot name. When `None`, an ephemeral snapshot is
    /// created for the scan and automatically dropped when the lease ends.
    pub snapshot_name: Option<String>,
    /// Optional Bearer auth token (`user:password` or API key).
    pub token: Option<String>,
    /// GC/compaction protection lease TTL in seconds (default 300s).
    pub ttl_seconds: i64,
}

impl LiveMilvusConfig {
    pub fn new(endpoint: impl Into<String>, collection_name: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            db_name: "default".into(),
            collection_name: collection_name.into(),
            snapshot_name: None,
            token: None,
            ttl_seconds: 300,
        }
    }
}

/// RAII GC-protection lease for a live Milvus 3.0 snapshot scan.
///
/// While alive, Milvus DataCoord will not GC segment files referenced by the
/// snapshot. When dropped (query finished or cancelled), releases the pin and
/// drops any ephemeral snapshot created for this scan.
pub struct SnapshotLease {
    http: Client,
    endpoint: String,
    token: Option<String>,
    db_name: String,
    collection_name: String,
    snapshot_name: String,
    pin_id: String,
    ephemeral: bool,
    released: AtomicBool,
}

impl SnapshotLease {
    pub fn pin_id(&self) -> &str {
        &self.pin_id
    }

    pub fn snapshot_name(&self) -> &str {
        &self.snapshot_name
    }

    /// Explicitly release the lease asynchronously (idempotent).
    pub async fn release(&self) {
        if self.released.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = post_json::<_, serde_json::Value>(
            &self.http,
            &self.endpoint,
            self.token.as_deref(),
            "/v2/vectordb/snapshots/unpin",
            &UnpinSnapshotReq {
                pin_id: self.pin_id.clone(),
            },
        )
        .await;

        if self.ephemeral {
            let _ = post_json::<_, serde_json::Value>(
                &self.http,
                &self.endpoint,
                self.token.as_deref(),
                "/v2/vectordb/snapshots/drop",
                &SnapshotNameReq {
                    db_name: self.db_name.clone(),
                    collection_name: self.collection_name.clone(),
                    snapshot_name: self.snapshot_name.clone(),
                },
            )
            .await;
        }
    }
}

impl Drop for SnapshotLease {
    fn drop(&mut self) {
        if self.released.swap(true, Ordering::SeqCst) {
            return;
        }
        let http = self.http.clone();
        let endpoint = self.endpoint.clone();
        let token = self.token.clone();
        let db_name = self.db_name.clone();
        let collection_name = self.collection_name.clone();
        let snapshot_name = self.snapshot_name.clone();
        let pin_id = self.pin_id.clone();
        let ephemeral = self.ephemeral;

        // Best-effort async cleanup on the shared Tokio runtime; TTL guarantees
        // server-side expiration even if the host process terminates abruptly.
        milvus_vortex_layout::TOKIO_RT.spawn(async move {
            let _ = post_json::<_, serde_json::Value>(
                &http,
                &endpoint,
                token.as_deref(),
                "/v2/vectordb/snapshots/unpin",
                &UnpinSnapshotReq { pin_id },
            )
            .await;
            if ephemeral {
                let _ = post_json::<_, serde_json::Value>(
                    &http,
                    &endpoint,
                    token.as_deref(),
                    "/v2/vectordb/snapshots/drop",
                    &SnapshotNameReq {
                        db_name,
                        collection_name,
                        snapshot_name,
                    },
                )
                .await;
            }
        });
    }
}

/// Resolves a live Milvus 3.0 collection into a GC-pinned [`CollectionSnapshot`]
/// ready for direct StorageV3 object-storage scanning (bypassing QueryNodes).
pub struct LiveMilvusResolver;

impl LiveMilvusResolver {
    pub async fn resolve_with_lease(
        cfg: &LiveMilvusConfig,
        storage_opts: &StorageOptions,
    ) -> Result<(StorageClient, CollectionSnapshot, SnapshotLease)> {
        let endpoint = cfg.endpoint.trim().trim_end_matches('/').to_string();
        if endpoint.is_empty() {
            return Err(Error::InvalidArgument("Milvus endpoint cannot be empty".into()));
        }
        let http = Client::builder().build()?;

        let (snapshot_name, ephemeral) = match &cfg.snapshot_name {
            Some(name) if !name.is_empty() => (name.clone(), false),
            _ => {
                let name = format!("__duckdb_ondemand_{}", Uuid::new_v4().simple());
                post_json::<_, serde_json::Value>(
                    &http,
                    &endpoint,
                    cfg.token.as_deref(),
                    "/v2/vectordb/snapshots/create",
                    &CreateSnapshotReq {
                        db_name: cfg.db_name.clone(),
                        collection_name: cfg.collection_name.clone(),
                        snapshot_name: name.clone(),
                        description: "ephemeral on-demand DuckDB scan".into(),
                        compaction_protection_seconds: cfg.ttl_seconds.max(60),
                    },
                )
                .await?;
                (name, true)
            }
        };

        // Acquire GC pin BEFORE describing/reading files so DataCoord cannot reclaim them.
        let pin_resp: PinSnapshotDataResp = match post_json(
            &http,
            &endpoint,
            cfg.token.as_deref(),
            "/v2/vectordb/snapshots/pin",
            &PinSnapshotReq {
                db_name: cfg.db_name.clone(),
                collection_name: cfg.collection_name.clone(),
                snapshot_name: snapshot_name.clone(),
                ttl_seconds: cfg.ttl_seconds.max(60),
            },
        )
        .await
        {
            Ok(resp) => resp,
            Err(err) => {
                if ephemeral {
                    let _ = post_json::<_, serde_json::Value>(
                        &http,
                        &endpoint,
                        cfg.token.as_deref(),
                        "/v2/vectordb/snapshots/drop",
                        &SnapshotNameReq {
                            db_name: cfg.db_name.clone(),
                            collection_name: cfg.collection_name.clone(),
                            snapshot_name,
                        },
                    )
                    .await;
                }
                return Err(err);
            }
        };

        let lease = SnapshotLease {
            http: http.clone(),
            endpoint: endpoint.clone(),
            token: cfg.token.clone(),
            db_name: cfg.db_name.clone(),
            collection_name: cfg.collection_name.clone(),
            snapshot_name: snapshot_name.clone(),
            pin_id: pin_resp.pin_id,
            ephemeral,
            released: AtomicBool::new(false),
        };

        let desc: DescribeSnapshotResp = post_json(
            &http,
            &endpoint,
            cfg.token.as_deref(),
            "/v2/vectordb/snapshots/describe",
            &SnapshotNameReq {
                db_name: cfg.db_name.clone(),
                collection_name: cfg.collection_name.clone(),
                snapshot_name,
            },
        )
        .await?;

        let metadata_uri = desc
            .snapshot_metadata_uri
            .or(desc.s3_location)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::ControlPlane(
                    "DescribeSnapshot returned neither snapshotMetadataURI nor s3Location".into(),
                )
            })?;

        let (client, snapshot) =
            SnapshotOcfResolver::load_from_metadata_uri(&metadata_uri, storage_opts).await?;

        Ok((client, snapshot, lease))
    }
}

// --- Milvus 3.0 REST v2 wire types ---

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CreateSnapshotReq {
    db_name: String,
    collection_name: String,
    snapshot_name: String,
    description: String,
    compaction_protection_seconds: i64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SnapshotNameReq {
    db_name: String,
    collection_name: String,
    snapshot_name: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PinSnapshotReq {
    db_name: String,
    collection_name: String,
    snapshot_name: String,
    ttl_seconds: i64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct UnpinSnapshotReq {
    pin_id: String,
}

#[derive(Deserialize)]
struct RestEnvelope<T> {
    code: i64,
    #[serde(default)]
    message: Option<String>,
    data: Option<T>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PinSnapshotDataResp {
    #[serde(deserialize_with = "deserialize_string_or_int")]
    pin_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DescribeSnapshotResp {
    #[serde(default)]
    s3_location: Option<String>,
    #[serde(default, rename = "snapshotMetadataURI")]
    snapshot_metadata_uri: Option<String>,
}

fn deserialize_string_or_int<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<String, D::Error> {
    struct V;
    impl serde::de::Visitor<'_> for V {
        type Value = String;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("string or integer")
        }
        fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
        fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
        fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<String, E> {
            Ok(v.to_string())
        }
    }
    d.deserialize_any(V)
}

async fn post_json<Req: Serialize, Resp: for<'de> Deserialize<'de>>(
    http: &Client,
    endpoint: &str,
    token: Option<&str>,
    path: &str,
    body: &Req,
) -> Result<Resp> {
    let url = format!("{endpoint}{path}");
    let mut req = http.post(&url).json(body);
    if let Some(tok) = token
        && !tok.is_empty()
    {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(Error::ControlPlane(format!(
            "Milvus REST {path} returned HTTP {status}: {text}"
        )));
    }
    let envelope: RestEnvelope<Resp> = resp.json().await?;
    if envelope.code != 0 {
        return Err(Error::ControlPlane(format!(
            "Milvus REST {path} failed (code={}): {}",
            envelope.code,
            envelope.message.unwrap_or_default()
        )));
    }
    envelope.data.ok_or_else(|| {
        Error::ControlPlane(format!("Milvus REST {path} succeeded but omitted data field"))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::File;
    use std::sync::{Arc, Mutex};

    use apache_avro::{Schema as AvroSchema, Writer as AvroWriter};
    use arrow_array::cast::AsArray;
    use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use milvus_vortex_layout::{VORTEX_SESSION, build_row_group_strategy};
    use parquet::arrow::ArrowWriter;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use vortex::array::ArrayRef as VortexArrayRef;
    use vortex::array::arrow::FromArrowArray;
    use vortex::expr::stats::Stat;
    use vortex::file::VortexWriteOptions;

    use super::*;
    use crate::catalog::SNAPSHOT_SEGMENT_OCF_SCHEMA;
    use crate::manifest::{STORAGE_V3_MANIFEST_AVRO_SCHEMA, StorageV3Manifest};
    use crate::segment::{SegmentScanOptions, TwoPhaseSegmentReader};

    #[tokio::test]
    async fn live_milvus_ephemeral_snapshot_pin_scan_unpin_drop_lifecycle() {
        // 1. Build a realistic 2-segment + 1-L0 Milvus 3.0 Snapshot OCF directory.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("snapshots/100/metadata")).unwrap();
        std::fs::create_dir_all(root.join("snapshots/100/manifests/1")).unwrap();
        std::fs::create_dir_all(root.join("files/insert_log/100/10/1001/_metadata")).unwrap();
        std::fs::create_dir_all(root.join("files/insert_log/100/10/1001/_data")).unwrap();
        std::fs::create_dir_all(root.join("files/delta_log/100")).unwrap();

        // Segment 1001: Vortex v2 scalar + Parquet vector
        let scalar_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let scalar_batch = RecordBatch::try_new(
            scalar_schema,
            vec![
                Arc::new(Int64Array::from(vec![1i64, 2, 3, 4])),
                Arc::new(Int64Array::from(vec![50i64, 50, 50, 50])),
                Arc::new(StringArray::from(vec!["x", "y", "x", "z"])),
            ],
        )
        .unwrap();
        let v_arr = VortexArrayRef::from_arrow(scalar_batch, false).unwrap();
        let stats = Arc::from([Stat::Min, Stat::Max, Stat::NullCount]);
        let mut buf = Vec::new();
        VortexWriteOptions::new(VORTEX_SESSION.clone())
            .with_strategy(build_row_group_strategy(2, true, stats, false))
            .write(&mut buf, v_arr.to_array_stream())
            .await
            .unwrap();
        std::fs::write(
            root.join("files/insert_log/100/10/1001/_data/s.vortex"),
            buf,
        )
        .unwrap();

        let vec_arr = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            2,
            Arc::new(Float32Array::from(vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0])),
            None,
        )
        .unwrap();
        let vec_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 2),
                false,
            )])),
            vec![Arc::new(vec_arr)],
        )
        .unwrap();
        let f = File::create(root.join("files/insert_log/100/10/1001/_data/v.parquet")).unwrap();
        let mut pw = ArrowWriter::try_new(f, vec_batch.schema(), None).unwrap();
        pw.write(&vec_batch).unwrap();
        pw.close().unwrap();

        // L0 delta deleting pk=2 at ts=60
        let delta_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("pk", DataType::Int64, false),
                Field::new("ts", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![2i64])),
                Arc::new(Int64Array::from(vec![60i64])),
            ],
        )
        .unwrap();
        let df = File::create(root.join("files/delta_log/100/l0.parquet")).unwrap();
        let mut dw = ArrowWriter::try_new(df, delta_batch.schema(), None).unwrap();
        dw.write(&delta_batch).unwrap();
        dw.close().unwrap();

        // StorageV3 manifest for segment 1001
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
        let m_schema = AvroSchema::parse_str(STORAGE_V3_MANIFEST_AVRO_SCHEMA).unwrap();
        let mut mw = AvroWriter::new(&m_schema, Vec::new());
        mw.append_ser(MRec {
            column_groups: vec![
                CgRec {
                    columns: vec!["id", "ts", "tag"],
                    format: "vortex",
                    files: vec![FRec {
                        path: "s.vortex",
                        start_index: Some(0),
                        end_index: Some(4),
                        properties: HashMap::new(),
                    }],
                },
                CgRec {
                    columns: vec!["vec"],
                    format: "parquet",
                    files: vec![FRec {
                        path: "v.parquet",
                        start_index: Some(0),
                        end_index: Some(4),
                        properties: HashMap::new(),
                    }],
                },
            ],
            delta_logs: vec![],
            indexes: vec![],
        })
        .unwrap();
        std::fs::write(
            root.join("files/insert_log/100/10/1001/_metadata/manifest-1.avro"),
            mw.into_inner().unwrap(),
        )
        .unwrap();

        // Snapshot v6 OCF segment manifests (segment 1001 + L0 segment 2001)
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
        let s_schema = AvroSchema::parse_str(SNAPSHOT_SEGMENT_OCF_SCHEMA).unwrap();
        let mut sw1 = AvroWriter::new(&s_schema, Vec::new());
        sw1.append_ser(SegDesc {
            segment_id: 1001,
            partition_id: 10,
            segment_level: 2,
            num_of_rows: 4,
            storage_version: 3,
            deltalog_files: vec![],
        })
        .unwrap();
        std::fs::write(
            root.join("snapshots/100/manifests/1/1001.avro"),
            sw1.into_inner().unwrap(),
        )
        .unwrap();

        let mut sw2 = AvroWriter::new(&s_schema, Vec::new());
        sw2.append_ser(SegDesc {
            segment_id: 2001,
            partition_id: -1,
            segment_level: 1,
            num_of_rows: 0,
            storage_version: 3,
            deltalog_files: vec![FbRec {
                field_id: 100,
                binlogs: vec![BlRec {
                    log_path: "files/delta_log/100/l0.parquet",
                }],
            }],
        })
        .unwrap();
        std::fs::write(
            root.join("snapshots/100/manifests/1/2001.avro"),
            sw2.into_inner().unwrap(),
        )
        .unwrap();

        let meta_path = root.join("snapshots/100/metadata/1.json");
        let meta_json = serde_json::json!({
            "format_version": 6,
            "manifest_list": [
                "snapshots/100/manifests/1/1001.avro",
                "snapshots/100/manifests/1/2001.avro"
            ],
            "storagev2_manifest_list": [
                {
                    "segment_id": "1001",
                    "manifest": "{\"ver\":1,\"base_path\":\"files/insert_log/100/10/1001\"}"
                }
            ],
            "collection": {
                "db_name": "default",
                "collection_name": "docs",
                "collection_id": "100",
                "schema": { "fields": [{ "name": "id", "is_primary_key": true }] }
            }
        });
        std::fs::write(&meta_path, serde_json::to_vec(&meta_json).unwrap()).unwrap();

        // 2. Spin up an in-process mock Milvus 3.0 REST v2 server recording call order.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let calls: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let calls_srv = Arc::clone(&calls);
        let meta_uri = meta_path.to_string_lossy().into_owned();

        let server = tokio::spawn(async move {
            for _ in 0..5 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let path = req_str
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("")
                    .to_string();
                calls_srv.lock().unwrap().push(path.clone());

                let body = match path.as_str() {
                    "/v2/vectordb/snapshots/create" => r#"{"code":0,"data":{}}"#.to_string(),
                    "/v2/vectordb/snapshots/pin" => {
                        r#"{"code":0,"data":{"pinId":"777888"}}"#.to_string()
                    }
                    "/v2/vectordb/snapshots/describe" => serde_json::json!({
                        "code": 0,
                        "data": {
                            "snapshotName": "demo",
                            "collectionName": "docs",
                            "s3Location": meta_uri
                        }
                    })
                    .to_string(),
                    "/v2/vectordb/snapshots/unpin" => r#"{"code":0,"data":{}}"#.to_string(),
                    "/v2/vectordb/snapshots/drop" => r#"{"code":0,"data":{}}"#.to_string(),
                    _ => r#"{"code":1,"message":"unexpected path"}"#.to_string(),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        // 3. Resolve live collection -> scan StorageV3 directly -> release lease!
        let cfg = LiveMilvusConfig::new(format!("http://{addr}"), "docs");
        let (client, snap, lease) =
            LiveMilvusResolver::resolve_with_lease(&cfg, &StorageOptions::default())
                .await
                .expect("resolve live Milvus snapshot");

        assert_eq!(lease.pin_id(), "777888");
        assert_eq!(snap.segments.len(), 1);
        assert_eq!(snap.collection_l0_deltalogs.len(), 1);

        let seg = &snap.segments[0];
        let manifest = StorageV3Manifest::load(&client, &seg.manifest_base_path, seg.manifest_version)
            .await
            .unwrap();
        let reader = TwoPhaseSegmentReader::open(&client, manifest, &snap.collection_l0_deltalogs)
            .await
            .unwrap();
        let (batches, _) = reader
            .scan(&SegmentScanOptions {
                projection: Some(vec!["id".into(), "vec".into()]),
                apply_deletes: true,
                pk_column: snap.pk_column.clone(),
                ts_column: Some("ts".into()),
                ..Default::default()
            })
            .await
            .unwrap();

        let ids: Vec<i64> = batches[0]
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>()
            .values()
            .to_vec();
        assert_eq!(ids, vec![1, 3, 4], "L0 tombstone should delete pk=2");

        lease.release().await;
        server.await.unwrap();

        let recorded = calls.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                "/v2/vectordb/snapshots/create",
                "/v2/vectordb/snapshots/pin",
                "/v2/vectordb/snapshots/describe",
                "/v2/vectordb/snapshots/unpin",
                "/v2/vectordb/snapshots/drop",
            ]
        );
    }
}
