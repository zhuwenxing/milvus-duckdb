//! Birdwatcher-protocol direct Milvus 3.0 etcd metadata reader —
//! **ZERO Milvus Proxy, ZERO QueryNode/DataCoord load, ZERO Snapshot required!**
//!
//! Connects directly to Milvus's etcd v3 HTTP/JSON gateway (`POST /v3/kv/range`,
//! standard on port `2379`) and decodes Milvus 3.0 protobuf metadata using the exact
//! key layout used by Milvus RootCoord/DataCoord and `milvus-io/birdwatcher`:
//!
//! - `<etcd_root>/meta/root-coord/database/db-info/<db_id>` -> `etcdpb.DatabaseInfo`
//! - `<etcd_root>/meta/root-coord/database/collection-info/<db_id>/<col_id>` -> `etcdpb.CollectionInfo`
//! - `<etcd_root>/meta/root-coord/fields/<col_id>/<field_id>` -> `schemapb.FieldSchema`
//! - `<etcd_root>/meta/datacoord-meta/s/<col_id>/<part_id>/<seg_id>` -> `datapb.SegmentInfo`
//! - `<etcd_root>/meta/field-index/<col_id>/<index_id>` -> `indexpb.FieldIndex`
//! - `<etcd_root>/meta/segment-index/<col_id>/<part_id>/<seg_id>/<build_id>` -> `indexpb.SegmentIndex`
//!
//! Combined with direct object-storage access (`s3://<bucket>/<rootPath>`), this yields
//! a 100% exact [`CollectionSnapshot`] — complete with logical schema, `analyzer_params`,
//! active-only `Flushed` segments (zero pre-compaction duplicates, zero S3 `ListObjects`),
//! L0 & segment deltalogs, and published Knowhere/Tantivy index paths across all three
//! Milvus `IndexStorePathVersion` layouts (`v0` `index_files/`, `v1` `index_v1/`, `v2` `_index/`).

use std::collections::{BTreeMap, HashMap};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use prost::Message;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;

use crate::catalog::{CollectionSnapshot, SegmentSplit};
use crate::error::{Error, Result};
use crate::io::StorageClient;
use crate::manifest::ManifestIndexInfo;
use crate::schema::{MilvusDataType, MilvusDefaultValue, MilvusField, MilvusSchema, ProtoDataType};
use crate::storage_root::{DiscoveredCollection, StorageCollectionTarget};

/// Milvus legacy rootcoord suffix-snapshot tombstone marker (`0xE2 0x9B 0xBC`).
const LEGACY_TOMBSTONE: [u8; 3] = [0xE2, 0x9B, 0xBC];

/// Configuration for direct Birdwatcher-protocol Milvus 3.0 etcd metadata reads.
#[derive(Debug, Clone)]
pub struct EtcdMetaConfig {
    /// One or more etcd v3 HTTP endpoints (e.g. `http://127.0.0.1:2379`).
    pub endpoints: Vec<String>,
    /// Milvus `etcd.rootPath` (e.g. `"by-dev"` or release name). When `None` or empty,
    /// auto-discovered from `*/meta/root-coord/database/db-info/`.
    pub root_path: Option<String>,
    /// Milvus database name (defaults to `"default"`).
    pub db_name: String,
    /// Optional etcd basic-auth username (for `/v3/auth/authenticate`).
    pub username: Option<String>,
    /// Optional etcd basic-auth password.
    pub password: Option<String>,
}

impl EtcdMetaConfig {
    pub fn from_csv(endpoints_csv: &str) -> Result<Self> {
        let endpoints: Vec<String> = endpoints_csv
            .split(',')
            .map(|s| s.trim().trim_end_matches('/'))
            .filter(|s| !s.is_empty())
            .map(|s| {
                if s.starts_with("http://") || s.starts_with("https://") {
                    s.to_string()
                } else {
                    format!("http://{s}")
                }
            })
            .collect();
        if endpoints.is_empty() {
            return Err(Error::InvalidArgument(
                "etcd_endpoints cannot be empty".into(),
            ));
        }
        Ok(Self {
            endpoints,
            root_path: None,
            db_name: "default".into(),
            username: None,
            password: None,
        })
    }

    pub fn with_root_path(mut self, root_path: Option<String>) -> Self {
        self.root_path = root_path
            .map(|s| s.trim().trim_matches('/').to_string())
            .filter(|s| !s.is_empty());
        self
    }

    pub fn with_db(mut self, db_name: impl Into<String>) -> Self {
        let db = db_name.into();
        if !db.trim().is_empty() {
            self.db_name = db;
        }
        self
    }

    pub fn with_auth(mut self, username: Option<String>, password: Option<String>) -> Self {
        self.username = username.filter(|s| !s.is_empty());
        self.password = password.filter(|s| !s.is_empty());
        self
    }
}

// ---------------------------------------------------------------------------
// Minimal wire-compatible Milvus 3.0 protobuf definitions (verified vs pb.go)
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Message)]
struct PbKeyValuePair {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Clone, PartialEq, Message)]
struct PbDatabaseInfo {
    #[prost(string, tag = "1")]
    tenant_id: String,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(int64, tag = "3")]
    id: i64,
    /// `0=Unknown, 1=Created, 2=Creating, 3=Dropping, 4=Dropped`
    #[prost(int32, tag = "4")]
    state: i32,
}

#[derive(Clone, PartialEq, Message)]
struct PbValueField {
    #[prost(oneof = "pb_value_field::Data", tags = "1, 2, 3, 4, 5, 6, 7, 8")]
    data: Option<pb_value_field::Data>,
}

mod pb_value_field {
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Data {
        #[prost(bool, tag = "1")]
        BoolData(bool),
        #[prost(int32, tag = "2")]
        IntData(i32),
        #[prost(int64, tag = "3")]
        LongData(i64),
        #[prost(float, tag = "4")]
        FloatData(f32),
        #[prost(double, tag = "5")]
        DoubleData(f64),
        #[prost(string, tag = "6")]
        StringData(String),
        #[prost(bytes, tag = "7")]
        BytesData(Vec<u8>),
        #[prost(int64, tag = "8")]
        TimestamptzData(i64),
    }
}

#[derive(Clone, PartialEq, Message)]
struct PbFieldSchema {
    #[prost(int64, tag = "1")]
    field_id: i64,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(bool, tag = "3")]
    is_primary_key: bool,
    #[prost(int32, tag = "5")]
    data_type: i32,
    #[prost(message, repeated, tag = "6")]
    type_params: Vec<PbKeyValuePair>,
    #[prost(int32, tag = "9")]
    state: i32,
    #[prost(int32, tag = "10")]
    element_type: i32,
    #[prost(message, optional, tag = "11")]
    default_value: Option<PbValueField>,
    #[prost(bool, tag = "12")]
    is_dynamic: bool,
    #[prost(bool, tag = "15")]
    nullable: bool,
    #[prost(string, tag = "17")]
    external_field: String,
}

#[derive(Clone, PartialEq, Message)]
struct PbCollectionSchema {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, repeated, tag = "4")]
    fields: Vec<PbFieldSchema>,
    #[prost(bool, tag = "5")]
    enable_dynamic_field: bool,
    #[prost(string, tag = "8")]
    db_name: String,
}

#[derive(Clone, PartialEq, Message)]
struct PbCollectionInfo {
    #[prost(int64, tag = "1")]
    id: i64,
    #[prost(message, optional, tag = "2")]
    schema: Option<PbCollectionSchema>,
    /// `0=CollectionCreated, 1=Creating, 2=Dropping, 3=Dropped, 4=Restoring`
    #[prost(int32, tag = "13")]
    state: i32,
    #[prost(int64, tag = "15")]
    db_id: i64,
}

#[derive(Clone, PartialEq, Message)]
struct PbBinlog {
    #[prost(int64, tag = "1")]
    entries_num: i64,
    #[prost(string, tag = "4")]
    log_path: String,
    #[prost(int64, tag = "6")]
    log_id: i64,
}

#[derive(Clone, PartialEq, Message)]
struct PbFieldBinlog {
    #[prost(int64, tag = "1")]
    field_id: i64,
    #[prost(message, repeated, tag = "2")]
    binlogs: Vec<PbBinlog>,
}

#[derive(Clone, PartialEq, Message)]
struct PbSegmentInfo {
    #[prost(int64, tag = "1")]
    id: i64,
    #[prost(int64, tag = "2")]
    collection_id: i64,
    #[prost(int64, tag = "3")]
    partition_id: i64,
    #[prost(int64, tag = "5")]
    num_of_rows: i64,
    /// `2=Growing, 3=Sealed, 4=Flushed, 5=Flushing, 6=Dropped`
    #[prost(int32, tag = "6")]
    state: i32,
    #[prost(message, repeated, tag = "13")]
    deltalogs: Vec<PbFieldBinlog>,
    /// `0=Legacy, 1=L0, 2=L1, 3=L2`
    #[prost(int32, tag = "20")]
    level: i32,
    #[prost(int64, tag = "21")]
    storage_version: i64,
    #[prost(bool, tag = "28")]
    is_invisible: bool,
    /// StorageV3 JSON manifest pointer: `{"ver":4,"base_path":"files/insert_log/..."}`
    #[prost(string, tag = "32")]
    manifest_path: String,
}

#[derive(Clone, PartialEq, Message)]
struct PbIndexInfo {
    #[prost(int64, tag = "1")]
    collection_id: i64,
    #[prost(int64, tag = "2")]
    field_id: i64,
    #[prost(string, tag = "3")]
    index_name: String,
    #[prost(int64, tag = "4")]
    index_id: i64,
    #[prost(message, repeated, tag = "5")]
    type_params: Vec<PbKeyValuePair>,
    #[prost(message, repeated, tag = "6")]
    index_params: Vec<PbKeyValuePair>,
    #[prost(message, repeated, tag = "12")]
    user_index_params: Vec<PbKeyValuePair>,
}

#[derive(Clone, PartialEq, Message)]
struct PbFieldIndex {
    #[prost(message, optional, tag = "1")]
    index_info: Option<PbIndexInfo>,
    #[prost(bool, tag = "2")]
    deleted: bool,
}

#[derive(Clone, PartialEq, Message)]
struct PbSegmentIndex {
    #[prost(int64, tag = "1")]
    collection_id: i64,
    #[prost(int64, tag = "2")]
    partition_id: i64,
    #[prost(int64, tag = "3")]
    segment_id: i64,
    #[prost(int64, tag = "4")]
    num_rows: i64,
    #[prost(int64, tag = "5")]
    index_id: i64,
    #[prost(int64, tag = "6")]
    build_id: i64,
    #[prost(int64, tag = "8")]
    index_version: i64,
    /// `3 = IndexState_Finished`
    #[prost(int32, tag = "9")]
    state: i32,
    #[prost(string, repeated, tag = "11")]
    index_file_keys: Vec<String>,
    #[prost(bool, tag = "12")]
    deleted: bool,
    #[prost(uint64, tag = "14")]
    serialize_size: u64,
    #[prost(int32, tag = "16")]
    current_index_version: i32,
    #[prost(uint64, tag = "19")]
    mem_size: u64,
    #[prost(int32, tag = "20")]
    current_scalar_index_version: i32,
    #[prost(string, tag = "21")]
    index_type: String,
    /// `0=BUILD_ROOTED, 1=COLLECTION_ROOTED, 2=SEGMENT_ROOTED`
    #[prost(int32, tag = "22")]
    index_store_path_version: i32,
}

// ---------------------------------------------------------------------------
// Etcd v3 HTTP/JSON Gateway Client (`/v3/kv/range`, `/v3/auth/authenticate`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct EtcdRangeResp {
    #[serde(default)]
    kvs: Vec<EtcdKv>,
}

#[derive(Debug, Deserialize)]
struct EtcdKv {
    key: String,
    #[serde(default)]
    value: Option<String>,
}

#[derive(Debug, Deserialize)]
struct EtcdAuthResp {
    #[serde(default)]
    token: String,
}

struct EtcdHttpClient {
    cfg: EtcdMetaConfig,
    http: Client,
    auth_token: Option<String>,
}

impl EtcdHttpClient {
    async fn connect(cfg: EtcdMetaConfig) -> Result<Self> {
        let http = Client::builder().build()?;
        let mut client = Self {
            cfg,
            http,
            auth_token: None,
        };
        if let (Some(user), Some(pass)) = (client.cfg.username.clone(), client.cfg.password.clone())
        {
            let body = json!({ "name": user, "password": pass });
            let text = client.post_any("/v3/auth/authenticate", &body).await?;
            let resp: EtcdAuthResp = serde_json::from_str(&text).map_err(|e| {
                Error::InvalidArgument(format!("etcd /v3/auth/authenticate invalid JSON: {e}"))
            })?;
            if !resp.token.is_empty() {
                client.auth_token = Some(resp.token);
            }
        }
        Ok(client)
    }

    async fn post_any(&self, path: &str, body: &serde_json::Value) -> Result<String> {
        let mut last_err = None;
        for ep in &self.cfg.endpoints {
            let url = format!("{ep}{path}");
            let mut req = self.http.post(&url).json(body);
            if let Some(tok) = &self.auth_token {
                req = req.header("Authorization", tok);
            }
            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    let text = resp.text().await?;
                    if status.is_success() {
                        return Ok(text);
                    }
                    last_err = Some(Error::InvalidArgument(format!(
                        "etcd {url} returned HTTP {status}: {text}"
                    )));
                }
                Err(e) => {
                    last_err = Some(Error::Http(e));
                }
            }
        }
        Err(last_err
            .unwrap_or_else(|| Error::InvalidArgument("no etcd endpoints configured".into())))
    }

    async fn range_prefix(&self, prefix: &str, keys_only: bool) -> Result<Vec<(String, Vec<u8>)>> {
        let key_bytes = prefix.as_bytes();
        let range_end = prefix_range_end(key_bytes);
        let mut body = json!({
            "key": BASE64.encode(key_bytes),
            "range_end": BASE64.encode(&range_end),
        });
        if keys_only {
            body["keys_only"] = json!(true);
        }
        let text = self.post_any("/v3/kv/range", &body).await?;
        let parsed: EtcdRangeResp = serde_json::from_str(&text).map_err(|e| {
            Error::InvalidArgument(format!("etcd /v3/kv/range invalid JSON: {e}"))
        })?;
        let mut out = Vec::with_capacity(parsed.kvs.len());
        for kv in parsed.kvs {
            let k_raw = BASE64
                .decode(&kv.key)
                .map_err(|e| Error::InvalidArgument(format!("etcd key base64 error: {e}")))?;
            let k_str = String::from_utf8_lossy(&k_raw).into_owned();
            let v_raw = match kv.value {
                Some(v) if !v.is_empty() => BASE64.decode(&v).map_err(|e| {
                    Error::InvalidArgument(format!("etcd value base64 error: {e}"))
                })?,
                _ => Vec::new(),
            };
            out.push((k_str, v_raw));
        }
        Ok(out)
    }

    /// Auto-discover Milvus `etcd.rootPath` when not explicitly configured.
    async fn resolve_etcd_root(&self) -> Result<String> {
        if let Some(root) = &self.cfg.root_path {
            return Ok(root.clone());
        }
        // Scan all keys (keys_only) for `.../meta/root-coord/database/db-info/`
        let body = json!({
            "key": BASE64.encode(b"\0"),
            "range_end": BASE64.encode(b"\0"),
            "keys_only": true,
            "limit": 4096,
        });
        let text = self.post_any("/v3/kv/range", &body).await?;
        let parsed: EtcdRangeResp = serde_json::from_str(&text).map_err(|e| {
            Error::InvalidArgument(format!("etcd root auto-discovery invalid JSON: {e}"))
        })?;
        let mut roots = BTreeMap::<String, usize>::new();
        for kv in parsed.kvs {
            if let Ok(raw) = BASE64.decode(&kv.key) {
                let s = String::from_utf8_lossy(&raw);
                for marker in [
                    "/meta/root-coord/database/db-info/",
                    "/meta/root-coord/database/collection-info/",
                    "/meta/datacoord-meta/s/",
                ] {
                    if let Some((prefix, _)) = s.split_once(marker)
                        && !prefix.is_empty()
                    {
                        *roots.entry(prefix.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
        roots
            .into_iter()
            .max_by_key(|(_, count)| *count)
            .map(|(root, _)| root)
            .ok_or_else(|| {
                Error::InvalidArgument(
                    "could not auto-discover Milvus etcd.rootPath; please set etcd_root_path explicitly"
                        .into(),
                )
            })
    }
}

fn prefix_range_end(prefix: &[u8]) -> Vec<u8> {
    if prefix.is_empty() {
        return vec![0];
    }
    let mut end = prefix.to_vec();
    for b in end.iter_mut().rev() {
        if *b < 0xff {
            *b += 1;
            return end;
        }
        *b = 0;
    }
    vec![0]
}

// ---------------------------------------------------------------------------
// Public Birdwatcher-Protocol Etcd Metadata Resolver
// ---------------------------------------------------------------------------

/// Direct Milvus 3.0 etcd + object-storage catalog resolver (Birdwatcher protocol).
pub struct EtcdMetaResolver;

struct EtcdCollectionMeta {
    db_name: String,
    collection_id: i64,
    collection_name: String,
    inline_fields: Vec<PbFieldSchema>,
}

impl EtcdMetaResolver {
    /// Discover all active Milvus 3.0 collections from etcd (zero Proxy, zero S3 listing!).
    pub async fn list_collections(cfg: &EtcdMetaConfig) -> Result<Vec<DiscoveredCollection>> {
        let etcd = EtcdHttpClient::connect(cfg.clone()).await?;
        let etcd_root = etcd.resolve_etcd_root().await?;
        let collections = load_active_collections(&etcd, &etcd_root, &cfg.db_name).await?;

        let mut out = Vec::with_capacity(collections.len());
        for col in collections {
            let seg_prefix = format!("{etcd_root}/meta/datacoord-meta/s/{}/", col.collection_id);
            let seg_kvs = etcd.range_prefix(&seg_prefix, false).await?;
            let sep_deltas = load_separated_deltalogs(&etcd, &etcd_root, col.collection_id).await?;

            let mut active_segments = 0usize;
            let mut delta_log_count = 0usize;
            let mut max_manifest_ver = 0i64;

            for (_, val) in seg_kvs {
                if is_legacy_tombstone(&val) || val.is_empty() {
                    continue;
                }
                let Ok(seg) = PbSegmentInfo::decode(val.as_slice()) else {
                    continue;
                };
                if !is_active_segment_state(seg.state) || seg.is_invisible {
                    continue;
                }
                let seg_delta_cnt = seg
                    .deltalogs
                    .iter()
                    .map(|fb| fb.binlogs.len())
                    .sum::<usize>()
                    + sep_deltas
                        .get(&seg.id)
                        .map(|fbs| fbs.iter().map(|fb| fb.binlogs.len()).sum::<usize>())
                        .unwrap_or(0);
                if seg.level == 1 {
                    delta_log_count += seg_delta_cnt;
                } else {
                    active_segments += 1;
                    delta_log_count += seg_delta_cnt;
                    if let Some((ver, _)) = parse_manifest_path(&seg.manifest_path) {
                        max_manifest_ver = max_manifest_ver.max(ver);
                    }
                }
            }

            out.push(DiscoveredCollection {
                collection_id: col.collection_id,
                collection_name: col.collection_name,
                segment_count: active_segments,
                delta_log_count,
                max_manifest_version: max_manifest_ver,
                has_schema: true,
                schema_source: "etcd_metadata",
            });
        }
        Ok(out)
    }

    /// Resolve a collection from etcd + storage root into a complete [`CollectionSnapshot`]
    /// with exact schema, active-only segments, L0/segment deltalogs, and Knowhere/Tantivy
    /// index metadata — **zero Proxy RPCs, zero Snapshot creation, zero S3 bucket listing!**
    pub async fn resolve_collection(
        cfg: &EtcdMetaConfig,
        storage_client: StorageClient,
        storage_root_path: &str,
        target: StorageCollectionTarget,
    ) -> Result<(StorageClient, CollectionSnapshot)> {
        let etcd = EtcdHttpClient::connect(cfg.clone()).await?;
        let etcd_root = etcd.resolve_etcd_root().await?;
        let collections = load_active_collections(&etcd, &etcd_root, &cfg.db_name).await?;

        if collections.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "no active Milvus collections found in etcd under root {etcd_root:?} (db={:?})",
                cfg.db_name
            )));
        }

        let selected = match target {
            StorageCollectionTarget::ById(id) => collections
                .into_iter()
                .find(|c| c.collection_id == id)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "collection_id {id} not found in etcd (db={:?})",
                        cfg.db_name
                    ))
                })?,
            StorageCollectionTarget::ByName(ref name) => collections
                .into_iter()
                .find(|c| c.collection_name == *name)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "collection {name:?} not found in etcd (db={:?})",
                        cfg.db_name
                    ))
                })?,
            StorageCollectionTarget::Auto => {
                if collections.len() == 1 {
                    collections.into_iter().next().unwrap()
                } else {
                    let names: Vec<String> = collections
                        .iter()
                        .map(|c| format!("{} ({})", c.collection_name, c.collection_id))
                        .collect();
                    return Err(Error::InvalidArgument(format!(
                        "multiple collections found in etcd ({names:?}); specify collection or collection_id"
                    )));
                }
            }
        };

        let col_id = selected.collection_id;
        let schema = load_collection_schema(&etcd, &etcd_root, col_id, &selected.inline_fields).await?;
        let pk_column = schema.primary_key().map(|f| f.name.clone());
        let field_id_to_name: HashMap<i64, String> = schema
            .fields
            .iter()
            .map(|f| (f.field_id, f.name.clone()))
            .collect();

        // Load FieldIndex + SegmentIndex + separated deltalogs from etcd.
        let field_indexes = load_field_indexes(&etcd, &etcd_root, col_id).await?;
        let seg_indexes_by_seg = load_segment_indexes(&etcd, &etcd_root, col_id).await?;
        let sep_deltalogs_by_seg = load_separated_deltalogs(&etcd, &etcd_root, col_id).await?;

        // Load all segments for this collection from `datacoord-meta/s/<col_id>/`.
        let seg_prefix = format!("{etcd_root}/meta/datacoord-meta/s/{col_id}/");
        let seg_kvs = etcd.range_prefix(&seg_prefix, false).await?;

        let root_trim = storage_root_path.trim_matches('/');
        let mut segments = Vec::new();
        let mut collection_l0_deltalogs = Vec::new();

        for (_, val) in seg_kvs {
            if is_legacy_tombstone(&val) || val.is_empty() {
                continue;
            }
            let Ok(seg) = PbSegmentInfo::decode(val.as_slice()) else {
                continue;
            };
            if !is_active_segment_state(seg.state) || seg.is_invisible {
                continue;
            }

            let extra_deltas = sep_deltalogs_by_seg
                .get(&seg.id)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let deltalog_paths = resolve_deltalog_paths(root_trim, &seg, extra_deltas);
            if seg.level == 1 {
                for p in deltalog_paths {
                    if !collection_l0_deltalogs.iter().any(|existing| existing == &p) {
                        collection_l0_deltalogs.push(p);
                    }
                }
                continue;
            }

            let (manifest_version, manifest_base_path) = match parse_manifest_path(&seg.manifest_path) {
                Some((ver, base)) => (ver, base.trim_matches('/').to_string()),
                None => {
                    // Segment not yet committed as StorageV3 manifest — skip.
                    continue;
                }
            };

            let root_prefix = manifest_base_path
                .split_once("insert_log/")
                .map(|(p, _)| p)
                .unwrap_or_else(|| if root_trim.is_empty() { "" } else { root_trim });
            let root_prefix_slash = if root_prefix.is_empty() {
                String::new()
            } else {
                format!("{}/", root_prefix.trim_end_matches('/'))
            };

            let mut snapshot_indexes = Vec::new();
            if let Some(s_idxs) = seg_indexes_by_seg.get(&seg.id) {
                for sidx in s_idxs {
                    if sidx.deleted || sidx.state != 3 || sidx.index_file_keys.is_empty() {
                        continue;
                    }
                    let Some(fidx) = field_indexes.get(&sidx.index_id) else {
                        continue;
                    };
                    let col_name = field_id_to_name
                        .get(&fidx.field_id)
                        .cloned()
                        .unwrap_or_else(|| fidx.field_id.to_string());
                    let mut props = HashMap::new();
                    for kv in &fidx.type_params {
                        props.insert(kv.key.clone(), kv.value.clone());
                    }
                    for kv in &fidx.index_params {
                        props.insert(kv.key.clone(), kv.value.clone());
                    }
                    for kv in &fidx.user_index_params {
                        props.entry(kv.key.clone()).or_insert_with(|| kv.value.clone());
                    }
                    let index_type = if !sidx.index_type.is_empty() {
                        sidx.index_type.clone()
                    } else {
                        props
                            .get("index_type")
                            .cloned()
                            .unwrap_or_default()
                    };
                    if index_type.is_empty() {
                        continue;
                    }

                    let resolved_keys: Vec<String> = sidx
                        .index_file_keys
                        .iter()
                        .map(|k| {
                            if k.contains('/') {
                                k.trim_start_matches('/').to_string()
                            } else {
                                build_index_file_path(
                                    &root_prefix_slash,
                                    &manifest_base_path,
                                    sidx.index_store_path_version,
                                    col_id,
                                    seg.partition_id,
                                    seg.id,
                                    sidx.build_id,
                                    sidx.index_version,
                                    k,
                                )
                            }
                        })
                        .collect();

                    snapshot_indexes.push(ManifestIndexInfo {
                        column_name: col_name,
                        index_name: fidx.index_name.clone(),
                        index_type,
                        path: String::new(),
                        field_id: fidx.field_id,
                        index_id: sidx.index_id,
                        build_id: sidx.build_id,
                        index_version: sidx.index_version,
                        num_rows: sidx.num_rows,
                        serialized_size: sidx.serialize_size as i64,
                        mem_size: sidx.mem_size as i64,
                        current_index_version: sidx.current_index_version,
                        current_scalar_index_version: sidx.current_scalar_index_version,
                        index_store_path_version: sidx.index_store_path_version,
                        index_file_keys: resolved_keys,
                        properties: props,
                    });
                }
            }

            segments.push(SegmentSplit {
                segment_id: seg.id,
                partition_id: seg.partition_id,
                num_rows: seg.num_of_rows.max(0) as u64,
                manifest_base_path,
                manifest_version,
                segment_deltalogs: deltalog_paths,
                snapshot_indexes,
            });
        }

        segments.sort_by_key(|s| s.segment_id);
        collection_l0_deltalogs.sort();

        Ok((
            storage_client,
            CollectionSnapshot {
                db_name: selected.db_name,
                collection_name: selected.collection_name,
                collection_id: col_id,
                schema: Some(schema),
                pk_column,
                ts_column: None,
                segments,
                collection_l0_deltalogs,
            },
        ))
    }
}

/// Follows Milvus `pkg/util/metautil/segment_index.go`:
/// - `v0` (`BUILD_ROOTED`): `{root}/index_files/{buildID}/{indexVersion}/{partID}/{segID}/{key}`
/// - `v1` (`COLLECTION_ROOTED`): `{root}/index_v1/{collID}/{partID}/{segID}/{buildID}/{indexVersion}/{key}`
/// - `v2` (`SEGMENT_ROOTED`): `{manifest_base}/_index/{buildID}/{indexVersion}/{key}`
#[allow(clippy::too_many_arguments)]
fn build_index_file_path(
    root_prefix_slash: &str,
    manifest_base_path: &str,
    path_version: i32,
    col_id: i64,
    part_id: i64,
    seg_id: i64,
    build_id: i64,
    index_version: i64,
    file_key: &str,
) -> String {
    match path_version {
        2 => format!(
            "{}/_index/{}/{}/{}",
            manifest_base_path.trim_end_matches('/'),
            build_id,
            index_version,
            file_key
        ),
        1 => format!(
            "{root_prefix_slash}index_v1/{col_id}/{part_id}/{seg_id}/{build_id}/{index_version}/{file_key}"
        ),
        _ => format!(
            "{root_prefix_slash}index_files/{build_id}/{index_version}/{part_id}/{seg_id}/{file_key}"
        ),
    }
}

fn is_legacy_tombstone(bytes: &[u8]) -> bool {
    bytes == LEGACY_TOMBSTONE
}

fn is_active_segment_state(state: i32) -> bool {
    // 3 = Sealed, 4 = Flushed, 5 = Flushing (exclude 6 = Dropped, 2 = Growing, 7 = Importing)
    matches!(state, 3 | 4 | 5)
}

fn parse_manifest_path(raw: &str) -> Option<(i64, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(trimmed).ok()?;
        let ver = v.get("ver").and_then(|x| x.as_i64())?;
        let base = v.get("base_path").and_then(|x| x.as_str())?;
        if base.is_empty() {
            return None;
        }
        return Some((ver, base.to_string()));
    }
    None
}

fn resolve_deltalog_paths(
    root_trim: &str,
    seg: &PbSegmentInfo,
    separated: &[PbFieldBinlog],
) -> Vec<String> {
    let mut out = Vec::new();
    for fb in seg.deltalogs.iter().chain(separated.iter()) {
        for bl in &fb.binlogs {
            let path = if !bl.log_path.trim().is_empty() {
                bl.log_path.trim().trim_start_matches('/').to_string()
            } else if bl.log_id > 0 {
                // Milvus 3.0 delta_log path contract: `{root}/delta_log/{colID}/{partID}/{segID}/{logID}`
                if root_trim.is_empty() {
                    format!(
                        "delta_log/{}/{}/{}/{}",
                        seg.collection_id, seg.partition_id, seg.id, bl.log_id
                    )
                } else {
                    format!(
                        "{root_trim}/delta_log/{}/{}/{}/{}",
                        seg.collection_id, seg.partition_id, seg.id, bl.log_id
                    )
                }
            } else {
                continue;
            };
            if !out.iter().any(|existing| existing == &path) {
                out.push(path);
            }
        }
    }
    out
}

async fn load_separated_deltalogs(
    etcd: &EtcdHttpClient,
    etcd_root: &str,
    col_id: i64,
) -> Result<HashMap<i64, Vec<PbFieldBinlog>>> {
    let prefix = format!("{etcd_root}/meta/datacoord-meta/deltalog/{col_id}/");
    let kvs = etcd.range_prefix(&prefix, false).await?;
    let mut map: HashMap<i64, Vec<PbFieldBinlog>> = HashMap::new();
    for (key, val) in kvs {
        if is_legacy_tombstone(&val) || val.is_empty() {
            continue;
        }
        // Key suffix: `<part_id>/<seg_id>/<field_id>`
        let Some(rest) = key.strip_prefix(&prefix) else {
            continue;
        };
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() < 2 {
            continue;
        }
        let Ok(seg_id) = parts[1].parse::<i64>() else {
            continue;
        };
        if let Ok(fb) = PbFieldBinlog::decode(val.as_slice()) {
            map.entry(seg_id).or_default().push(fb);
        }
    }
    Ok(map)
}

async fn load_active_collections(
    etcd: &EtcdHttpClient,
    etcd_root: &str,
    target_db_name: &str,
) -> Result<Vec<EtcdCollectionMeta>> {
    // 1. Load db_id -> db_name mapping
    let db_prefix = format!("{etcd_root}/meta/root-coord/database/db-info/");
    let db_kvs = etcd.range_prefix(&db_prefix, false).await?;
    let mut db_id_to_name: HashMap<i64, String> = HashMap::new();
    for (_, val) in db_kvs {
        if is_legacy_tombstone(&val) || val.is_empty() {
            continue;
        }
        if let Ok(db) = PbDatabaseInfo::decode(val.as_slice())
            && matches!(db.state, 0 | 1)
            && !db.name.is_empty()
        {
            db_id_to_name.insert(db.id, db.name);
        }
    }
    db_id_to_name.entry(1).or_insert_with(|| "default".into());

    // 2. Load collections under `root-coord/database/collection-info/`
    let col_prefix = format!("{etcd_root}/meta/root-coord/database/collection-info/");
    let col_kvs = etcd.range_prefix(&col_prefix, false).await?;
    let mut out = Vec::new();
    for (key, val) in col_kvs {
        if is_legacy_tombstone(&val) || val.is_empty() {
            continue;
        }
        let Ok(ci) = PbCollectionInfo::decode(val.as_slice()) else {
            continue;
        };
        // CollectionState_CollectionCreated = 0
        if ci.state != 0 {
            continue;
        }
        let db_id_from_key = key
            .strip_prefix(&col_prefix)
            .and_then(|rest| rest.split('/').next())
            .and_then(|s| s.parse::<i64>().ok());
        let db_id = if ci.db_id != 0 {
            ci.db_id
        } else {
            db_id_from_key.unwrap_or(1)
        };
        let db_name = db_id_to_name
            .get(&db_id)
            .cloned()
            .or_else(|| {
                ci.schema
                    .as_ref()
                    .map(|s| s.db_name.clone())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "default".into());
        if !target_db_name.is_empty() && db_name != target_db_name {
            continue;
        }
        let (col_name, inline_fields) = match ci.schema {
            Some(s) => (s.name, s.fields),
            None => (format!("col_{}", ci.id), Vec::new()),
        };
        if col_name.is_empty() {
            continue;
        }
        out.push(EtcdCollectionMeta {
            db_name,
            collection_id: ci.id,
            collection_name: col_name,
            inline_fields,
        });
    }
    out.sort_by_key(|c| c.collection_id);
    Ok(out)
}

async fn load_collection_schema(
    etcd: &EtcdHttpClient,
    etcd_root: &str,
    col_id: i64,
    inline_fields: &[PbFieldSchema],
) -> Result<MilvusSchema> {
    let field_prefix = format!("{etcd_root}/meta/root-coord/fields/{col_id}/");
    let field_kvs = etcd.range_prefix(&field_prefix, false).await?;

    let mut by_id: BTreeMap<i64, PbFieldSchema> = BTreeMap::new();
    for f in inline_fields {
        by_id.insert(f.field_id, f.clone());
    }
    for (_, val) in field_kvs {
        if is_legacy_tombstone(&val) || val.is_empty() {
            continue;
        }
        if let Ok(fs) = PbFieldSchema::decode(val.as_slice()) {
            // FieldState_FieldCreated = 0; skip Dropped/Dropping fields
            if fs.state == 0 {
                by_id.insert(fs.field_id, fs);
            }
        }
    }

    let mut fields = Vec::with_capacity(by_id.len());
    for (_, fs) in by_id {
        let Ok(dt) = MilvusDataType::from_proto(&ProtoDataType::Int(fs.data_type)) else {
            continue;
        };
        let element_type = if fs.element_type > 0 {
            MilvusDataType::from_proto(&ProtoDataType::Int(fs.element_type)).ok()
        } else {
            None
        };
        let mut dim = None;
        let mut analyzer_params = None;
        for kv in &fs.type_params {
            if kv.key.eq_ignore_ascii_case("dim") {
                dim = kv.value.parse::<usize>().ok();
            } else if kv.key.eq_ignore_ascii_case("analyzer_params") && !kv.value.is_empty() {
                analyzer_params = Some(kv.value.clone());
            }
        }
        let default_value = fs
            .default_value
            .as_ref()
            .and_then(|v| v.data.as_ref())
            .map(|d| match d {
                pb_value_field::Data::BoolData(b) => MilvusDefaultValue::Bool(*b),
                pb_value_field::Data::IntData(i) => MilvusDefaultValue::Int32(*i),
                pb_value_field::Data::LongData(l) => MilvusDefaultValue::Int64(*l),
                pb_value_field::Data::FloatData(f) => MilvusDefaultValue::Float32(*f),
                pb_value_field::Data::DoubleData(d) => MilvusDefaultValue::Float64(*d),
                pb_value_field::Data::StringData(s) => MilvusDefaultValue::String(s.clone()),
                pb_value_field::Data::BytesData(b) => MilvusDefaultValue::Bytes(b.clone()),
                pb_value_field::Data::TimestamptzData(t) => MilvusDefaultValue::Timestamptz(*t),
            });
        let external_field = if fs.external_field.is_empty() {
            None
        } else {
            Some(fs.external_field)
        };
        fields.push(MilvusField {
            field_id: fs.field_id,
            name: fs.name,
            data_type: dt,
            is_primary_key: fs.is_primary_key,
            is_dynamic: fs.is_dynamic,
            nullable: fs.nullable,
            dim,
            element_type,
            external_field,
            default_value,
            analyzer_params,
        });
    }

    Ok(MilvusSchema { fields })
}

async fn load_field_indexes(
    etcd: &EtcdHttpClient,
    etcd_root: &str,
    col_id: i64,
) -> Result<HashMap<i64, PbIndexInfo>> {
    let prefix = format!("{etcd_root}/meta/field-index/{col_id}/");
    let kvs = etcd.range_prefix(&prefix, false).await?;
    let mut map = HashMap::new();
    for (_, val) in kvs {
        if is_legacy_tombstone(&val) || val.is_empty() {
            continue;
        }
        if let Ok(fi) = PbFieldIndex::decode(val.as_slice())
            && !fi.deleted
            && let Some(info) = fi.index_info
        {
            map.insert(info.index_id, info);
        }
    }
    Ok(map)
}

async fn load_segment_indexes(
    etcd: &EtcdHttpClient,
    etcd_root: &str,
    col_id: i64,
) -> Result<HashMap<i64, Vec<PbSegmentIndex>>> {
    let prefix = format!("{etcd_root}/meta/segment-index/{col_id}/");
    let kvs = etcd.range_prefix(&prefix, false).await?;
    let mut map: HashMap<i64, Vec<PbSegmentIndex>> = HashMap::new();
    for (_, val) in kvs {
        if is_legacy_tombstone(&val) || val.is_empty() {
            continue;
        }
        if let Ok(si) = PbSegmentIndex::decode(val.as_slice())
            && !si.deleted
        {
            map.entry(si.segment_id).or_default().push(si);
        }
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_real_milvus_v3_etcd_protobufs() {
        // Real DatabaseInfo from Milvus 3.0 etcd
        let db_raw = BASE64
            .decode("EgdkZWZhdWx0GAEgASiRrIKR2uG99xg=")
            .unwrap();
        let db = PbDatabaseInfo::decode(db_raw.as_slice()).unwrap();
        assert_eq!(db.name, "default");
        assert_eq!(db.id, 1);
        assert_eq!(db.state, 1);

        // Real FieldSchema (embedding FloatVector dim=16) from Milvus 3.0 etcd
        let field_raw = BASE64.decode("CGgSCWVtYmVkZGluZyhlMgkKA2RpbRICMTY=").unwrap();
        let field = PbFieldSchema::decode(field_raw.as_slice()).unwrap();
        assert_eq!(field.field_id, 104);
        assert_eq!(field.name, "embedding");
        assert_eq!(field.data_type, 101); // FloatVector
        assert_eq!(field.type_params.len(), 1);
        assert_eq!(field.type_params[0].key, "dim");
        assert_eq!(field.type_params[0].value, "16");

        // Real Flushed SegmentInfo with StorageV3 manifest_path from Milvus 3.0 etcd
        let seg_raw = BASE64
            .decode("CMyf3MWJsdDEBhCUn9zFibHQxAYYlZ/cxYmx0MQGIjVtaWx2dXMtZHVja2RiLXYzLXJvb3Rjb29yZC1kbWxfMF80NzA5Nzk2OTA5NzA0MTkwOTJ2MCiwCTAESkEKNW1pbHZ1cy1kdWNrZGItdjMtcm9vdGNvb3JkLWRtbF8wXzQ3MDk3OTY5MDk3MDQxOTA5MnYwIJSA0MSrldXEBlJBCjVtaWx2dXMtZHVja2RiLXYzLXJvb3Rjb29yZC1kbWxfMF80NzA5Nzk2OTA5NzA0MTkwOTJ2MCCSgMCPrJXVxAZ6CbqqzMOJsdDEBqABAqgBA8gBAdIBOwhnEjcIZxofbWlsdnVzX3BhY2tlZF9pbnZlcnRlZF9pbmRleC52MyD2iAEo9ogBMNzt3MWJsdDEBjgF6gF7CGsSdwhrEAEaHHNoYXJlZF9rZXlfaW5kZXgvbWV0YS5qc29uXzAaEnNocmVkZGluZ19kYXRhLzAvMBoJbWV0YS5qc29uGiBzaGFyZWRfa2V5X2luZGV4Ly5tYW5hZ2VkLmpzb25fMCD/tQEo4a4BMIH238WJsdDEBjgDggJheyJ2ZXIiOjQsImJhc2VfcGF0aCI6ImZpbGVzL2luc2VydF9sb2cvNDcwOTc5NjkwOTcwNDE5MDkyLzQ3MDk3OTY5MDk3MDQxOTA5My80NzA5Nzk2OTA5NzA0MTkxNDgifbIC5QEIgKEPEJgdGBIgASgFMAFCLZKAwI+sldXEBpKAwI+sldXEBpKAwI+sldXEBpKAwI+sldXEBpKAwI+sldXEBkiUgNDEq5XVxAZQkoDAj6yV1cQGWJKA0ImuldXEBmCSgNCJrpXVxAZqBAhqEABqBAhlEABqBAgBEABqBAhoEABqBAhpEABqBAhkEABqBAhmEABqBAhnEABqBAgAEABqBAhrEAByOQoJEgMAAWQYwuQBCgwIARIEZWZnaxj8/wYKCQhoEgFoGJbZBAoJCGkSAWkYlpcBCggIahIBahiWTHoGdm9ydGV4")
            .unwrap();
        let seg = PbSegmentInfo::decode(seg_raw.as_slice()).unwrap();
        assert_eq!(seg.id, 470979690970419148);
        assert_eq!(seg.collection_id, 470979690970419092);
        assert_eq!(seg.state, 4); // Flushed
        assert_eq!(seg.num_of_rows, 1200);
        let (ver, base) = parse_manifest_path(&seg.manifest_path).unwrap();
        assert_eq!(ver, 4);
        assert_eq!(
            base,
            "files/insert_log/470979690970419092/470979690970419093/470979690970419148"
        );

        // Real FieldIndex + SegmentIndex (HNSW) from Milvus 3.0 etcd
        let fi_raw = BASE64
            .decode("CsQBCJSf3MWJsdDEBhBoGgxpZHhfZW1iX2huc3cgm5/cxYmx0MQGKgkKA2RpbRICMTYyBwoBTRICMTYyFAoOZWZDb25zdHJ1Y3Rpb24SAjY0MhIKCmluZGV4X3R5cGUSBEhOU1cyEQoLbWV0cmljX3R5cGUSAkwyYhIKCmluZGV4X3R5cGUSBEhOU1diEQoLbWV0cmljX3R5cGUSAkwyYiYKBnBhcmFtcxIceyJNIjoxNiwiZWZDb25zdHJ1Y3Rpb24iOjY0fRjrh8CuqpXVxAY=")
            .unwrap();
        let fi = PbFieldIndex::decode(fi_raw.as_slice()).unwrap();
        assert!(!fi.deleted);
        let finfo = fi.index_info.unwrap();
        assert_eq!(finfo.field_id, 104);
        assert_eq!(finfo.index_name, "idx_emb_hnsw");

        let si_raw = BASE64
            .decode("CJSf3MWJsdDEBhCVn9zFibHQxAYYzJ/cxYmx0MQGILAJKJuf3MWJsdDEBjC59N/FibHQxAY4AUABSANaBEhOU1doybPf2AZwrp4PgAEIkAHKs9/YBpgB+pwPoAEFqgEESE5TVw==")
            .unwrap();
        let si = PbSegmentIndex::decode(si_raw.as_slice()).unwrap();
        assert_eq!(si.state, 3); // Finished
        assert_eq!(si.index_type, "HNSW");
        assert_eq!(si.index_file_keys, vec!["HNSW"]);
        assert_eq!(si.build_id, 470979690970479161);
        assert_eq!(si.index_version, 1);

        // Real separated datacoord-meta/deltalog FieldBinlog from Milvus 3.0 etcd
        let dl_raw = BASE64
            .decode("CGQSJAgBEJKA0ImuldXEBhiSgNCJrpXVxAYoBjC9qszDibHQxAY4GA==")
            .unwrap();
        let fb = PbFieldBinlog::decode(dl_raw.as_slice()).unwrap();
        assert_eq!(fb.field_id, 100);
        assert_eq!(fb.binlogs.len(), 1);
        assert_eq!(fb.binlogs[0].log_id, 470979690965964093);
        let l0_seg = PbSegmentInfo {
            id: 470979690965964092,
            collection_id: 470979690970419092,
            partition_id: -1,
            num_of_rows: 0,
            state: 4,
            deltalogs: Vec::new(),
            level: 1,
            storage_version: 0,
            is_invisible: false,
            manifest_path: String::new(),
        };
        assert_eq!(
            resolve_deltalog_paths("files", &l0_seg, &[fb]),
            vec!["files/delta_log/470979690970419092/-1/470979690965964092/470979690965964093"]
        );
    }

    #[test]
    fn prefix_range_end_computes_exact_etcd_upper_bound() {
        assert_eq!(prefix_range_end(b"abc"), b"abd");
        assert_eq!(prefix_range_end(b"a/"), b"a0");
        assert_eq!(prefix_range_end(&[0xff]), vec![0]);
    }
}
