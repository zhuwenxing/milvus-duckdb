//! Pluggable catalog resolution for Milvus 3.0 StorageV3 collections.
//!
//! Unifies:
//! - Offline Milvus 3.0 Snapshot OCF metadata (`format_version >= 6`, StorageV3 only)
//! - Online Live Milvus 3.0 Control Plane resolution (Phase 3: `LiveMilvusResolver`)
//!
//! Both produce the exact same [`CollectionSnapshot`] plan consumed by parallel
//! multi-segment execution (`claim_batch` in DuckDB).

use std::collections::HashMap;
use std::io::Cursor;

use apache_avro::Reader as AvroReader;
use apache_avro::types::Value as AvroValue;
use async_trait::async_trait;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::io::StorageClient;
use crate::manifest::{AVRO_OCF_MAGIC, ManifestIndexInfo, ManifestRefJson};
use crate::schema::{MilvusField, MilvusSchema, ProtoFieldSchema};

/// `datapb.SegmentLevel_L0`
const SEGMENT_LEVEL_L0: i64 = 1;
/// Minimum Milvus storage version accepted under zero-legacy policy.
const MIN_STORAGE_VERSION: i64 = 3;
/// Minimum Milvus snapshot format version that writes self-describing Avro OCF.
const MIN_SNAPSHOT_FORMAT_VERSION: i32 = 6;

/// One sealed StorageV3 segment ready for parallel scanning.
#[derive(Debug, Clone)]
pub struct SegmentSplit {
    pub segment_id: i64,
    pub partition_id: i64,
    pub num_rows: u64,
    pub manifest_base_path: String,
    pub manifest_version: i64,
    pub segment_deltalogs: Vec<String>,
    /// Index artifacts advertised by the Snapshot v6+ segment OCF (`index_files`).
    /// Merged with StorageV3 `_metadata/manifest-*.avro` indexes at read time so both
    /// segment-rooted (`_index/`) and build-rooted (`index_files/`) layouts work seamlessly.
    pub snapshot_indexes: Vec<ManifestIndexInfo>,
}

/// Consistent read view of a Milvus 3.0 collection across one or more sealed
/// StorageV3 segments plus collection-level L0 delete overlays.
#[derive(Debug, Clone)]
pub struct CollectionSnapshot {
    pub db_name: String,
    pub collection_name: String,
    pub collection_id: i64,
    pub schema: Option<MilvusSchema>,
    pub pk_column: Option<String>,
    pub ts_column: Option<String>,
    pub segments: Vec<SegmentSplit>,
    pub collection_l0_deltalogs: Vec<String>,
}

impl CollectionSnapshot {
    pub fn estimated_rows(&self) -> u64 {
        self.segments.iter().map(|s| s.num_rows).sum()
    }
}

/// Common trait implemented by offline Snapshot OCF and live Milvus Control Plane resolvers.
#[async_trait]
pub trait CatalogResolver: Send + Sync {
    async fn resolve(&self) -> Result<CollectionSnapshot>;
}

/// Resolves a Milvus 3.0 Snapshot Metadata JSON (`format_version >= 6`, OCF manifests).
pub struct SnapshotOcfResolver {
    client: StorageClient,
    metadata_rel_path: String,
}

impl SnapshotOcfResolver {
    pub fn new(client: StorageClient, metadata_rel_path: impl Into<String>) -> Self {
        Self {
            client,
            metadata_rel_path: metadata_rel_path.into(),
        }
    }

    /// Convenience helper: accept either a full path to `.../<snapshot_id>.json`
    /// (splitting into parent root + filename) or a storage root + relative metadata path.
    pub async fn load_from_metadata_uri(
        metadata_uri: &str,
        opts: &crate::io::StorageOptions,
    ) -> Result<(StorageClient, CollectionSnapshot)> {
        let trimmed = metadata_uri.trim();
        let (root_uri, rel_meta) = split_snapshot_uri(trimmed)?;
        let client = StorageClient::open(&root_uri, opts)?;
        let snapshot = Self::new(client.clone(), rel_meta).resolve().await?;
        Ok((client, snapshot))
    }
}

/// Derive `(storage_root, metadata_rel_path)` from a snapshot metadata JSON path.
///
/// Recognizes standard Milvus 3.0 snapshot layouts:
/// - Object-store URIs (`s3://bucket/files/snapshots/.../metadata/1.json`,
///   `minio://host:9000/bucket/files/snapshots/.../metadata/1.json`): split at bucket root
///   because Milvus 3.0 writes bucket-relative keys (`files/snapshots/...`, `files/insert_log/...`)
///   inside `metadata.json`.
/// - Local paths (`<root>/snapshots/<coll_id>/metadata/<snap_id>.json`): split before `/snapshots/`.
fn split_snapshot_uri(uri: &str) -> Result<(String, String)> {
    if !uri.ends_with(".json") {
        return Err(Error::InvalidArgument(format!(
            "Milvus 3.0 snapshot path must point to a snapshot metadata .json file, got {uri:?}"
        )));
    }
    if let Some(split) = crate::io::split_object_store_uri_at_bucket(uri)? {
        return Ok(split);
    }
    if let Some(pos) = uri.rfind("/snapshots/") {
        return Ok((uri[..pos].to_string(), uri[pos + 1..].to_string()));
    }
    let slash = uri.rfind('/').ok_or_else(|| {
        Error::InvalidArgument(format!("cannot determine parent directory for {uri:?}"))
    })?;
    Ok((uri[..slash].to_string(), uri[slash + 1..].to_string()))
}

#[derive(Debug, Deserialize)]
struct SnapshotMetadataJson {
    format_version: Option<i32>,
    #[serde(default)]
    manifest_list: Vec<String>,
    #[serde(default)]
    storagev2_manifest_list: Vec<StorageManifestEntry>,
    collection: Option<CollectionDescJson>,
}

#[derive(Debug, Deserialize)]
struct StorageManifestEntry {
    segment_id: Option<ProtoI64>,
    manifest: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CollectionDescJson {
    #[serde(default)]
    db_name: Option<String>,
    #[serde(default)]
    collection_name: Option<String>,
    #[serde(default)]
    collection_id: Option<ProtoI64>,
    #[serde(default)]
    schema: Option<CollectionSchemaJson>,
}

#[derive(Debug, Deserialize)]
struct CollectionSchemaJson {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    fields: Vec<ProtoFieldSchema>,
}

/// Accepts protojson int64 encoded as either JSON string or JSON integer.
#[derive(Debug, Clone, Copy)]
struct ProtoI64(i64);

impl<'de> Deserialize<'de> for ProtoI64 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = ProtoI64;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("int64 or decimal string")
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<ProtoI64, E> {
                Ok(ProtoI64(v))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<ProtoI64, E> {
                Ok(ProtoI64(v as i64))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<ProtoI64, E> {
                v.parse::<i64>()
                    .map(ProtoI64)
                    .map_err(serde::de::Error::custom)
            }
        }
        d.deserialize_any(V)
    }
}

#[async_trait]
impl CatalogResolver for SnapshotOcfResolver {
    async fn resolve(&self) -> Result<CollectionSnapshot> {
        let bytes = self.client.get_bytes(&self.metadata_rel_path).await?;
        let meta: SnapshotMetadataJson = serde_json::from_slice(&bytes)?;

        let format_version = meta.format_version.unwrap_or(0);
        if format_version < MIN_SNAPSHOT_FORMAT_VERSION {
            return Err(Error::UnsupportedLegacy(format!(
                "snapshot format_version={format_version} is below minimum OCF version {MIN_SNAPSHOT_FORMAT_VERSION}"
            )));
        }

        let (db_name, collection_name, collection_id, schema, pk_column) = match meta.collection {
            Some(c) => {
                let mut parsed_fields: Vec<MilvusField> = Vec::new();
                let mut fallback_pk: Option<String> = None;
                let mut schema_name: Option<String> = None;
                if let Some(s) = c.schema {
                    schema_name = s.name.filter(|n| !n.is_empty());
                    for pf in s.fields {
                        if pf.is_primary_key && fallback_pk.is_none() {
                            fallback_pk = Some(pf.name.clone());
                        }
                        if let Some(mf) = pf.into_milvus_field()? {
                            parsed_fields.push(mf);
                        }
                    }
                }
                let milvus_schema = if parsed_fields.is_empty() {
                    None
                } else {
                    Some(MilvusSchema {
                        fields: parsed_fields,
                    })
                };
                let pk = milvus_schema
                    .as_ref()
                    .and_then(|s| s.primary_key().map(|f| f.name.clone()))
                    .or(fallback_pk);
                let cname = c
                    .collection_name
                    .filter(|n| !n.is_empty())
                    .or(schema_name)
                    .unwrap_or_default();
                (
                    c.db_name
                        .filter(|n| !n.is_empty())
                        .unwrap_or_else(|| "default".into()),
                    cname,
                    c.collection_id.map(|id| id.0).unwrap_or(0),
                    milvus_schema,
                    pk,
                )
            }
            None => ("default".into(), String::new(), 0, None, None),
        };

        let field_id_to_name: HashMap<i64, String> = schema
            .as_ref()
            .map(|s| {
                s.fields
                    .iter()
                    .map(|f| (f.field_id, f.name.clone()))
                    .collect()
            })
            .unwrap_or_default();

        let storage_manifests: HashMap<i64, &str> = meta
            .storagev2_manifest_list
            .iter()
            .filter_map(|e| Some((e.segment_id?.0, e.manifest.as_deref()?)))
            .collect();

        let mut segments = Vec::new();
        let mut collection_l0_deltalogs = Vec::new();

        for raw_manifest_path in &meta.manifest_list {
            let rel_path = normalize_relative_key(raw_manifest_path);
            let seg_bytes = self.client.get_bytes(&rel_path).await?;
            if !seg_bytes.starts_with(AVRO_OCF_MAGIC) {
                return Err(Error::UnsupportedLegacy(format!(
                    "segment manifest {rel_path:?} is not an Avro OCF file (missing Obj\\x01)"
                )));
            }
            let seg = parse_segment_manifest_ocf(&seg_bytes, &rel_path, &field_id_to_name)?;

            if seg.segment_level == SEGMENT_LEVEL_L0 {
                for path in seg.deltalogs {
                    if !collection_l0_deltalogs.iter().any(|p| p == &path) {
                        collection_l0_deltalogs.push(path);
                    }
                }
                continue;
            }

            if seg.storage_version < MIN_STORAGE_VERSION {
                return Err(Error::UnsupportedLegacy(format!(
                    "segment {} uses storage_version={}, expected StorageV3 (>= {MIN_STORAGE_VERSION})",
                    seg.segment_id, seg.storage_version
                )));
            }

            let manifest_ref = storage_manifests.get(&seg.segment_id).copied().ok_or_else(|| {
                Error::Manifest(format!(
                    "StorageV3 segment {} missing entry in storagev2_manifest_list",
                    seg.segment_id
                ))
            })?;
            let (manifest_version, raw_base_path) = ManifestRefJson::parse(manifest_ref)?;
            let manifest_base_path = normalize_relative_key(&raw_base_path);

            let root_prefix = manifest_base_path
                .split_once("insert_log/")
                .map(|(p, _)| p)
                .unwrap_or("");
            let snapshot_indexes: Vec<ManifestIndexInfo> = seg
                .index_files
                .into_iter()
                .map(|mut idx| {
                    idx.index_file_keys = idx
                        .index_file_keys
                        .into_iter()
                        .map(|k| {
                            if k.contains('/') {
                                normalize_relative_key(&k)
                            } else if idx.index_store_path_version == 1 {
                                format!(
                                    "{}/_index/{}/{}/{}",
                                    manifest_base_path.trim_end_matches('/'),
                                    idx.build_id,
                                    idx.index_version,
                                    k
                                )
                            } else {
                                format!(
                                    "{root_prefix}index_files/{}/{}/{}/{}/{}",
                                    idx.build_id,
                                    idx.index_version,
                                    seg.partition_id,
                                    seg.segment_id,
                                    k
                                )
                            }
                        })
                        .collect();
                    idx
                })
                .collect();

            segments.push(SegmentSplit {
                segment_id: seg.segment_id,
                partition_id: seg.partition_id,
                num_rows: seg.num_of_rows.max(0) as u64,
                manifest_base_path,
                manifest_version,
                segment_deltalogs: seg.deltalogs,
                snapshot_indexes,
            });
        }

        segments.sort_by_key(|s| s.segment_id);

        Ok(CollectionSnapshot {
            db_name,
            collection_name,
            collection_id,
            schema,
            pk_column,
            ts_column: None,
            segments,
            collection_l0_deltalogs,
        })
    }
}

struct ParsedSegmentDesc {
    segment_id: i64,
    partition_id: i64,
    segment_level: i64,
    num_of_rows: i64,
    storage_version: i64,
    deltalogs: Vec<String>,
    index_files: Vec<ManifestIndexInfo>,
}

fn parse_segment_manifest_ocf(
    bytes: &[u8],
    path: &str,
    field_id_to_name: &HashMap<i64, String>,
) -> Result<ParsedSegmentDesc> {
    let reader = AvroReader::new(Cursor::new(bytes))?;
    let mut records = Vec::new();
    for item in reader {
        records.push(item?);
    }
    if records.len() != 1 {
        return Err(Error::Manifest(format!(
            "segment manifest {path:?} contains {} records, expected 1",
            records.len()
        )));
    }
    let rec = &records[0];
    let get_long = |name: &str, default: i64| -> i64 {
        avro_field(rec, name).and_then(avro_as_i64).unwrap_or(default)
    };

    let mut deltalogs = Vec::new();
    if let Some(groups) = avro_field(rec, "deltalog_files").and_then(avro_as_array) {
        for group in groups {
            if let Some(binlogs) = avro_field(group, "binlogs").and_then(avro_as_array) {
                for binlog in binlogs {
                    if let Some(lp) = avro_field(binlog, "log_path").and_then(avro_as_str)
                        && !lp.is_empty()
                    {
                        deltalogs.push(normalize_relative_key(lp));
                    }
                }
            }
        }
    }

    let mut index_files = Vec::new();
    if let Some(raw_idxs) = avro_field(rec, "index_files").and_then(avro_as_array) {
        for raw_idx in raw_idxs {
            let mut properties = HashMap::new();
            if let Some(params) = avro_field(raw_idx, "index_params").and_then(avro_as_array) {
                for kv in params {
                    if let (Some(k), Some(v)) = (
                        avro_field(kv, "key").and_then(avro_as_str),
                        avro_field(kv, "value").and_then(avro_as_str),
                    ) {
                        properties.insert(k.to_string(), v.to_string());
                    }
                }
            }
            let index_type = avro_field(raw_idx, "index_type")
                .and_then(avro_as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .or_else(|| properties.get("index_type").cloned())
                .unwrap_or_default();
            if index_type.is_empty() {
                continue;
            }
            let field_id = avro_field(raw_idx, "field_id").and_then(avro_as_i64).unwrap_or(0);
            let column_name = field_id_to_name
                .get(&field_id)
                .cloned()
                .unwrap_or_else(|| field_id.to_string());
            let index_name = avro_field(raw_idx, "index_name")
                .and_then(avro_as_str)
                .unwrap_or_default()
                .to_string();
            let index_file_keys: Vec<String> = avro_field(raw_idx, "index_file_paths")
                .and_then(avro_as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(avro_as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            if index_file_keys.is_empty() {
                continue;
            }
            index_files.push(ManifestIndexInfo {
                column_name,
                index_name,
                index_type,
                path: String::new(),
                field_id,
                index_id: avro_field(raw_idx, "index_id").and_then(avro_as_i64).unwrap_or(0),
                build_id: avro_field(raw_idx, "build_id").and_then(avro_as_i64).unwrap_or(0),
                index_version: avro_field(raw_idx, "index_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0),
                num_rows: avro_field(raw_idx, "num_rows").and_then(avro_as_i64).unwrap_or(0),
                serialized_size: avro_field(raw_idx, "serialized_size")
                    .and_then(avro_as_i64)
                    .unwrap_or(0),
                mem_size: avro_field(raw_idx, "mem_size").and_then(avro_as_i64).unwrap_or(0),
                current_index_version: avro_field(raw_idx, "current_index_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0) as i32,
                current_scalar_index_version: avro_field(raw_idx, "current_scalar_index_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0) as i32,
                index_store_path_version: avro_field(raw_idx, "index_store_path_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0) as i32,
                index_file_keys,
                properties,
            });
        }
    }

    Ok(ParsedSegmentDesc {
        segment_id: get_long("segment_id", -1),
        partition_id: get_long("partition_id", -1),
        segment_level: get_long("segment_level", 0),
        num_of_rows: get_long("num_of_rows", 0),
        storage_version: get_long("storage_version", 0),
        deltalogs,
        index_files,
    })
}

fn normalize_relative_key(key: &str) -> String {
    let stripped = if let Some(idx) = key.find("://") {
        let rest = &key[idx + 3..];
        match rest.find('/') {
            Some(slash) => &rest[slash + 1..],
            None => rest,
        }
    } else {
        key
    };
    stripped.trim_start_matches('/').to_string()
}

/// Avro OCF schema for Milvus 3.0 Snapshot v6+ per-segment manifests (used in tests).
pub const SNAPSHOT_SEGMENT_OCF_SCHEMA: &str = r#"{
  "type": "record",
  "name": "SegmentDescription",
  "fields": [
    {"name": "segment_id", "type": "long"},
    {"name": "partition_id", "type": "long"},
    {"name": "segment_level", "type": "long"},
    {"name": "num_of_rows", "type": "long"},
    {"name": "storage_version", "type": "long"},
    {
      "name": "deltalog_files",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "FieldBinlog",
          "fields": [
            {"name": "field_id", "type": "long"},
            {
              "name": "binlogs",
              "type": {
                "type": "array",
                "items": {
                  "type": "record",
                  "name": "Binlog",
                  "fields": [
                    {"name": "log_path", "type": "string"}
                  ]
                }
              }
            }
          ]
        }
      },
      "default": []
    }
  ]
}"#;

fn avro_unwrap(v: &AvroValue) -> Option<&AvroValue> {
    match v {
        AvroValue::Union(_, inner) => avro_unwrap(inner),
        AvroValue::Null => None,
        other => Some(other),
    }
}

fn avro_field<'a>(record: &'a AvroValue, name: &str) -> Option<&'a AvroValue> {
    let AvroValue::Record(fields) = avro_unwrap(record)? else {
        return None;
    };
    fields
        .iter()
        .find(|(k, _)| k == name)
        .and_then(|(_, v)| avro_unwrap(v))
}

fn avro_as_array(v: &AvroValue) -> Option<&[AvroValue]> {
    match avro_unwrap(v)? {
        AvroValue::Array(items) => Some(items.as_slice()),
        _ => None,
    }
}

fn avro_as_str(v: &AvroValue) -> Option<&str> {
    match avro_unwrap(v)? {
        AvroValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn avro_as_i64(v: &AvroValue) -> Option<i64> {
    match avro_unwrap(v)? {
        AvroValue::Long(n) => Some(*n),
        AvroValue::Int(n) => Some(i64::from(*n)),
        _ => None,
    }
}
