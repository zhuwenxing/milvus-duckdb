//! Milvus 3.0 StorageV3 Avro OCF manifest parser (`_metadata/manifest-<ver>.avro`).
//!
//! Zero-legacy policy:
//! - Only self-describing Avro Object Container Files (OCF) are accepted.
//! - Only StorageV3 column groups (`vortex` / `parquet`) and `_delta/` / L0
//!   Parquet deltalogs are supported.

use std::collections::HashMap;
use std::io::Cursor;

use apache_avro::Reader as AvroReader;
use apache_avro::types::Value as AvroValue;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::io::StorageClient;

/// Avro OCF magic header (`Obj\x01`).
pub const AVRO_OCF_MAGIC: &[u8; 4] = b"Obj\x01";

/// Physical columnar file format of a StorageV3 column group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnGroupFormat {
    Vortex,
    Parquet,
}

impl ColumnGroupFormat {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "vortex" => Ok(Self::Vortex),
            "parquet" => Ok(Self::Parquet),
            other => Err(Error::Manifest(format!(
                "unsupported StorageV3 column group format {other:?} (expected 'vortex' or 'parquet')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vortex => "vortex",
            Self::Parquet => "parquet",
        }
    }
}

/// One physical data file inside a StorageV3 column group.
#[derive(Debug, Clone)]
pub struct ColumnGroupFile {
    /// Path relative to the segment base (resolved from `_data/<path>` when relative).
    pub path: String,
    pub start_index: Option<i64>,
    pub end_index: Option<i64>,
    pub properties: HashMap<String, String>,
}

/// One column group inside a StorageV3 manifest.
#[derive(Debug, Clone)]
pub struct ColumnGroup {
    pub columns: Vec<String>,
    pub format: ColumnGroupFormat,
    pub files: Vec<ColumnGroupFile>,
}

/// One delta log reference recorded in a StorageV3 manifest.
#[derive(Debug, Clone)]
pub struct DeltaLogEntry {
    pub path: String,
    pub num_entries: i64,
}

/// One statistics entry recorded in a StorageV3 manifest (`stats` map), e.g.
/// `text_index.<field_id>` pointing to `_stats/text_index.<field_id>/...`.
#[derive(Debug, Clone, Default)]
pub struct ManifestStatsEntry {
    pub paths: Vec<String>,
    pub metadata: HashMap<String, String>,
}

/// Resolved location of a Tantivy full-text or inverted index artifact.
#[derive(Debug, Clone)]
pub struct TantivyArtifactLocation {
    pub cache_key: String,
    pub index_type: String,
    /// `(file_basename, full_storage_path)` pairs to stage into the Tantivy directory.
    pub files: Vec<(String, String)>,
}

/// One completed index artifact recorded in a StorageV3 manifest (`indexes` field).
///
/// Mirrors `milvus_storage::api::Index` (`LoonIndexInfo` / `ManifestIndexInfo`).
#[derive(Debug, Clone)]
pub struct ManifestIndexInfo {
    pub column_name: String,
    pub index_name: String,
    pub index_type: String,
    /// Resolved artifact directory prefix (e.g. `{segment_base}/_index/{build_id}/{index_version}`).
    pub path: String,
    pub field_id: i64,
    pub index_id: i64,
    pub build_id: i64,
    pub index_version: i64,
    pub num_rows: i64,
    pub serialized_size: i64,
    pub mem_size: i64,
    pub current_index_version: i32,
    pub current_scalar_index_version: i32,
    pub index_store_path_version: i32,
    /// Relative keys under `path` (e.g. `SLICE_META`, `hnsw_0`, `valid_data`).
    pub index_file_keys: Vec<String>,
    /// Index build/load properties (e.g. `metric_type`, `M`, `efConstruction`, `nlist`).
    pub properties: HashMap<String, String>,
}

impl ManifestIndexInfo {
    /// Return the configured metric type from `properties`, if present.
    pub fn metric_type(&self) -> Option<&str> {
        self.properties
            .get("metric_type")
            .or_else(|| self.properties.get("METRIC_TYPE"))
            .map(String::as_str)
    }

    /// Returns `true` if this manifest entry represents a Knowhere dense/binary vector index.
    pub fn is_knowhere_dense_or_binary_index(&self) -> bool {
        matches!(
            self.index_type.to_ascii_uppercase().as_str(),
            "FLAT"
                | "IVF_FLAT"
                | "IVF_SQ8"
                | "IVF_PQ"
                | "IVF_RABITQ"
                | "HNSW"
                | "HNSW_SQ"
                | "HNSW_PQ"
                | "HNSW_PRQ"
                | "SCANN"
                | "DISKANN"
                | "AISAQ"
                | "BIN_FLAT"
                | "BIN_IVF_FLAT"
                | "AUTOINDEX"
        )
    }

    /// Returns `true` if this index uses file-backed disk loading (`DISKANN` / `AISAQ`).
    pub fn is_disk_index(&self) -> bool {
        matches!(
            self.index_type.to_ascii_uppercase().as_str(),
            "DISKANN" | "AISAQ"
        )
    }

    /// Returns `true` if this manifest entry represents a Tantivy scalar inverted or ngram index.
    pub fn is_tantivy_scalar_index(&self) -> bool {
        matches!(
            self.index_type.to_ascii_uppercase().as_str(),
            "INVERTED" | "NGRAM" | "MARISA" | "TEXT" | "BM25"
        )
    }

    /// Resolve every `index_file_keys` entry to `(file_key_basename, storage_path)`.
    pub fn resolved_files(&self) -> Vec<(String, String)> {
        let prefix = self.path.trim_end_matches('/');
        self.index_file_keys
            .iter()
            .map(|key| {
                let basename = key
                    .rsplit('/')
                    .next()
                    .unwrap_or(key.as_str())
                    .to_string();
                let full_path = if key.contains("://") || key.starts_with('/') {
                    key.clone()
                } else if prefix.is_empty() {
                    key.trim_start_matches('/').to_string()
                } else {
                    format!("{prefix}/{}", key.trim_start_matches('/'))
                };
                (basename, full_path)
            })
            .collect()
    }
}

/// Parsed Milvus 3.0 StorageV3 segment manifest (`_metadata/manifest-<ver>.avro`).
#[derive(Debug, Clone)]
pub struct StorageV3Manifest {
    pub version: i64,
    pub base_path: String,
    pub column_groups: Vec<ColumnGroup>,
    pub delta_logs: Vec<DeltaLogEntry>,
    pub stats: HashMap<String, ManifestStatsEntry>,
    pub indexes: Vec<ManifestIndexInfo>,
}

impl StorageV3Manifest {
    /// Load and parse `{segment_base}/_metadata/manifest-{version}.avro`.
    pub async fn load(
        client: &StorageClient,
        segment_base: &str,
        version: i64,
    ) -> Result<Self> {
        let base = segment_base.trim_matches('/');
        let manifest_rel = if base.is_empty() {
            format!("_metadata/manifest-{version}.avro")
        } else {
            format!("{base}/_metadata/manifest-{version}.avro")
        };
        let bytes = client.get_bytes(&manifest_rel).await?;
        Self::parse_ocf(&bytes, base, version)
    }

    /// Parse raw Avro OCF bytes of a `milvus-storage` manifest.
    pub fn parse_ocf(bytes: &[u8], segment_base: &str, version: i64) -> Result<Self> {
        if !bytes.starts_with(AVRO_OCF_MAGIC) {
            return Err(Error::UnsupportedLegacy(
                "pre-OCF raw Avro StorageV3 manifests are not supported; expected Obj\\x01 OCF header"
                    .into(),
            ));
        }
        let reader = AvroReader::new(Cursor::new(bytes))?;
        let mut records = Vec::new();
        for item in reader {
            records.push(item?);
        }
        if records.len() != 1 {
            return Err(Error::Manifest(format!(
                "expected 1 record in StorageV3 manifest, found {}",
                records.len()
            )));
        }
        let root = &records[0];
        let base = segment_base.trim_matches('/');

        let raw_groups = avro_field(root, "column_groups")
            .and_then(avro_as_array)
            .ok_or_else(|| Error::Manifest("StorageV3 manifest missing column_groups array".into()))?;

        let mut column_groups = Vec::with_capacity(raw_groups.len());
        for group in raw_groups {
            let columns = avro_field(group, "columns")
                .and_then(avro_as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(avro_as_str)
                        .map(ToOwned::to_owned)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();

            let format_str = avro_field(group, "format")
                .and_then(avro_as_str)
                .ok_or_else(|| Error::Manifest("column_group missing format".into()))?;
            let format = ColumnGroupFormat::parse(format_str)?;

            let raw_files = avro_field(group, "files")
                .and_then(avro_as_array)
                .ok_or_else(|| Error::Manifest("column_group missing files array".into()))?;

            let mut files = Vec::with_capacity(raw_files.len());
            for file in raw_files {
                let raw_path = avro_field(file, "path")
                    .and_then(avro_as_str)
                    .ok_or_else(|| Error::Manifest("column_group file missing path".into()))?;
                let resolved_path = resolve_manifest_data_path(base, "_data", raw_path);
                let start_index = avro_field(file, "start_index").and_then(avro_as_i64);
                let end_index = avro_field(file, "end_index").and_then(avro_as_i64);
                let properties = avro_field(file, "properties")
                    .map(avro_as_string_map)
                    .unwrap_or_default();
                files.push(ColumnGroupFile {
                    path: resolved_path,
                    start_index,
                    end_index,
                    properties,
                });
            }

            column_groups.push(ColumnGroup {
                columns,
                format,
                files,
            });
        }

        let mut delta_logs = Vec::new();
        if let Some(raw_deltas) = avro_field(root, "delta_logs").and_then(avro_as_array) {
            for delta in raw_deltas {
                if let Some(raw_path) = avro_field(delta, "path").and_then(avro_as_str) {
                    let resolved = resolve_manifest_data_path(base, "_delta", raw_path);
                    let num_entries = avro_field(delta, "num_entries")
                        .and_then(avro_as_i64)
                        .unwrap_or(0);
                    delta_logs.push(DeltaLogEntry {
                        path: resolved,
                        num_entries,
                    });
                }
            }
        }

        let mut stats = HashMap::new();
        if let Some(AvroValue::Map(raw_stats)) = avro_field(root, "stats") {
            for (stat_key, stat_val) in raw_stats {
                let paths = avro_field(stat_val, "paths")
                    .and_then(avro_as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(avro_as_str)
                            .map(|p| resolve_manifest_data_path(base, "_stats", p))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let metadata = avro_field(stat_val, "metadata")
                    .map(avro_as_string_map)
                    .unwrap_or_default();
                stats.insert(stat_key.clone(), ManifestStatsEntry { paths, metadata });
            }
        }

        let mut indexes = Vec::new();
        if let Some(raw_indexes) = avro_field(root, "indexes").and_then(avro_as_array) {
            for raw_idx in raw_indexes {
                let column_name = avro_field(raw_idx, "column_name")
                    .and_then(avro_as_str)
                    .unwrap_or_default()
                    .to_string();
                let index_name = avro_field(raw_idx, "index_name")
                    .and_then(avro_as_str)
                    .unwrap_or_default()
                    .to_string();
                let index_type = avro_field(raw_idx, "index_type")
                    .and_then(avro_as_str)
                    .unwrap_or_default()
                    .to_string();
                let raw_path = avro_field(raw_idx, "path")
                    .and_then(avro_as_str)
                    .unwrap_or_default();
                let resolved_path = resolve_manifest_data_path(base, "_index", raw_path);
                let field_id = avro_field(raw_idx, "field_id")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let index_id = avro_field(raw_idx, "index_id")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let build_id = avro_field(raw_idx, "build_id")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let index_version = avro_field(raw_idx, "index_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let num_rows = avro_field(raw_idx, "num_rows")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let serialized_size = avro_field(raw_idx, "serialized_size")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let mem_size = avro_field(raw_idx, "mem_size")
                    .and_then(avro_as_i64)
                    .unwrap_or(0);
                let current_index_version = avro_field(raw_idx, "current_index_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0) as i32;
                let current_scalar_index_version =
                    avro_field(raw_idx, "current_scalar_index_version")
                        .and_then(avro_as_i64)
                        .unwrap_or(0) as i32;
                let index_store_path_version = avro_field(raw_idx, "index_store_path_version")
                    .and_then(avro_as_i64)
                    .unwrap_or(0) as i32;
                let index_file_keys = avro_field(raw_idx, "index_file_keys")
                    .and_then(avro_as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(avro_as_str)
                            .map(ToOwned::to_owned)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let properties = avro_field(raw_idx, "properties")
                    .map(avro_as_string_map)
                    .unwrap_or_default();

                if !index_type.is_empty() {
                    indexes.push(ManifestIndexInfo {
                        column_name,
                        index_name,
                        index_type,
                        path: resolved_path,
                        field_id,
                        index_id,
                        build_id,
                        index_version,
                        num_rows,
                        serialized_size,
                        mem_size,
                        current_index_version,
                        current_scalar_index_version,
                        index_store_path_version,
                        index_file_keys,
                        properties,
                    });
                }
            }
        }

        Ok(Self {
            version,
            base_path: base.to_string(),
            column_groups,
            delta_logs,
            stats,
            indexes,
        })
    }

    /// Return all unique column names declared across all column groups in order.
    pub fn declared_columns(&self) -> Vec<String> {
        let mut out = Vec::new();
        for group in &self.column_groups {
            for col in &group.columns {
                if !out.iter().any(|existing| existing == col) {
                    out.push(col.clone());
                }
            }
        }
        out
    }

    /// Estimate the total row count in this segment from column-group file index ranges
    /// (falling back to index metadata `num_rows` if index ranges are absent).
    pub fn estimated_rows(&self) -> u64 {
        if let Some(group) = self.column_groups.first() {
            let mut sum: u64 = 0;
            let mut saw_range = false;
            for f in &group.files {
                if let (Some(start), Some(end)) = (f.start_index, f.end_index)
                    && end >= start
                {
                    sum += (end - start) as u64;
                    saw_range = true;
                }
            }
            if saw_range {
                return sum;
            }
        }
        self.indexes
            .iter()
            .map(|i| i.num_rows.max(0) as u64)
            .max()
            .unwrap_or(0)
    }

    /// Merge external index metadata discovered from a Milvus 3.0 Snapshot v6+
    /// segment OCF (`index_files`) when not already published into `_metadata/manifest-*.avro`.
    pub fn merge_external_indexes(&mut self, extra: &[ManifestIndexInfo]) {
        for idx in extra {
            let duplicate = self.indexes.iter().any(|existing| {
                (idx.build_id > 0 && existing.build_id == idx.build_id)
                    || (!idx.index_name.is_empty()
                        && existing.index_name == idx.index_name
                        && existing.field_id == idx.field_id)
            });
            if !duplicate {
                self.indexes.push(idx.clone());
            }
        }
    }

    /// Find a published Knowhere vector index matching the given column (by logical name,
    /// physical column name, or `field_id`).
    pub fn find_vector_index(
        &self,
        logical_column: &str,
        physical_column: Option<&str>,
        field_id: Option<i64>,
    ) -> Option<&ManifestIndexInfo> {
        self.indexes.iter().find(|idx| {
            if !idx.is_knowhere_dense_or_binary_index() {
                return false;
            }
            if let Some(fid) = field_id
                && idx.field_id > 0
                && idx.field_id == fid
            {
                return true;
            }
            if idx.column_name == logical_column {
                return true;
            }
            if let Some(phys) = physical_column
                && idx.column_name == phys
            {
                return true;
            }
            false
        })
    }

    /// Find a published Tantivy scalar `INVERTED` or `NGRAM` index matching the column.
    pub fn find_inverted_index(
        &self,
        logical_column: &str,
        physical_column: Option<&str>,
        field_id: Option<i64>,
    ) -> Option<TantivyArtifactLocation> {
        let idx = self.indexes.iter().find(|idx| {
            let ty = idx.index_type.to_ascii_uppercase();
            if ty != "INVERTED" && ty != "NGRAM" {
                return false;
            }
            if let Some(fid) = field_id
                && idx.field_id > 0
                && idx.field_id == fid
            {
                return true;
            }
            if idx.column_name == logical_column {
                return true;
            }
            if let Some(phys) = physical_column
                && idx.column_name == phys
            {
                return true;
            }
            false
        })?;
        Some(TantivyArtifactLocation {
            cache_key: format!(
                "tantivy_idx_{}_{}_{}",
                self.base_path, idx.build_id, idx.index_version
            ),
            index_type: idx.index_type.clone(),
            files: idx.resolved_files(),
        })
    }

    /// Find a published Milvus full-text (`TEXT` / BM25) Tantivy index matching the column:
    /// 1. Checks StorageV3 `stats["text_index.<field_id>"]` (and `stats["text_index.<col>"]`)
    /// 2. Falls back to `indexes` entries with `index_type` in `("TEXT", "BM25", "INVERTED")`
    pub fn find_text_index(
        &self,
        logical_column: &str,
        physical_column: Option<&str>,
        field_id: Option<i64>,
    ) -> Option<TantivyArtifactLocation> {
        let mut candidate_stat_keys = Vec::new();
        if let Some(fid) = field_id {
            candidate_stat_keys.push(format!("text_index.{fid}"));
        }
        candidate_stat_keys.push(format!("text_index.{logical_column}"));
        if let Some(phys) = physical_column {
            candidate_stat_keys.push(format!("text_index.{phys}"));
        }

        for key in candidate_stat_keys {
            if let Some(entry) = self.stats.get(&key)
                && !entry.paths.is_empty()
            {
                let files: Vec<(String, String)> = entry
                    .paths
                    .iter()
                    .map(|full| {
                        let base = full
                            .rsplit('/')
                            .next()
                            .unwrap_or(full.as_str())
                            .to_string();
                        (base, full.clone())
                    })
                    .collect();
                return Some(TantivyArtifactLocation {
                    cache_key: format!("tantivy_stat_{}_{key}", self.base_path),
                    index_type: "TANTIVY_BM25".to_string(),
                    files,
                });
            }
        }

        let idx = self.indexes.iter().find(|idx| {
            let ty = idx.index_type.to_ascii_uppercase();
            if ty != "TEXT" && ty != "BM25" && ty != "INVERTED" {
                return false;
            }
            if let Some(fid) = field_id
                && idx.field_id > 0
                && idx.field_id == fid
            {
                return true;
            }
            if idx.column_name == logical_column {
                return true;
            }
            if let Some(phys) = physical_column
                && idx.column_name == phys
            {
                return true;
            }
            false
        })?;
        Some(TantivyArtifactLocation {
            cache_key: format!(
                "tantivy_idx_{}_{}_{}",
                self.base_path, idx.build_id, idx.index_version
            ),
            index_type: if idx.index_type.eq_ignore_ascii_case("INVERTED") {
                "TANTIVY_INVERTED".to_string()
            } else {
                "TANTIVY_BM25".to_string()
            },
            files: idx.resolved_files(),
        })
    }
}

/// Resolve a file path inside a manifest relative to `{base}/{subdir}/` unless
/// it is already absolute or URI-qualified.
fn resolve_manifest_data_path(base: &str, subdir: &str, raw_path: &str) -> String {
    if raw_path.contains("://") || raw_path.starts_with('/') {
        return raw_path.to_string();
    }
    // Some manifests already include `_data/` or `_delta/` prefix.
    let rel = if raw_path.starts_with(&format!("{subdir}/")) {
        raw_path.to_string()
    } else {
        format!("{subdir}/{raw_path}")
    };
    if base.is_empty() {
        rel
    } else {
        format!("{base}/{rel}")
    }
}

/// JSON manifest reference string stored in Milvus 3.0 `storagev2_manifest_list`
/// (`{"ver": 1, "base_path": "..."}`).
#[derive(Debug, Deserialize)]
pub struct ManifestRefJson {
    #[serde(alias = "ver")]
    pub version: Option<i64>,
    pub base_path: String,
}

impl ManifestRefJson {
    pub fn parse(raw: &str) -> Result<(i64, String)> {
        let parsed: Self = serde_json::from_str(raw)?;
        Ok((parsed.version.unwrap_or(1), parsed.base_path))
    }
}

/// Avro OCF schema used by `milvus-storage` manifests (handy for tests and validation).
pub const STORAGE_V3_MANIFEST_AVRO_SCHEMA: &str = r#"{
  "type": "record",
  "name": "Manifest",
  "fields": [
    {
      "name": "column_groups",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "ColumnGroup",
          "fields": [
            {"name": "columns", "type": {"type": "array", "items": "string"}},
            {"name": "format", "type": "string"},
            {
              "name": "files",
              "type": {
                "type": "array",
                "items": {
                  "type": "record",
                  "name": "ColumnGroupFile",
                  "fields": [
                    {"name": "path", "type": "string"},
                    {"name": "start_index", "type": ["null", "long"], "default": null},
                    {"name": "end_index", "type": ["null", "long"], "default": null},
                    {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
                  ]
                }
              }
            }
          ]
        }
      }
    },
    {
      "name": "delta_logs",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "DeltaLog",
          "fields": [
            {"name": "path", "type": "string"},
            {"name": "num_entries", "type": "long", "default": 0}
          ]
        }
      },
      "default": []
    },
    {
      "name": "indexes",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "Index",
          "fields": [
            {"name": "column_name", "type": "string"},
            {"name": "index_name", "type": "string", "default": ""},
            {"name": "index_type", "type": "string"},
            {"name": "path", "type": "string"},
            {"name": "field_id", "type": "long", "default": 0},
            {"name": "index_id", "type": "long", "default": 0},
            {"name": "build_id", "type": "long", "default": 0},
            {"name": "index_version", "type": "long", "default": 0},
            {"name": "num_rows", "type": "long", "default": 0},
            {"name": "serialized_size", "type": "long", "default": 0},
            {"name": "mem_size", "type": "long", "default": 0},
            {"name": "current_index_version", "type": "int", "default": 0},
            {"name": "current_scalar_index_version", "type": "int", "default": 0},
            {"name": "index_store_path_version", "type": "int", "default": 0},
            {"name": "index_file_keys", "type": {"type": "array", "items": "string"}, "default": []},
            {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
          ]
        }
      },
      "default": []
    }
  ]
}"#;

/// Full StorageV3 manifest Avro OCF schema including `stats` (`text_index.<field_id>`).
pub const STORAGE_V3_MANIFEST_WITH_STATS_AVRO_SCHEMA: &str = r#"{
  "type": "record",
  "name": "Manifest",
  "fields": [
    {
      "name": "column_groups",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "ColumnGroup",
          "fields": [
            {"name": "columns", "type": {"type": "array", "items": "string"}},
            {"name": "format", "type": "string"},
            {
              "name": "files",
              "type": {
                "type": "array",
                "items": {
                  "type": "record",
                  "name": "ColumnGroupFile",
                  "fields": [
                    {"name": "path", "type": "string"},
                    {"name": "start_index", "type": ["null", "long"], "default": null},
                    {"name": "end_index", "type": ["null", "long"], "default": null},
                    {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
                  ]
                }
              }
            }
          ]
        }
      }
    },
    {
      "name": "delta_logs",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "DeltaLog",
          "fields": [
            {"name": "path", "type": "string"},
            {"name": "num_entries", "type": "long", "default": 0}
          ]
        }
      },
      "default": []
    },
    {
      "name": "stats",
      "type": {
        "type": "map",
        "values": {
          "type": "record",
          "name": "Statistics",
          "fields": [
            {"name": "paths", "type": {"type": "array", "items": "string"}},
            {"name": "metadata", "type": {"type": "map", "values": "string"}, "default": {}}
          ]
        }
      },
      "default": {}
    },
    {
      "name": "indexes",
      "type": {
        "type": "array",
        "items": {
          "type": "record",
          "name": "Index",
          "fields": [
            {"name": "column_name", "type": "string"},
            {"name": "index_name", "type": "string", "default": ""},
            {"name": "index_type", "type": "string"},
            {"name": "path", "type": "string"},
            {"name": "field_id", "type": "long", "default": 0},
            {"name": "index_id", "type": "long", "default": 0},
            {"name": "build_id", "type": "long", "default": 0},
            {"name": "index_version", "type": "long", "default": 0},
            {"name": "num_rows", "type": "long", "default": 0},
            {"name": "serialized_size", "type": "long", "default": 0},
            {"name": "mem_size", "type": "long", "default": 0},
            {"name": "current_index_version", "type": "int", "default": 0},
            {"name": "current_scalar_index_version", "type": "int", "default": 0},
            {"name": "index_store_path_version", "type": "int", "default": 0},
            {"name": "index_file_keys", "type": {"type": "array", "items": "string"}, "default": []},
            {"name": "properties", "type": {"type": "map", "values": "string"}, "default": {}}
          ]
        }
      },
      "default": []
    }
  ]
}"#;

fn avro_unwrap_union(v: &AvroValue) -> Option<&AvroValue> {
    match v {
        AvroValue::Union(_, inner) => avro_unwrap_union(inner),
        AvroValue::Null => None,
        other => Some(other),
    }
}

fn avro_field<'a>(record: &'a AvroValue, name: &str) -> Option<&'a AvroValue> {
    let inner = avro_unwrap_union(record)?;
    let AvroValue::Record(fields) = inner else {
        return None;
    };
    fields
        .iter()
        .find(|(k, _)| k == name)
        .and_then(|(_, v)| avro_unwrap_union(v))
}

fn avro_as_array(v: &AvroValue) -> Option<&[AvroValue]> {
    match avro_unwrap_union(v)? {
        AvroValue::Array(items) => Some(items.as_slice()),
        _ => None,
    }
}

fn avro_as_str(v: &AvroValue) -> Option<&str> {
    match avro_unwrap_union(v)? {
        AvroValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn avro_as_i64(v: &AvroValue) -> Option<i64> {
    match avro_unwrap_union(v)? {
        AvroValue::Long(n) => Some(*n),
        AvroValue::Int(n) => Some(i64::from(*n)),
        _ => None,
    }
}

fn avro_as_string_map(v: &AvroValue) -> HashMap<String, String> {
    match avro_unwrap_union(v) {
        Some(AvroValue::Map(map)) => map
            .iter()
            .filter_map(|(k, val)| Some((k.clone(), avro_as_str(val)?.to_string())))
            .collect(),
        _ => HashMap::new(),
    }
}
