//! Direct Milvus 3.0 Storage Root (`bucket` + `rootPath`) discovery & reading —
//! **ZERO Snapshot required!**
//!
//! Given a Milvus 3.0 storage root URI (e.g., `s3://my-bucket/files`,
//! `minio://host:9000/my-bucket/files`, `/var/lib/milvus/data`, or a direct
//! collection path `s3://my-bucket/files/insert_log/<collection_id>`), discovers:
//!
//! 1. All StorageV3 collections and segments under
//!    `{rootPath}/insert_log/<collection_id>/<partition_id>/<segment_id>/_metadata/manifest-<ver>.avro`
//!    (selecting the highest committed `<ver>` per segment).
//! 2. Collection-level L0 deltalogs under `{rootPath}/delta_log/<collection_id>/...`.
//! 3. Optional logical schema (`MilvusSchema` with field names, vector dtypes,
//!    primary key, and `analyzer_params`) from:
//!    - Optional Milvus REST v2 `DescribeCollection` metadata lookup (lightweight,
//!      **never creates or pins a Snapshot**), OR
//!    - Any existing `{rootPath}/snapshots/<collection_id>/metadata/*.json` if present
//!      in the same storage root, OR
//!    - Falls back cleanly to physical StorageV3 manifest columns (`"0"`, `"1"`, `"100"`, ...).

use std::collections::{BTreeMap, HashMap};

use crate::catalog::{CatalogResolver, CollectionSnapshot, SegmentSplit, SnapshotOcfResolver};
use crate::error::{Error, Result};
use crate::etcd_meta::{EtcdMetaConfig, EtcdMetaResolver};
use crate::io::{StorageClient, StorageOptions, split_object_store_uri_at_bucket};
use crate::manifest::StorageV3Manifest;
use crate::rest_client::{MilvusRestClient, MilvusRestConfig};
use crate::schema::MilvusSchema;

/// Summary of one StorageV3 collection discovered under `bucket/rootPath`.
#[derive(Debug, Clone)]
pub struct DiscoveredCollection {
    pub collection_id: i64,
    pub collection_name: String,
    pub segment_count: usize,
    pub delta_log_count: usize,
    pub max_manifest_version: i64,
    pub has_schema: bool,
    pub schema_source: &'static str,
}

/// Target selector when opening a collection from a Milvus storage root.
#[derive(Debug, Clone)]
pub enum StorageCollectionTarget {
    /// Explicit numeric Milvus `collection_id`.
    ById(i64),
    /// Logical collection name (resolved via optional Milvus metadata or existing snapshot metadata).
    ByName(String),
    /// Auto-select if the URI already embeds `/insert_log/<collection_id>` or if
    /// the storage root contains exactly one collection.
    Auto,
}

/// Resolves Milvus 3.0 StorageV3 collections directly from `{bucket}/{rootPath}`.
pub struct StorageRootResolver;

#[derive(Debug, Default)]
struct ScannedCollection {
    /// `(partition_id, segment_id)` -> `(max_version, manifest_base_path)`
    segments: BTreeMap<(i64, i64), (i64, String)>,
    /// Collection-level L0 deltalogs discovered under `{rootPath}/delta_log/<col_id>/...`
    delta_logs: Vec<String>,
    /// Optional latest snapshot metadata JSON discovered under `{rootPath}/snapshots/<col_id>/metadata/*.json`
    latest_snapshot_meta: Option<(i64, String)>,
}

/// Parse a storage root URI into `(storage_client_at_bucket_or_local_root, root_path_prefix, optional_embedded_col_id)`.
pub fn parse_storage_root_uri(
    uri: &str,
    opts: &StorageOptions,
) -> Result<(StorageClient, String, Option<i64>)> {
    let trimmed = uri.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument("storage root URI cannot be empty".into()));
    }

    // Check if the URI directly targets `.../insert_log/<collection_id>`
    let (base_uri, embedded_col_id) = if let Some(pos) = trimmed.rfind("/insert_log/") {
        let after = &trimmed[pos + "/insert_log/".len()..];
        let parts: Vec<&str> = after.split('/').filter(|s| !s.is_empty()).collect();
        if parts.len() == 1
            && let Ok(cid) = parts[0].parse::<i64>()
        {
            (&trimmed[..pos], Some(cid))
        } else {
            (trimmed, None)
        }
    } else {
        (trimmed, None)
    };

    if let Some((bucket_root, root_path)) = split_object_store_uri_at_bucket(base_uri)? {
        let client = StorageClient::open(&bucket_root, opts)?;
        Ok((client, root_path.trim_matches('/').to_string(), embedded_col_id))
    } else {
        let client = StorageClient::open(base_uri, opts)?;
        Ok((client, String::new(), embedded_col_id))
    }
}

/// Returns `true` when `uri` points to a Milvus `insert_log/<collection_id>` collection directory
/// (as opposed to a single segment `<collection_id>/<partition_id>/<segment_id>`).
pub fn is_insert_log_collection_uri(uri: &str) -> bool {
    let trimmed = uri.trim().trim_end_matches('/');
    if let Some(pos) = trimmed.rfind("/insert_log/") {
        let after = &trimmed[pos + "/insert_log/".len()..];
        let parts: Vec<&str> = after.split('/').filter(|s| !s.is_empty()).collect();
        return parts.len() == 1 && parts[0].parse::<i64>().is_ok();
    }
    false
}

impl StorageRootResolver {
    /// Discover all StorageV3 collections present under `root_uri` (`s3://<bucket>/<rootPath>`).
    pub async fn list_collections(
        root_uri: &str,
        opts: &StorageOptions,
        milvus_meta: Option<&MilvusRestConfig>,
    ) -> Result<Vec<DiscoveredCollection>> {
        Self::list_collections_with_etcd(root_uri, opts, None, milvus_meta).await
    }

    /// Discover all StorageV3 collections under `root_uri`, optionally using direct
    /// Birdwatcher-protocol Milvus etcd metadata (**zero Milvus Proxy, zero Snapshot**).
    pub async fn list_collections_with_etcd(
        root_uri: &str,
        opts: &StorageOptions,
        etcd_meta: Option<&EtcdMetaConfig>,
        milvus_meta: Option<&MilvusRestConfig>,
    ) -> Result<Vec<DiscoveredCollection>> {
        if let Some(etcd_cfg) = etcd_meta {
            return EtcdMetaResolver::list_collections(etcd_cfg).await;
        }
        let (client, root_path, embedded_col_id) = parse_storage_root_uri(root_uri, opts)?;
        let scanned = scan_storage_root(&client, &root_path, embedded_col_id).await?;
        let meta_by_id = load_optional_milvus_metadata(milvus_meta).await;

        let rest_client = milvus_meta.and_then(|cfg| MilvusRestClient::new(cfg.clone()).ok());

        let mut out = Vec::with_capacity(scanned.len());
        for (col_id, sc) in &scanned {
            let mut active_seg_count = sc.segments.len();
            if let Some(ref rc) = rest_client
                && meta_by_id.contains_key(col_id)
            {
                let seg_ids: Vec<i64> = sc.segments.keys().map(|(_, sid)| *sid).collect();
                if let Ok(infos) = rc.describe_segments(*col_id, &seg_ids).await
                    && !infos.is_empty()
                {
                    active_seg_count = seg_ids
                        .iter()
                        .filter(|sid| {
                            infos
                                .get(sid)
                                .map(|info| info.is_active_data_segment())
                                .unwrap_or(false)
                        })
                        .count();
                }
            }

            let max_ver = sc
                .segments
                .values()
                .map(|(v, _)| *v)
                .max()
                .unwrap_or(0);
            let (name, has_schema, schema_source) = if let Some((cname, _)) = meta_by_id.get(col_id) {
                (cname.clone(), true, "milvus_metadata")
            } else if sc.latest_snapshot_meta.is_some() {
                let snap_name = try_read_snapshot_name_and_schema(&client, sc)
                    .await
                    .map(|(n, _)| n)
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| format!("col_{col_id}"));
                (snap_name, true, "snapshot_schema")
            } else {
                (format!("col_{col_id}"), false, "physical_manifest")
            };

            out.push(DiscoveredCollection {
                collection_id: *col_id,
                collection_name: name,
                segment_count: active_seg_count,
                delta_log_count: sc.delta_logs.len(),
                max_manifest_version: max_ver,
                has_schema,
                schema_source,
            });
        }
        Ok(out)
    }

    /// Resolve a specific collection directly from `root_uri` (`s3://<bucket>/<rootPath>`)
    /// into a ready-to-scan `(StorageClient, CollectionSnapshot)` with **zero Snapshot creation**.
    pub async fn resolve_collection(
        root_uri: &str,
        target: StorageCollectionTarget,
        opts: &StorageOptions,
        milvus_meta: Option<&MilvusRestConfig>,
    ) -> Result<(StorageClient, CollectionSnapshot)> {
        Self::resolve_collection_with_etcd(root_uri, target, opts, None, milvus_meta).await
    }

    /// Resolve a specific collection from `root_uri`, optionally using direct
    /// Birdwatcher-protocol Milvus etcd metadata (**zero Milvus Proxy, zero Snapshot,
    /// full Knowhere & Tantivy index metadata**).
    pub async fn resolve_collection_with_etcd(
        root_uri: &str,
        target: StorageCollectionTarget,
        opts: &StorageOptions,
        etcd_meta: Option<&EtcdMetaConfig>,
        milvus_meta: Option<&MilvusRestConfig>,
    ) -> Result<(StorageClient, CollectionSnapshot)> {
        let (client, root_path, embedded_col_id) = parse_storage_root_uri(root_uri, opts)?;
        if let Some(etcd_cfg) = etcd_meta {
            let effective_target = match (target, embedded_col_id) {
                (StorageCollectionTarget::Auto, Some(id)) => StorageCollectionTarget::ById(id),
                (other, _) => other,
            };
            return EtcdMetaResolver::resolve_collection(
                etcd_cfg,
                client,
                &root_path,
                effective_target,
            )
            .await;
        }
        let meta_by_id = load_optional_milvus_metadata(milvus_meta).await;

        let filter_col_id = match (&target, embedded_col_id) {
            (StorageCollectionTarget::ById(id), _) => Some(*id),
            (StorageCollectionTarget::ByName(name), _) => {
                meta_by_id
                    .iter()
                    .find(|(_, (cname, _))| cname == name)
                    .map(|(cid, _)| *cid)
            }
            (StorageCollectionTarget::Auto, Some(id)) => Some(id),
            (StorageCollectionTarget::Auto, None) => None,
        };

        let scanned = scan_storage_root(&client, &root_path, filter_col_id).await?;
        if scanned.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "no StorageV3 segments found under {root_uri:?} (expected {{rootPath}}/insert_log/<col_id>/<part_id>/<seg_id>/_metadata/manifest-<ver>.avro)"
            )));
        }

        // Resolve target collection_id
        let selected_col_id = match target {
            StorageCollectionTarget::ById(id) => {
                if !scanned.contains_key(&id) {
                    return Err(Error::InvalidArgument(format!(
                        "collection_id {id} not found under {root_uri:?}"
                    )));
                }
                id
            }
            StorageCollectionTarget::ByName(ref name) => {
                // 1) Match by Milvus metadata
                if let Some((cid, _)) = meta_by_id
                    .iter()
                    .find(|(cid, (cname, _))| cname == name && scanned.contains_key(cid))
                {
                    *cid
                } else if let Some(stripped) = name.strip_prefix("col_")
                    && let Ok(cid) = stripped.parse::<i64>()
                    && scanned.contains_key(&cid)
                {
                    cid
                } else {
                    // 2) Match against any existing snapshot metadata name
                    let mut found = None;
                    for (cid, sc) in &scanned {
                        if let Some((snap_col_name, _)) =
                            try_read_snapshot_name_and_schema(&client, sc).await
                            && snap_col_name == *name
                        {
                            found = Some(*cid);
                            break;
                        }
                    }
                    found.ok_or_else(|| {
                        let available: Vec<String> = scanned
                            .keys()
                            .map(|id| {
                                meta_by_id
                                    .get(id)
                                    .map(|(n, _)| format!("{n} ({id})"))
                                    .unwrap_or_else(|| format!("col_{id}"))
                            })
                            .collect();
                        Error::InvalidArgument(format!(
                            "collection {name:?} not found under {root_uri:?}; discovered: {available:?}"
                        ))
                    })?
                }
            }
            StorageCollectionTarget::Auto => {
                if let Some(id) = embedded_col_id {
                    id
                } else if scanned.len() == 1 {
                    *scanned.keys().next().unwrap()
                } else {
                    let ids: Vec<i64> = scanned.keys().copied().collect();
                    return Err(Error::InvalidArgument(format!(
                        "multiple collections found under {root_uri:?} ({ids:?}); specify collection_id or collection name"
                    )));
                }
            }
        };

        let sc = &scanned[&selected_col_id];
        let (collection_name, schema) = if let Some((cname, s)) = meta_by_id.get(&selected_col_id) {
            (cname.clone(), Some(s.clone()))
        } else if let Some((cname, s)) = try_read_snapshot_name_and_schema(&client, sc).await {
            let resolved_name = if cname.is_empty() {
                format!("col_{selected_col_id}")
            } else {
                cname
            };
            (resolved_name, s)
        } else {
            (format!("col_{selected_col_id}"), None)
        };

        let pk_column = schema
            .as_ref()
            .and_then(|s| s.primary_key().map(|f| f.name.clone()));

        // When Milvus metadata endpoint is available, query segment lifecycle states via
        // `POST /v2/vectordb/segments/describe` (read-only, zero snapshot) so pre-compaction
        // `Dropped` (`state = 6`) segments awaiting GC are excluded and never double-counted.
        let segment_states = if let Some(cfg) = milvus_meta
            && let Ok(rc) = MilvusRestClient::new(cfg.clone())
        {
            let candidate_ids: Vec<i64> = sc.segments.keys().map(|(_, sid)| *sid).collect();
            rc.describe_segments(selected_col_id, &candidate_ids)
                .await
                .ok()
                .filter(|m| !m.is_empty())
        } else {
            None
        };

        let mut segments = Vec::with_capacity(sc.segments.len());
        for ((part_id, seg_id), (ver, base_path)) in &sc.segments {
            if let Some(ref states) = segment_states {
                match states.get(seg_id) {
                    Some(info) if info.is_active_data_segment() => {}
                    _ => continue,
                }
            }
            // Load manifest header to obtain accurate estimated row count.
            let num_rows = StorageV3Manifest::load(&client, base_path, *ver)
                .await
                .map(|m| m.estimated_rows())
                .unwrap_or(0);
            segments.push(SegmentSplit {
                segment_id: *seg_id,
                partition_id: *part_id,
                num_rows,
                manifest_base_path: base_path.clone(),
                manifest_version: *ver,
                segment_deltalogs: Vec::new(),
                snapshot_indexes: Vec::new(),
            });
        }

        let db_name = milvus_meta
            .map(|m| m.db_name.clone())
            .unwrap_or_else(|| "default".into());

        Ok((
            client,
            CollectionSnapshot {
                db_name,
                collection_name,
                collection_id: selected_col_id,
                schema,
                pk_column,
                ts_column: None,
                segments,
                collection_l0_deltalogs: sc.delta_logs.clone(),
            },
        ))
    }
}

async fn scan_storage_root(
    client: &StorageClient,
    root_path: &str,
    filter_col_id: Option<i64>,
) -> Result<BTreeMap<i64, ScannedCollection>> {
    let join = |sub: &str| -> String {
        if root_path.is_empty() {
            sub.to_string()
        } else {
            format!("{root_path}/{sub}")
        }
    };

    let insert_prefix = match filter_col_id {
        Some(cid) => join(&format!("insert_log/{cid}")),
        None => join("insert_log"),
    };
    let insert_keys = client.list_prefix(&insert_prefix).await.unwrap_or_default();

    let mut collections: BTreeMap<i64, ScannedCollection> = BTreeMap::new();
    for key in insert_keys {
        if let Some((col_id, part_id, seg_id, ver, base_path)) = parse_manifest_key(&key) {
            if let Some(target_id) = filter_col_id
                && col_id != target_id
            {
                continue;
            }
            let entry = collections.entry(col_id).or_default();
            entry
                .segments
                .entry((part_id, seg_id))
                .and_modify(|(cur_ver, cur_base)| {
                    if ver > *cur_ver {
                        *cur_ver = ver;
                        *cur_base = base_path.clone();
                    }
                })
                .or_insert((ver, base_path));
        }
    }

    if collections.is_empty() {
        return Ok(collections);
    }

    // Discover collection-level L0 deltalogs under `{rootPath}/delta_log/<col_id>/...`
    let delta_prefix = match filter_col_id {
        Some(cid) => join(&format!("delta_log/{cid}")),
        None => join("delta_log"),
    };
    let delta_keys = client.list_prefix(&delta_prefix).await.unwrap_or_default();
    for key in delta_keys {
        if let Some(col_id) = parse_delta_log_collection_id(&key)
            && let Some(entry) = collections.get_mut(&col_id)
        {
            entry.delta_logs.push(key);
        }
    }

    // Opportunistically locate any existing snapshot metadata JSON (strictly read-only
    // schema/name hint — never required and never creates a snapshot).
    let snap_prefix = match filter_col_id {
        Some(cid) => join(&format!("snapshots/{cid}/metadata")),
        None => join("snapshots"),
    };
    let snap_keys = client.list_prefix(&snap_prefix).await.unwrap_or_default();
    for key in snap_keys {
        if let Some((col_id, snap_ver)) = parse_snapshot_meta_key(&key)
            && let Some(entry) = collections.get_mut(&col_id)
        {
            let replace = entry
                .latest_snapshot_meta
                .as_ref()
                .is_none_or(|(cur, _)| snap_ver > *cur);
            if replace {
                entry.latest_snapshot_meta = Some((snap_ver, key));
            }
        }
    }

    Ok(collections)
}

/// Parse `.../insert_log/<col_id>/<part_id>/<seg_id>/_metadata/manifest-<ver>.avro`
/// into `(col_id, part_id, seg_id, ver, manifest_base_path)`.
fn parse_manifest_key(key: &str) -> Option<(i64, i64, i64, i64, String)> {
    let meta_marker = "/_metadata/manifest-";
    let meta_pos = key.rfind(meta_marker)?;
    let ver_part = key[meta_pos + meta_marker.len()..].strip_suffix(".avro")?;
    let ver = ver_part.parse::<i64>().ok()?;

    let base_path = &key[..meta_pos];
    let insert_marker = "insert_log/";
    let ins_pos = base_path.rfind(insert_marker)?;
    let id_tail = &base_path[ins_pos + insert_marker.len()..];
    let parts: Vec<&str> = id_tail.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() != 3 {
        return None;
    }
    let col_id = parts[0].parse::<i64>().ok()?;
    let part_id = parts[1].parse::<i64>().ok()?;
    let seg_id = parts[2].parse::<i64>().ok()?;
    Some((col_id, part_id, seg_id, ver, base_path.to_string()))
}

/// Parse `.../delta_log/<col_id>/<part_id>/<seg_id>/<log_id>` -> `col_id`.
fn parse_delta_log_collection_id(key: &str) -> Option<i64> {
    let marker = "delta_log/";
    let pos = key.rfind(marker)?;
    let tail = &key[pos + marker.len()..];
    let first = tail.split('/').next()?;
    first.parse::<i64>().ok()
}

/// Parse `.../snapshots/<col_id>/metadata/<snap_id>.json` -> `(col_id, snap_id)`.
fn parse_snapshot_meta_key(key: &str) -> Option<(i64, i64)> {
    if !key.ends_with(".json") {
        return None;
    }
    let marker = "snapshots/";
    let pos = key.rfind(marker)?;
    let tail = &key[pos + marker.len()..];
    let parts: Vec<&str> = tail.split('/').collect();
    if parts.len() != 3 || parts[1] != "metadata" {
        return None;
    }
    let col_id = parts[0].parse::<i64>().ok()?;
    let snap_id = parts[2].strip_suffix(".json")?.parse::<i64>().unwrap_or(0);
    Some((col_id, snap_id))
}

async fn load_optional_milvus_metadata(
    milvus_meta: Option<&MilvusRestConfig>,
) -> HashMap<i64, (String, MilvusSchema)> {
    let mut map = HashMap::new();
    let Some(cfg) = milvus_meta else {
        return map;
    };
    let Ok(client) = MilvusRestClient::new(cfg.clone()) else {
        return map;
    };
    let Ok(cols) = client.list_collections().await else {
        return map;
    };
    for col in cols {
        if let Ok(desc) = client.describe_collection(&col).await
            && desc.collection_id != 0
        {
            let schema = desc.to_milvus_schema();
            map.insert(desc.collection_id, (desc.collection_name, schema));
        }
    }
    map
}

async fn try_read_snapshot_name_and_schema(
    client: &StorageClient,
    sc: &ScannedCollection,
) -> Option<(String, Option<MilvusSchema>)> {
    let (_, meta_key) = sc.latest_snapshot_meta.as_ref()?;
    let snap = SnapshotOcfResolver::new(client.clone(), meta_key.clone())
        .resolve()
        .await
        .ok()?;
    Some((snap.collection_name, snap.schema))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_and_deltalog_key_parsers_match_milvus_path_contract() {
        let k = "files/insert_log/470979690969284654/470979690969284655/470979690969284658/_metadata/manifest-3.avro";
        let parsed = parse_manifest_key(k).unwrap();
        assert_eq!(parsed.0, 470979690969284654);
        assert_eq!(parsed.1, 470979690969284655);
        assert_eq!(parsed.2, 470979690969284658);
        assert_eq!(parsed.3, 3);
        assert_eq!(
            parsed.4,
            "files/insert_log/470979690969284654/470979690969284655/470979690969284658"
        );

        let dk = "files/delta_log/470979690969284654/470979690969284655/470979690969284699/470979690969284700";
        assert_eq!(parse_delta_log_collection_id(dk), Some(470979690969284654));

        let sk = "files/snapshots/470979690969284654/metadata/470979690969344799.json";
        assert_eq!(
            parse_snapshot_meta_key(sk),
            Some((470979690969284654, 470979690969344799))
        );

        assert!(is_insert_log_collection_uri(
            "s3://milvus-bucket/files/insert_log/470979690969284654"
        ));
        assert!(!is_insert_log_collection_uri(
            "s3://milvus-bucket/files/insert_log/470979690969284654/10/20"
        ));
    }
}
