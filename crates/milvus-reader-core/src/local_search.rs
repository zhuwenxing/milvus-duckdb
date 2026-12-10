//! In-process native Milvus vector search engine backed by `zilliztech/knowhere`
//! (HNSW, IVF_*, SCANN, FLAT, BIN_*, DISKANN) + SIMD brute-force fallback +
//! StorageV3 two-phase Vortex/Parquet late materialization.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use arrow::compute::{concat_batches, take};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int8Type};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, FixedSizeBinaryArray, FixedSizeListArray,
    Float32Array, LargeBinaryArray, RecordBatch, StringArray, UInt32Array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::future::try_join_all;
use milvus_knowhere::{
    KnowhereBinarySet, KnowhereDType, KnowhereIndex, VectorBuffer, bruteforce_search,
};

use crate::cold_ivf::{
    ColdIvfIndex, clear_cold_ivf_cache, cold_ivf_stats, extract_nprobe_from_params,
    extract_refine_k_from_params, is_cold_ivf_enabled, reset_cold_ivf_stats,
};
use crate::error::{Error, Result};
use crate::expr::FilterExpr;
use crate::index_artifact::{
    NullableRowMap, load_memory_index_artifact, stage_disk_index_artifact,
};
use crate::l1_lru::BoundedByteLru;
use crate::manifest::ManifestIndexInfo;
use crate::schema::MilvusDataType;
use crate::segment::{SegmentScanOptions, TwoPhaseSegmentReader};

static INDEX_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static INDEX_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static INDEXED_SEARCHES: AtomicU64 = AtomicU64::new(0);
static BRUTEFORCE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of process-wide Knowhere + 2-RTT Cold IVF index execution & L1 LRU cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalIndexSearchStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub indexed_searches: u64,
    pub bruteforce_fallbacks: u64,
    pub cached_bytes: u64,
    pub evictions: u64,
    pub cold_ivf_searches: u64,
    pub cold_ivf_bytes_read: u64,
    pub cold_ivf_bytes_saved: u64,
}

pub fn local_index_search_stats() -> LocalIndexSearchStats {
    let (cached_bytes, evictions) = global_index_cache()
        .lock()
        .map(|g| (g.current_bytes(), g.evictions()))
        .unwrap_or((0, 0));
    let civf = cold_ivf_stats();
    LocalIndexSearchStats {
        cache_hits: INDEX_CACHE_HITS.load(Ordering::Relaxed) + civf.header_hits,
        cache_misses: INDEX_CACHE_MISSES.load(Ordering::Relaxed) + civf.header_misses,
        indexed_searches: INDEXED_SEARCHES.load(Ordering::Relaxed),
        bruteforce_fallbacks: BRUTEFORCE_FALLBACKS.load(Ordering::Relaxed),
        cached_bytes: cached_bytes + civf.header_cache_bytes,
        evictions,
        cold_ivf_searches: civf.searches,
        cold_ivf_bytes_read: civf.bytes_read,
        cold_ivf_bytes_saved: civf.bytes_saved(),
    }
}

pub fn reset_local_index_search_stats() {
    INDEX_CACHE_HITS.store(0, Ordering::Relaxed);
    INDEX_CACHE_MISSES.store(0, Ordering::Relaxed);
    INDEXED_SEARCHES.store(0, Ordering::Relaxed);
    BRUTEFORCE_FALLBACKS.store(0, Ordering::Relaxed);
    reset_cold_ivf_stats();
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct IndexCacheKey {
    segment_base: String,
    build_id: i64,
    index_version: i64,
    index_type: String,
    dtype_raw: i32,
}

struct CachedKnowhereIndex {
    index: KnowhereIndex,
    index_type: String,
    metric_type: Option<String>,
    nullable_map: Option<NullableRowMap>,
    /// Keep staged DiskANN directory path recorded for debugging/lifecycle.
    _disk_stage_dir: Option<PathBuf>,
}

fn l1_vector_budget_bytes() -> u64 {
    std::env::var("MILVUS_DUCKDB_L1_VECTOR_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(512)
        .saturating_mul(1024 * 1024)
}

fn global_index_cache() -> &'static Mutex<BoundedByteLru<IndexCacheKey, Arc<CachedKnowhereIndex>>> {
    static CACHE: OnceLock<Mutex<BoundedByteLru<IndexCacheKey, Arc<CachedKnowhereIndex>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedByteLru::new(l1_vector_budget_bytes())))
}

pub fn clear_local_index_cache() {
    if let Ok(mut guard) = global_index_cache().lock() {
        guard.clear();
    }
    clear_cold_ivf_cache();
}

fn is_cold_ivf_candidate(index_type: &str, dtype: KnowhereDType) -> bool {
    dtype == KnowhereDType::Fp32
        && matches!(
            index_type.to_ascii_uppercase().as_str(),
            "IVF_FLAT" | "IVF_SQ8" | "IVF_RABITQ"
        )
}

/// Proactively warm Knowhere vector indexes for `segments` into L2 `t4` NVMe and L1 RAM LRU.
/// Returns the number of segment vector indexes warmed.
pub async fn warmup_segment_vector_indexes(
    segments: &[TwoPhaseSegmentReader],
    filter_columns: Option<&[String]>,
) -> usize {
    let mut warmed = 0usize;
    for seg in segments {
        for field in seg.schema().fields() {
            let col = field.name();
            if let Some(cols) = filter_columns
                && !cols.iter().any(|c| c.eq_ignore_ascii_case(col))
            {
                continue;
            }
            let phys = seg.physical_column_name(col);
            let field_id = seg.logical_field(col).map(|f| f.field_id);
            if let Some(idx_info) = seg.manifest().find_vector_index(col, Some(&phys), field_id) {
                let dtype = infer_vector_dtype(seg, col, KnowhereDType::Fp32)
                    .unwrap_or(KnowhereDType::Fp32);
                if is_cold_ivf_enabled()
                    && is_cold_ivf_candidate(&idx_info.index_type, dtype)
                    && ColdIvfIndex::open_cached(seg.client(), &seg.manifest().base_path, idx_info)
                        .await
                        .is_ok()
                {
                    warmed += 1;
                    continue;
                }
                if load_or_get_cached_index(seg, idx_info, dtype).await.is_ok() {
                    warmed += 1;
                }
            }
        }
    }
    warmed
}

pub(crate) fn default_disk_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MILVUS_DUCKDB_CACHE_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    std::env::temp_dir().join("milvus-duckdb-index-cache")
}

/// Request parameters for in-process Knowhere vector search across one or more segments.
#[derive(Debug, Clone)]
pub struct LocalVectorSearchRequest {
    pub vector_column: String,
    pub query: VectorBuffer,
    pub top_k: usize,
    /// Optional explicit metric override (e.g. `L2`, `IP`, `COSINE`, `HAMMING`, `JACCARD`).
    /// When `None`, inherits `properties["metric_type"]` from the manifest index or defaults
    /// to `L2` (or `HAMMING` for binary vectors).
    pub metric_type: Option<String>,
    /// Optional Knowhere JSON search params (e.g. `{"ef": 64}`, `{"nprobe": 16}`, `{"search_list": 64}`).
    pub search_params_json: Option<String>,
    /// Optional scalar pre-filter evaluated before ANN search (converted into Knowhere exclusion Bitset).
    pub filter: Option<FilterExpr>,
    /// Apply Milvus delta-log tombstones (`delete_ts > insert_ts`). Defaults to `true`.
    pub apply_deletes: bool,
    pub pk_column: Option<String>,
    pub ts_column: Option<String>,
    /// Logical columns to materialize for the winning `top_k` rows. `None` = all schema columns.
    pub projection: Option<Vec<String>>,
    /// When `true` (default), use published StorageV3 `_index` artifacts when available;
    /// when `false`, force Knowhere SIMD brute-force search.
    pub use_index: bool,
}

/// One ranked vector search hit (before Phase 2 late materialization).
#[derive(Debug, Clone)]
pub struct LocalVectorHit {
    pub segment_idx: usize,
    pub logical_row: u64,
    pub distance: f32,
    pub index_used: String,
}

/// Output schema of `search_segments_local`: `[projected_columns..., _distance: Float32, _index_used: Utf8]`.
pub fn local_search_output_schema(
    base_schema: &Schema,
    projection: Option<&[String]>,
) -> SchemaRef {
    let mut fields: Vec<Arc<Field>> = match projection {
        Some(cols) => cols
            .iter()
            .map(|name| {
                base_schema
                    .field_with_name(name)
                    .map(|f| Arc::new(f.clone()))
                    .unwrap_or_else(|_| Arc::new(Field::new(name, DataType::Null, true)))
            })
            .collect(),
        None => base_schema.fields().iter().cloned().collect(),
    };
    fields.push(Arc::new(Field::new("_distance", DataType::Float32, false)));
    fields.push(Arc::new(Field::new("_index_used", DataType::Utf8, false)));
    Arc::new(Schema::new(fields))
}

/// Execute Knowhere vector search across `segments` and return the globally ranked
/// Top-K `(segment_idx, logical_row, distance, index_used)` hits without materializing
/// wide columns yet (reused by both `search_segments_local` and `search_segments_hybrid`).
pub async fn search_segments_local_hits(
    segments: &[TwoPhaseSegmentReader],
    req: &LocalVectorSearchRequest,
) -> Result<Vec<LocalVectorHit>> {
    if req.top_k == 0 {
        return Err(Error::InvalidArgument("top_k must be > 0".into()));
    }
    if req.query.rows() != 1 {
        return Err(Error::InvalidArgument(format!(
            "local vector search expects exactly 1 query vector, got {}",
            req.query.rows()
        )));
    }
    if segments.is_empty() {
        return Err(Error::InvalidArgument(
            "no segments provided for local vector search".into(),
        ));
    }

    let seg_futs = segments
        .iter()
        .enumerate()
        .map(|(seg_idx, seg)| async move {
            if seg.total_rows() == 0 {
                return Ok::<(Option<String>, Vec<LocalVectorHit>), Error>((None, Vec::new()));
            }
            let scan_opts = SegmentScanOptions {
                projection: None,
                filter: req.filter.clone(),
                apply_deletes: req.apply_deletes,
                pk_column: req.pk_column.clone(),
                ts_column: req.ts_column.clone(),
                batch_size: 2048,
            };
            let surviving = seg.compute_surviving_rows(&scan_opts).await?;
            if let Some(ref rows) = surviving
                && rows.is_empty()
            {
                return Ok((None, Vec::new()));
            }

            let phys_vec = seg.physical_column_name(&req.vector_column);
            let field_id = seg.logical_field(&req.vector_column).map(|f| f.field_id);
            let manifest_idx = if req.use_index {
                seg.manifest()
                    .find_vector_index(&req.vector_column, Some(&phys_vec), field_id)
            } else {
                None
            };

            let mut seg_metric: Option<String> = req.metric_type.clone();
            let seg_hits = if let Some(idx_info) = manifest_idx {
                let expected_dtype =
                    infer_vector_dtype(seg, &req.vector_column, req.query.dtype())?;
                if expected_dtype != req.query.dtype() {
                    return Err(Error::InvalidArgument(format!(
                        "query vector dtype {:?} does not match column {:?} dtype {:?}",
                        req.query.dtype(),
                        req.vector_column,
                        expected_dtype
                    )));
                }

                let total_rows = seg.total_rows() as usize;
                let logical_excluded = surviving
                    .as_ref()
                    .map(|rows| build_exclusion_bitset(total_rows, rows));

                // 2-RTT / 3-RTT Cold IVF Range-Read fast path (Turbopuffer / Lakebase-style):
                // Reads ONLY header + centroids (cached in L1) + top `nprobe` inverted lists
                // (+ optional coalesced refine candidates) via parallel Range GETs through `t4`.
                let cold_ivf_hits = if is_cold_ivf_enabled()
                    && is_cold_ivf_candidate(&idx_info.index_type, expected_dtype)
                    && let Some(query_f32) = req.query.as_f32_slice()
                {
                    match ColdIvfIndex::open_cached(
                        seg.client(),
                        &seg.manifest().base_path,
                        idx_info,
                    )
                    .await
                    {
                        Ok(cold) => {
                            let nprobe =
                                extract_nprobe_from_params(req.search_params_json.as_deref());
                            let refine_k =
                                extract_refine_k_from_params(req.search_params_json.as_deref());
                            match cold
                                .search(
                                    seg.client(),
                                    query_f32,
                                    req.top_k,
                                    nprobe,
                                    refine_k,
                                    logical_excluded.as_deref(),
                                )
                                .await
                            {
                                Ok(pairs) => {
                                    if seg_metric.is_none() {
                                        seg_metric = Some(
                                            req.metric_type
                                                .clone()
                                                .unwrap_or_else(|| cold.metric_type().to_string())
                                                .to_ascii_uppercase(),
                                        );
                                    }
                                    INDEXED_SEARCHES.fetch_add(1, Ordering::Relaxed);
                                    let label = cold.index_type_label().to_string();
                                    Some(
                                        pairs
                                            .into_iter()
                                            .map(|(logical_row, distance)| LocalVectorHit {
                                                segment_idx: seg_idx,
                                                logical_row,
                                                distance,
                                                index_used: label.clone(),
                                            })
                                            .collect::<Vec<_>>(),
                                    )
                                }
                                Err(_) => None,
                            }
                        }
                        Err(_) => None,
                    }
                } else {
                    None
                };

                if let Some(hits) = cold_ivf_hits {
                    hits
                } else {
                    let cached = load_or_get_cached_index(seg, idx_info, expected_dtype).await?;
                    let metric = req
                        .metric_type
                        .as_deref()
                        .or(cached.metric_type.as_deref())
                        .unwrap_or_else(|| default_metric_for_dtype(expected_dtype))
                        .to_ascii_uppercase();
                    if seg_metric.is_none() {
                        seg_metric = Some(metric.clone());
                    }

                    let search_json = build_search_params_json(
                        &cached.index_type,
                        &metric,
                        req.top_k,
                        req.search_params_json.as_deref(),
                    )?;

                    let (phys_bitset_owned, phys_bits) =
                        match (&logical_excluded, &cached.nullable_map) {
                            (Some(log_bits), Some(map)) => {
                                let projected = map.project_excluded_bitset(log_bits);
                                let bits = map.physical_rows() as i64;
                                (Some(projected), bits)
                            }
                            (Some(log_bits), None) => (Some(log_bits.clone()), total_rows as i64),
                            (None, _) => (None, 0),
                        };

                    let bitset_arg = phys_bitset_owned.as_deref().map(|bytes| (bytes, phys_bits));

                    let res =
                        cached
                            .index
                            .search(&req.query, bitset_arg, req.top_k, &search_json)?;
                    INDEXED_SEARCHES.fetch_add(1, Ordering::Relaxed);

                    let label = cached.index_type.clone();
                    res.hits_for_query(0)
                        .into_iter()
                        .filter_map(|(id, distance)| {
                            let logical_row = match &cached.nullable_map {
                                Some(map) => map.to_logical(id)? as u64,
                                None => u64::try_from(id).ok()?,
                            };
                            Some(LocalVectorHit {
                                segment_idx: seg_idx,
                                logical_row,
                                distance,
                                index_used: label.clone(),
                            })
                        })
                        .collect::<Vec<_>>()
                }
            } else {
                let metric = req
                    .metric_type
                    .as_deref()
                    .unwrap_or_else(|| default_metric_for_dtype(req.query.dtype()))
                    .to_ascii_uppercase();
                if seg_metric.is_none() {
                    seg_metric = Some(metric.clone());
                }

                let target_rows: Vec<u64> = match surviving {
                    Some(rows) => rows,
                    None => (0..seg.total_rows()).collect(),
                };
                let vec_batch = seg
                    .materialize_selected_rows(&[req.vector_column.clone()], &target_rows)
                    .await?;
                let (base_buf, valid_row_map) = extract_vector_buffer_from_array(
                    vec_batch.column(0),
                    req.query.dtype(),
                    &target_rows,
                )?;
                if base_buf.rows() == 0 {
                    Vec::new()
                } else {
                    let bf_params = serde_json::json!({ "metric_type": metric }).to_string();
                    let k = req.top_k.min(base_buf.rows());
                    let res = bruteforce_search(&base_buf, &req.query, None, k, &bf_params)?;
                    BRUTEFORCE_FALLBACKS.fetch_add(1, Ordering::Relaxed);

                    res.hits_for_query(0)
                        .into_iter()
                        .filter_map(|(pos, distance)| {
                            let logical_row = *valid_row_map.get(usize::try_from(pos).ok()?)?;
                            Some(LocalVectorHit {
                                segment_idx: seg_idx,
                                logical_row,
                                distance,
                                index_used: "BRUTE_FORCE".to_string(),
                            })
                        })
                        .collect()
                }
            };

            Ok((seg_metric, seg_hits))
        });

    let seg_results = try_join_all(seg_futs).await?;
    let mut effective_metric: Option<String> = req.metric_type.clone();
    let mut all_hits: Vec<LocalVectorHit> = Vec::new();
    for (m, hits) in seg_results {
        if effective_metric.is_none() {
            effective_metric = m;
        }
        all_hits.extend(hits);
    }

    let metric_upper =
        effective_metric.unwrap_or_else(|| default_metric_for_dtype(req.query.dtype()).to_string());
    let larger_is_better = is_similarity_metric(&metric_upper);
    all_hits.sort_by(|a, b| {
        if larger_is_better {
            b.distance.total_cmp(&a.distance)
        } else {
            a.distance.total_cmp(&b.distance)
        }
    });
    all_hits.truncate(req.top_k);
    Ok(all_hits)
}

/// Execute an in-process Knowhere vector search across `segments` (1 or many),
/// merging global Top-K hits and late-materializing only the winning `top_k` rows.
pub async fn search_segments_local(
    segments: &[TwoPhaseSegmentReader],
    req: &LocalVectorSearchRequest,
) -> Result<RecordBatch> {
    let all_hits = search_segments_local_hits(segments, req).await?;
    let base_schema = segments[0].schema();
    let projected_cols: Vec<String> = match &req.projection {
        Some(cols) => cols.clone(),
        None => base_schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect(),
    };
    let out_schema = local_search_output_schema(&base_schema, Some(&projected_cols));
    if all_hits.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema));
    }

    // Phase 2: Late-materialize ONLY the winning top_k rows per segment!
    let mut rows_by_segment: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    for hit in &all_hits {
        rows_by_segment
            .entry(hit.segment_idx)
            .or_default()
            .push(hit.logical_row);
    }

    // Materialize each segment's winning rows in ascending order (required by Vortex/Parquet),
    // track (segment_idx, logical_row) -> flat row index in the combined materialized batch.
    let mut flat_batches: Vec<RecordBatch> = Vec::with_capacity(rows_by_segment.len());
    let mut flat_lookup: HashMap<(usize, u64), u32> = HashMap::with_capacity(all_hits.len());
    let mut running_offset = 0u32;

    for (seg_idx, mut row_list) in rows_by_segment {
        row_list.sort_unstable();
        row_list.dedup();
        let batch = segments[seg_idx]
            .materialize_selected_rows(&projected_cols, &row_list)
            .await?;
        for (i, &logical_row) in row_list.iter().enumerate() {
            flat_lookup.insert((seg_idx, logical_row), running_offset + i as u32);
        }
        running_offset += batch.num_rows() as u32;
        flat_batches.push(batch);
    }

    let combined = if flat_batches.len() == 1 {
        flat_batches.pop().unwrap()
    } else {
        let unified_schema = flat_batches[0].schema();
        let aligned_batches: Result<Vec<RecordBatch>> = flat_batches
            .into_iter()
            .map(|b| {
                if b.schema() == unified_schema {
                    Ok(b)
                } else {
                    let cols: Result<Vec<ArrayRef>> = b
                        .columns()
                        .iter()
                        .zip(unified_schema.fields())
                        .map(|(c, f)| {
                            if c.data_type() == f.data_type() {
                                Ok(Arc::clone(c))
                            } else {
                                Ok(arrow::compute::cast(c.as_ref(), f.data_type())?)
                            }
                        })
                        .collect();
                    Ok(RecordBatch::try_new(Arc::clone(&unified_schema), cols?)?)
                }
            })
            .collect();
        concat_batches(&unified_schema, &aligned_batches?)?
    };

    // Reorder into exact global Top-K rank order using Arrow `take`, and align
    // each column to `out_schema` (e.g. Vortex `Utf8View` -> logical `Utf8`).
    let mut take_indices = Vec::with_capacity(all_hits.len());
    let mut distances = Vec::with_capacity(all_hits.len());
    let mut index_labels = Vec::with_capacity(all_hits.len());
    for hit in &all_hits {
        let flat_pos = *flat_lookup
            .get(&(hit.segment_idx, hit.logical_row))
            .ok_or_else(|| {
                Error::Integrity(format!(
                    "missing materialized row for segment {} row {}",
                    hit.segment_idx, hit.logical_row
                ))
            })?;
        take_indices.push(flat_pos);
        distances.push(hit.distance);
        index_labels.push(hit.index_used.as_str());
    }
    let idx_array = UInt32Array::from(take_indices);

    let mut out_cols: Vec<ArrayRef> = Vec::with_capacity(projected_cols.len() + 2);
    for (col_idx, col) in combined.columns().iter().enumerate() {
        let taken = take(col.as_ref(), &idx_array, None)?;
        let expected_dt = out_schema.field(col_idx).data_type();
        let aligned = if taken.data_type() == expected_dt {
            taken
        } else {
            arrow::compute::cast(taken.as_ref(), expected_dt)?
        };
        out_cols.push(aligned);
    }
    out_cols.push(Arc::new(Float32Array::from(distances)) as ArrayRef);
    out_cols.push(Arc::new(StringArray::from(index_labels)) as ArrayRef);

    Ok(RecordBatch::try_new(out_schema, out_cols)?)
}

async fn load_or_get_cached_index(
    seg: &TwoPhaseSegmentReader,
    info: &ManifestIndexInfo,
    dtype: KnowhereDType,
) -> Result<Arc<CachedKnowhereIndex>> {
    let key = IndexCacheKey {
        segment_base: seg.manifest().base_path.clone(),
        build_id: info.build_id,
        index_version: info.index_version,
        index_type: info.index_type.clone(),
        dtype_raw: dtype.as_raw(),
    };

    if let Ok(mut guard) = global_index_cache().lock()
        && let Some(hit) = guard.get(&key)
    {
        INDEX_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(hit);
    }

    INDEX_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
    let knowhere_type = normalize_knowhere_index_type(&info.index_type);
    let metric = info.metric_type().map(|m| m.to_ascii_uppercase());

    let (cached, est_bytes) = if info.is_disk_index() {
        let cache_root = default_disk_cache_dir();
        let staged = stage_disk_index_artifact(seg.client(), info, &cache_root).await?;
        let load_metric = metric
            .clone()
            .unwrap_or_else(|| default_metric_for_dtype(dtype).to_string());
        let cache_budget_gb = if info.num_rows > 0 && info.num_rows < 4096 {
            0.0f64
        } else if info.serialized_size > 0 {
            // Stay comfortably below Knowhere's 1/3 total-nodes cache cap.
            ((info.serialized_size as f64) * 0.10 / (1024.0 * 1024.0 * 1024.0)).min(0.25)
        } else {
            0.0f64
        };
        let load_params = serde_json::json!({
            "metric_type": load_metric,
            "index_prefix": staged.index_prefix,
            "search_cache_budget_gb": cache_budget_gb,
            "beamwidth": 8
        })
        .to_string();
        let empty_bs = KnowhereBinarySet::new()?;
        let index = KnowhereIndex::create(knowhere_type, dtype, info.current_index_version)?;
        index.deserialize(&empty_bs, &load_params)?;
        let bytes = (info.mem_size.max(info.serialized_size).max(0) as u64).max(1024 * 1024) / 4;
        (
            Arc::new(CachedKnowhereIndex {
                index,
                index_type: info.index_type.clone(),
                metric_type: metric,
                nullable_map: staged.nullable_map,
                _disk_stage_dir: Some(staged.stage_dir),
            }),
            bytes,
        )
    } else {
        let decoded = load_memory_index_artifact(seg.client(), info).await?;
        let decoded_bytes: u64 = decoded.entries.values().map(|v| v.len() as u64).sum();
        let binset = KnowhereBinarySet::from_entries(&decoded.entries)?;
        let index = KnowhereIndex::create(knowhere_type, dtype, info.current_index_version)?;
        let load_params = match &metric {
            Some(m) => serde_json::json!({ "metric_type": m }).to_string(),
            None => "{}".to_string(),
        };
        index.deserialize(&binset, &load_params)?;
        let bytes = (info.mem_size.max(info.serialized_size).max(0) as u64).max(decoded_bytes);
        (
            Arc::new(CachedKnowhereIndex {
                index,
                index_type: info.index_type.clone(),
                metric_type: metric,
                nullable_map: decoded.nullable_map,
                _disk_stage_dir: None,
            }),
            bytes,
        )
    };

    if let Ok(mut guard) = global_index_cache().lock() {
        guard.insert(key, Arc::clone(&cached), est_bytes);
    }
    Ok(cached)
}

fn normalize_knowhere_index_type(raw: &str) -> &str {
    match raw.to_ascii_uppercase().as_str() {
        "AUTOINDEX" => "HNSW",
        _ => raw,
    }
}

/// Infer the Knowhere vector dtype (`FP32` / `BIN1` / `FP16` / `BF16` / `INT8`)
/// for a logical column in `seg`.
pub fn infer_vector_dtype(
    seg: &TwoPhaseSegmentReader,
    logical_col: &str,
    fallback: KnowhereDType,
) -> Result<KnowhereDType> {
    if let Some(mf) = seg.logical_field(logical_col) {
        return match mf.data_type {
            MilvusDataType::FloatVector => Ok(KnowhereDType::Fp32),
            MilvusDataType::BinaryVector => Ok(KnowhereDType::Bin1),
            MilvusDataType::Float16Vector => Ok(KnowhereDType::Fp16),
            MilvusDataType::BFloat16Vector => Ok(KnowhereDType::Bf16),
            MilvusDataType::Int8Vector => Ok(KnowhereDType::Int8),
            other => Err(Error::InvalidArgument(format!(
                "column {logical_col:?} has non-dense vector type {other:?}"
            ))),
        };
    }
    let schema = seg.schema();
    if let Ok(field) = schema.field_with_name(logical_col) {
        match field.data_type() {
            DataType::FixedSizeList(elem, _) => match elem.data_type() {
                DataType::Float32 => return Ok(KnowhereDType::Fp32),
                DataType::Int8 => return Ok(KnowhereDType::Int8),
                _ => {}
            },
            DataType::FixedSizeBinary(_) => return Ok(fallback),
            _ => {}
        }
    }
    Ok(fallback)
}

fn default_metric_for_dtype(dtype: KnowhereDType) -> &'static str {
    match dtype {
        KnowhereDType::Bin1 => "HAMMING",
        _ => "L2",
    }
}

/// Returns `true` when larger score means closer match (`IP`, `COSINE`).
pub fn is_similarity_metric(metric: &str) -> bool {
    matches!(
        metric.to_ascii_uppercase().as_str(),
        "IP" | "COSINE" | "MAX_SIM" | "MAX_SIM_IP" | "MAX_SIM_COSINE"
    )
}

/// Convert a user `FLOAT[]` query vector into the matching Knowhere `VectorBuffer`
/// (`Fp32`, `Fp16`, or `Bf16`) based on the target column's Milvus schema type.
pub fn float_query_to_vector_buffer(
    seg: &TwoPhaseSegmentReader,
    logical_col: &str,
    values: Vec<f32>,
) -> Result<VectorBuffer> {
    let dim = values.len();
    let dtype = infer_vector_dtype(seg, logical_col, KnowhereDType::Fp32)?;
    match dtype {
        KnowhereDType::Fp32 => Ok(VectorBuffer::Fp32 {
            data: values,
            rows: 1,
            dim,
        }),
        KnowhereDType::Fp16 => {
            let data: Vec<u16> = values
                .into_iter()
                .map(|v| half::f16::from_f32(v).to_bits())
                .collect();
            Ok(VectorBuffer::Fp16 { data, rows: 1, dim })
        }
        KnowhereDType::Bf16 => {
            let data: Vec<u16> = values
                .into_iter()
                .map(|v| half::bf16::from_f32(v).to_bits())
                .collect();
            Ok(VectorBuffer::Bf16 { data, rows: 1, dim })
        }
        other => Err(Error::InvalidArgument(format!(
            "column {logical_col:?} has vector dtype {other:?}; use milvus_vector_search_int8 or milvus_vector_search_bytes"
        ))),
    }
}

/// Build an LSB-first exclusion bitset of length `total_rows` where bit `r = 1`
/// means row `r` is EXCLUDED (not in `surviving_rows`).
pub(crate) fn build_exclusion_bitset(total_rows: usize, surviving_rows: &[u64]) -> Vec<u8> {
    let mut excluded = vec![0xFFu8; total_rows.div_ceil(8)];
    // Clear trailing bits beyond total_rows for cleanliness.
    let rem = total_rows % 8;
    if rem != 0
        && let Some(last) = excluded.last_mut()
    {
        *last = (1u8 << rem) - 1;
    }
    for &row in surviving_rows {
        let r = row as usize;
        if r < total_rows {
            excluded[r / 8] &= !(1u8 << (r % 8));
        }
    }
    excluded
}

fn build_search_params_json(
    index_type: &str,
    metric_type: &str,
    top_k: usize,
    user_json: Option<&str>,
) -> Result<String> {
    let mut map = match user_json.map(str::trim) {
        Some(s) if !s.is_empty() => {
            let val: serde_json::Value = serde_json::from_str(s)?;
            val.as_object().cloned().ok_or_else(|| {
                Error::InvalidArgument("search_params must be a JSON object".into())
            })?
        }
        _ => serde_json::Map::new(),
    };
    map.remove("k");
    map.entry("metric_type".to_string())
        .or_insert_with(|| serde_json::Value::String(metric_type.to_string()));

    let upper = index_type.to_ascii_uppercase();
    if upper.starts_with("HNSW") || upper == "AUTOINDEX" {
        map.entry("ef".to_string())
            .or_insert_with(|| serde_json::json!((top_k * 2).max(64)));
    } else if upper.starts_with("IVF") || upper == "BIN_IVF_FLAT" {
        let default_nprobe = std::env::var("MILVUS_DUCKDB_COLD_IVF_NPROBE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(16);
        map.entry("nprobe".to_string())
            .or_insert_with(|| serde_json::json!(default_nprobe));
        if upper == "IVF_RABITQ"
            && let Ok(rk) = std::env::var("MILVUS_DUCKDB_COLD_IVF_REFINE_K")
            && let Ok(v) = rk.trim().parse::<f64>()
            && v >= 1.0
        {
            map.entry("refine_k".to_string())
                .or_insert_with(|| serde_json::json!(v));
        }
    } else if upper == "DISKANN" || upper == "AISAQ" {
        map.entry("search_list".to_string())
            .or_insert_with(|| serde_json::json!((top_k * 2).max(64)));
        map.entry("beamwidth".to_string())
            .or_insert_with(|| serde_json::json!(8));
    }

    Ok(serde_json::to_string(&serde_json::Value::Object(map))?)
}

/// Extract a contiguous Knowhere `VectorBuffer` + parallel logical row map from a
/// decoded Arrow vector column (skipping NULL vector rows).
fn extract_vector_buffer_from_array(
    col: &ArrayRef,
    dtype: KnowhereDType,
    logical_rows: &[u64],
) -> Result<(VectorBuffer, Vec<u64>)> {
    match dtype {
        KnowhereDType::Fp32 => {
            if let Some(fsl) = col.as_any().downcast_ref::<FixedSizeListArray>() {
                let dim = fsl.value_length() as usize;
                let vals = fsl.values().as_primitive::<Float32Type>().values();
                let mut data = Vec::with_capacity(fsl.len() * dim);
                let mut map = Vec::with_capacity(fsl.len());
                for (i, &lrow) in logical_rows.iter().enumerate() {
                    if !fsl.is_null(i) {
                        let start = i * dim;
                        data.extend_from_slice(&vals[start..start + dim]);
                        map.push(lrow);
                    }
                }
                let rows = map.len();
                Ok((VectorBuffer::Fp32 { data, rows, dim }, map))
            } else if let Some(fsb) = col.as_any().downcast_ref::<FixedSizeBinaryArray>() {
                let byte_len = fsb.value_length() as usize;
                if byte_len % 4 != 0 {
                    return Err(Error::Integrity(format!(
                        "FixedSizeBinary FP32 byte length {byte_len} not divisible by 4"
                    )));
                }
                let dim = byte_len / 4;
                let mut data = Vec::with_capacity(fsb.len() * dim);
                let mut map = Vec::with_capacity(fsb.len());
                for (i, &lrow) in logical_rows.iter().enumerate() {
                    if !fsb.is_null(i) {
                        for chunk in fsb.value(i).chunks_exact(4) {
                            data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                        }
                        map.push(lrow);
                    }
                }
                let rows = map.len();
                Ok((VectorBuffer::Fp32 { data, rows, dim }, map))
            } else {
                Err(Error::InvalidArgument(format!(
                    "expected FixedSizeList<Float32> or FixedSizeBinary for FP32 vector, got {:?}",
                    col.data_type()
                )))
            }
        }
        KnowhereDType::Int8 => {
            if let Some(fsl) = col.as_any().downcast_ref::<FixedSizeListArray>() {
                let dim = fsl.value_length() as usize;
                let vals = fsl.values().as_primitive::<Int8Type>().values();
                let mut data = Vec::with_capacity(fsl.len() * dim);
                let mut map = Vec::with_capacity(fsl.len());
                for (i, &lrow) in logical_rows.iter().enumerate() {
                    if !fsl.is_null(i) {
                        let start = i * dim;
                        data.extend_from_slice(&vals[start..start + dim]);
                        map.push(lrow);
                    }
                }
                let rows = map.len();
                Ok((VectorBuffer::Int8 { data, rows, dim }, map))
            } else {
                Err(Error::InvalidArgument(format!(
                    "expected FixedSizeList<Int8> for INT8 vector, got {:?}",
                    col.data_type()
                )))
            }
        }
        KnowhereDType::Bin1 => {
            let (rows_bytes, byte_len, map) = extract_binary_rows(col, logical_rows)?;
            let dim_bits = byte_len * 8;
            let rows = map.len();
            Ok((
                VectorBuffer::Bin1 {
                    data: rows_bytes,
                    rows,
                    dim_bits,
                },
                map,
            ))
        }
        KnowhereDType::Fp16 | KnowhereDType::Bf16 => {
            let (rows_bytes, byte_len, map) = extract_binary_rows(col, logical_rows)?;
            if byte_len % 2 != 0 {
                return Err(Error::Integrity(format!(
                    "{dtype:?} byte length {byte_len} not divisible by 2"
                )));
            }
            let dim = byte_len / 2;
            let data: Vec<u16> = rows_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let rows = map.len();
            let buf = if dtype == KnowhereDType::Fp16 {
                VectorBuffer::Fp16 { data, rows, dim }
            } else {
                VectorBuffer::Bf16 { data, rows, dim }
            };
            Ok((buf, map))
        }
    }
}

/// Extract contiguous non-null fixed-width byte rows from any Arrow binary array
/// (`FixedSizeBinary`, `Binary`, `LargeBinary`, or `BinaryView`).
fn extract_binary_rows(col: &ArrayRef, logical_rows: &[u64]) -> Result<(Vec<u8>, usize, Vec<u64>)> {
    let mut data = Vec::new();
    let mut map = Vec::with_capacity(logical_rows.len());
    let mut expected_len: Option<usize> = None;

    macro_rules! collect_bin {
        ($arr:expr) => {{
            for (i, &lrow) in logical_rows.iter().enumerate() {
                if !$arr.is_null(i) {
                    let slice = $arr.value(i);
                    match expected_len {
                        None => expected_len = Some(slice.len()),
                        Some(prev) if prev != slice.len() => {
                            return Err(Error::Integrity(format!(
                                "inconsistent binary vector byte length: expected {prev}, got {}",
                                slice.len()
                            )));
                        }
                        _ => {}
                    }
                    data.extend_from_slice(slice);
                    map.push(lrow);
                }
            }
        }};
    }

    if let Some(arr) = col.as_any().downcast_ref::<FixedSizeBinaryArray>() {
        expected_len = Some(arr.value_length() as usize);
        collect_bin!(arr);
    } else if let Some(arr) = col.as_any().downcast_ref::<BinaryArray>() {
        collect_bin!(arr);
    } else if let Some(arr) = col.as_any().downcast_ref::<LargeBinaryArray>() {
        collect_bin!(arr);
    } else if let Some(arr) = col.as_any().downcast_ref::<BinaryViewArray>() {
        collect_bin!(arr);
    } else {
        return Err(Error::InvalidArgument(format!(
            "expected binary array for vector column, got {:?}",
            col.data_type()
        )));
    }
    Ok((data, expected_len.unwrap_or(0), map))
}

#[cfg(test)]
pub(crate) fn global_index_stats_test_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    use apache_avro::{Schema as AvroSchema, Writer as AvroWriter};
    use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
    use arrow_array::{Int64Array, StringArray};
    use milvus_vortex_layout::{VORTEX_SESSION, build_row_group_strategy};
    use parquet::arrow::ArrowWriter;
    use serde::Serialize;
    use vortex::array::ArrayRef as VxArrayRef;
    use vortex::array::arrow::FromArrowArray;
    use vortex::expr::stats::Stat;
    use vortex::file::VortexWriteOptions;

    use crate::expr::{CmpOp, LiteralValue};
    use crate::index_artifact::{disassemble_entries, encode_milvus_index_binlog};
    use crate::io::StorageOptions;
    use crate::manifest::{STORAGE_V3_MANIFEST_AVRO_SCHEMA, StorageV3Manifest};

    #[derive(Serialize)]
    struct TestCgFile {
        path: String,
        start_index: Option<i64>,
        end_index: Option<i64>,
        properties: HashMap<String, String>,
    }
    #[derive(Serialize)]
    struct TestCg {
        columns: Vec<String>,
        format: String,
        files: Vec<TestCgFile>,
    }
    #[derive(Serialize)]
    struct TestDelta {
        path: String,
        num_entries: i64,
    }
    #[derive(Serialize)]
    struct TestIndex {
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
    struct TestManifest {
        column_groups: Vec<TestCg>,
        delta_logs: Vec<TestDelta>,
        indexes: Vec<TestIndex>,
    }

    async fn write_indexed_segment(
        root: &Path,
        id_offset: i64,
        num_rows: usize,
        dim: usize,
        index_kind: Option<&str>,
        delete_ids: &[i64],
    ) {
        std::fs::create_dir_all(root.join("_data")).unwrap();
        std::fs::create_dir_all(root.join("_delta")).unwrap();
        std::fs::create_dir_all(root.join("_metadata")).unwrap();

        let ids: Vec<i64> = (0..num_rows as i64).map(|i| id_offset + i).collect();
        let ts: Vec<i64> = vec![100; num_rows];
        let cats: Vec<String> = (0..num_rows)
            .map(|i| if i % 2 == 0 { "even" } else { "odd" }.to_string())
            .collect();

        let mut vec_flat = Vec::with_capacity(num_rows * dim);
        let mut vb = FixedSizeListBuilder::new(Float32Builder::new(), dim as i32);
        for i in 0..num_rows {
            for d in 0..dim {
                let v = (id_offset as f32 + i as f32) * 1.0 + (d as f32) * 0.05;
                vec_flat.push(v);
                vb.values().append_value(v);
            }
            vb.append(true);
        }
        let vec_arr: ArrayRef = Arc::new(vb.finish());

        // Group 0 (narrow scalar Vortex)
        let scalar_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("category", DataType::Utf8, false),
        ]));
        let scalar_batch = RecordBatch::try_new(
            scalar_schema,
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(ts)),
                Arc::new(StringArray::from(cats)),
            ],
        )
        .unwrap();
        let vx_scalar = VxArrayRef::from_arrow(scalar_batch, false).unwrap();
        let mut buf = Vec::new();
        VortexWriteOptions::new(VORTEX_SESSION.clone())
            .with_strategy(build_row_group_strategy(
                1024 * 1024,
                true,
                Arc::from([Stat::Min, Stat::Max]),
                false,
            ))
            .write(&mut buf, vx_scalar.to_array_stream())
            .await
            .unwrap();
        std::fs::write(root.join("_data/scalar.vx"), buf).unwrap();

        // Group 1 (wide vector Parquet)
        let vec_schema = Arc::new(Schema::new(vec![Field::new(
            "embedding",
            vec_arr.data_type().clone(),
            false,
        )]));
        let vec_batch = RecordBatch::try_new(vec_schema.clone(), vec![vec_arr]).unwrap();
        let f1 = std::fs::File::create(root.join("_data/vec.parquet")).unwrap();
        let mut pw = ArrowWriter::try_new(f1, vec_schema, None).unwrap();
        pw.write(&vec_batch).unwrap();
        pw.close().unwrap();

        // Delta log tombstones
        let mut delta_logs = Vec::new();
        if !delete_ids.is_empty() {
            let dschema = Arc::new(Schema::new(vec![
                Field::new("pk", DataType::Int64, false),
                Field::new("ts", DataType::Int64, false),
            ]));
            let dbatch = RecordBatch::try_new(
                dschema.clone(),
                vec![
                    Arc::new(Int64Array::from(delete_ids.to_vec())),
                    Arc::new(Int64Array::from(vec![200i64; delete_ids.len()])),
                ],
            )
            .unwrap();
            let df = std::fs::File::create(root.join("_delta/del.parquet")).unwrap();
            let mut dw = ArrowWriter::try_new(df, dschema, None).unwrap();
            dw.write(&dbatch).unwrap();
            dw.close().unwrap();
            delta_logs.push(TestDelta {
                path: "del.parquet".into(),
                num_entries: delete_ids.len() as i64,
            });
        }

        // Build real Knowhere index into `_index/<build_id>/1/` using Milvus wire format
        let mut indexes = Vec::new();
        if let Some(kind) = index_kind {
            let build_id = 7000 + id_offset;
            let rel_idx_dir = format!("{build_id}/1");
            let idx_dir = root.join("_index").join(&rel_idx_dir);
            std::fs::create_dir_all(&idx_dir).unwrap();

            let base_buf = VectorBuffer::Fp32 {
                data: vec_flat,
                rows: num_rows,
                dim,
            };
            let mut file_keys = Vec::new();
            let mut props = HashMap::new();
            props.insert("metric_type".to_string(), "L2".to_string());

            if kind == "DISKANN" {
                let stage = root.join("_tmp_diskann_build");
                std::fs::create_dir_all(&stage).unwrap();
                let data_file = stage.join("raw.bin");
                let prefix = stage.join("seg");
                base_buf.write_diskann_data_file(&data_file).unwrap();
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

                for entry in std::fs::read_dir(&stage).unwrap() {
                    let entry = entry.unwrap();
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name == "raw.bin" {
                        continue;
                    }
                    let raw_bytes = std::fs::read(entry.path()).unwrap();
                    std::fs::write(idx_dir.join(&name), raw_bytes).unwrap();
                    file_keys.push(name);
                }
                let _ = std::fs::remove_dir_all(&stage);
            } else {
                let build_params = match kind {
                    "HNSW" => r#"{"metric_type":"L2","M":16,"efConstruction":64}"#,
                    "IVF_FLAT" => r#"{"metric_type":"L2","nlist":4}"#,
                    _ => r#"{"metric_type":"L2"}"#,
                };
                let builder = KnowhereIndex::create(kind, KnowhereDType::Fp32, 0).unwrap();
                builder.build(&base_buf, build_params).unwrap();
                let raw_entries = builder.serialize().unwrap().to_entries().unwrap();
                // Test Milvus SLICE_META + IndexFileEvent binlog framing!
                let sliced = disassemble_entries(raw_entries, 4096);
                for (name, payload) in sliced {
                    let binlog = encode_milvus_index_binlog(&payload, build_id);
                    std::fs::write(idx_dir.join(&name), binlog).unwrap();
                    file_keys.push(name);
                }
            }

            indexes.push(TestIndex {
                column_name: "embedding".into(),
                index_name: format!("idx_{kind}"),
                index_type: kind.into(),
                path: rel_idx_dir,
                field_id: 102,
                index_id: 9001,
                build_id,
                index_version: 1,
                num_rows: num_rows as i64,
                serialized_size: 1024,
                mem_size: 2048,
                current_index_version: milvus_knowhere::index_version_current(),
                current_scalar_index_version: 0,
                index_store_path_version: 2,
                index_file_keys: file_keys,
                properties: props,
            });
        }

        let manifest = TestManifest {
            column_groups: vec![
                TestCg {
                    columns: vec!["id".into(), "ts".into(), "category".into()],
                    format: "vortex".into(),
                    files: vec![TestCgFile {
                        path: "scalar.vx".into(),
                        start_index: Some(0),
                        end_index: Some(num_rows as i64),
                        properties: HashMap::new(),
                    }],
                },
                TestCg {
                    columns: vec!["embedding".into()],
                    format: "parquet".into(),
                    files: vec![TestCgFile {
                        path: "vec.parquet".into(),
                        start_index: Some(0),
                        end_index: Some(num_rows as i64),
                        properties: HashMap::new(),
                    }],
                },
            ],
            delta_logs,
            indexes,
        };
        let avro_schema = AvroSchema::parse_str(STORAGE_V3_MANIFEST_AVRO_SCHEMA).unwrap();
        let mut writer = AvroWriter::new(&avro_schema, Vec::new());
        writer.append_ser(manifest).unwrap();
        let bytes = writer.into_inner().unwrap();
        std::fs::write(root.join("_metadata/manifest-1.avro"), bytes).unwrap();
    }

    #[tokio::test]
    async fn multi_segment_hnsw_ivf_diskann_and_bruteforce_with_tombstones_and_filter() {
        let _guard = global_index_stats_test_lock().lock().await;
        clear_local_index_cache();
        reset_local_index_search_stats();
        let tmp = tempfile::tempdir().unwrap();
        let seg_hnsw = tmp.path().join("seg_hnsw");
        let seg_ivf = tmp.path().join("seg_ivf");
        let seg_disk = tmp.path().join("seg_diskann");
        let seg_raw = tmp.path().join("seg_bruteforce");

        // 4 segments: 0..64 (HNSW, id=10 deleted), 64..128 (IVF_FLAT), 128..256 (DISKANN), 256..300 (unindexed brute force)
        write_indexed_segment(&seg_hnsw, 0, 64, 16, Some("HNSW"), &[10]).await;
        write_indexed_segment(&seg_ivf, 64, 64, 16, Some("IVF_FLAT"), &[]).await;
        write_indexed_segment(&seg_disk, 128, 128, 16, Some("DISKANN"), &[150]).await;
        write_indexed_segment(&seg_raw, 256, 44, 16, None, &[]).await;

        let client = crate::io::StorageClient::open(
            tmp.path().to_str().unwrap(),
            &StorageOptions::default(),
        )
        .unwrap();

        let mut readers = Vec::new();
        for name in ["seg_hnsw", "seg_ivf", "seg_diskann", "seg_bruteforce"] {
            let m = StorageV3Manifest::load(&client, name, 1).await.unwrap();
            readers.push(TwoPhaseSegmentReader::open(&client, m, &[]).await.unwrap());
        }

        // 1. Query near deleted id=10 with category='even' filter -> id=10 excluded by tombstone,
        //    id=9 and id=11 excluded by category='even', so closest must be id=8 or id=12 from HNSW!
        let q10 = VectorBuffer::Fp32 {
            data: (0..16).map(|d| 10.0 + (d as f32) * 0.05).collect(),
            rows: 1,
            dim: 16,
        };
        let batch = search_segments_local(
            &readers,
            &LocalVectorSearchRequest {
                vector_column: "embedding".into(),
                query: q10,
                top_k: 3,
                metric_type: Some("L2".into()),
                search_params_json: None,
                filter: Some(FilterExpr::Cmp {
                    column: "category".into(),
                    op: CmpOp::Eq,
                    value: LiteralValue::Utf8("even".into()),
                }),
                apply_deletes: true,
                pk_column: Some("id".into()),
                ts_column: Some("ts".into()),
                projection: Some(vec!["id".into(), "category".into()]),
                use_index: true,
            },
        )
        .await
        .unwrap();
        let ids = batch
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>();
        let idx_used = batch.column(3).as_string::<i32>();
        assert_eq!(batch.num_rows(), 3);
        assert!(ids.values().iter().all(|&id| id != 10 && id % 2 == 0));
        assert!(ids.value(0) == 8 || ids.value(0) == 12);
        assert_eq!(idx_used.value(0), "HNSW");

        // 2. Query near DiskANN segment (id=150 deleted -> should hit 149 or 151 via DISKANN)
        let q150 = VectorBuffer::Fp32 {
            data: (0..16).map(|d| 150.0 + (d as f32) * 0.05).collect(),
            rows: 1,
            dim: 16,
        };
        let batch_disk = search_segments_local(
            &readers,
            &LocalVectorSearchRequest {
                vector_column: "embedding".into(),
                query: q150,
                top_k: 2,
                metric_type: Some("L2".into()),
                search_params_json: None,
                filter: None,
                apply_deletes: true,
                pk_column: Some("id".into()),
                ts_column: Some("ts".into()),
                projection: Some(vec!["id".into()]),
                use_index: true,
            },
        )
        .await
        .unwrap();
        let disk_ids = batch_disk
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>();
        let disk_used = batch_disk.column(2).as_string::<i32>();
        assert!(disk_ids.value(0) == 149 || disk_ids.value(0) == 151);
        assert_eq!(disk_used.value(0), "DISKANN");

        // 3. Query near unindexed brute-force segment (id=280 -> exact match via BRUTE_FORCE)
        let q280 = VectorBuffer::Fp32 {
            data: (0..16).map(|d| 280.0 + (d as f32) * 0.05).collect(),
            rows: 1,
            dim: 16,
        };
        let batch_bf = search_segments_local(
            &readers,
            &LocalVectorSearchRequest {
                vector_column: "embedding".into(),
                query: q280,
                top_k: 2,
                metric_type: Some("L2".into()),
                search_params_json: None,
                filter: None,
                apply_deletes: true,
                pk_column: Some("id".into()),
                ts_column: Some("ts".into()),
                projection: Some(vec!["id".into()]),
                use_index: true,
            },
        )
        .await
        .unwrap();
        let bf_ids = batch_bf
            .column(0)
            .as_primitive::<arrow_array::types::Int64Type>();
        let bf_used = batch_bf.column(2).as_string::<i32>();
        assert_eq!(bf_ids.value(0), 280);
        assert_eq!(bf_used.value(0), "BRUTE_FORCE");

        // Verify warm IndexCache hits on the 2nd & 3rd queries!
        let stats = local_index_search_stats();
        assert_eq!(stats.cache_misses, 3); // HNSW, IVF_FLAT, DISKANN loaded once
        assert_eq!(stats.cache_hits, 6); // 3 cached indexes x 2 subsequent queries
        assert_eq!(stats.indexed_searches, 9);
        assert_eq!(stats.bruteforce_fallbacks, 3);
    }
}
