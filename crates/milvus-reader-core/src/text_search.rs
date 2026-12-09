//! In-process Milvus 3.0 Tantivy full-text (BM25 / Phrase / Fuzzy), scalar
//! `INVERTED` / `NGRAM` pushdown, and Hybrid (Knowhere ANN + Tantivy BM25 + RRF)
//! search engine over StorageV3 `_stats/text_index.<field_id>` and `_index/`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io;
use std::ops::Bound;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use arrow::compute::{concat_batches, take};
use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray, UInt32Array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use milvus_tantivy::{MilvusTantivyIndex, PackedRangeReader, ScalarTerm, TextSearchMode};

use crate::error::{Error, Result};
use crate::expr::{CmpOp, FilterExpr, LiteralValue};
use crate::index_artifact::stage_tantivy_directory;
use crate::io::StorageClient;
use crate::l1_lru::BoundedByteLru;
#[cfg(feature = "knowhere")]
use crate::local_search::{
    LocalVectorSearchRequest, build_exclusion_bitset, default_disk_cache_dir,
    search_segments_local_hits,
};
use crate::manifest::TantivyArtifactLocation;
use crate::segment::{SegmentScanOptions, TwoPhaseSegmentReader};

static TANTIVY_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static TANTIVY_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);
static TANTIVY_TEXT_SEARCHES: AtomicU64 = AtomicU64::new(0);
static TANTIVY_INVERTED_PRUNES: AtomicU64 = AtomicU64::new(0);
static HYBRID_SEARCHES: AtomicU64 = AtomicU64::new(0);
static TANTIVY_ZERO_UNPACK_OPENS: AtomicU64 = AtomicU64::new(0);

/// Process-wide Tantivy full-text, inverted-index pruning, L1 LRU, and hybrid RRF counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TantivySearchStats {
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub text_searches: u64,
    pub inverted_prunes: u64,
    pub hybrid_searches: u64,
    pub zero_unpack_opens: u64,
    pub cached_bytes: u64,
    pub evictions: u64,
}

pub fn tantivy_search_stats() -> TantivySearchStats {
    let (cached_bytes, evictions) = global_tantivy_cache()
        .lock()
        .map(|g| (g.current_bytes(), g.evictions()))
        .unwrap_or((0, 0));
    TantivySearchStats {
        cache_hits: TANTIVY_CACHE_HITS.load(Ordering::Relaxed),
        cache_misses: TANTIVY_CACHE_MISSES.load(Ordering::Relaxed),
        text_searches: TANTIVY_TEXT_SEARCHES.load(Ordering::Relaxed),
        inverted_prunes: TANTIVY_INVERTED_PRUNES.load(Ordering::Relaxed),
        hybrid_searches: HYBRID_SEARCHES.load(Ordering::Relaxed),
        zero_unpack_opens: TANTIVY_ZERO_UNPACK_OPENS.load(Ordering::Relaxed),
        cached_bytes,
        evictions,
    }
}

pub fn reset_tantivy_search_stats() {
    TANTIVY_CACHE_HITS.store(0, Ordering::Relaxed);
    TANTIVY_CACHE_MISSES.store(0, Ordering::Relaxed);
    TANTIVY_TEXT_SEARCHES.store(0, Ordering::Relaxed);
    TANTIVY_INVERTED_PRUNES.store(0, Ordering::Relaxed);
    HYBRID_SEARCHES.store(0, Ordering::Relaxed);
    TANTIVY_ZERO_UNPACK_OPENS.store(0, Ordering::Relaxed);
}

fn l1_tantivy_budget_bytes() -> u64 {
    std::env::var("MILVUS_DUCKDB_L1_TANTIVY_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(256)
        .saturating_mul(1024 * 1024)
}

fn global_tantivy_cache() -> &'static Mutex<BoundedByteLru<String, Arc<MilvusTantivyIndex>>> {
    static CACHE: OnceLock<Mutex<BoundedByteLru<String, Arc<MilvusTantivyIndex>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedByteLru::new(l1_tantivy_budget_bytes())))
}

pub fn clear_tantivy_index_cache() {
    if let Ok(mut g) = global_tantivy_cache().lock() {
        g.clear();
    }
}

/// Proactively warm Tantivy V7 text (`_stats/text_index.*`) and scalar `INVERTED`/`NGRAM`
/// indexes into L2 `t4` NVMe and L1 RAM LRU. Returns the number of unique Tantivy indexes warmed.
pub async fn warmup_segment_text_indexes(
    segments: &[TwoPhaseSegmentReader],
    filter_columns: Option<&[String]>,
) -> usize {
    let mut warmed = 0usize;
    let mut seen_keys = std::collections::HashSet::new();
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
            if let Some(loc) = seg.manifest().find_text_index(col, Some(&phys), field_id)
                && seen_keys.insert(loc.cache_key.clone())
                && load_or_get_tantivy(seg, &loc).await.is_ok()
            {
                warmed += 1;
            }
            if let Some(loc) = seg.manifest().find_inverted_index(col, Some(&phys), field_id)
                && seen_keys.insert(loc.cache_key.clone())
                && load_or_get_tantivy(seg, &loc).await.is_ok()
            {
                warmed += 1;
            }
        }
    }
    warmed
}

fn tantivy_cache_root() -> PathBuf {
    #[cfg(feature = "knowhere")]
    {
        default_disk_cache_dir()
    }
    #[cfg(not(feature = "knowhere"))]
    {
        if let Ok(dir) = std::env::var("MILVUS_DUCKDB_CACHE_DIR")
            && !dir.is_empty()
        {
            return PathBuf::from(dir);
        }
        std::env::temp_dir().join("milvus-duckdb-index-cache")
    }
}

#[cfg(not(feature = "knowhere"))]
fn build_exclusion_bitset(total_rows: usize, surviving_rows: &[u64]) -> Vec<u8> {
    let mut excluded = vec![0xFFu8; total_rows.div_ceil(8)];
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

/// Bridges synchronous Tantivy `PackedRangeReader` calls onto `StorageClient::get_range`
/// (which is backed by `spiraldb/t4` RAM + disk block cache on remote object stores).
struct StoragePackedRangeReader {
    client: StorageClient,
    rel_path: String,
    file_len: u64,
}

impl fmt::Debug for StoragePackedRangeReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoragePackedRangeReader")
            .field("rel_path", &self.rel_path)
            .field("file_len", &self.file_len)
            .finish()
    }
}

impl PackedRangeReader for StoragePackedRangeReader {
    fn file_len(&self) -> u64 {
        self.file_len
    }

    fn read_range(&self, start: u64, end: u64) -> io::Result<Bytes> {
        let client = self.client.clone();
        let rel_path = self.rel_path.clone();
        let fut = async move { client.get_range(&rel_path, start, end).await };

        let res = match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
                    tokio::task::block_in_place(|| handle.block_on(fut))
                } else {
                    // Current-thread test runtime: execute on dedicated multi-thread TOKIO_RT.
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    milvus_vortex_layout::TOKIO_RT.spawn(async move {
                        let _ = tx.send(fut.await);
                    });
                    rx.recv().map_err(|e| {
                        io::Error::new(io::ErrorKind::BrokenPipe, format!("range read cancelled: {e}"))
                    })?
                }
            }
            Err(_) => milvus_vortex_layout::TOKIO_RT.block_on(fut),
        };

        res.map_err(|e| io::Error::other(e.to_string()))
    }
}

async fn load_or_get_tantivy(
    seg: &TwoPhaseSegmentReader,
    loc: &TantivyArtifactLocation,
) -> Result<Arc<MilvusTantivyIndex>> {
    if let Ok(mut guard) = global_tantivy_cache().lock()
        && let Some(hit) = guard.get(&loc.cache_key)
    {
        TANTIVY_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(hit);
    }
    TANTIVY_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);

    // Zero-unpack fast path for Milvus 3.0 `MVSIDXV3` packed archives
    // (`milvus_packed_inverted_index.v3`): Tantivy reads ranges on demand directly
    // through `StorageClient` / `spiraldb/t4` without extracting to `/tmp`.
    let (idx, est_bytes) = if loc.files.len() == 1 && loc.files[0].0.ends_with(".v3") {
        let full_path = loc.files[0].1.clone();
        let file_len = seg.client().head_size(&full_path).await.unwrap_or(0);
        let zero_unpack = if file_len >= 40 {
            let reader = Arc::new(StoragePackedRangeReader {
                client: seg.client().clone(),
                rel_path: full_path,
                file_len,
            });
            MilvusTantivyIndex::open_packed_v3(reader).ok()
        } else {
            None
        };
        if let Some(opened) = zero_unpack {
            TANTIVY_ZERO_UNPACK_OPENS.fetch_add(1, Ordering::Relaxed);
            (Arc::new(opened), file_len.max(64 * 1024))
        } else {
            let stage_dir = stage_tantivy_directory(
                seg.client(),
                &loc.cache_key,
                &loc.files,
                &tantivy_cache_root(),
            )
            .await?;
            (
                Arc::new(MilvusTantivyIndex::open_dir(&stage_dir)?),
                file_len.max(64 * 1024),
            )
        }
    } else {
        let stage_dir = stage_tantivy_directory(
            seg.client(),
            &loc.cache_key,
            &loc.files,
            &tantivy_cache_root(),
        )
        .await?;
        let est_bytes: u64 = std::fs::read_dir(&stage_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok()?.metadata().ok().map(|m| m.len()))
            .sum::<u64>()
            .max(64 * 1024);
        (Arc::new(MilvusTantivyIndex::open_dir(&stage_dir)?), est_bytes)
    };

    if let Ok(mut guard) = global_tantivy_cache().lock() {
        guard.insert(loc.cache_key.clone(), Arc::clone(&idx), est_bytes);
    }
    Ok(idx)
}

// ===========================================================================
// 1. Scalar INVERTED Index Filter Pushdown (called by Phase 1 in segment.rs)
// ===========================================================================

/// Attempt to evaluate a [`FilterExpr`] entirely via published Milvus Tantivy
/// `INVERTED` indexes in `seg.manifest()`.
///
/// Returns `Ok(Some(sorted_row_offsets))` when every predicate in `filter` was
/// answered directly by Tantivy (avoiding Vortex/Parquet column reads), or
/// `Ok(None)` to fall back to Vortex ZoneMap / Arrow evaluation.
pub async fn try_eval_filter_via_inverted_index(
    seg: &TwoPhaseSegmentReader,
    filter: &FilterExpr,
) -> Result<Option<Vec<u64>>> {
    let res = Box::pin(eval_filter_node(seg, filter)).await?;
    if res.is_some() {
        TANTIVY_INVERTED_PRUNES.fetch_add(1, Ordering::Relaxed);
    }
    Ok(res)
}

async fn eval_filter_node(
    seg: &TwoPhaseSegmentReader,
    filter: &FilterExpr,
) -> Result<Option<Vec<u64>>> {
    let total_rows = seg.total_rows();
    match filter {
        FilterExpr::And(a, b) => {
            let Some(left) = Box::pin(eval_filter_node(seg, a)).await? else {
                return Ok(None);
            };
            let Some(right) = Box::pin(eval_filter_node(seg, b)).await? else {
                return Ok(None);
            };
            Ok(Some(sorted_intersect(&left, &right)))
        }
        FilterExpr::Or(a, b) => {
            let Some(left) = Box::pin(eval_filter_node(seg, a)).await? else {
                return Ok(None);
            };
            let Some(right) = Box::pin(eval_filter_node(seg, b)).await? else {
                return Ok(None);
            };
            Ok(Some(sorted_union(&left, &right)))
        }
        FilterExpr::IsNull(col) => {
            let Some(idx) = open_inverted_for_col(seg, col).await? else {
                return Ok(None);
            };
            Ok(Some(idx.null_offsets().to_vec()))
        }
        FilterExpr::IsNotNull(col) => {
            let Some(idx) = open_inverted_for_col(seg, col).await? else {
                return Ok(None);
            };
            Ok(Some(complement_rows(total_rows, idx.null_offsets())))
        }
        FilterExpr::Cmp { column, op, value } => {
            let Some(idx) = open_inverted_for_col(seg, column).await? else {
                return Ok(None);
            };
            let term = literal_to_scalar_term(value);
            let matched = match op {
                CmpOp::Eq => idx.inverted_eq(&term)?,
                CmpOp::Ne => {
                    let eq_rows = idx.inverted_eq(&term)?;
                    let excluded = sorted_union(&eq_rows, idx.null_offsets());
                    complement_rows(total_rows, &excluded)
                }
                CmpOp::Lt => idx.inverted_range(Bound::Unbounded, Bound::Excluded(&term))?,
                CmpOp::Lte => idx.inverted_range(Bound::Unbounded, Bound::Included(&term))?,
                CmpOp::Gt => idx.inverted_range(Bound::Excluded(&term), Bound::Unbounded)?,
                CmpOp::Gte => idx.inverted_range(Bound::Included(&term), Bound::Unbounded)?,
            };
            Ok(Some(matched))
        }
    }
}

async fn open_inverted_for_col(
    seg: &TwoPhaseSegmentReader,
    logical_col: &str,
) -> Result<Option<Arc<MilvusTantivyIndex>>> {
    let phys = seg.physical_column_name(logical_col);
    let fid = seg.logical_field(logical_col).map(|f| f.field_id);
    let Some(loc) = seg.manifest().find_inverted_index(logical_col, Some(&phys), fid) else {
        return Ok(None);
    };
    // Only use exact scalar `INVERTED` indexes for `Cmp` pushdown (NGRAM is for substring).
    if !loc.index_type.eq_ignore_ascii_case("INVERTED") {
        return Ok(None);
    }
    Ok(Some(load_or_get_tantivy(seg, &loc).await?))
}

fn literal_to_scalar_term(lit: &LiteralValue) -> ScalarTerm {
    match lit {
        LiteralValue::Bool(v) => ScalarTerm::Bool(*v),
        LiteralValue::Int64(v) => ScalarTerm::I64(*v),
        LiteralValue::Float64(v) => ScalarTerm::F64(*v),
        LiteralValue::Utf8(v) => ScalarTerm::Str(v.clone()),
    }
}

fn sorted_intersect(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn sorted_union(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn complement_rows(total_rows: u64, excluded_sorted: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity((total_rows as usize).saturating_sub(excluded_sorted.len()));
    let mut ex_idx = 0;
    for r in 0..total_rows {
        while ex_idx < excluded_sorted.len() && excluded_sorted[ex_idx] < r {
            ex_idx += 1;
        }
        if ex_idx < excluded_sorted.len() && excluded_sorted[ex_idx] == r {
            continue;
        }
        out.push(r);
    }
    out
}

// ===========================================================================
// 2. Full-Text BM25 / Phrase / Fuzzy Search (`milvus_text_search`)
// ===========================================================================

#[derive(Debug, Clone)]
pub struct LocalTextSearchRequest {
    pub text_column: String,
    pub query_text: String,
    pub top_k: usize,
    pub mode: TextSearchMode,
    /// Optional explicit analyzer name (built-in or registered custom) or Milvus `analyzer_params`
    /// JSON. When `None`, inherits `analyzer_params` from the Milvus collection schema.
    pub analyzer: Option<String>,
    pub filter: Option<FilterExpr>,
    pub apply_deletes: bool,
    pub pk_column: Option<String>,
    pub ts_column: Option<String>,
    pub projection: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct LocalTextHit {
    pub segment_idx: usize,
    pub logical_row: u64,
    pub score: f32,
    pub index_used: String,
}

pub fn text_search_output_schema(base_schema: &Schema, projection: Option<&[String]>) -> SchemaRef {
    let mut fields = project_base_fields(base_schema, projection);
    fields.push(Arc::new(Field::new("_score", DataType::Float32, false)));
    fields.push(Arc::new(Field::new("_index_used", DataType::Utf8, false)));
    Arc::new(Schema::new(fields))
}

pub async fn search_segments_text_hits(
    segments: &[TwoPhaseSegmentReader],
    req: &LocalTextSearchRequest,
) -> Result<Vec<LocalTextHit>> {
    if req.top_k == 0 {
        return Err(Error::InvalidArgument("top_k must be > 0".into()));
    }
    if segments.is_empty() {
        return Err(Error::InvalidArgument(
            "no segments provided for text search".into(),
        ));
    }

    let mut all_hits = Vec::new();
    for (seg_idx, seg) in segments.iter().enumerate() {
        if seg.total_rows() == 0 {
            continue;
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
            continue;
        }

        let phys = seg.physical_column_name(&req.text_column);
        let fid = seg.logical_field(&req.text_column).map(|f| f.field_id);
        let Some(loc) = seg.manifest().find_text_index(&req.text_column, Some(&phys), fid) else {
            return Err(Error::Manifest(format!(
                "segment {:?} has no published Tantivy text/BM25 index for column {:?}",
                seg.manifest().base_path,
                req.text_column
            )));
        };

        let idx = load_or_get_tantivy(seg, &loc).await?;
        let excluded_owned = surviving
            .as_ref()
            .map(|rows| build_exclusion_bitset(seg.total_rows() as usize, rows));
        let schema_analyzer = seg
            .logical_field(&req.text_column)
            .and_then(|f| f.analyzer_params.as_deref());
        let effective_analyzer = req
            .analyzer
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or(schema_analyzer);
        let hits = idx.search_text_with_analyzer(
            &req.query_text,
            req.mode,
            excluded_owned.as_deref(),
            req.top_k,
            effective_analyzer,
        )?;
        TANTIVY_TEXT_SEARCHES.fetch_add(1, Ordering::Relaxed);

        for (logical_row, score) in hits {
            all_hits.push(LocalTextHit {
                segment_idx: seg_idx,
                logical_row,
                score,
                index_used: loc.index_type.clone(),
            });
        }
    }

    all_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.segment_idx.cmp(&b.segment_idx))
            .then_with(|| a.logical_row.cmp(&b.logical_row))
    });
    all_hits.truncate(req.top_k);
    Ok(all_hits)
}

pub async fn search_segments_text(
    segments: &[TwoPhaseSegmentReader],
    req: &LocalTextSearchRequest,
) -> Result<RecordBatch> {
    let hits = search_segments_text_hits(segments, req).await?;
    let base_schema = segments[0].schema();
    let projected_cols = resolve_projected_cols(&base_schema, req.projection.as_deref());
    let out_schema = text_search_output_schema(&base_schema, Some(&projected_cols));
    if hits.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema));
    }

    let ordered_keys: Vec<(usize, u64)> = hits
        .iter()
        .map(|h| (h.segment_idx, h.logical_row))
        .collect();
    let mut cols = materialize_ranked_rows(segments, &projected_cols, &out_schema, &ordered_keys).await?;
    cols.push(Arc::new(Float32Array::from(
        hits.iter().map(|h| h.score).collect::<Vec<_>>(),
    )) as ArrayRef);
    cols.push(Arc::new(StringArray::from(
        hits.iter().map(|h| h.index_used.as_str()).collect::<Vec<_>>(),
    )) as ArrayRef);
    Ok(RecordBatch::try_new(out_schema, cols)?)
}

// ===========================================================================
// 3. In-Process Hybrid Search: Knowhere ANN + Tantivy BM25 + RRF Fusion
// ===========================================================================

#[cfg(feature = "knowhere")]
#[derive(Debug, Clone)]
pub struct LocalHybridSearchRequest {
    pub vector_column: String,
    pub query_vector: milvus_knowhere::VectorBuffer,
    pub text_column: String,
    pub query_text: String,
    pub top_k: usize,
    pub rrf_k: f32,
    pub vector_weight: f32,
    pub text_weight: f32,
    pub metric_type: Option<String>,
    pub search_params_json: Option<String>,
    pub text_mode: TextSearchMode,
    pub analyzer: Option<String>,
    pub filter: Option<FilterExpr>,
    pub apply_deletes: bool,
    pub pk_column: Option<String>,
    pub ts_column: Option<String>,
    pub projection: Option<Vec<String>>,
    pub use_index: bool,
}

#[cfg(feature = "knowhere")]
pub fn hybrid_search_output_schema(
    base_schema: &Schema,
    projection: Option<&[String]>,
) -> SchemaRef {
    let mut fields = project_base_fields(base_schema, projection);
    fields.push(Arc::new(Field::new("_rrf_score", DataType::Float32, false)));
    fields.push(Arc::new(Field::new("_vector_distance", DataType::Float32, true)));
    fields.push(Arc::new(Field::new("_bm25_score", DataType::Float32, true)));
    fields.push(Arc::new(Field::new("_index_used", DataType::Utf8, false)));
    Arc::new(Schema::new(fields))
}

#[cfg(feature = "knowhere")]
pub async fn search_segments_hybrid(
    segments: &[TwoPhaseSegmentReader],
    req: &LocalHybridSearchRequest,
) -> Result<RecordBatch> {
    if req.top_k == 0 {
        return Err(Error::InvalidArgument("top_k must be > 0".into()));
    }
    if req.rrf_k <= 0.0 {
        return Err(Error::InvalidArgument("rrf_k must be > 0".into()));
    }
    if segments.is_empty() {
        return Err(Error::InvalidArgument(
            "no segments provided for hybrid search".into(),
        ));
    }

    let base_schema = segments[0].schema();
    let projected_cols = resolve_projected_cols(&base_schema, req.projection.as_deref());
    let out_schema = hybrid_search_output_schema(&base_schema, Some(&projected_cols));

    let candidate_k = (req.top_k * 3).max(64);
    let vec_req = LocalVectorSearchRequest {
        vector_column: req.vector_column.clone(),
        query: req.query_vector.clone(),
        top_k: candidate_k,
        metric_type: req.metric_type.clone(),
        search_params_json: req.search_params_json.clone(),
        filter: req.filter.clone(),
        apply_deletes: req.apply_deletes,
        pk_column: req.pk_column.clone(),
        ts_column: req.ts_column.clone(),
        projection: None,
        use_index: req.use_index,
    };
    let text_req = LocalTextSearchRequest {
        text_column: req.text_column.clone(),
        query_text: req.query_text.clone(),
        top_k: candidate_k,
        mode: req.text_mode,
        analyzer: req.analyzer.clone(),
        filter: req.filter.clone(),
        apply_deletes: req.apply_deletes,
        pk_column: req.pk_column.clone(),
        ts_column: req.ts_column.clone(),
        projection: None,
    };

    let (vec_hits, text_hits) = tokio::try_join!(
        search_segments_local_hits(segments, &vec_req),
        search_segments_text_hits(segments, &text_req),
    )?;
    HYBRID_SEARCHES.fetch_add(1, Ordering::Relaxed);

    #[derive(Default)]
    struct FusedAcc {
        rrf_score: f32,
        vector_distance: Option<f32>,
        bm25_score: Option<f32>,
        vec_label: Option<String>,
        text_label: Option<String>,
    }

    let mut fused: HashMap<(usize, u64), FusedAcc> = HashMap::new();
    for (rank0, h) in vec_hits.into_iter().enumerate() {
        let entry = fused.entry((h.segment_idx, h.logical_row)).or_default();
        entry.rrf_score += req.vector_weight / (req.rrf_k + (rank0 as f32) + 1.0);
        entry.vector_distance = Some(h.distance);
        entry.vec_label = Some(h.index_used);
    }
    for (rank0, h) in text_hits.into_iter().enumerate() {
        let entry = fused.entry((h.segment_idx, h.logical_row)).or_default();
        entry.rrf_score += req.text_weight / (req.rrf_k + (rank0 as f32) + 1.0);
        entry.bm25_score = Some(h.score);
        entry.text_label = Some(h.index_used);
    }

    let mut ranked: Vec<((usize, u64), FusedAcc)> = fused.into_iter().collect();
    ranked.sort_by(|a, b| {
        b.1.rrf_score
            .total_cmp(&a.1.rrf_score)
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(req.top_k);

    if ranked.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema));
    }

    let ordered_keys: Vec<(usize, u64)> = ranked.iter().map(|(k, _)| *k).collect();
    let mut cols =
        materialize_ranked_rows(segments, &projected_cols, &out_schema, &ordered_keys).await?;

    let rrf_scores: Vec<f32> = ranked.iter().map(|(_, v)| v.rrf_score).collect();
    let vec_dists: Vec<Option<f32>> = ranked.iter().map(|(_, v)| v.vector_distance).collect();
    let bm25_scores: Vec<Option<f32>> = ranked.iter().map(|(_, v)| v.bm25_score).collect();
    let labels: Vec<String> = ranked
        .iter()
        .map(|(_, v)| match (&v.vec_label, &v.text_label) {
            (Some(a), Some(b)) => format!("{a}+{b}"),
            (Some(a), None) => a.clone(),
            (None, Some(b)) => b.clone(),
            (None, None) => String::new(),
        })
        .collect();

    cols.push(Arc::new(Float32Array::from(rrf_scores)) as ArrayRef);
    cols.push(Arc::new(Float32Array::from(vec_dists)) as ArrayRef);
    cols.push(Arc::new(Float32Array::from(bm25_scores)) as ArrayRef);
    cols.push(Arc::new(StringArray::from(
        labels.iter().map(String::as_str).collect::<Vec<_>>(),
    )) as ArrayRef);
    Ok(RecordBatch::try_new(out_schema, cols)?)
}

// ===========================================================================
// Shared Phase 2 Ranked Late-Materialization Helper
// ===========================================================================

fn resolve_projected_cols(base_schema: &Schema, projection: Option<&[String]>) -> Vec<String> {
    match projection {
        Some(cols) => cols.to_vec(),
        None => base_schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect(),
    }
}

fn project_base_fields(base_schema: &Schema, projection: Option<&[String]>) -> Vec<Arc<Field>> {
    match projection {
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
    }
}

async fn materialize_ranked_rows(
    segments: &[TwoPhaseSegmentReader],
    projected_cols: &[String],
    out_schema: &SchemaRef,
    ordered_keys: &[(usize, u64)],
) -> Result<Vec<ArrayRef>> {
    let mut rows_by_segment: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
    for &(seg_idx, row) in ordered_keys {
        rows_by_segment.entry(seg_idx).or_default().push(row);
    }

    let mut flat_batches = Vec::with_capacity(rows_by_segment.len());
    let mut flat_lookup: HashMap<(usize, u64), u32> = HashMap::with_capacity(ordered_keys.len());
    let mut running_offset = 0u32;

    for (seg_idx, mut row_list) in rows_by_segment {
        row_list.sort_unstable();
        row_list.dedup();
        let batch = segments[seg_idx]
            .materialize_selected_rows(projected_cols, &row_list)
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
        let aligned: Result<Vec<RecordBatch>> = flat_batches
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
        concat_batches(&unified_schema, &aligned?)?
    };

    let mut take_indices = Vec::with_capacity(ordered_keys.len());
    for key in ordered_keys {
        let pos = *flat_lookup.get(key).ok_or_else(|| {
            Error::Integrity(format!(
                "missing materialized row for segment {} row {}",
                key.0, key.1
            ))
        })?;
        take_indices.push(pos);
    }
    let idx_array = UInt32Array::from(take_indices);

    let mut out_cols = Vec::with_capacity(projected_cols.len() + 4);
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
    Ok(out_cols)
}
