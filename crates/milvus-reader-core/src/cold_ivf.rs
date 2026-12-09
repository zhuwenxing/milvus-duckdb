//! 2-RTT Object-Storage Cold Vector Search for Milvus 3.0 `IVF_FLAT` & `IVF_SQ8` indexes
//! (Turbopuffer-style Range-Read lazy loading directly through `spiraldb/t4`).
//!
//! Instead of downloading and deserializing an entire multi-GB IVF index file on a cold query:
//! 1. **RTT 1 (Header + Centroids + List Sizes, cached in L1 RAM LRU)**:
//!    - Unwraps Milvus `0x00fffabc` binlog header (~180 bytes) or `SLICE_META` slice map via small
//!      `Range GET`s.
//!    - Parses the Faiss `IwFl` (`IVF_FLAT`) or `IwSq` (`IVF_SQ8`) header, coarse quantizer
//!      centroids (`nlist * dim * 4` bytes), optional `ScalarQuantizer` parameters, and
//!      `ArrayInvertedLists` (`ilar`) list size table (`nlist * 8` bytes).
//!    - Typically reads **< 1%** of the index file!
//! 2. **In-Memory Centroid Search (< 0.2 ms)**:
//!    - Ranks all `nlist` centroids against the query vector and selects top `nprobe` clusters.
//! 3. **RTT 2 (Parallel `Range GET` of ONLY the `nprobe` clusters through `t4` NVMe/RAM cache)**:
//!    - Concurrently fetches `[codes_i | ids_i]` for only the selected `nprobe` clusters.
//!    - Scores surviving (non-tombstoned, pre-filter-passing) candidates with exact L2/IP/COSINE
//!      math and maps physical IDs back through Milvus's optional `NullableRowMap`.
//!
//! Subsequent warm queries hit `spiraldb/t4` local NVMe / RAM blocks with **0 S3 RTTs**.

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use futures::future::try_join_all;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::index_artifact::{
    INDEX_FILE_SLICE_META, MILVUS_BINLOG_MAGIC, NullableRowMap, VALID_DATA_COUNT_KEY,
    VALID_DATA_KEY, unwrap_milvus_index_file,
};
use crate::io::StorageClient;
use crate::l1_lru::BoundedByteLru;
use crate::manifest::ManifestIndexInfo;

/// Initial prefix probe size for RTT 1 header + centroids read (64 KiB; auto-expands to exact header end).
const INITIAL_HEADER_PROBE_BYTES: u64 = 64 * 1024;
/// Probe size to parse a Milvus `0x00fffabc` binlog header (~180 bytes).
const BINLOG_HEADER_PROBE_BYTES: u64 = 4096;

/// Event constants matching `crates/milvus-reader-core/src/index_artifact.rs`.
const EVENT_HEADER_BYTES: usize = 17;
const DESCRIPTOR_FIX_PART_BYTES: usize = 52;
const EVENT_TYPE_END: usize = 8;
const BASE_EVENT_TS_BYTES: usize = 16;
const EVENT_TYPE_DESCRIPTOR: i8 = 0;
const EVENT_TYPE_INDEX_FILE: i8 = 7;

static COLD_IVF_SEARCHES: AtomicU64 = AtomicU64::new(0);
static COLD_IVF_HEADER_HITS: AtomicU64 = AtomicU64::new(0);
static COLD_IVF_HEADER_MISSES: AtomicU64 = AtomicU64::new(0);
static COLD_IVF_LISTS_PROBED: AtomicU64 = AtomicU64::new(0);
static COLD_IVF_BYTES_READ: AtomicU64 = AtomicU64::new(0);
static COLD_IVF_TOTAL_INDEX_BYTES: AtomicU64 = AtomicU64::new(0);

/// Observability counters for 2-RTT object-storage cold IVF range-read searches.
#[derive(Debug, Clone, Copy, Default)]
pub struct ColdIvfStats {
    pub searches: u64,
    pub header_hits: u64,
    pub header_misses: u64,
    pub lists_probed: u64,
    pub bytes_read: u64,
    pub total_index_bytes: u64,
    pub header_cache_bytes: u64,
}

impl ColdIvfStats {
    pub fn bytes_saved(&self) -> u64 {
        self.total_index_bytes.saturating_sub(self.bytes_read)
    }
}

pub fn cold_ivf_stats() -> ColdIvfStats {
    let header_cache_bytes = global_cold_ivf_cache()
        .lock()
        .map(|g| g.current_bytes())
        .unwrap_or(0);
    ColdIvfStats {
        searches: COLD_IVF_SEARCHES.load(Ordering::Relaxed),
        header_hits: COLD_IVF_HEADER_HITS.load(Ordering::Relaxed),
        header_misses: COLD_IVF_HEADER_MISSES.load(Ordering::Relaxed),
        lists_probed: COLD_IVF_LISTS_PROBED.load(Ordering::Relaxed),
        bytes_read: COLD_IVF_BYTES_READ.load(Ordering::Relaxed),
        total_index_bytes: COLD_IVF_TOTAL_INDEX_BYTES.load(Ordering::Relaxed),
        header_cache_bytes,
    }
}

pub fn reset_cold_ivf_stats() {
    COLD_IVF_SEARCHES.store(0, Ordering::Relaxed);
    COLD_IVF_HEADER_HITS.store(0, Ordering::Relaxed);
    COLD_IVF_HEADER_MISSES.store(0, Ordering::Relaxed);
    COLD_IVF_LISTS_PROBED.store(0, Ordering::Relaxed);
    COLD_IVF_BYTES_READ.store(0, Ordering::Relaxed);
    COLD_IVF_TOTAL_INDEX_BYTES.store(0, Ordering::Relaxed);
}

pub fn clear_cold_ivf_cache() {
    if let Ok(mut g) = global_cold_ivf_cache().lock() {
        g.clear();
    }
}

/// Whether 2-RTT Cold IVF Range-Read is enabled (defaults to `true`; disable via `MILVUS_DUCKDB_COLD_IVF=0`).
pub fn is_cold_ivf_enabled() -> bool {
    match std::env::var("MILVUS_DUCKDB_COLD_IVF") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

fn cold_ivf_cache_budget_bytes() -> u64 {
    std::env::var("MILVUS_DUCKDB_L1_COLD_IVF_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(256)
        .saturating_mul(1024 * 1024)
}

fn env_cold_ivf_nprobe() -> Option<usize> {
    std::env::var("MILVUS_DUCKDB_COLD_IVF_NPROBE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ColdIvfCacheKey {
    root_uri: String,
    segment_base: String,
    build_id: i64,
    index_version: i64,
    index_type: String,
}

fn global_cold_ivf_cache() -> &'static Mutex<BoundedByteLru<ColdIvfCacheKey, Arc<ColdIvfIndex>>> {
    static CACHE: OnceLock<Mutex<BoundedByteLru<ColdIvfCacheKey, Arc<ColdIvfIndex>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedByteLru::new(cold_ivf_cache_budget_bytes())))
}

// ---------------------------------------------------------------------------
// Virtual Range-Seekable Stream over Milvus Single or SLICE_META Index Files
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SliceSpan {
    rel_path: String,
    /// Offset inside `rel_path` where raw Knowhere/Faiss payload starts (after binlog header).
    payload_start: u64,
    payload_len: u64,
    /// Starting offset in the logical reassembled index stream.
    logical_start: u64,
}

/// Maps logical byte ranges `[start, end)` across 1 or more Milvus binlog / raw index objects
/// directly to `StorageClient::get_range` calls (backed by `spiraldb/t4`).
#[derive(Debug, Clone)]
struct LogicalIndexStream {
    spans: Vec<SliceSpan>,
    total_len: u64,
}

#[derive(Debug, Deserialize)]
struct SliceMetaDoc {
    meta: Vec<SliceMetaEntry>,
}

#[derive(Debug, Deserialize)]
struct SliceMetaEntry {
    name: String,
    slice_num: usize,
    total_len: u64,
}

impl LogicalIndexStream {
    /// Read `[start, end)` from the logical stream, spanning multiple slices if necessary.
    async fn read_range(&self, client: &StorageClient, start: u64, end: u64) -> Result<Vec<u8>> {
        let clamped_end = end.min(self.total_len);
        if start >= clamped_end {
            return Ok(Vec::new());
        }
        let want = (clamped_end - start) as usize;
        let mut out = Vec::with_capacity(want);

        // Locate first overlapping span via binary search.
        let mut idx = self
            .spans
            .partition_point(|s| s.logical_start + s.payload_len <= start);
        let mut cur = start;
        while cur < clamped_end && idx < self.spans.len() {
            let sp = &self.spans[idx];
            let span_end = sp.logical_start + sp.payload_len;
            if cur >= span_end {
                idx += 1;
                continue;
            }
            let take_end = clamped_end.min(span_end);
            let local_start = sp.payload_start + (cur - sp.logical_start);
            let local_end = sp.payload_start + (take_end - sp.logical_start);
            let chunk = client.get_range(&sp.rel_path, local_start, local_end).await?;
            out.extend_from_slice(&chunk);
            cur = take_end;
            idx += 1;
        }
        Ok(out)
    }
}

/// Probe the first 4 KiB of one Milvus index object to determine `(payload_start, payload_len)`.
/// Rejects Parquet-wrapped (`PAR1`) or encrypted (`edek`) files so caller cleanly falls back.
async fn probe_single_object_span(
    client: &StorageClient,
    rel_path: &str,
) -> Result<(u64, u64)> {
    let file_size = client.head_size(rel_path).await?;
    if file_size < 4 {
        return Err(Error::Integrity(format!(
            "index file {rel_path:?} too small ({file_size} bytes)"
        )));
    }
    let probe_end = file_size.min(BINLOG_HEADER_PROBE_BYTES);
    let head = client.get_range(rel_path, 0, probe_end).await?;
    let magic = i32::from_le_bytes(head[0..4].try_into().unwrap());
    if magic != MILVUS_BINLOG_MAGIC {
        // Raw Knowhere/Faiss binary directly on object storage
        return Ok((0, file_size));
    }

    if head.len() < 4 + EVENT_HEADER_BYTES {
        return Err(Error::Integrity(
            "truncated Milvus binlog descriptor header".into(),
        ));
    }
    let desc_type = head[4 + 8] as i8;
    let desc_len = i32::from_le_bytes(head[4 + 9..4 + 13].try_into().unwrap());
    if desc_type != EVENT_TYPE_DESCRIPTOR || desc_len < 0 {
        return Err(Error::Integrity(format!(
            "invalid Milvus binlog descriptor header in {rel_path:?}"
        )));
    }
    let descriptor_bytes = 4usize + desc_len as usize;
    if descriptor_bytes + EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES > head.len() {
        // Unusual descriptor > 4 KiB; read exact header size
        let need = (descriptor_bytes + EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES + 16)
            .min(file_size as usize) as u64;
        let extended = client.get_range(rel_path, 0, need).await?;
        return parse_binlog_payload_bounds(rel_path, &extended, file_size);
    }
    parse_binlog_payload_bounds(rel_path, &head, file_size)
}

fn parse_binlog_payload_bounds(
    rel_path: &str,
    head: &[u8],
    file_size: u64,
) -> Result<(u64, u64)> {
    let desc_len = i32::from_le_bytes(head[4 + 9..4 + 13].try_into().unwrap()) as usize;
    let descriptor_bytes = 4 + desc_len;
    let extra_len_offset = 4 + EVENT_HEADER_BYTES + DESCRIPTOR_FIX_PART_BYTES + EVENT_TYPE_END;
    if extra_len_offset + 4 <= descriptor_bytes && extra_len_offset + 4 <= head.len() {
        let extra_len = i32::from_le_bytes(
            head[extra_len_offset..extra_len_offset + 4]
                .try_into()
                .unwrap(),
        );
        if extra_len > 0 && extra_len_offset + 4 + extra_len as usize <= head.len() {
            let extra_json = &head[extra_len_offset + 4..extra_len_offset + 4 + extra_len as usize];
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(extra_json)
                && v.get("edek")
                    .and_then(|e| e.as_str())
                    .is_some_and(|s| !s.is_empty())
            {
                return Err(Error::InvalidArgument(
                    "encrypted binlog not supported in cold range-read".into(),
                ));
            }
        }
    }

    let ev_start = descriptor_bytes;
    if ev_start + EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES > head.len() {
        return Err(Error::Integrity(format!(
            "truncated event header in {rel_path:?}"
        )));
    }
    let ev_type = head[ev_start + 8] as i8;
    let ev_len = i32::from_le_bytes(head[ev_start + 9..ev_start + 13].try_into().unwrap());
    if ev_type != EVENT_TYPE_INDEX_FILE || ev_len < (EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES) as i32
    {
        return Err(Error::Integrity(format!(
            "unexpected event in {rel_path:?}: type={ev_type} len={ev_len}"
        )));
    }
    let payload_start = (ev_start + EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES) as u64;
    let payload_len = (ev_len as usize - EVENT_HEADER_BYTES - BASE_EVENT_TS_BYTES) as u64;
    if payload_start + payload_len > file_size {
        return Err(Error::Integrity(format!(
            "payload bounds exceed file size in {rel_path:?}"
        )));
    }
    // Check if payload begins with Parquet magic `PAR1` (legacy Parquet-wrapped index)
    let ps = payload_start as usize;
    if ps + 4 <= head.len() && &head[ps..ps + 4] == b"PAR1" {
        return Err(Error::UnsupportedLegacy(
            "Parquet-wrapped index file requires full decode".into(),
        ));
    }
    Ok((payload_start, payload_len))
}

// ---------------------------------------------------------------------------
// Parsed Faiss IVF_FLAT (`IwFl`) & IVF_SQ8 (`IwSq`) Header & Index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum IvfEncoding {
    /// Raw FP32 vectors (`code_size = dim * 4`).
    FlatFp32,
    /// Faiss `QT_8bit` / `QT_8bit_uniform` scalar quantizer (`code_size = dim`).
    Sq8 {
        /// `vmin` (len == `dim` or `1` for uniform).
        vmin: Vec<f32>,
        /// `vdiff` (len == `dim` or `1` for uniform).
        vdiff: Vec<f32>,
        /// If `true`, quantized value is residual `x - centroid`.
        by_residual: bool,
    },
}

#[derive(Debug, Clone, Copy)]
struct IvfListSpan {
    count: usize,
    codes_offset: u64,
    total_bytes: u64,
}

/// Cached lightweight header for a Milvus 3.0 `IVF_FLAT` or `IVF_SQ8` segment index.
/// Holds ONLY centroids + byte offset table (~0.3% of full index size) in RAM; inverted
/// lists remain on S3 / NVMe `t4` and are range-read on demand.
#[derive(Debug)]
pub struct ColdIvfIndex {
    stream: LogicalIndexStream,
    dim: usize,
    ntotal: usize,
    /// Faiss metric: `0 = METRIC_INNER_PRODUCT`, `1 = METRIC_L2`.
    faiss_metric: i32,
    /// Logical Milvus metric (e.g., `"L2"`, `"IP"`, `"COSINE"`).
    metric_label: String,
    index_type_label: String,
    nlist: usize,
    default_nprobe: usize,
    code_size: usize,
    /// Contiguous `[nlist * dim]` FP32 coarse centroids.
    centroids: Vec<f32>,
    encoding: IvfEncoding,
    /// Per-cluster inverted list byte offsets in `stream`.
    lists: Vec<IvfListSpan>,
    /// True for Knowhere `IndexIVFFlatCosine`, which stores un-normalized FP32 vectors in `codes`
    /// and appends `n` L2 norms (`f32`) right after `ids` in every `ilar` inverted list.
    with_norm: bool,
    nullable_map: Option<NullableRowMap>,
}

impl ColdIvfIndex {
    pub fn metric_type(&self) -> &str {
        &self.metric_label
    }

    pub fn index_type_label(&self) -> &str {
        &self.index_type_label
    }

    pub fn total_index_bytes(&self) -> u64 {
        self.stream.total_len
    }

    pub fn estimated_header_ram_bytes(&self) -> u64 {
        let centroid_bytes = (self.centroids.len() * 4) as u64;
        let list_meta = (self.lists.len() * std::mem::size_of::<IvfListSpan>()) as u64;
        let null_bytes = self
            .nullable_map
            .as_ref()
            .map(|m| (m.phys_to_logical.len() * std::mem::size_of::<usize>()) as u64)
            .unwrap_or(0);
        centroid_bytes + list_meta + null_bytes + 4096
    }

    /// Open (or retrieve from L1 RAM cache) a 2-RTT Cold IVF index for `idx_info`.
    pub async fn open_cached(
        client: &StorageClient,
        segment_base: &str,
        idx_info: &ManifestIndexInfo,
    ) -> Result<Arc<Self>> {
        let key = ColdIvfCacheKey {
            root_uri: client.root_uri().to_string(),
            segment_base: segment_base.to_string(),
            build_id: idx_info.build_id,
            index_version: idx_info.index_version,
            index_type: idx_info.index_type.to_ascii_uppercase(),
        };
        if let Ok(mut guard) = global_cold_ivf_cache().lock()
            && let Some(hit) = guard.get(&key)
        {
            COLD_IVF_HEADER_HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(hit);
        }
        COLD_IVF_HEADER_MISSES.fetch_add(1, Ordering::Relaxed);

        let opened = Arc::new(Self::open_uncached(client, idx_info).await?);
        let est_bytes = opened.estimated_header_ram_bytes();
        if let Ok(mut guard) = global_cold_ivf_cache().lock() {
            guard.insert(key, Arc::clone(&opened), est_bytes);
        }
        Ok(opened)
    }

    async fn open_uncached(
        client: &StorageClient,
        idx_info: &ManifestIndexInfo,
    ) -> Result<Self> {
        let files = idx_info.resolved_files();
        if files.is_empty() {
            return Err(Error::Manifest("IVF index has no resolved files".into()));
        }
        let by_name: HashMap<String, String> = files.into_iter().collect();

        // 1. Optional tiny nullable `valid_data` sidecars
        let nullable_map = if let (Some(vd_path), Some(vdc_path)) =
            (by_name.get(VALID_DATA_KEY), by_name.get(VALID_DATA_COUNT_KEY))
        {
            let (vd_raw, vdc_raw) = tokio::try_join!(
                client.get_bytes(vd_path),
                client.get_bytes(vdc_path),
            )?;
            let vd = unwrap_milvus_index_file(&vd_raw)?;
            let vdc = unwrap_milvus_index_file(&vdc_raw)?;
            Some(NullableRowMap::decode(&vdc, &vd)?)
        } else {
            None
        };

        // 2. Build LogicalIndexStream across either SLICE_META slices or the single IVF file
        let stream = build_ivf_logical_stream(client, &by_name, &idx_info.index_type).await?;

        // 3. RTT 1: Read header + centroids + inverted-list size table via Range GET (NOT full file!)
        let first_len = stream.total_len.min(INITIAL_HEADER_PROBE_BYTES);
        let mut prefix = stream.read_range(client, 0, first_len).await?;
        let parsed = match parse_faiss_ivf_header(&prefix, stream.total_len)? {
            HeaderParseOutcome::Ready(hdr) => hdr,
            HeaderParseOutcome::NeedBytes(needed) => {
                if needed > stream.total_len {
                    return Err(Error::Integrity(format!(
                        "IVF header requires {needed} bytes > stream len {}",
                        stream.total_len
                    )));
                }
                let more = stream
                    .read_range(client, prefix.len() as u64, needed)
                    .await?;
                prefix.extend_from_slice(&more);
                match parse_faiss_ivf_header(&prefix, stream.total_len)? {
                    HeaderParseOutcome::Ready(hdr) => hdr,
                    HeaderParseOutcome::NeedBytes(n2) => {
                        return Err(Error::Integrity(format!(
                            "IVF header incomplete even after reading {needed} bytes (wants {n2})"
                        )));
                    }
                }
            }
        };

        let metric_label = idx_info
            .metric_type()
            .map(|m| m.to_ascii_uppercase())
            .unwrap_or_else(|| {
                if parsed.faiss_metric == 0 {
                    "IP".into()
                } else {
                    "L2".into()
                }
            });
        let index_type_label = match parsed.encoding {
            IvfEncoding::FlatFp32 => "IVF_FLAT".into(),
            IvfEncoding::Sq8 { .. } => "IVF_SQ8".into(),
        };

        Ok(Self {
            stream,
            dim: parsed.dim,
            ntotal: parsed.ntotal,
            faiss_metric: parsed.faiss_metric,
            metric_label,
            index_type_label,
            nlist: parsed.nlist,
            default_nprobe: parsed.default_nprobe.max(1),
            code_size: parsed.code_size,
            centroids: parsed.centroids,
            encoding: parsed.encoding,
            lists: parsed.lists,
            with_norm: parsed.with_norm,
            nullable_map,
        })
    }

    /// Execute a 2-RTT Range-Read IVF search against `client` (backed by `spiraldb/t4`),
    /// returning `(logical_row, distance)` hits ranked in metric order.
    pub async fn search(
        &self,
        client: &StorageClient,
        query: &[f32],
        top_k: usize,
        nprobe_override: Option<usize>,
        logical_excluded_bitset: Option<&[u8]>,
    ) -> Result<Vec<(u64, f32)>> {
        if query.len() != self.dim {
            return Err(Error::InvalidArgument(format!(
                "query vector dim {} does not match IVF index dim {}",
                query.len(),
                self.dim
            )));
        }
        if top_k == 0 || self.ntotal == 0 || self.nlist == 0 {
            return Ok(Vec::new());
        }

        let is_cosine = self.metric_label.eq_ignore_ascii_case("COSINE");
        let is_ip = self.faiss_metric == 0 || is_cosine;

        // Normalize query vector if COSINE (matching Knowhere's Faiss COSINE convention)
        let norm_query_owned: Vec<f32>;
        let q: &[f32] = if is_cosine {
            let norm = query.iter().map(|&x| x * x).sum::<f32>().sqrt();
            norm_query_owned = if norm > 0.0 {
                query.iter().map(|&x| x / norm).collect()
            } else {
                query.to_vec()
            };
            &norm_query_owned
        } else {
            query
        };

        // 1. In-memory coarse centroid ranking (< 0.2 ms)
        // Adaptive default nprobe = ceil(sqrt(nlist)) capped at 32 (classic IVF heuristic:
        // probes 4/16 = 25% on small indexes and 32/1024 = 3.1% on production indexes),
        // overridable per-query via `search_params` or globally via `MILVUS_DUCKDB_COLD_IVF_NPROBE`.
        let nprobe = nprobe_override
            .or_else(env_cold_ivf_nprobe)
            .unwrap_or_else(|| {
                let adaptive = (self.nlist as f64).sqrt().ceil() as usize;
                adaptive.max(self.default_nprobe).min(32)
            })
            .clamp(1, self.nlist);

        let mut centroid_scores: Vec<(usize, f32)> = Vec::with_capacity(self.nlist);
        for cid in 0..self.nlist {
            if self.lists[cid].count == 0 {
                continue;
            }
            let c = &self.centroids[cid * self.dim..(cid + 1) * self.dim];
            let score = if is_ip {
                dot_f32(q, c)
            } else {
                l2_sq_f32(q, c)
            };
            centroid_scores.push((cid, score));
        }

        if is_ip {
            centroid_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        } else {
            centroid_scores.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        }
        centroid_scores.truncate(nprobe);

        if centroid_scores.is_empty() {
            return Ok(Vec::new());
        }

        // 2. RTT 2: Parallel Range GETs of ONLY the selected `nprobe` inverted lists through t4!
        let futs = centroid_scores.iter().map(|&(cid, _)| {
            let span = self.lists[cid];
            async move {
                let bytes = self
                    .stream
                    .read_range(client, span.codes_offset, span.codes_offset + span.total_bytes)
                    .await?;
                Ok::<(usize, Vec<u8>), Error>((cid, bytes))
            }
        });
        let fetched_lists = try_join_all(futs).await?;

        let bytes_read: u64 = fetched_lists.iter().map(|(_, b)| b.len() as u64).sum();
        COLD_IVF_SEARCHES.fetch_add(1, Ordering::Relaxed);
        COLD_IVF_LISTS_PROBED.fetch_add(fetched_lists.len() as u64, Ordering::Relaxed);
        COLD_IVF_BYTES_READ.fetch_add(bytes_read, Ordering::Relaxed);
        COLD_IVF_TOTAL_INDEX_BYTES.fetch_add(self.stream.total_len, Ordering::Relaxed);

        // Project logical exclusion bitset into physical domain if nullable
        let phys_excluded_owned = match (logical_excluded_bitset, &self.nullable_map) {
            (Some(log_bits), Some(map)) => Some(map.project_excluded_bitset(log_bits)),
            _ => None,
        };
        let excluded: Option<&[u8]> = match (&phys_excluded_owned, logical_excluded_bitset) {
            (Some(p), _) => Some(p.as_slice()),
            (None, log_bits) => log_bits,
        };

        // 3. Score candidates & maintain Top-K heap
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(top_k + 1);
        for (cid, raw) in fetched_lists {
            let span = self.lists[cid];
            let count = span.count;
            let codes_bytes = count * self.code_size;
            let ids_bytes = count * 8;
            let norms_bytes = if self.with_norm { count * 4 } else { 0 };
            if raw.len() < codes_bytes + ids_bytes + norms_bytes {
                return Err(Error::Integrity(format!(
                    "truncated inverted list {cid}: need {} bytes, got {}",
                    codes_bytes + ids_bytes + norms_bytes,
                    raw.len()
                )));
            }
            let codes_buf = &raw[..codes_bytes];
            let ids_buf = &raw[codes_bytes..codes_bytes + ids_bytes];
            let norms_buf = if self.with_norm {
                Some(&raw[codes_bytes + ids_bytes..codes_bytes + ids_bytes + norms_bytes])
            } else {
                None
            };
            let centroid = &self.centroids[cid * self.dim..(cid + 1) * self.dim];

            for i in 0..count {
                let phys_id = i64::from_le_bytes(ids_buf[i * 8..(i + 1) * 8].try_into().unwrap());
                if phys_id < 0 {
                    continue;
                }
                let pid = phys_id as usize;
                if let Some(bits) = excluded
                    && pid / 8 < bits.len()
                    && ((bits[pid / 8] >> (pid % 8)) & 1 == 1)
                {
                    continue;
                }
                let logical_row = match &self.nullable_map {
                    Some(map) => match map.to_logical(phys_id) {
                        Some(r) => r as u64,
                        None => continue,
                    },
                    None => pid as u64,
                };

                let code = &codes_buf[i * self.code_size..(i + 1) * self.code_size];
                let raw_score = match &self.encoding {
                    IvfEncoding::FlatFp32 => {
                        if is_ip {
                            dot_f32_le_bytes(q, code)
                        } else {
                            l2_sq_f32_le_bytes(q, code)
                        }
                    }
                    IvfEncoding::Sq8 {
                        vmin,
                        vdiff,
                        by_residual,
                    } => {
                        if is_ip {
                            dot_sq8(q, code, vmin, vdiff, if *by_residual { Some(centroid) } else { None })
                        } else {
                            l2_sq_sq8(q, code, vmin, vdiff, if *by_residual { Some(centroid) } else { None })
                        }
                    }
                };
                let score = match norms_buf {
                    Some(nb) => {
                        let norm = f32::from_le_bytes(nb[i * 4..(i + 1) * 4].try_into().unwrap());
                        if norm > 0.0 { raw_score / norm } else { 0.0 }
                    }
                    None => raw_score,
                };

                // Heap root holds the WORST element in current Top-K so we can evict in O(log K).
                // For L2 (smaller is better): max-heap on `score` (largest score at root).
                // For IP/COSINE (larger is better): min-heap on `score` (smallest score at root).
                let heap_key = if is_ip { -score } else { score };
                if heap.len() < top_k {
                    heap.push(HeapEntry {
                        sort_key: heap_key,
                        row: logical_row,
                        score,
                    });
                } else if let Some(worst) = heap.peek()
                    && heap_key < worst.sort_key
                {
                    heap.pop();
                    heap.push(HeapEntry {
                        sort_key: heap_key,
                        row: logical_row,
                        score,
                    });
                }
            }
        }

        let mut results: Vec<(u64, f32)> = heap.into_iter().map(|e| (e.row, e.score)).collect();
        if is_ip {
            results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else {
            results.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        }
        Ok(results)
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    sort_key: f32,
    row: u64,
    score: f32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.sort_key.to_bits() == other.sort_key.to_bits() && self.row == other.row
    }
}
impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.sort_key
            .total_cmp(&other.sort_key)
            .then_with(|| self.row.cmp(&other.row))
    }
}

/// Build a [`LogicalIndexStream`] for the primary IVF binary entry across single-file or `SLICE_META`.
async fn build_ivf_logical_stream(
    client: &StorageClient,
    by_name: &HashMap<String, String>,
    index_type: &str,
) -> Result<LogicalIndexStream> {
    if let Some(meta_path) = by_name.get(INDEX_FILE_SLICE_META) {
        let raw_meta = client.get_bytes(meta_path).await?;
        let unwrapped = unwrap_milvus_index_file(&raw_meta)?;
        // Milvus's AppendSliceMeta appends a trailing NUL byte.
        let trimmed = match unwrapped.iter().position(|&b| b == 0) {
            Some(nul) => &unwrapped[..nul],
            None => &unwrapped[..],
        };
        let doc: SliceMetaDoc = serde_json::from_slice(trimmed).map_err(|e| {
            Error::Integrity(format!("invalid SLICE_META JSON in {meta_path:?}: {e}"))
        })?;
        // Find the primary IVF entry (skip valid_data sidecars)
        let entry = doc
            .meta
            .into_iter()
            .find(|e| {
                e.name != VALID_DATA_KEY
                    && e.name != VALID_DATA_COUNT_KEY
                    && (e.name.eq_ignore_ascii_case(index_type)
                        || e.name.to_ascii_uppercase().contains("IVF"))
            })
            .ok_or_else(|| {
                Error::Manifest(format!("no IVF entry found in SLICE_META for {index_type}"))
            })?;

        let mut slice_paths = Vec::with_capacity(entry.slice_num);
        for i in 0..entry.slice_num {
            let slice_name = format!("{}_{i}", entry.name);
            let path = by_name.get(&slice_name).cloned().ok_or_else(|| {
                Error::Manifest(format!("missing IVF slice {slice_name:?}"))
            })?;
            slice_paths.push(path);
        }

        let probe_futs = slice_paths
            .iter()
            .map(|p| async move { probe_single_object_span(client, p).await });
        let bounds = try_join_all(probe_futs).await?;

        let mut spans = Vec::with_capacity(bounds.len());
        let mut logical_cursor = 0u64;
        for (path, (payload_start, payload_len)) in slice_paths.into_iter().zip(bounds) {
            spans.push(SliceSpan {
                rel_path: path,
                payload_start,
                payload_len,
                logical_start: logical_cursor,
            });
            logical_cursor += payload_len;
        }
        let total_len = if entry.total_len > 0 {
            entry.total_len.min(logical_cursor)
        } else {
            logical_cursor
        };
        return Ok(LogicalIndexStream { spans, total_len });
    }

    // Unsliced single object: look for key matching index_type or `"IVF"`
    let primary_path = by_name
        .iter()
        .find(|(k, _)| {
            k.as_str() != VALID_DATA_KEY
                && k.as_str() != VALID_DATA_COUNT_KEY
                && (k.eq_ignore_ascii_case(index_type) || k.to_ascii_uppercase().contains("IVF"))
        })
        .map(|(_, p)| p.clone())
        .ok_or_else(|| {
            Error::Manifest(format!(
                "no IVF binary artifact found for index_type {index_type:?}"
            ))
        })?;

    let (payload_start, payload_len) = probe_single_object_span(client, &primary_path).await?;
    Ok(LogicalIndexStream {
        spans: vec![SliceSpan {
            rel_path: primary_path,
            payload_start,
            payload_len,
            logical_start: 0,
        }],
        total_len: payload_len,
    })
}

// ---------------------------------------------------------------------------
// Faiss `IwFl` (`IVF_FLAT`) & `IwSq` (`IVF_SQ8`) Binary Header Parser
// ---------------------------------------------------------------------------

struct ParsedIvfHeader {
    dim: usize,
    ntotal: usize,
    faiss_metric: i32,
    nlist: usize,
    default_nprobe: usize,
    code_size: usize,
    centroids: Vec<f32>,
    encoding: IvfEncoding,
    lists: Vec<IvfListSpan>,
    with_norm: bool,
}

enum HeaderParseOutcome {
    Ready(ParsedIvfHeader),
    NeedBytes(u64),
}

struct CursorReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CursorReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn ensure(&self, n: usize) -> std::result::Result<(), u64> {
        let need = self.pos.saturating_add(n);
        if need > self.buf.len() {
            Err(need as u64)
        } else {
            Ok(())
        }
    }

    fn read_bytes(&mut self, n: usize) -> std::result::Result<&'a [u8], u64> {
        self.ensure(n)?;
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn read_u8(&mut self) -> std::result::Result<u8, u64> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i32(&mut self) -> std::result::Result<i32, u64> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> std::result::Result<f32, u64> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> std::result::Result<i64, u64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> std::result::Result<u64, u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
}

fn parse_faiss_ivf_header(buf: &[u8], total_stream_len: u64) -> Result<HeaderParseOutcome> {
    match parse_faiss_ivf_header_inner(buf, total_stream_len) {
        Ok(hdr) => Ok(HeaderParseOutcome::Ready(hdr)),
        Err(ParseErr::NeedMore(need)) => Ok(HeaderParseOutcome::NeedBytes(need)),
        Err(ParseErr::Fatal(e)) => Err(e),
    }
}

enum ParseErr {
    NeedMore(u64),
    Fatal(Error),
}

impl From<u64> for ParseErr {
    fn from(need: u64) -> Self {
        Self::NeedMore(need)
    }
}

fn parse_faiss_ivf_header_inner(
    buf: &[u8],
    total_stream_len: u64,
) -> std::result::Result<ParsedIvfHeader, ParseErr> {
    let mut r = CursorReader::new(buf);
    let fourcc = r.read_bytes(4)?;
    let is_flat = fourcc == b"IwFl";
    let is_sq = fourcc == b"IwSq";
    if !is_flat && !is_sq {
        return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
            "unsupported Faiss IVF fourcc {:?} for cold range-read",
            String::from_utf8_lossy(fourcc)
        ))));
    }

    // IndexHeader: d(i32), ntotal(i64), dummy1(i64), dummy2(i64), is_trained(u8), metric_type(i32)
    let dim = r.read_i32()?;
    let ntotal = r.read_i64()?;
    let _dummy1 = r.read_i64()?;
    let _dummy2 = r.read_i64()?;
    let _is_trained = r.read_u8()?;
    let faiss_metric = r.read_i32()?;
    if faiss_metric > 1 {
        let _metric_arg = r.read_f32()?;
    }
    if dim <= 0 || ntotal < 0 {
        return Err(ParseErr::Fatal(Error::Integrity(format!(
            "invalid Faiss IVF header dim={dim} ntotal={ntotal}"
        ))));
    }
    let dim = dim as usize;
    let ntotal = ntotal as usize;

    let nlist = r.read_u64()? as usize;
    let default_nprobe = r.read_u64()? as usize;

    // Coarse Quantizer: must be IndexFlatL2 (`IxF2`) or IndexFlatIP (`IxFI`)
    let q_fourcc = r.read_bytes(4)?;
    if q_fourcc != b"IxF2" && q_fourcc != b"IxFI" {
        return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
            "unsupported IVF coarse quantizer fourcc {:?} (expected IxF2/IxFI)",
            String::from_utf8_lossy(q_fourcc)
        ))));
    }
    let q_dim = r.read_i32()? as usize;
    let q_ntotal = r.read_i64()? as usize;
    let _qd1 = r.read_i64()?;
    let _qd2 = r.read_i64()?;
    let _qtr = r.read_u8()?;
    let q_metric = r.read_i32()?;
    if q_metric > 1 {
        let _q_marg = r.read_f32()?;
    }
    if q_dim != dim || q_ntotal != nlist {
        return Err(ParseErr::Fatal(Error::Integrity(format!(
            "quantizer mismatch: q_dim={q_dim} vs dim={dim}, q_ntotal={q_ntotal} vs nlist={nlist}"
        ))));
    }

    // IndexFlat::codes vector length (in f32 elements in Knowhere/Faiss IxF2/IxFI, or bytes if 4x)
    let q_vec_len = r.read_u64()? as usize;
    let expected_f32 = nlist.saturating_mul(dim);
    let centroid_bytes_len = if q_vec_len == expected_f32 {
        expected_f32 * 4
    } else if q_vec_len == expected_f32 * 4 {
        q_vec_len
    } else {
        return Err(ParseErr::Fatal(Error::Integrity(format!(
            "unexpected quantizer vector len {q_vec_len} for nlist={nlist} dim={dim}"
        ))));
    };

    // Estimate complete header size early if buffer is too short so caller does at most 1 more Range GET
    let extra_est = (nlist * 8 + 4096 + if is_sq { dim * 8 + 256 } else { 0 }) as u64;
    if r.pos + centroid_bytes_len > buf.len() {
        return Err(ParseErr::NeedMore(
            (r.pos as u64 + centroid_bytes_len as u64 + extra_est).min(total_stream_len),
        ));
    }
    let centroid_raw = r.read_bytes(centroid_bytes_len)?;
    let mut centroids = Vec::with_capacity(expected_f32);
    for chunk in centroid_raw.chunks_exact(4) {
        centroids.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }

    // DirectMap
    let dm_type = r.read_u8()?;
    let dm_len = r.read_u64()? as usize;
    if dm_len > 0 {
        let skip = dm_len.saturating_mul(8);
        let _ = r.read_bytes(skip)?;
    }
    if dm_type == 2 {
        // Hashtable: vector of (i64, i64)
        let ht_len = r.read_u64()? as usize;
        let _ = r.read_bytes(ht_len.saturating_mul(16))?;
    }

    // ScalarQuantizer header for IwSq (IVF_SQ8)
    let encoding = if is_sq {
        let qtype = r.read_i32()?;
        let _rangestat = r.read_i32()?;
        let _rangestat_arg = r.read_f32()?;
        let sq_d = r.read_u64()? as usize;
        let sq_code_size = r.read_u64()? as usize;
        let trained_len = r.read_u64()? as usize;
        // QT_8bit = 0, QT_8bit_uniform = 2
        if qtype != 0 && qtype != 2 {
            return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
                "unsupported ScalarQuantizer qtype={qtype} (cold range-read supports QT_8bit / QT_8bit_uniform)"
            ))));
        }
        if sq_d != dim || sq_code_size != dim {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "ScalarQuantizer dim mismatch: sq_d={sq_d} sq_cs={sq_code_size} dim={dim}"
            ))));
        }
        let trained_raw = r.read_bytes(trained_len.saturating_mul(4))?;
        let mut trained = Vec::with_capacity(trained_len);
        for chunk in trained_raw.chunks_exact(4) {
            trained.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let (vmin, vdiff) = if trained.len() == 2 * dim {
            (trained[..dim].to_vec(), trained[dim..].to_vec())
        } else if trained.len() == 2 {
            (vec![trained[0]], vec![trained[1]])
        } else {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "unexpected ScalarQuantizer trained length {} for dim={dim}",
                trained.len()
            ))));
        };
        let _ivf_sq_code_size = r.read_u64()?;
        let by_residual = r.read_u8()? != 0;
        IvfEncoding::Sq8 {
            vmin,
            vdiff,
            by_residual,
        }
    } else {
        IvfEncoding::FlatFp32
    };

    // ArrayInvertedLists (`ilar`)
    let il_fourcc = r.read_bytes(4)?;
    if il_fourcc != b"ilar" {
        return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
            "unsupported InvertedLists fourcc {:?} (expected ilar)",
            String::from_utf8_lossy(il_fourcc)
        ))));
    }
    let il_nlist = r.read_u64()? as usize;
    let code_size = r.read_u64()? as usize;
    if il_nlist != nlist {
        return Err(ParseErr::Fatal(Error::Integrity(format!(
            "InvertedLists nlist {il_nlist} != header nlist {nlist}"
        ))));
    }
    let list_type = r.read_bytes(4)?;
    let mut list_counts = vec![0usize; nlist];
    if list_type == b"full" {
        let sz_len = r.read_u64()? as usize;
        if sz_len != nlist {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "full InvertedLists sizes len {sz_len} != nlist {nlist}"
            ))));
        }
        let sz_raw = r.read_bytes(sz_len.saturating_mul(8))?;
        for (i, chunk) in sz_raw.chunks_exact(8).enumerate() {
            list_counts[i] = u64::from_le_bytes(chunk.try_into().unwrap()) as usize;
        }
    } else if list_type == b"sprs" {
        let pairs_len = r.read_u64()? as usize;
        let pairs_raw = r.read_bytes(pairs_len.saturating_mul(8))?;
        let mut iter = pairs_raw.chunks_exact(8);
        while let (Some(id_c), Some(sz_c)) = (iter.next(), iter.next()) {
            let cid = u64::from_le_bytes(id_c.try_into().unwrap()) as usize;
            let sz = u64::from_le_bytes(sz_c.try_into().unwrap()) as usize;
            if cid < nlist {
                list_counts[cid] = sz;
            }
        }
    } else {
        return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
            "unsupported ArrayInvertedLists list_type {:?}",
            String::from_utf8_lossy(list_type)
        ))));
    }

    // Detect Knowhere's `ArrayInvertedLists::with_norm` (`IndexIVFFlatCosine`), which is NOT
    // serialized as a header flag (`// don't serialize 'with_norm'`) but appends `n * 4` bytes of
    // per-vector L2 norms right after `ids[i]` in every inverted list.
    let total_items: u64 = list_counts.iter().map(|&c| c as u64).sum();
    let header_end = r.pos as u64;
    let remaining = total_stream_len.saturating_sub(header_end);
    let plain_bytes = total_items.saturating_mul((code_size as u64) + 8);
    let norm_bytes = total_items.saturating_mul((code_size as u64) + 12);
    let with_norm = if total_items > 0 && remaining == norm_bytes {
        true
    } else if remaining == plain_bytes {
        false
    } else {
        return Err(ParseErr::Fatal(Error::Integrity(format!(
            "IVF inverted list payload length mismatch: remaining={remaining}, expected plain={plain_bytes} or with_norm={norm_bytes}"
        ))));
    };

    // Compute exact deterministic byte offsets for every inverted list `i = 0..nlist`
    let mut cursor = header_end;
    let mut lists = Vec::with_capacity(nlist);
    let norm_stride = if with_norm { 4u64 } else { 0u64 };
    for count in list_counts {
        let codes_len = (count as u64).saturating_mul(code_size as u64);
        let ids_len = (count as u64).saturating_mul(8);
        let norms_len = (count as u64).saturating_mul(norm_stride);
        let codes_offset = cursor;
        let total_bytes = codes_len + ids_len + norms_len;
        lists.push(IvfListSpan {
            count,
            codes_offset,
            total_bytes,
        });
        cursor += total_bytes;
    }

    Ok(ParsedIvfHeader {
        dim,
        ntotal,
        faiss_metric,
        nlist,
        default_nprobe,
        code_size,
        centroids,
        encoding,
        lists,
        with_norm,
    })
}

// ---------------------------------------------------------------------------
// Fast SIMD-friendly FP32 & SQ8 distance kernels
// ---------------------------------------------------------------------------

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum += d * d;
    }
    sum
}

#[inline]
fn dot_f32_le_bytes(q: &[f32], code: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (&qx, chunk) in q.iter().zip(code.chunks_exact(4)) {
        let vx = f32::from_le_bytes(chunk.try_into().unwrap());
        sum += qx * vx;
    }
    sum
}

#[inline]
fn l2_sq_f32_le_bytes(q: &[f32], code: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (&qx, chunk) in q.iter().zip(code.chunks_exact(4)) {
        let vx = f32::from_le_bytes(chunk.try_into().unwrap());
        let d = qx - vx;
        sum += d * d;
    }
    sum
}

#[inline]
fn dot_sq8(
    q: &[f32],
    code: &[u8],
    vmin: &[f32],
    vdiff: &[f32],
    centroid: Option<&[f32]>,
) -> f32 {
    const INV_255: f32 = 1.0 / 255.0;
    let uniform = vmin.len() == 1;
    let mut sum = 0.0f32;
    for (j, (&qx, &c)) in q.iter().zip(code.iter()).enumerate() {
        let mn = if uniform { vmin[0] } else { vmin[j] };
        let df = if uniform { vdiff[0] } else { vdiff[j] };
        let mut vx = mn + df * ((c as f32) + 0.5) * INV_255;
        if let Some(cent) = centroid {
            vx += cent[j];
        }
        sum += qx * vx;
    }
    sum
}

#[inline]
fn l2_sq_sq8(
    q: &[f32],
    code: &[u8],
    vmin: &[f32],
    vdiff: &[f32],
    centroid: Option<&[f32]>,
) -> f32 {
    const INV_255: f32 = 1.0 / 255.0;
    let uniform = vmin.len() == 1;
    let mut sum = 0.0f32;
    for (j, (&qx, &c)) in q.iter().zip(code.iter()).enumerate() {
        let mn = if uniform { vmin[0] } else { vmin[j] };
        let df = if uniform { vdiff[0] } else { vdiff[j] };
        let mut vx = mn + df * ((c as f32) + 0.5) * INV_255;
        if let Some(cent) = centroid {
            vx += cent[j];
        }
        let d = qx - vx;
        sum += d * d;
    }
    sum
}

/// Extract optional `nprobe` integer from a Knowhere JSON `search_params` string.
pub fn extract_nprobe_from_params(search_params_json: Option<&str>) -> Option<usize> {
    let raw = search_params_json?.trim();
    if raw.is_empty() {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    val.get("nprobe")
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .map(|n| n as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_artifact::{disassemble_entries, encode_milvus_index_binlog};
    use crate::io::StorageOptions;
    use milvus_knowhere::{KnowhereDType, KnowhereIndex, VectorBuffer};

    #[tokio::test]
    async fn cold_ivf_flat_and_sq8_match_knowhere_and_cut_io() {
        let _guard = crate::local_search::global_index_stats_test_lock().lock().await;
        let dim = 16usize;
        let nrows = 512usize;
        let mut flat_vecs = Vec::with_capacity(nrows * dim);
        for i in 0..nrows {
            let cluster = i % dim;
            for d in 0..dim {
                let base = if d == cluster { 10.0 } else { 0.5 };
                let jitter = ((i * 7 + d * 13) % 97) as f32 * 0.01;
                flat_vecs.push(base + jitter);
            }
        }
        let vbuf = VectorBuffer::Fp32 {
            data: flat_vecs.clone(),
            rows: nrows,
            dim,
        };
        let query: Vec<f32> = flat_vecs[42 * dim..43 * dim].to_vec();
        let qbuf = VectorBuffer::Fp32 {
            data: query.clone(),
            rows: 1,
            dim,
        };

        for (idx_type, metric, sliced) in [
            ("IVF_FLAT", "L2", false),
            ("IVF_FLAT", "COSINE", true),
            ("IVF_SQ8", "L2", false),
            ("IVF_SQ8", "IP", true),
        ] {
            let kh = KnowhereIndex::create(idx_type, KnowhereDType::Fp32, 0).unwrap();
            let build_params = format!(r#"{{"metric_type":"{metric}","nlist":16}}"#);
            kh.build(&vbuf, &build_params).unwrap();

            // Ground-truth Knowhere C++ search with nprobe=4
            let search_params = format!(r#"{{"metric_type":"{metric}","nprobe":4}}"#);
            let kh_res = kh.search(&qbuf, None, 5, &search_params).unwrap();
            let kh_hits = kh_res.hits_for_query(0);
            assert_eq!(kh_hits.len(), 5);

            // Serialize to Milvus binlog files (testing both single-file & multi-slice SLICE_META!)
            let binset = kh.serialize().unwrap();
            let entries = binset.to_entries().unwrap();
            let tmp = tempfile::tempdir().unwrap();
            let mut file_keys = Vec::new();
            let build_id = if sliced { 200 } else { 100 };
            if sliced {
                let sliced_map = disassemble_entries(entries, 8192);
                for (k, v) in sliced_map {
                    let wrapped = encode_milvus_index_binlog(&v, build_id);
                    std::fs::write(tmp.path().join(&k), &wrapped).unwrap();
                    file_keys.push(k);
                }
            } else {
                for (k, v) in entries {
                    let wrapped = encode_milvus_index_binlog(&v, build_id);
                    std::fs::write(tmp.path().join(&k), &wrapped).unwrap();
                    file_keys.push(k);
                }
            }

            let client =
                StorageClient::open(tmp.path().to_str().unwrap(), &StorageOptions::default())
                    .unwrap();
            let mut props = HashMap::new();
            props.insert("metric_type".into(), metric.into());
            let info = ManifestIndexInfo {
                column_name: "vec".into(),
                index_name: "idx".into(),
                index_type: idx_type.into(),
                path: String::new(),
                field_id: 100,
                index_id: 1,
                build_id: if sliced { 200 } else { 100 },
                index_version: 1,
                num_rows: nrows as i64,
                serialized_size: 0,
                mem_size: 0,
                current_index_version: 0,
                current_scalar_index_version: 0,
                index_store_path_version: 0,
                index_file_keys: file_keys,
                properties: props,
            };

            reset_cold_ivf_stats();
            clear_cold_ivf_cache();
            let cold = ColdIvfIndex::open_cached(&client, "seg", &info)
                .await
                .unwrap();
            let cold_hits = cold.search(&client, &query, 5, Some(4), None).await.unwrap();
            assert_eq!(cold_hits.len(), 5);

            // Top-5 IDs must match Knowhere C++ exactly across L2, IP, and COSINE!
            // (For L2 and COSINE, row 42 itself is also guaranteed to be Top-1.)
            let kh_ids: Vec<u64> = kh_hits.iter().map(|(id, _)| *id as u64).collect();
            let cold_ids: Vec<u64> = cold_hits.iter().map(|(id, _)| *id).collect();
            if metric != "IP" {
                assert_eq!(cold_ids[0], 42, "{idx_type}/{metric} top-1 mismatch");
            }
            assert_eq!(
                cold_ids, kh_ids,
                "{idx_type}/{metric} (sliced={sliced}) cold range-read must match Knowhere C++!"
            );

            // Verify massive I/O reduction (nprobe=4 out of nlist=16 -> ~25% of index bytes read!)
            let st = cold_ivf_stats();
            assert_eq!(st.searches, 1);
            assert_eq!(st.lists_probed, 4);
            assert!(
                st.bytes_read < st.total_index_bytes / 2,
                "expected <50% bytes read for nprobe=4/16, got {}/{}",
                st.bytes_read,
                st.total_index_bytes
            );

            // Verify tombstone/pre-filter bitset exclusion (exclude the top-1 hit!)
            let top1 = cold_ids[0] as usize;
            let mut excl = vec![0u8; nrows.div_ceil(8)];
            excl[top1 / 8] |= 1u8 << (top1 % 8);
            let filtered = cold
                .search(&client, &query, 5, Some(4), Some(&excl))
                .await
                .unwrap();
            assert!(
                !filtered.iter().any(|(r, _)| *r == top1 as u64),
                "excluded top-1 row {top1} must not appear"
            );
        }
    }
}
