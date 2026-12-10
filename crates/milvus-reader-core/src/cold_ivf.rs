//! 2-RTT / 3-RTT Object-Storage Cold Vector Search for Milvus 3.0 `IVF_FLAT`, `IVF_SQ8`,
//! and `IVF_RABITQ` (with optional `IndexRefine` `FLAT`/`SQ8`/`FP16`/`BF16`/`INT8`) indexes
//! (Turbopuffer / Lakebase-style Range-Read lazy loading directly through `spiraldb/t4`).
//!
//! Instead of downloading and deserializing an entire multi-GB IVF index file on a cold query:
//! 1. **RTT 1 (Header + Rotation Matrix + Centroids + List Sizes, cached in L1 RAM LRU)**:
//!    - Unwraps Milvus `0x00fffabc` binlog header (~180 bytes) or `SLICE_META` slice map via small
//!      `Range GET`s.
//!    - Parses `IwFl` (`IVF_FLAT`), `IwSq` (`IVF_SQ8`), `IxPT(rrot) + IwrQ/Iwrq/Iwrr` (`IVF_RABITQ`),
//!      and optional outer `IxRF` (`IndexRefine` header located at the tail of the base index).
//!    - Typically reads **< 1%** of the index file!
//! 2. **In-Memory Centroid Search (< 0.2 ms)**:
//!    - Applies optional orthogonal rotation (`RandomRotationMatrix`) to the query, ranks all
//!      `nlist` centroids, and selects top `nprobe` clusters.
//! 3. **RTT 2 (Parallel `Range GET` of ONLY the `nprobe` clusters through `t4` NVMe/RAM cache)**:
//!    - Concurrently fetches `[codes_i | ids_i | optional norms_i]` for only the selected `nprobe`
//!      clusters (`IVF_RABITQ` 1-bit codes are ~29× smaller than `IVF_FLAT` at 1536-D!).
//!    - Scores surviving (non-tombstoned, pre-filter-passing) candidates with exact L2/IP/COSINE
//!      math and maps physical IDs back through Milvus's optional `NullableRowMap`.
//! 4. **Optional RTT 3 (Coalesced `Range GET` Refine when `IxRF` is present)**:
//!    - Fetches ONLY the top `top_k * refine_k` candidate vectors directly from the `refine_index`
//!      byte range (`FLAT`/`SQ8`/`FP16`/`BF16`/`INT8`) and re-ranks against the un-rotated query.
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

fn env_cold_ivf_refine_k() -> Option<f32> {
    std::env::var("MILVUS_DUCKDB_COLD_IVF_REFINE_K")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|&k| k.is_finite() && k >= 1.0)
}

fn env_cold_ivf_direct_refine() -> bool {
    std::env::var("MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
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
    /// Read `[start, end)` from the logical stream through `t4`, spanning multiple slices if needed.
    async fn read_range(&self, client: &StorageClient, start: u64, end: u64) -> Result<Vec<u8>> {
        self.read_range_impl(client, start, end, false).await
    }

    /// Read a tiny scattered range `[start, end)` directly from object storage (bypassing `t4`
    /// 1 MiB block alignment) to eliminate >100× read amplification on IxRF point refine reads.
    async fn read_range_direct(
        &self,
        client: &StorageClient,
        start: u64,
        end: u64,
    ) -> Result<Vec<u8>> {
        self.read_range_impl(client, start, end, true).await
    }

    async fn read_range_impl(
        &self,
        client: &StorageClient,
        start: u64,
        end: u64,
        direct: bool,
    ) -> Result<Vec<u8>> {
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
            let chunk = if direct {
                client
                    .get_range_direct(&sp.rel_path, local_start, local_end)
                    .await?
            } else {
                client
                    .get_range(&sp.rel_path, local_start, local_end)
                    .await?
            };
            out.extend_from_slice(&chunk);
            cur = take_end;
            idx += 1;
        }
        Ok(out)
    }
}

/// Probe the first 4 KiB of one Milvus index object to determine `(payload_start, payload_len)`.
/// Uses `get_range_direct` so probing 100+ `SLICE_META` slices reads 4 KiB/slice instead of
/// triggering 1 MiB `t4` block fetches per slice (256× less cold-open S3 traffic).
/// Rejects Parquet-wrapped (`PAR1`) or encrypted (`edek`) files so caller cleanly falls back.
async fn probe_single_object_span(client: &StorageClient, rel_path: &str) -> Result<(u64, u64)> {
    let file_size = client.head_size(rel_path).await?;
    if file_size < 4 {
        return Err(Error::Integrity(format!(
            "index file {rel_path:?} too small ({file_size} bytes)"
        )));
    }
    let probe_end = file_size.min(BINLOG_HEADER_PROBE_BYTES);
    let head = client.get_range_direct(rel_path, 0, probe_end).await?;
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

fn parse_binlog_payload_bounds(rel_path: &str, head: &[u8], file_size: u64) -> Result<(u64, u64)> {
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
    if ev_type != EVENT_TYPE_INDEX_FILE
        || ev_len < (EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES) as i32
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
// Parsed Faiss IVF_FLAT (`IwFl`), IVF_SQ8 (`IwSq`), IVF_RABITQ (`IxPT`/`IwrQ`/`Iwrr`),
// and optional outer IndexRefine (`IxRF`) Header & Index
// ---------------------------------------------------------------------------

/// Row-major affine transform `y = A * x (+ b)` matching Faiss `LinearTransform` / `RandomRotationMatrix`.
#[derive(Debug, Clone)]
struct LinearTransform {
    d_in: usize,
    d_out: usize,
    have_bias: bool,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl LinearTransform {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; self.d_out];
        for (row, out) in y.iter_mut().enumerate() {
            let a_row = &self.a[row * self.d_in..(row + 1) * self.d_in];
            let dot = dot_f32(a_row, x);
            *out = if self.have_bias {
                self.b[row] + dot
            } else {
                dot
            };
        }
        y
    }
}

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
    /// Faiss / Knowhere RaBitQ (`IwrQ` 1-bit legacy, `Iwrq` 1-bit baseline, `Iwrr` multi-bit 2..=9).
    RaBitQ { nb_bits: u8, by_residual: bool },
}

/// Optional contiguous row-addressable `IndexRefine` storage (`IxRF`) appended after `base_index`.
#[derive(Debug, Clone)]
enum RefineEncoding {
    FlatFp32,
    Sq8 { vmin: Vec<f32>, vdiff: Vec<f32> },
    Fp16,
    Bf16,
    Int8Signed,
}

#[derive(Debug, Clone)]
struct RefineIndexSpan {
    /// Logical stream byte offset where contiguous row-major refine codes begin.
    data_offset: u64,
    /// Byte length per vector (`dim * 4`, `dim * 2`, or `dim`).
    row_stride: usize,
    ntotal: usize,
    encoding: RefineEncoding,
    /// Default `k_factor` stored at the tail of `IxRF`.
    default_k_factor: f32,
}

#[derive(Debug, Clone, Copy)]
struct IvfListSpan {
    count: usize,
    codes_offset: u64,
    total_bytes: u64,
}

/// Cached lightweight header for a Milvus 3.0 `IVF_FLAT`, `IVF_SQ8`, or `IVF_RABITQ` segment index.
/// Holds ONLY pre-transforms + centroids + byte offset tables in RAM; inverted lists and
/// optional refine vectors remain on S3 / NVMe `t4` and are range-read on demand.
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
    /// Optional pre-transform chain (e.g., `RandomRotationMatrix` for `IVF_RABITQ`).
    pre_transforms: Vec<LinearTransform>,
    /// Contiguous `[nlist * dim]` FP32 coarse centroids.
    centroids: Vec<f32>,
    encoding: IvfEncoding,
    /// Per-cluster inverted list byte offsets in `stream`.
    lists: Vec<IvfListSpan>,
    /// True for Knowhere `IndexIVFFlatCosine`, which stores un-normalized FP32 vectors in `codes`
    /// and appends `n` L2 norms (`f32`) right after `ids` in every `ilar` inverted list.
    with_norm: bool,
    /// Optional 3rd-RTT contiguous row-addressable refine storage (`IxRF`).
    refine: Option<RefineIndexSpan>,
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
        let transform_bytes: u64 = self
            .pre_transforms
            .iter()
            .map(|t| ((t.a.len() + t.b.len()) * 4) as u64)
            .sum();
        let centroid_bytes = (self.centroids.len() * 4) as u64;
        let list_meta = (self.lists.len() * std::mem::size_of::<IvfListSpan>()) as u64;
        let null_bytes = self
            .nullable_map
            .as_ref()
            .map(|m| (m.phys_to_logical.len() * std::mem::size_of::<usize>()) as u64)
            .unwrap_or(0);
        transform_bytes + centroid_bytes + list_meta + null_bytes + 4096
    }

    /// Open (or retrieve from L1 RAM cache) a 2-RTT / 3-RTT Cold IVF index for `idx_info`.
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

    async fn open_uncached(client: &StorageClient, idx_info: &ManifestIndexInfo) -> Result<Self> {
        let files = idx_info.resolved_files();
        if files.is_empty() {
            return Err(Error::Manifest("IVF index has no resolved files".into()));
        }
        let by_name: HashMap<String, String> = files.into_iter().collect();

        // 1. Optional tiny nullable `valid_data` sidecars
        let nullable_map = if let (Some(vd_path), Some(vdc_path)) = (
            by_name.get(VALID_DATA_KEY),
            by_name.get(VALID_DATA_COUNT_KEY),
        ) {
            let (vd_raw, vdc_raw) =
                tokio::try_join!(client.get_bytes(vd_path), client.get_bytes(vdc_path),)?;
            let vd = unwrap_milvus_index_file(&vd_raw)?;
            let vdc = unwrap_milvus_index_file(&vdc_raw)?;
            Some(NullableRowMap::decode(&vdc, &vd)?)
        } else {
            None
        };

        // 2. Build LogicalIndexStream across either SLICE_META slices or the single IVF file
        let stream = build_ivf_logical_stream(client, &by_name, &idx_info.index_type).await?;

        // 3. RTT 1: Read header + optional rotation matrix + centroids + inverted-list size table
        // via bounded incremental Range GETs (NEVER downloads inverted lists or refine payloads!).
        let first_len = stream.total_len.min(INITIAL_HEADER_PROBE_BYTES);
        let mut prefix = stream.read_range(client, 0, first_len).await?;
        let parsed = {
            let mut rounds = 0usize;
            loop {
                match parse_faiss_ivf_header(&prefix, stream.total_len)? {
                    HeaderParseOutcome::Ready(hdr) => break hdr,
                    HeaderParseOutcome::NeedBytes(needed) => {
                        rounds += 1;
                        if rounds > 6 || needed > stream.total_len || needed <= prefix.len() as u64
                        {
                            return Err(Error::Integrity(format!(
                                "IVF header requires {needed} bytes (have {}, stream len {}, round {rounds})",
                                prefix.len(),
                                stream.total_len
                            )));
                        }
                        let more = stream
                            .read_range(client, prefix.len() as u64, needed)
                            .await?;
                        prefix.extend_from_slice(&more);
                    }
                }
            }
        };

        // 4. If wrapped in `IxRF` (IndexRefine), probe ONLY the refine index header at `base_end`
        // + trailing 4-byte `k_factor` without reading either the inverted lists or refine vectors!
        let refine = if parsed.has_outer_refine {
            Some(parse_refine_index_span(client, &stream, parsed.base_end, parsed.dim).await?)
        } else {
            None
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
            IvfEncoding::RaBitQ { .. } => "IVF_RABITQ".into(),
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
            pre_transforms: parsed.pre_transforms,
            centroids: parsed.centroids,
            encoding: parsed.encoding,
            lists: parsed.lists,
            with_norm: parsed.with_norm,
            refine,
            nullable_map,
        })
    }

    /// Execute a 2-RTT (or 3-RTT when `IxRF` refine is present) Range-Read IVF search against
    /// `client` (backed by `spiraldb/t4`), returning `(logical_row, distance)` hits in metric order.
    pub async fn search(
        &self,
        client: &StorageClient,
        query: &[f32],
        top_k: usize,
        nprobe_override: Option<usize>,
        refine_k_override: Option<f32>,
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

        // Apply optional pre-transform chain (e.g. RandomRotationMatrix for IVF_RABITQ)
        let transformed_owned: Vec<f32>;
        let q_search: &[f32] = if self.pre_transforms.is_empty() {
            q
        } else {
            let mut cur = q.to_vec();
            for t in &self.pre_transforms {
                cur = t.apply(&cur);
            }
            transformed_owned = cur;
            &transformed_owned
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
                dot_f32(q_search, c)
            } else {
                l2_sq_f32(q_search, c)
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
                    .read_range(
                        client,
                        span.codes_offset,
                        span.codes_offset + span.total_bytes,
                    )
                    .await?;
                Ok::<(usize, Vec<u8>), Error>((cid, bytes))
            }
        });
        let fetched_lists = try_join_all(futs).await?;

        let mut total_bytes_read: u64 = fetched_lists.iter().map(|(_, b)| b.len() as u64).sum();

        // Project logical exclusion bitset into physical domain if nullable
        let phys_excluded_owned = match (logical_excluded_bitset, &self.nullable_map) {
            (Some(log_bits), Some(map)) => Some(map.project_excluded_bitset(log_bits)),
            _ => None,
        };
        let excluded: Option<&[u8]> = match (&phys_excluded_owned, logical_excluded_bitset) {
            (Some(p), _) => Some(p.as_slice()),
            (None, log_bits) => log_bits,
        };

        // Determine candidate count for RTT 2: if 3rd-RTT refine is active, collect `top_k * refine_k`.
        let cand_k = if let Some(ref rf) = self.refine {
            let min_default = match self.encoding {
                IvfEncoding::RaBitQ { nb_bits: 1, .. } => 10.0f32,
                _ => 4.0f32,
            };
            let k_fac = refine_k_override
                .or_else(env_cold_ivf_refine_k)
                .unwrap_or_else(|| rf.default_k_factor.max(min_default))
                .max(1.0);
            ((top_k as f32 * k_fac).ceil() as usize).max(top_k)
        } else {
            top_k
        };

        // 3. Score candidates & maintain Top-`cand_k` heap
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(cand_k + 1);
        let q_search_norm_l2sqr = if is_ip {
            dot_f32(q_search, q_search)
        } else {
            0.0
        };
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

            // Precompute per-cluster RaBitQ query factors + L1-resident 4-bit nibble LUT once per probed list
            let rbq_qfac = match &self.encoding {
                IvfEncoding::RaBitQ {
                    nb_bits,
                    by_residual,
                } => Some(RaBitQClusterQuery::new(
                    q_search,
                    if *by_residual { Some(centroid) } else { None },
                    q_search_norm_l2sqr,
                    is_ip,
                    *nb_bits <= 1,
                )),
                _ => None,
            };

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
                            dot_f32_le_bytes(q_search, code)
                        } else {
                            l2_sq_f32_le_bytes(q_search, code)
                        }
                    }
                    IvfEncoding::Sq8 {
                        vmin,
                        vdiff,
                        by_residual,
                    } => {
                        if is_ip {
                            dot_sq8(
                                q_search,
                                code,
                                vmin,
                                vdiff,
                                if *by_residual { Some(centroid) } else { None },
                            )
                        } else {
                            l2_sq_sq8(
                                q_search,
                                code,
                                vmin,
                                vdiff,
                                if *by_residual { Some(centroid) } else { None },
                            )
                        }
                    }
                    IvfEncoding::RaBitQ { nb_bits, .. } => {
                        let qfac = rbq_qfac.as_ref().unwrap();
                        if *nb_bits <= 1 {
                            score_rabitq_1bit(qfac, code, self.dim, is_ip)
                        } else {
                            score_rabitq_multibit(qfac, code, self.dim, *nb_bits as usize, is_ip)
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
                if heap.len() < cand_k {
                    heap.push(HeapEntry {
                        sort_key: heap_key,
                        phys_id: pid,
                        row: logical_row,
                        score,
                    });
                } else if let Some(worst) = heap.peek()
                    && heap_key < worst.sort_key
                {
                    heap.pop();
                    heap.push(HeapEntry {
                        sort_key: heap_key,
                        phys_id: pid,
                        row: logical_row,
                        score,
                    });
                }
            }
        }

        // 4. Optional RTT 3: Coalesced parallel Range-GET of ONLY the `cand_k` winning vectors
        // from `refine_index` (`FLAT` / `SQ8` / `FP16` / `BF16` / `INT8`)!
        let mut results: Vec<(u64, f32)> = if let Some(ref rf) = self.refine {
            let mut cands: Vec<HeapEntry> = heap.into_iter().collect();
            if cands.is_empty() {
                Vec::new()
            } else {
                // Sort by physical ID so nearby rows coalesce into single Range GETs (<= 4 KiB gap)
                cands.sort_unstable_by_key(|c| c.phys_id);
                let stride = rf.row_stride as u64;
                const COALESCE_GAP_BYTES: u64 = 4096;

                struct CoalescedGroup {
                    start_offset: u64,
                    end_offset: u64,
                    items: Vec<(usize, u64, u64)>, // (phys_id, logical_row, offset_in_group)
                }
                let mut groups: Vec<CoalescedGroup> = Vec::new();
                for c in &cands {
                    if c.phys_id >= rf.ntotal {
                        continue;
                    }
                    let row_start = rf.data_offset + (c.phys_id as u64) * stride;
                    let row_end = row_start + stride;
                    if let Some(last) = groups.last_mut()
                        && row_start <= last.end_offset + COALESCE_GAP_BYTES
                    {
                        let rel = row_start - last.start_offset;
                        last.end_offset = last.end_offset.max(row_end);
                        last.items.push((c.phys_id, c.row, rel));
                    } else {
                        groups.push(CoalescedGroup {
                            start_offset: row_start,
                            end_offset: row_end,
                            items: vec![(c.phys_id, c.row, 0)],
                        });
                    }
                }

                // Default to `t4` RAM/NVMe cache for RTT 3 refine reads so hot/warm queries avoid
                // repeated small S3 HTTP round-trips (72 ms Hot P50 vs 313 ms uncached at 1M rows).
                // Set `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE=1` on strict low-RAM cold-only pods
                // to bypass `t4` 1 MiB block rounding for small (< 128 KiB) refine point reads.
                const DIRECT_REFINE_THRESHOLD_BYTES: u64 = 128 * 1024;
                let direct_refine = env_cold_ivf_direct_refine();
                let rf_futs = groups.iter().map(|g| async move {
                    let bytes = if direct_refine
                        && g.end_offset - g.start_offset < DIRECT_REFINE_THRESHOLD_BYTES
                    {
                        self.stream
                            .read_range_direct(client, g.start_offset, g.end_offset)
                            .await?
                    } else {
                        self.stream
                            .read_range(client, g.start_offset, g.end_offset)
                            .await?
                    };
                    Ok::<Vec<u8>, Error>(bytes)
                });
                let rf_bufs = try_join_all(rf_futs).await?;
                total_bytes_read += rf_bufs.iter().map(|b| b.len() as u64).sum::<u64>();

                let mut refined = Vec::with_capacity(cands.len());
                for (g, buf) in groups.iter().zip(rf_bufs.iter()) {
                    for &(_pid, logical_row, rel) in &g.items {
                        let start = rel as usize;
                        let end = start + rf.row_stride;
                        if end > buf.len() {
                            continue;
                        }
                        let row_bytes = &buf[start..end];
                        let score = score_refine_vector(q, row_bytes, &rf.encoding, is_ip);
                        refined.push((logical_row, score));
                    }
                }
                refined
            }
        } else {
            heap.into_iter().map(|e| (e.row, e.score)).collect()
        };

        COLD_IVF_SEARCHES.fetch_add(1, Ordering::Relaxed);
        COLD_IVF_LISTS_PROBED.fetch_add(centroid_scores.len() as u64, Ordering::Relaxed);
        COLD_IVF_BYTES_READ.fetch_add(total_bytes_read, Ordering::Relaxed);
        COLD_IVF_TOTAL_INDEX_BYTES.fetch_add(self.stream.total_len, Ordering::Relaxed);

        if is_ip {
            results.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else {
            results.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        }
        results.truncate(top_k);
        Ok(results)
    }
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    sort_key: f32,
    phys_id: usize,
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
            let path = by_name
                .get(&slice_name)
                .cloned()
                .ok_or_else(|| Error::Manifest(format!("missing IVF slice {slice_name:?}")))?;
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
// Faiss `IwFl` (`IVF_FLAT`), `IwSq` (`IVF_SQ8`), `IxPT`+`IwrQ`/`Iwrq`/`Iwrr`
// (`IVF_RABITQ`), and outer `IxRF` (`IndexRefine`) Binary Header Parser
// ---------------------------------------------------------------------------

struct ParsedIvfHeader {
    dim: usize,
    ntotal: usize,
    faiss_metric: i32,
    nlist: usize,
    default_nprobe: usize,
    code_size: usize,
    pre_transforms: Vec<LinearTransform>,
    centroids: Vec<f32>,
    encoding: IvfEncoding,
    lists: Vec<IvfListSpan>,
    with_norm: bool,
    has_outer_refine: bool,
    /// Exact byte offset in `stream` where the base IVF index ends (and `refine_index` begins if `has_outer_refine`).
    base_end: u64,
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

fn read_index_header(
    r: &mut CursorReader<'_>,
) -> std::result::Result<(usize, usize, i32), ParseErr> {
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
            "invalid Faiss IndexHeader dim={dim} ntotal={ntotal}"
        ))));
    }
    Ok((dim as usize, ntotal as usize, faiss_metric))
}

fn read_linear_transform(
    r: &mut CursorReader<'_>,
    buf_len: usize,
    total_stream_len: u64,
) -> std::result::Result<LinearTransform, ParseErr> {
    let vt_fourcc = r.read_bytes(4)?;
    if vt_fourcc != b"rrot" && vt_fourcc != b"LTra" {
        return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
            "unsupported VectorTransform fourcc {:?} for cold range-read",
            String::from_utf8_lossy(vt_fourcc)
        ))));
    }
    let have_bias = r.read_u8()? != 0;
    let a_len = r.read_u64()? as usize;
    let a_bytes = a_len.saturating_mul(4);
    if r.pos + a_bytes > buf_len {
        return Err(ParseErr::NeedMore(
            (r.pos as u64 + a_bytes as u64 + 65536).min(total_stream_len),
        ));
    }
    let a_raw = r.read_bytes(a_bytes)?;
    let mut a = Vec::with_capacity(a_len);
    for chunk in a_raw.chunks_exact(4) {
        a.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    let b_len = r.read_u64()? as usize;
    let b_bytes = b_len.saturating_mul(4);
    let b_raw = r.read_bytes(b_bytes)?;
    let mut b = Vec::with_capacity(b_len);
    for chunk in b_raw.chunks_exact(4) {
        b.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    let d_in = r.read_i32()? as usize;
    let d_out = r.read_i32()? as usize;
    let _is_trained = r.read_u8()?;
    if a.len() != d_out.saturating_mul(d_in) || (have_bias && b.len() != d_out) {
        return Err(ParseErr::Fatal(Error::Integrity(format!(
            "LinearTransform shape mismatch: d_in={d_in} d_out={d_out} a={} b={}",
            a.len(),
            b.len()
        ))));
    }
    Ok(LinearTransform {
        d_in,
        d_out,
        have_bias,
        a,
        b,
    })
}

fn parse_faiss_ivf_header_inner(
    buf: &[u8],
    total_stream_len: u64,
) -> std::result::Result<ParsedIvfHeader, ParseErr> {
    let mut r = CursorReader::new(buf);
    let mut fourcc = r.read_bytes(4)?;

    // Optional outer `IxRF` (IndexRefine wrapping base_index + refine_index)
    let mut has_outer_refine = false;
    if fourcc == b"IxRF" {
        has_outer_refine = true;
        let _ = read_index_header(&mut r)?;
        fourcc = r.read_bytes(4)?;
    }

    // Optional `IxPT` (IndexPreTransform wrapping RandomRotationMatrix + inner IVF)
    let mut pre_transforms = Vec::new();
    if fourcc == b"IxPT" {
        let _ = read_index_header(&mut r)?;
        let nt = r.read_i32()?;
        if !(0..=8).contains(&nt) {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "unexpected IndexPreTransform chain length {nt}"
            ))));
        }
        for _ in 0..nt {
            pre_transforms.push(read_linear_transform(&mut r, buf.len(), total_stream_len)?);
        }
        fourcc = r.read_bytes(4)?;
    }

    let is_flat = fourcc == b"IwFl";
    let is_sq = fourcc == b"IwSq";
    let is_rbq_legacy = fourcc == b"IwrQ";
    let is_rbq_1bit = fourcc == b"Iwrq";
    let is_rbq_multi = fourcc == b"Iwrr";
    let is_rbq = is_rbq_legacy || is_rbq_1bit || is_rbq_multi;
    if !is_flat && !is_sq && !is_rbq {
        return Err(ParseErr::Fatal(Error::UnsupportedLegacy(format!(
            "unsupported Faiss IVF fourcc {:?} for cold range-read",
            String::from_utf8_lossy(fourcc)
        ))));
    }

    let (dim, ntotal, faiss_metric) = read_index_header(&mut r)?;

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
    let (q_dim, q_ntotal, _q_metric) = read_index_header(&mut r)?;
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

    // Encoding-specific header: ScalarQuantizer (IwSq) or RaBitQuantizer (IwrQ/Iwrq/Iwrr)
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
    } else if is_rbq {
        let rbq_d = r.read_u64()? as usize;
        let _rbq_code_size = r.read_u64()? as usize;
        let _rbq_metric = r.read_i32()?;
        let nb_bits = if is_rbq_multi {
            let v = r.read_u64()?;
            if !(1..=9).contains(&v) {
                return Err(ParseErr::Fatal(Error::Integrity(format!(
                    "invalid RaBitQuantizer nb_bits={v}"
                ))));
            }
            v as u8
        } else {
            1u8
        };
        if rbq_d != dim || !(1..=9).contains(&nb_bits) {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "invalid RaBitQuantizer header: d={rbq_d} (expected {dim}), nb_bits={nb_bits}"
            ))));
        }
        let _ivf_rbq_code_size = r.read_u64()?;
        let by_residual = r.read_u8()? != 0;
        let _qb = r.read_u8()?;
        IvfEncoding::RaBitQ {
            nb_bits,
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
    // Validate minimum code_size for RaBitQ so scoring kernels never index out of bounds
    if let IvfEncoding::RaBitQ { nb_bits, .. } = &encoding {
        let sign_bytes = dim.div_ceil(8);
        let min_cs = if *nb_bits <= 1 {
            sign_bytes + 8
        } else {
            let ex_bits = (*nb_bits as usize) - 1;
            sign_bytes + 12 + (dim * ex_bits).div_ceil(8) + 8
        };
        if code_size < min_cs {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "RaBitQ code_size {code_size} < minimum {min_cs} for dim={dim} nb_bits={nb_bits}"
            ))));
        }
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
    let with_norm = if has_outer_refine {
        if plain_bytes > remaining {
            return Err(ParseErr::Fatal(Error::Integrity(format!(
                "IVF base_index payload {plain_bytes} exceeds remaining {remaining} bytes before refine_index"
            ))));
        }
        false
    } else if is_flat && total_items > 0 && remaining == norm_bytes {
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
        pre_transforms,
        centroids,
        encoding,
        lists,
        with_norm,
        has_outer_refine,
        base_end: cursor,
    })
}

/// Probe ONLY the header of `IndexRefine::refine_index` (`IxF2`/`IxFI`/`IxSQ`) at `refine_start`
/// plus the trailing 4-byte `k_factor` without reading any refine vector payloads!
async fn parse_refine_index_span(
    client: &StorageClient,
    stream: &LogicalIndexStream,
    refine_start: u64,
    expected_dim: usize,
) -> Result<RefineIndexSpan> {
    if refine_start + 4 > stream.total_len {
        return Err(Error::Integrity("truncated IxRF refine_index".into()));
    }
    let probe_end = (refine_start + INITIAL_HEADER_PROBE_BYTES).min(stream.total_len);
    let buf = stream.read_range(client, refine_start, probe_end).await?;
    let mut r = CursorReader::new(&buf);
    let fourcc = r
        .read_bytes(4)
        .map_err(|_| Error::Integrity("truncated refine_index fourcc".into()))?;
    let (rf_dim, rf_ntotal, _rf_metric) = read_index_header(&mut r).map_err(|e| match e {
        ParseErr::Fatal(err) => err,
        ParseErr::NeedMore(_) => Error::Integrity("truncated refine_index header".into()),
    })?;
    if rf_dim != expected_dim {
        return Err(Error::Integrity(format!(
            "refine_index dim {rf_dim} != base dim {expected_dim}"
        )));
    }

    let (encoding, row_stride, codes_bytes_len) = if fourcc == b"IxF2" || fourcc == b"IxFI" {
        let vec_len = r
            .read_u64()
            .map_err(|_| Error::Integrity("truncated IxF2/IxFI codes len".into()))?
            as usize;
        let expected_f32 = rf_ntotal.saturating_mul(rf_dim);
        let bytes_len = if vec_len == expected_f32 {
            (expected_f32 as u64) * 4
        } else if vec_len == expected_f32 * 4 {
            vec_len as u64
        } else {
            return Err(Error::Integrity(format!(
                "unexpected FLAT refine_index vec_len={vec_len} for ntotal={rf_ntotal} dim={rf_dim}"
            )));
        };
        (RefineEncoding::FlatFp32, rf_dim * 4, bytes_len)
    } else if fourcc == b"IxSQ" {
        let qtype = r
            .read_i32()
            .map_err(|_| Error::Integrity("truncated IxSQ qtype".into()))?;
        let _rangestat = r
            .read_i32()
            .map_err(|_| Error::Integrity("truncated IxSQ rangestat".into()))?;
        let _rangestat_arg = r
            .read_f32()
            .map_err(|_| Error::Integrity("truncated IxSQ rangestat_arg".into()))?;
        let sq_d = r
            .read_u64()
            .map_err(|_| Error::Integrity("truncated IxSQ d".into()))? as usize;
        let sq_code_size = r
            .read_u64()
            .map_err(|_| Error::Integrity("truncated IxSQ code_size".into()))?
            as usize;
        let trained_len = r
            .read_u64()
            .map_err(|_| Error::Integrity("truncated IxSQ trained_len".into()))?
            as usize;
        if sq_d != rf_dim {
            return Err(Error::Integrity(format!(
                "IxSQ refine dim mismatch: {sq_d} != {rf_dim}"
            )));
        }
        let trained_raw = r
            .read_bytes(trained_len.saturating_mul(4))
            .map_err(|_| Error::Integrity("truncated IxSQ trained table".into()))?;
        let mut trained = Vec::with_capacity(trained_len);
        for chunk in trained_raw.chunks_exact(4) {
            trained.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let enc = match qtype {
            // QT_8bit = 0, QT_8bit_uniform = 2
            0 | 2 => {
                if sq_code_size != rf_dim {
                    return Err(Error::Integrity(format!(
                        "IxSQ SQ8 code_size {sq_code_size} != dim {rf_dim}"
                    )));
                }
                let (vmin, vdiff) = if trained.len() == 2 * rf_dim {
                    (trained[..rf_dim].to_vec(), trained[rf_dim..].to_vec())
                } else if trained.len() == 2 {
                    (vec![trained[0]], vec![trained[1]])
                } else {
                    return Err(Error::Integrity(format!(
                        "unexpected IxSQ SQ8 trained len {} for dim={rf_dim}",
                        trained.len()
                    )));
                };
                RefineEncoding::Sq8 { vmin, vdiff }
            }
            // QT_fp16 = 4
            4 => {
                if sq_code_size != rf_dim * 2 {
                    return Err(Error::Integrity(format!(
                        "IxSQ FP16 code_size {sq_code_size} != 2*dim"
                    )));
                }
                RefineEncoding::Fp16
            }
            // QT_bf16 = 7
            7 => {
                if sq_code_size != rf_dim * 2 {
                    return Err(Error::Integrity(format!(
                        "IxSQ BF16 code_size {sq_code_size} != 2*dim"
                    )));
                }
                RefineEncoding::Bf16
            }
            // QT_8bit_direct_signed = 8
            8 => {
                if sq_code_size != rf_dim {
                    return Err(Error::Integrity(format!(
                        "IxSQ INT8 code_size {sq_code_size} != dim"
                    )));
                }
                RefineEncoding::Int8Signed
            }
            other => {
                return Err(Error::UnsupportedLegacy(format!(
                    "unsupported IxSQ refine qtype={other} (cold refine supports FLAT/SQ8/SQ8U/FP16/BF16/INT8)"
                )));
            }
        };
        let codes_len = r
            .read_u64()
            .map_err(|_| Error::Integrity("truncated IxSQ codes len".into()))?;
        let expected_bytes = (rf_ntotal as u64).saturating_mul(sq_code_size as u64);
        if codes_len != expected_bytes {
            return Err(Error::Integrity(format!(
                "IxSQ refine codes_len {codes_len} != expected {expected_bytes}"
            )));
        }
        (enc, sq_code_size, codes_len)
    } else {
        return Err(Error::UnsupportedLegacy(format!(
            "unsupported IxRF refine_index fourcc {:?}",
            String::from_utf8_lossy(fourcc)
        )));
    };

    let data_offset = refine_start + r.pos as u64;
    let refine_end = data_offset + codes_bytes_len;
    if refine_end + 4 != stream.total_len {
        return Err(Error::Integrity(format!(
            "IxRF refine_index end ({refine_end}) + 4 != stream total_len ({})",
            stream.total_len
        )));
    }

    // Read trailing 4-byte `k_factor: f32` (reusing `buf` if already in range!)
    let default_k_factor = if refine_end + 4 <= probe_end {
        let local = (refine_end - refine_start) as usize;
        f32::from_le_bytes(buf[local..local + 4].try_into().unwrap())
    } else {
        let tail = stream
            .read_range(client, refine_end, refine_end + 4)
            .await?;
        if tail.len() != 4 {
            return Err(Error::Integrity("truncated IxRF k_factor".into()));
        }
        f32::from_le_bytes(tail[0..4].try_into().unwrap())
    };

    Ok(RefineIndexSpan {
        data_offset,
        row_stride,
        ntotal: rf_ntotal,
        encoding,
        default_k_factor: if default_k_factor.is_finite() && default_k_factor >= 1.0 {
            default_k_factor
        } else {
            1.0
        },
    })
}

// ---------------------------------------------------------------------------
// Fast 4-way unrolled SIMD-friendly FP32, SQ8 & Branchless LUT RaBitQ kernels
// ---------------------------------------------------------------------------

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    while i < n {
        let d = a[i] - b[i];
        s0 += d * d;
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn dot_f32_le_bytes(q: &[f32], code: &[u8]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = q.len().min(code.len() / 4);
    let mut i = 0;
    while i + 4 <= n {
        let b = i * 4;
        let v0 = f32::from_le_bytes(code[b..b + 4].try_into().unwrap());
        let v1 = f32::from_le_bytes(code[b + 4..b + 8].try_into().unwrap());
        let v2 = f32::from_le_bytes(code[b + 8..b + 12].try_into().unwrap());
        let v3 = f32::from_le_bytes(code[b + 12..b + 16].try_into().unwrap());
        s0 += q[i] * v0;
        s1 += q[i + 1] * v1;
        s2 += q[i + 2] * v2;
        s3 += q[i + 3] * v3;
        i += 4;
    }
    while i < n {
        let b = i * 4;
        let v = f32::from_le_bytes(code[b..b + 4].try_into().unwrap());
        s0 += q[i] * v;
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn l2_sq_f32_le_bytes(q: &[f32], code: &[u8]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = q.len().min(code.len() / 4);
    let mut i = 0;
    while i + 4 <= n {
        let b = i * 4;
        let d0 = q[i] - f32::from_le_bytes(code[b..b + 4].try_into().unwrap());
        let d1 = q[i + 1] - f32::from_le_bytes(code[b + 4..b + 8].try_into().unwrap());
        let d2 = q[i + 2] - f32::from_le_bytes(code[b + 8..b + 12].try_into().unwrap());
        let d3 = q[i + 3] - f32::from_le_bytes(code[b + 12..b + 16].try_into().unwrap());
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    while i < n {
        let b = i * 4;
        let d = q[i] - f32::from_le_bytes(code[b..b + 4].try_into().unwrap());
        s0 += d * d;
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn dot_sq8(q: &[f32], code: &[u8], vmin: &[f32], vdiff: &[f32], centroid: Option<&[f32]>) -> f32 {
    const INV_255: f32 = 1.0 / 255.0;
    let uniform = vmin.len() == 1;
    let n = q.len().min(code.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    if !uniform {
        let mut j = 0;
        if let Some(cent) = centroid {
            while j + 4 <= n {
                let v0 = vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255 + cent[j];
                let v1 = vmin[j + 1]
                    + vdiff[j + 1] * ((code[j + 1] as f32) + 0.5) * INV_255
                    + cent[j + 1];
                let v2 = vmin[j + 2]
                    + vdiff[j + 2] * ((code[j + 2] as f32) + 0.5) * INV_255
                    + cent[j + 2];
                let v3 = vmin[j + 3]
                    + vdiff[j + 3] * ((code[j + 3] as f32) + 0.5) * INV_255
                    + cent[j + 3];
                s0 += q[j] * v0;
                s1 += q[j + 1] * v1;
                s2 += q[j + 2] * v2;
                s3 += q[j + 3] * v3;
                j += 4;
            }
            while j < n {
                let v = vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255 + cent[j];
                s0 += q[j] * v;
                j += 1;
            }
        } else {
            while j + 4 <= n {
                let v0 = vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255;
                let v1 = vmin[j + 1] + vdiff[j + 1] * ((code[j + 1] as f32) + 0.5) * INV_255;
                let v2 = vmin[j + 2] + vdiff[j + 2] * ((code[j + 2] as f32) + 0.5) * INV_255;
                let v3 = vmin[j + 3] + vdiff[j + 3] * ((code[j + 3] as f32) + 0.5) * INV_255;
                s0 += q[j] * v0;
                s1 += q[j + 1] * v1;
                s2 += q[j + 2] * v2;
                s3 += q[j + 3] * v3;
                j += 4;
            }
            while j < n {
                let v = vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255;
                s0 += q[j] * v;
                j += 1;
            }
        }
        return (s0 + s1) + (s2 + s3);
    }
    let mn = vmin[0];
    let step = vdiff[0] * INV_255;
    let base = mn + 0.5 * step;
    for j in 0..n {
        let mut vx = base + step * (code[j] as f32);
        if let Some(cent) = centroid {
            vx += cent[j];
        }
        s0 += q[j] * vx;
    }
    s0
}

#[inline]
fn l2_sq_sq8(q: &[f32], code: &[u8], vmin: &[f32], vdiff: &[f32], centroid: Option<&[f32]>) -> f32 {
    const INV_255: f32 = 1.0 / 255.0;
    let uniform = vmin.len() == 1;
    let n = q.len().min(code.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    if !uniform {
        let mut j = 0;
        if let Some(cent) = centroid {
            while j + 4 <= n {
                let d0 = q[j] - (vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255 + cent[j]);
                let d1 = q[j + 1]
                    - (vmin[j + 1]
                        + vdiff[j + 1] * ((code[j + 1] as f32) + 0.5) * INV_255
                        + cent[j + 1]);
                let d2 = q[j + 2]
                    - (vmin[j + 2]
                        + vdiff[j + 2] * ((code[j + 2] as f32) + 0.5) * INV_255
                        + cent[j + 2]);
                let d3 = q[j + 3]
                    - (vmin[j + 3]
                        + vdiff[j + 3] * ((code[j + 3] as f32) + 0.5) * INV_255
                        + cent[j + 3]);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                j += 4;
            }
            while j < n {
                let d = q[j] - (vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255 + cent[j]);
                s0 += d * d;
                j += 1;
            }
        } else {
            while j + 4 <= n {
                let d0 = q[j] - (vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255);
                let d1 = q[j + 1]
                    - (vmin[j + 1] + vdiff[j + 1] * ((code[j + 1] as f32) + 0.5) * INV_255);
                let d2 = q[j + 2]
                    - (vmin[j + 2] + vdiff[j + 2] * ((code[j + 2] as f32) + 0.5) * INV_255);
                let d3 = q[j + 3]
                    - (vmin[j + 3] + vdiff[j + 3] * ((code[j + 3] as f32) + 0.5) * INV_255);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                j += 4;
            }
            while j < n {
                let d = q[j] - (vmin[j] + vdiff[j] * ((code[j] as f32) + 0.5) * INV_255);
                s0 += d * d;
                j += 1;
            }
        }
        return (s0 + s1) + (s2 + s3);
    }
    let mn = vmin[0];
    let step = vdiff[0] * INV_255;
    let base = mn + 0.5 * step;
    for j in 0..n {
        let mut vx = base + step * (code[j] as f32);
        if let Some(cent) = centroid {
            vx += cent[j];
        }
        let d = q[j] - vx;
        s0 += d * d;
    }
    s0
}

/// Per-cluster query factors precomputed once per probed cluster for RaBitQ scoring
/// (exact mirror of `faiss::RaBitDistanceComputer::set_query` with `qb = 0` float queries),
/// plus an L1-resident 4-bit Nibble-LUT eliminating branch mispredictions on 1-bit RaBitQ.
struct RaBitQClusterQuery {
    rot_q: Vec<f32>,
    /// `[sign_bytes * 2][16]` lookup table for branchless 1-bit RaBitQ dot product (~10× faster).
    nibble_lut: Vec<[f32; 16]>,
    qr_to_c_l2sqr: f32,
    c1: f32,
    c34: f32,
    qr_norm_l2sqr: f32,
    q_dot_c: f32,
}

impl RaBitQClusterQuery {
    fn new(
        q_search: &[f32],
        centroid: Option<&[f32]>,
        qr_norm_l2sqr: f32,
        is_ip: bool,
        build_nibble_lut: bool,
    ) -> Self {
        let d = q_search.len();
        let mut rot_q = Vec::with_capacity(d);
        let mut qr_to_c_l2sqr = 0.0f32;
        let mut sum_q = 0.0f32;
        match centroid {
            Some(c) => {
                for (&qx, &cx) in q_search.iter().zip(c.iter()) {
                    let diff = qx - cx;
                    rot_q.push(diff);
                    qr_to_c_l2sqr += diff * diff;
                    sum_q += diff;
                }
            }
            None => {
                for &qx in q_search {
                    rot_q.push(qx);
                    qr_to_c_l2sqr += qx * qx;
                    sum_q += qx;
                }
            }
        }
        let inv_d = if d == 0 { 1.0 } else { 1.0 / (d as f32).sqrt() };
        let q_dot_c = if is_ip {
            centroid.map_or(0.0, |c| dot_f32(q_search, c))
        } else {
            0.0
        };
        let nibble_lut = if build_nibble_lut {
            let sign_bytes = d.div_ceil(8);
            let mut lut = vec![[0.0f32; 16]; sign_bytes * 2];
            for g in 0..(sign_bytes * 2) {
                let base = g * 4;
                let r0 = rot_q.get(base).copied().unwrap_or(0.0);
                let r1 = rot_q.get(base + 1).copied().unwrap_or(0.0);
                let r2 = rot_q.get(base + 2).copied().unwrap_or(0.0);
                let r3 = rot_q.get(base + 3).copied().unwrap_or(0.0);
                let entry = &mut lut[g];
                entry[0] = 0.0;
                entry[1] = r0;
                entry[2] = r1;
                entry[3] = r0 + r1;
                entry[4] = r2;
                entry[5] = r0 + r2;
                entry[6] = r1 + r2;
                entry[7] = r0 + r1 + r2;
                entry[8] = r3;
                entry[9] = r0 + r3;
                entry[10] = r1 + r3;
                entry[11] = r0 + r1 + r3;
                entry[12] = r2 + r3;
                entry[13] = r0 + r2 + r3;
                entry[14] = r1 + r2 + r3;
                entry[15] = r0 + r1 + r2 + r3;
            }
            lut
        } else {
            Vec::new()
        };
        Self {
            rot_q,
            nibble_lut,
            qr_to_c_l2sqr,
            c1: 2.0 * inv_d,
            c34: sum_q * inv_d,
            qr_norm_l2sqr,
            q_dot_c,
        }
    }
}

/// Exact 1-bit RaBitQ distance (`IwrQ` / `Iwrq`) via branchless 4-way unrolled 4-bit Nibble-LUT.
#[inline]
fn score_rabitq_1bit(qfac: &RaBitQClusterQuery, code: &[u8], dim: usize, is_ip: bool) -> f32 {
    let sign_bytes = dim.div_ceil(8);
    let or_minus_c_l2sqr = f32::from_le_bytes(code[sign_bytes..sign_bytes + 4].try_into().unwrap());
    let dp_multiplier =
        f32::from_le_bytes(code[sign_bytes + 4..sign_bytes + 8].try_into().unwrap());

    let lut = &qfac.nibble_lut;
    let sign_slice = &code[..sign_bytes];
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut b = 0usize;
    while b + 4 <= sign_bytes {
        let b0 = sign_slice[b];
        let b1 = sign_slice[b + 1];
        let b2 = sign_slice[b + 2];
        let b3 = sign_slice[b + 3];
        s0 += lut[b * 2][(b0 & 0x0F) as usize] + lut[b * 2 + 1][(b0 >> 4) as usize];
        s1 += lut[b * 2 + 2][(b1 & 0x0F) as usize] + lut[b * 2 + 3][(b1 >> 4) as usize];
        s2 += lut[b * 2 + 4][(b2 & 0x0F) as usize] + lut[b * 2 + 5][(b2 >> 4) as usize];
        s3 += lut[b * 2 + 6][(b3 & 0x0F) as usize] + lut[b * 2 + 7][(b3 >> 4) as usize];
        b += 4;
    }
    while b < sign_bytes {
        let bv = sign_slice[b];
        s0 += lut[b * 2][(bv & 0x0F) as usize] + lut[b * 2 + 1][(bv >> 4) as usize];
        b += 1;
    }
    let dot_qo = (s0 + s1) + (s2 + s3);
    let final_dot = qfac.c1 * dot_qo - qfac.c34;
    let pre_dist = or_minus_c_l2sqr + qfac.qr_to_c_l2sqr - 2.0 * dp_multiplier * final_dot;
    if is_ip {
        -0.5 * (pre_dist - qfac.qr_norm_l2sqr)
    } else {
        pre_dist.max(0.0)
    }
}

/// Exact multi-bit RaBitQ distance (`Iwrr`, `nb_bits in 2..=9`) mirroring
/// `faiss::rabitq_utils::compute_full_multibit_distance`.
#[inline]
fn score_rabitq_multibit(
    qfac: &RaBitQClusterQuery,
    code: &[u8],
    dim: usize,
    nb_bits: usize,
    is_ip: bool,
) -> f32 {
    let ex_bits = nb_bits - 1;
    let sign_bytes = dim.div_ceil(8);
    // SignBitFactorsWithError is 3 x f32 = 12 bytes
    let ex_offset = sign_bytes + 12;
    let ex_bytes = (dim * ex_bits).div_ceil(8);
    let ex_code = &code[ex_offset..ex_offset + ex_bytes];
    let ex_fac_off = ex_offset + ex_bytes;
    let f_add_ex = f32::from_le_bytes(code[ex_fac_off..ex_fac_off + 4].try_into().unwrap());
    let f_rescale_ex = f32::from_le_bytes(code[ex_fac_off + 4..ex_fac_off + 8].try_into().unwrap());

    let cb = -(((1usize << ex_bits) as f32) - 0.5);
    let mut ex_ip = 0.0f32;
    if ex_bits == 8 {
        for (i, &rq) in qfac.rot_q.iter().enumerate() {
            let sb = ((code[i / 8] >> (i % 8)) & 1) as usize;
            let ex_val = ex_code[i] as usize;
            ex_ip += rq * ((((sb << 8) + ex_val) as f32) + cb);
        }
    } else {
        let mask = (1u64 << ex_bits) - 1;
        for (i, &rq) in qfac.rot_q.iter().enumerate() {
            let sb = ((code[i / 8] >> (i % 8)) & 1) as usize;
            let bit_pos = i * ex_bits;
            let byte_idx = bit_pos / 8;
            let bit_off = bit_pos % 8;
            let mut win = [0u8; 8];
            let avail = ex_code.len().saturating_sub(byte_idx).min(8);
            win[..avail].copy_from_slice(&ex_code[byte_idx..byte_idx + avail]);
            let raw = u64::from_le_bytes(win);
            let ex_val = ((raw >> bit_off) & mask) as usize;
            ex_ip += rq * ((((sb << ex_bits) + ex_val) as f32) + cb);
        }
    }

    let qr_base = if is_ip {
        qfac.q_dot_c
    } else {
        qfac.qr_to_c_l2sqr
    };
    let dist = qr_base + f_add_ex + f_rescale_ex * ex_ip;
    if is_ip { dist } else { dist.max(0.0) }
}

/// Score a single candidate vector fetched from `IxRF::refine_index` (`FLAT`/`SQ8`/`FP16`/`BF16`/`INT8`).
#[inline]
fn score_refine_vector(q: &[f32], row: &[u8], encoding: &RefineEncoding, is_ip: bool) -> f32 {
    match encoding {
        RefineEncoding::FlatFp32 => {
            if is_ip {
                dot_f32_le_bytes(q, row)
            } else {
                l2_sq_f32_le_bytes(q, row)
            }
        }
        RefineEncoding::Sq8 { vmin, vdiff } => {
            if is_ip {
                dot_sq8(q, row, vmin, vdiff, None)
            } else {
                l2_sq_sq8(q, row, vmin, vdiff, None)
            }
        }
        RefineEncoding::Fp16 => {
            let mut sum = 0.0f32;
            for (&qx, chunk) in q.iter().zip(row.chunks_exact(2)) {
                let vx =
                    half::f16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32();
                if is_ip {
                    sum += qx * vx;
                } else {
                    let d = qx - vx;
                    sum += d * d;
                }
            }
            sum
        }
        RefineEncoding::Bf16 => {
            let mut sum = 0.0f32;
            for (&qx, chunk) in q.iter().zip(row.chunks_exact(2)) {
                let vx =
                    half::bf16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32();
                if is_ip {
                    sum += qx * vx;
                } else {
                    let d = qx - vx;
                    sum += d * d;
                }
            }
            sum
        }
        RefineEncoding::Int8Signed => {
            let mut sum = 0.0f32;
            for (&qx, &b) in q.iter().zip(row.iter()) {
                let vx = (b as i8) as f32;
                if is_ip {
                    sum += qx * vx;
                } else {
                    let d = qx - vx;
                    sum += d * d;
                }
            }
            sum
        }
    }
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

/// Extract optional `refine_k` float from a Knowhere JSON `search_params` string.
pub fn extract_refine_k_from_params(search_params_json: Option<&str>) -> Option<f32> {
    let raw = search_params_json?.trim();
    if raw.is_empty() {
        return None;
    }
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    val.get("refine_k")
        .and_then(|v| v.as_f64())
        .map(|k| k as f32)
        .filter(|&k| k.is_finite() && k >= 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index_artifact::{disassemble_entries, encode_milvus_index_binlog};
    use crate::io::StorageOptions;
    use milvus_knowhere::{KnowhereDType, KnowhereIndex, VectorBuffer};

    #[tokio::test]
    async fn cold_ivf_flat_and_sq8_match_knowhere_and_cut_io() {
        let _guard = crate::local_search::global_index_stats_test_lock()
            .lock()
            .await;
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
            let cold_hits = cold
                .search(&client, &query, 5, Some(4), None, None)
                .await
                .unwrap();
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
                .search(&client, &query, 5, Some(4), None, Some(&excl))
                .await
                .unwrap();
            assert!(
                !filtered.iter().any(|(r, _)| *r == top1 as u64),
                "excluded top-1 row {top1} must not appear"
            );
        }
    }

    #[tokio::test]
    async fn cold_ivf_rabitq_matches_knowhere_with_and_without_refine() {
        let _guard = crate::local_search::global_index_stats_test_lock()
            .lock()
            .await;
        let dim = 64usize;
        let nrows = 512usize;
        let mut flat_vecs = Vec::with_capacity(nrows * dim);
        for i in 0..nrows {
            let cluster = i % 16;
            for d in 0..dim {
                let base = if (d / 4) == cluster { 10.0 } else { 0.3 };
                let jitter = ((i * 11 + d * 17) % 89) as f32 * 0.015;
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

        // Cover 1-bit (`IwrQ`), multi-bit (`Iwrr` rbq_bits=4), and 3-RTT `IxRF` Refine (`FLAT`, `SQ8`, `FP16`),
        // across L2 & COSINE and single-file & multi-slice `SLICE_META`!
        let cases: &[(&str, u8, Option<&str>, bool)] = &[
            ("L2", 1, None, false),
            ("COSINE", 1, None, true),
            ("L2", 4, None, false),
            ("L2", 1, Some("FLAT"), false),
            ("COSINE", 1, Some("SQ8"), true),
            ("L2", 1, Some("FP16"), false),
        ];

        for &(metric, rbq_bits, refine_type, sliced) in cases {
            let kh = KnowhereIndex::create("IVF_RABITQ", KnowhereDType::Fp32, 0).unwrap();
            let build_params = match refine_type {
                Some(rt) => format!(
                    r#"{{"metric_type":"{metric}","nlist":16,"rbq_bits":{rbq_bits},"refine":true,"refine_type":"{rt}"}}"#
                ),
                None => format!(
                    r#"{{"metric_type":"{metric}","nlist":16,"rbq_bits":{rbq_bits},"refine":false}}"#
                ),
            };
            kh.build(&vbuf, &build_params).unwrap();

            let refine_k = refine_type.map(|_| 4.0f32);
            let search_params = match refine_k {
                Some(rk) => format!(
                    r#"{{"metric_type":"{metric}","nprobe":4,"rbq_bits_query":0,"refine_k":{rk}}}"#
                ),
                None => format!(r#"{{"metric_type":"{metric}","nprobe":4,"rbq_bits_query":0}}"#),
            };
            let kh_res = kh.search(&qbuf, None, 5, &search_params).unwrap();
            let kh_hits = kh_res.hits_for_query(0);
            assert_eq!(kh_hits.len(), 5);

            let binset = kh.serialize().unwrap();
            let entries = binset.to_entries().unwrap();
            let tmp = tempfile::tempdir().unwrap();
            let mut file_keys = Vec::new();
            let build_id = 300 + rbq_bits as i64;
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
                index_name: "idx_rbq".into(),
                index_type: "IVF_RABITQ".into(),
                path: String::new(),
                field_id: 100,
                index_id: 2,
                build_id,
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
            assert_eq!(cold.index_type_label(), "IVF_RABITQ");
            assert_eq!(cold.refine.is_some(), refine_type.is_some());

            let cold_hits = cold
                .search(&client, &query, 5, Some(4), refine_k, None)
                .await
                .unwrap();
            assert_eq!(cold_hits.len(), 5);

            let kh_ids: Vec<u64> = kh_hits.iter().map(|(id, _)| *id as u64).collect();
            let cold_ids: Vec<u64> = cold_hits.iter().map(|(id, _)| *id).collect();
            // When two 1-bit quantized vectors tie in distance (e.g. both clamp to 0.0 on L2),
            // Knowhere's max-heap and our ascending-ID sort may swap tied positions; check exact
            // top-1 whenever rank 0 is strictly separated from rank 1.
            if kh_hits.len() >= 2 && (kh_hits[0].1 - kh_hits[1].1).abs() > 1e-4 {
                assert_eq!(
                    cold_ids[0], kh_ids[0],
                    "IVF_RABITQ/{metric} rbq_bits={rbq_bits} refine={refine_type:?} sliced={sliced} top-1 mismatch (cold={cold_hits:?}, kh={kh_hits:?})"
                );
            }
            let mut kh_sorted = kh_ids.clone();
            let mut cold_sorted = cold_ids.clone();
            kh_sorted.sort_unstable();
            cold_sorted.sort_unstable();
            assert_eq!(
                cold_sorted, kh_sorted,
                "IVF_RABITQ/{metric} rbq_bits={rbq_bits} refine={refine_type:?} sliced={sliced} top-5 set must match Knowhere C++ (cold={cold_hits:?}, kh={kh_hits:?})!"
            );
            let kh_dist_map: HashMap<u64, f32> =
                kh_hits.iter().map(|(id, d)| (*id as u64, *d)).collect();
            for &(cid, cd) in &cold_hits {
                let kd = kh_dist_map[&cid];
                assert!(
                    (cd - kd).abs() < 1e-3,
                    "IVF_RABITQ/{metric} rbq_bits={rbq_bits} refine={refine_type:?} id={cid} distance mismatch: cold={cd} vs kh={kd}"
                );
            }
            if refine_type.is_some() {
                assert_eq!(cold_ids[0], 42, "refined IVF_RABITQ must hit exact row 42");
            }

            let st = cold_ivf_stats();
            assert_eq!(st.searches, 1);
            assert_eq!(st.lists_probed, 4);
            assert!(
                st.bytes_read < st.total_index_bytes / 2,
                "IVF_RABITQ/{metric} refine={refine_type:?} expected <50% bytes read, got {}/{}",
                st.bytes_read,
                st.total_index_bytes
            );

            // Verify tombstone exclusion on IVF_RABITQ (including 3-RTT refine!)
            let top1 = cold_ids[0] as usize;
            let mut excl = vec![0u8; nrows.div_ceil(8)];
            excl[top1 / 8] |= 1u8 << (top1 % 8);
            let filtered = cold
                .search(&client, &query, 5, Some(4), refine_k, Some(&excl))
                .await
                .unwrap();
            assert!(
                !filtered.iter().any(|(r, _)| *r == top1 as u64),
                "excluded top-1 row {top1} must not appear"
            );
        }
    }

    #[test]
    fn rabitq_1bit_nibble_lut_matches_scalar_reference() {
        for &dim in &[15usize, 32, 64, 768] {
            let q: Vec<f32> = (0..dim)
                .map(|i| ((i * 37 + 11) % 97) as f32 * 0.03 - 1.4)
                .collect();
            let c: Vec<f32> = (0..dim)
                .map(|i| ((i * 19 + 5) % 83) as f32 * 0.02 - 0.8)
                .collect();
            let q_norm: f32 = q.iter().map(|x| x * x).sum();
            let sign_bytes = dim.div_ceil(8);
            let mut code = vec![0u8; sign_bytes + 12];
            for (b, slot) in code[..sign_bytes].iter_mut().enumerate() {
                *slot = ((b * 73 + 29) & 0xFF) as u8;
            }
            // Zero any padding bits beyond `dim` (matches Faiss bit packing).
            if dim % 8 != 0 {
                let valid_mask = (1u8 << (dim % 8)) - 1;
                code[sign_bytes - 1] &= valid_mask;
            }
            code[sign_bytes..sign_bytes + 4].copy_from_slice(&12.5f32.to_le_bytes());
            code[sign_bytes + 4..sign_bytes + 8].copy_from_slice(&1.75f32.to_le_bytes());

            for &is_ip in &[false, true] {
                let qfac = RaBitQClusterQuery::new(&q, Some(&c), q_norm, is_ip, true);
                let lut_dist = score_rabitq_1bit(&qfac, &code, dim, is_ip);

                let mut ref_dot = 0.0f32;
                for (i, &rq) in qfac.rot_q.iter().enumerate() {
                    if ((code[i / 8] >> (i % 8)) & 1) != 0 {
                        ref_dot += rq;
                    }
                }
                let final_dot = qfac.c1 * ref_dot - qfac.c34;
                let pre_dist = 12.5f32 + qfac.qr_to_c_l2sqr - 2.0 * 1.75f32 * final_dot;
                let ref_dist = if is_ip {
                    -0.5 * (pre_dist - qfac.qr_norm_l2sqr)
                } else {
                    pre_dist.max(0.0)
                };
                assert!(
                    (lut_dist - ref_dist).abs() < 1e-4,
                    "dim={dim} is_ip={is_ip}: lut={lut_dist} vs ref={ref_dist}"
                );
            }
        }
    }
}
