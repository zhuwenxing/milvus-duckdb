//! Safe Rust bindings to Milvus's native vector index engine (`zilliztech/knowhere` C ABI v1).
//!
//! Supports:
//! - In-memory ANN indexes (`HNSW`, `HNSW_SQ`, `HNSW_PQ`, `IVF_FLAT`, `IVF_SQ8`, `IVF_PQ`, `SCANN`, `FLAT`, `BIN_FLAT`, `BIN_IVF_FLAT`, ...)
//! - File-backed DiskANN (`DISKANN`) via local staging prefix
//! - SIMD / OpenBLAS exact search fallback (`bruteforce_search`)
//! - Native LSB-first exclusion `Bitset` for tombstone + scalar pre-filter pruning

pub mod ffi;

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_void};
use std::path::Path;

use thiserror::Error;

pub type Result<T> = std::result::Result<T, KnowhereError>;

#[derive(Debug, Error)]
pub enum KnowhereError {
    #[error("knowhere invalid argument: {0}")]
    InvalidArgument(String),
    #[error("knowhere handle closed: {0}")]
    Closed(String),
    #[error("knowhere unsupported: {0}")]
    Unsupported(String),
    #[error("knowhere out of memory: {0}")]
    OutOfMemory(String),
    #[error("knowhere error ({code}): {message}")]
    Internal { code: i32, message: String },
    #[error("nul byte in string argument")]
    InteriorNul(#[from] std::ffi::NulError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

fn check_status(code: i32) -> Result<()> {
    if code == ffi::KNOWHERE_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = ffi::knowhere_last_error();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    match code {
        ffi::KNOWHERE_INVALID_ARGUMENT => Err(KnowhereError::InvalidArgument(msg)),
        ffi::KNOWHERE_CLOSED => Err(KnowhereError::Closed(msg)),
        ffi::KNOWHERE_UNSUPPORTED => Err(KnowhereError::Unsupported(msg)),
        ffi::KNOWHERE_OUT_OF_MEMORY => Err(KnowhereError::OutOfMemory(msg)),
        other => Err(KnowhereError::Internal {
            code: other,
            message: msg,
        }),
    }
}

/// Vector element dtype supported by Knowhere C ABI v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnowhereDType {
    Fp32 = 1,
    Bin1 = 2,
    Fp16 = 3,
    Bf16 = 4,
    Int8 = 5,
}

impl KnowhereDType {
    pub fn as_raw(self) -> i32 {
        self as i32
    }

    /// Bytes per vector for `dim` (bits for `Bin1`, elements otherwise).
    pub fn row_bytes(self, dim: usize) -> usize {
        match self {
            Self::Fp32 => dim * 4,
            Self::Bin1 => dim / 8,
            Self::Fp16 | Self::Bf16 => dim * 2,
            Self::Int8 => dim,
        }
    }
}

/// Properly aligned contiguous row-major vector buffer for Knowhere C ABI calls.
#[derive(Debug, Clone)]
pub enum VectorBuffer {
    Fp32 { data: Vec<f32>, rows: usize, dim: usize },
    Bin1 { data: Vec<u8>, rows: usize, dim_bits: usize },
    Fp16 { data: Vec<u16>, rows: usize, dim: usize },
    Bf16 { data: Vec<u16>, rows: usize, dim: usize },
    Int8 { data: Vec<i8>, rows: usize, dim: usize },
}

impl VectorBuffer {
    pub fn dtype(&self) -> KnowhereDType {
        match self {
            Self::Fp32 { .. } => KnowhereDType::Fp32,
            Self::Bin1 { .. } => KnowhereDType::Bin1,
            Self::Fp16 { .. } => KnowhereDType::Fp16,
            Self::Bf16 { .. } => KnowhereDType::Bf16,
            Self::Int8 { .. } => KnowhereDType::Int8,
        }
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Fp32 { rows, .. }
            | Self::Bin1 { rows, .. }
            | Self::Fp16 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Int8 { rows, .. } => *rows,
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::Fp32 { dim, .. }
            | Self::Fp16 { dim, .. }
            | Self::Bf16 { dim, .. }
            | Self::Int8 { dim, .. } => *dim,
            Self::Bin1 { dim_bits, .. } => *dim_bits,
        }
    }

    /// Borrow the underlying FP32 row-major slice when this buffer holds `Fp32` vectors.
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Fp32 { data, .. } => Some(data.as_slice()),
            _ => None,
        }
    }

    pub fn as_ffi(&self) -> ffi::knowhere_vectors {
        match self {
            Self::Fp32 { data, rows, dim } => ffi::knowhere_vectors {
                data: if data.is_empty() {
                    std::ptr::null()
                } else {
                    data.as_ptr() as *const c_void
                },
                bytes: std::mem::size_of_val(data.as_slice()) as u64,
                rows: *rows as i64,
                dimensions: *dim as i64,
                dtype: ffi::KNOWHERE_FP32,
            },
            Self::Bin1 {
                data,
                rows,
                dim_bits,
            } => ffi::knowhere_vectors {
                data: if data.is_empty() {
                    std::ptr::null()
                } else {
                    data.as_ptr() as *const c_void
                },
                bytes: data.len() as u64,
                rows: *rows as i64,
                dimensions: *dim_bits as i64,
                dtype: ffi::KNOWHERE_BIN1,
            },
            Self::Fp16 { data, rows, dim } => ffi::knowhere_vectors {
                data: if data.is_empty() {
                    std::ptr::null()
                } else {
                    data.as_ptr() as *const c_void
                },
                bytes: std::mem::size_of_val(data.as_slice()) as u64,
                rows: *rows as i64,
                dimensions: *dim as i64,
                dtype: ffi::KNOWHERE_FP16,
            },
            Self::Bf16 { data, rows, dim } => ffi::knowhere_vectors {
                data: if data.is_empty() {
                    std::ptr::null()
                } else {
                    data.as_ptr() as *const c_void
                },
                bytes: std::mem::size_of_val(data.as_slice()) as u64,
                rows: *rows as i64,
                dimensions: *dim as i64,
                dtype: ffi::KNOWHERE_BF16,
            },
            Self::Int8 { data, rows, dim } => ffi::knowhere_vectors {
                data: if data.is_empty() {
                    std::ptr::null()
                } else {
                    data.as_ptr() as *const c_void
                },
                bytes: data.len() as u64,
                rows: *rows as i64,
                dimensions: *dim as i64,
                dtype: ffi::KNOWHERE_INT8,
            },
        }
    }

    /// Write vectors in Knowhere's DiskANN file format:
    /// `[u32 LE rows][u32 LE dim][contiguous vector bytes]`.
    pub fn write_diskann_data_file(&self, path: &Path) -> Result<()> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.rows() as u32).to_le_bytes());
        out.extend_from_slice(&(self.dim() as u32).to_le_bytes());
        match self {
            Self::Fp32 { data, .. } => {
                for &v in data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Bin1 { data, .. } => out.extend_from_slice(data),
            Self::Fp16 { data, .. } | Self::Bf16 { data, .. } => {
                for &v in data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            Self::Int8 { data, .. } => {
                let bytes: &[u8] =
                    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
                out.extend_from_slice(bytes);
            }
        }
        std::fs::write(path, out)?;
        Ok(())
    }
}

/// Search results for `nq` queries × `top_k` slots in row-major order.
#[derive(Debug, Clone)]
pub struct KnowhereSearchResult {
    pub ids: Vec<i64>,
    pub distances: Vec<f32>,
    pub nq: usize,
    pub top_k: usize,
}

impl KnowhereSearchResult {
    /// Return valid `(id, distance)` pairs (`id >= 0`) for query `q`.
    pub fn hits_for_query(&self, q: usize) -> Vec<(i64, f32)> {
        let start = q * self.top_k;
        let end = start + self.top_k;
        self.ids[start..end]
            .iter()
            .zip(&self.distances[start..end])
            .filter_map(|(&id, &dist)| (id >= 0).then_some((id, dist)))
            .collect()
    }
}

/// Process-wide Knowhere version info.
pub fn c_abi_version() -> i32 {
    unsafe { ffi::knowhere_c_abi_version() }
}

pub fn index_version_current() -> i32 {
    unsafe { ffi::knowhere_index_version_current() }
}

pub fn index_version_range() -> (i32, i32) {
    unsafe {
        (
            ffi::knowhere_index_version_minimum(),
            ffi::knowhere_index_version_maximum(),
        )
    }
}

pub fn resize_search_thread_pool(threads: i64) -> Result<()> {
    check_status(unsafe { ffi::knowhere_search_thread_pool_resize(threads) })
}

pub fn resize_build_thread_pool(threads: i64) -> Result<()> {
    check_status(unsafe { ffi::knowhere_build_thread_pool_resize(threads) })
}

/// RAII wrapper around `knowhere_binary_set_handle`.
pub struct KnowhereBinarySet {
    handle: ffi::knowhere_binary_set_handle,
}

unsafe impl Send for KnowhereBinarySet {}
unsafe impl Sync for KnowhereBinarySet {}

impl KnowhereBinarySet {
    pub fn new() -> Result<Self> {
        let mut handle = 0;
        check_status(unsafe { ffi::knowhere_binary_set_create(&mut handle) })?;
        Ok(Self { handle })
    }

    pub fn from_entries(entries: &BTreeMap<String, Vec<u8>>) -> Result<Self> {
        let bs = Self::new()?;
        for (name, bytes) in entries {
            bs.insert(name, bytes)?;
        }
        Ok(bs)
    }

    pub fn insert(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let c_name = CString::new(name)?;
        let len = bytes.len() as u64;
        check_status(unsafe { ffi::knowhere_binary_set_allocate(self.handle, c_name.as_ptr(), len) })?;
        if len > 0 {
            check_status(unsafe {
                ffi::knowhere_binary_set_write(
                    self.handle,
                    c_name.as_ptr(),
                    0,
                    bytes.as_ptr() as *const c_void,
                    len,
                )
            })?;
        }
        Ok(())
    }

    pub fn to_entries(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut count = 0u64;
        check_status(unsafe { ffi::knowhere_binary_set_count(self.handle, &mut count) })?;
        let mut out = BTreeMap::new();
        for idx in 0..count {
            let mut required = 0u64;
            check_status(unsafe {
                ffi::knowhere_binary_set_name(
                    self.handle,
                    idx,
                    std::ptr::null_mut(),
                    0,
                    &mut required,
                )
            })?;
            let mut name_buf = vec![0u8; required as usize];
            check_status(unsafe {
                ffi::knowhere_binary_set_name(
                    self.handle,
                    idx,
                    name_buf.as_mut_ptr() as *mut std::ffi::c_char,
                    required,
                    &mut required,
                )
            })?;
            let c_name = CStr::from_bytes_with_nul(&name_buf)
                .map_err(|e| KnowhereError::InvalidArgument(e.to_string()))?;
            let name = c_name.to_string_lossy().into_owned();

            let mut length = 0u64;
            check_status(unsafe {
                ffi::knowhere_binary_set_length(self.handle, c_name.as_ptr(), &mut length)
            })?;
            let mut data = vec![0u8; length as usize];
            if length > 0 {
                check_status(unsafe {
                    ffi::knowhere_binary_set_read(
                        self.handle,
                        c_name.as_ptr(),
                        0,
                        data.as_mut_ptr() as *mut c_void,
                        length,
                    )
                })?;
            }
            out.insert(name, data);
        }
        Ok(out)
    }
}

impl Drop for KnowhereBinarySet {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = unsafe { ffi::knowhere_binary_set_destroy(self.handle) };
            self.handle = 0;
        }
    }
}

/// RAII wrapper around `knowhere_index_handle`.
///
/// Knowhere C ABI v1 guarantees per-handle serialization and safe concurrent drop.
pub struct KnowhereIndex {
    handle: ffi::knowhere_index_handle,
    index_type: String,
    dtype: KnowhereDType,
}

unsafe impl Send for KnowhereIndex {}
unsafe impl Sync for KnowhereIndex {}

impl KnowhereIndex {
    /// Create an uninitialized Knowhere index handle.
    /// When `version <= 0`, uses `knowhere_index_version_current()`.
    pub fn create(index_type: &str, dtype: KnowhereDType, version: i32) -> Result<Self> {
        let c_type = CString::new(index_type)?;
        let ver = if version > 0 {
            version
        } else {
            index_version_current()
        };
        let mut handle = 0;
        check_status(unsafe {
            ffi::knowhere_index_create(c_type.as_ptr(), dtype.as_raw(), ver, &mut handle)
        })?;
        Ok(Self {
            handle,
            index_type: index_type.to_string(),
            dtype,
        })
    }

    pub fn index_type(&self) -> &str {
        &self.index_type
    }

    pub fn dtype(&self) -> KnowhereDType {
        self.dtype
    }

    /// Build an in-memory index from `vectors` with JSON build parameters.
    pub fn build(&self, vectors: &VectorBuffer, params_json: &str) -> Result<()> {
        let ffi_vecs = vectors.as_ffi();
        let c_params = CString::new(params_json)?;
        check_status(unsafe {
            ffi::knowhere_index_build(self.handle, &ffi_vecs, c_params.as_ptr())
        })
    }

    /// Build a file-backed DiskANN index (`vectors == NULL`, JSON contains `data_path` and `index_prefix`).
    pub fn build_diskann(&self, params_json: &str) -> Result<()> {
        let c_params = CString::new(params_json)?;
        check_status(unsafe {
            ffi::knowhere_index_build(self.handle, std::ptr::null(), c_params.as_ptr())
        })
    }

    /// Serialize an initialized index into a `KnowhereBinarySet`.
    pub fn serialize(&self) -> Result<KnowhereBinarySet> {
        let mut bs_handle = 0;
        check_status(unsafe { ffi::knowhere_index_serialize(self.handle, &mut bs_handle) })?;
        Ok(KnowhereBinarySet { handle: bs_handle })
    }

    /// Deserialize an index from a `KnowhereBinarySet` and JSON load parameters.
    pub fn deserialize(&self, data: &KnowhereBinarySet, params_json: &str) -> Result<()> {
        let c_params = CString::new(params_json)?;
        check_status(unsafe {
            ffi::knowhere_index_deserialize(self.handle, data.handle, c_params.as_ptr())
        })
    }

    /// Query `(rows, dimensions)` of an initialized index.
    pub fn info(&self) -> Result<(i64, i64)> {
        let mut rows = 0;
        let mut dim = 0;
        check_status(unsafe { ffi::knowhere_index_info(self.handle, &mut rows, &mut dim) })?;
        Ok((rows, dim))
    }

    /// Execute ANN search with an optional LSB-first exclusion bitset (`bit i == 1` excludes row `i`).
    pub fn search(
        &self,
        queries: &VectorBuffer,
        excluded_bitset: Option<(&[u8], i64)>,
        top_k: usize,
        params_json: &str,
    ) -> Result<KnowhereSearchResult> {
        if top_k == 0 {
            return Err(KnowhereError::InvalidArgument("top_k must be > 0".into()));
        }
        let cleaned_params = strip_conflicting_k(params_json)?;
        let c_params = CString::new(cleaned_params)?;
        let ffi_q = queries.as_ffi();
        let nq = queries.rows();
        let total = nq * top_k;
        let mut ids = vec![-1i64; total];
        let mut distances = vec![0.0f32; total];
        let mut res = ffi::knowhere_search_result {
            ids: ids.as_mut_ptr(),
            ids_bytes: std::mem::size_of_val(ids.as_slice()) as u64,
            distances: distances.as_mut_ptr(),
            distances_bytes: std::mem::size_of_val(distances.as_slice()) as u64,
            top_k: top_k as i64,
        };
        let bs_struct = excluded_bitset.map(|(bytes, bits)| ffi::knowhere_bitset {
            data: if bytes.is_empty() || bits == 0 {
                std::ptr::null()
            } else {
                bytes.as_ptr()
            },
            bytes: bytes.len() as u64,
            bits,
        });
        let bs_ptr = bs_struct
            .as_ref()
            .map_or(std::ptr::null(), |b| b as *const ffi::knowhere_bitset);

        check_status(unsafe {
            ffi::knowhere_index_search(self.handle, &ffi_q, bs_ptr, &mut res, c_params.as_ptr())
        })?;
        Ok(KnowhereSearchResult {
            ids,
            distances,
            nq,
            top_k,
        })
    }
}

impl Drop for KnowhereIndex {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = unsafe { ffi::knowhere_index_destroy(self.handle) };
            self.handle = 0;
        }
    }
}

/// Exact SIMD/BLAS search via Knowhere's `knowhere_bruteforce` (used for unindexed segments).
pub fn bruteforce_search(
    base: &VectorBuffer,
    queries: &VectorBuffer,
    excluded_bitset: Option<(&[u8], i64)>,
    top_k: usize,
    params_json: &str,
) -> Result<KnowhereSearchResult> {
    if top_k == 0 {
        return Err(KnowhereError::InvalidArgument("top_k must be > 0".into()));
    }
    let cleaned_params = strip_conflicting_k(params_json)?;
    let c_params = CString::new(cleaned_params)?;
    let ffi_base = base.as_ffi();
    let ffi_q = queries.as_ffi();
    let nq = queries.rows();
    let total = nq * top_k;
    let mut ids = vec![-1i64; total];
    let mut distances = vec![0.0f32; total];
    let mut res = ffi::knowhere_search_result {
        ids: ids.as_mut_ptr(),
        ids_bytes: std::mem::size_of_val(ids.as_slice()) as u64,
        distances: distances.as_mut_ptr(),
        distances_bytes: std::mem::size_of_val(distances.as_slice()) as u64,
        top_k: top_k as i64,
    };
    let bs_struct = excluded_bitset.map(|(bytes, bits)| ffi::knowhere_bitset {
        data: if bytes.is_empty() || bits == 0 {
            std::ptr::null()
        } else {
            bytes.as_ptr()
        },
        bytes: bytes.len() as u64,
        bits,
    });
    let bs_ptr = bs_struct
        .as_ref()
        .map_or(std::ptr::null(), |b| b as *const ffi::knowhere_bitset);

    check_status(unsafe {
        ffi::knowhere_bruteforce(&ffi_base, &ffi_q, bs_ptr, &mut res, c_params.as_ptr())
    })?;
    Ok(KnowhereSearchResult {
        ids,
        distances,
        nq,
        top_k,
    })
}

/// Knowhere C ABI v1 declares `result.top_k` authoritative and rejects a conflicting JSON `"k"`.
fn strip_conflicting_k(params_json: &str) -> Result<String> {
    let trimmed = params_json.trim();
    if trimmed.is_empty() {
        return Ok("{}".to_string());
    }
    let mut val: serde_json::Value = serde_json::from_str(trimmed)?;
    if let Some(obj) = val.as_object_mut() {
        obj.remove("k");
    }
    Ok(serde_json::to_string(&val)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_fp32_vectors(rows: usize, dim: usize) -> VectorBuffer {
        let mut data = Vec::with_capacity(rows * dim);
        for r in 0..rows {
            for d in 0..dim {
                data.push((r as f32) * 0.5 + (d as f32) * 0.1);
            }
        }
        VectorBuffer::Fp32 { data, rows, dim }
    }

    #[test]
    fn hnsw_build_serialize_deserialize_and_bitset_search() {
        assert_eq!(c_abi_version(), 1);
        let base = sample_fp32_vectors(64, 8);
        let builder = KnowhereIndex::create("HNSW", KnowhereDType::Fp32, 0).unwrap();
        builder
            .build(
                &base,
                r#"{"metric_type":"L2","M":16,"efConstruction":64}"#,
            )
            .unwrap();
        let binset = builder.serialize().unwrap();
        let entries = binset.to_entries().unwrap();
        assert!(!entries.is_empty());

        let reloaded_bs = KnowhereBinarySet::from_entries(&entries).unwrap();
        let reader = KnowhereIndex::create("HNSW", KnowhereDType::Fp32, 0).unwrap();
        reader.deserialize(&reloaded_bs, "{}").unwrap();
        assert_eq!(reader.info().unwrap(), (64, 8));

        // Query exact vector for row 10
        let q = VectorBuffer::Fp32 {
            data: (0..8).map(|d| 10.0 * 0.5 + (d as f32) * 0.1).collect(),
            rows: 1,
            dim: 8,
        };
        let res = reader
            .search(&q, None, 3, r#"{"metric_type":"L2","ef":32}"#)
            .unwrap();
        let hits = res.hits_for_query(0);
        assert_eq!(hits[0].0, 10);
        assert!(hits[0].1 < 1e-4);

        // Exclude row 10 via bitset (bit 10 set -> excluded!)
        let mut bitset = vec![0u8; 64usize.div_ceil(8)];
        bitset[10 / 8] |= 1 << (10 % 8);
        let filtered = reader
            .search(&q, Some((&bitset, 64)), 3, r#"{"metric_type":"L2","ef":32}"#)
            .unwrap();
        let fhits = filtered.hits_for_query(0);
        assert!(fhits.iter().all(|(id, _)| *id != 10));
        assert!(fhits[0].0 == 9 || fhits[0].0 == 11);
    }

    #[test]
    fn ivf_flat_roundtrip_and_bruteforce_agreement() {
        let base = sample_fp32_vectors(128, 8);
        let builder = KnowhereIndex::create("IVF_FLAT", KnowhereDType::Fp32, 0).unwrap();
        builder
            .build(&base, r#"{"metric_type":"L2","nlist":4}"#)
            .unwrap();
        let entries = builder.serialize().unwrap().to_entries().unwrap();
        let reader = KnowhereIndex::create("IVF_FLAT", KnowhereDType::Fp32, 0).unwrap();
        reader
            .deserialize(&KnowhereBinarySet::from_entries(&entries).unwrap(), "{}")
            .unwrap();

        let q = VectorBuffer::Fp32 {
            data: (0..8).map(|d| 42.0 * 0.5 + (d as f32) * 0.1).collect(),
            rows: 1,
            dim: 8,
        };
        let ivf_hits = reader
            .search(&q, None, 5, r#"{"metric_type":"L2","nprobe":4}"#)
            .unwrap()
            .hits_for_query(0);
        let bf_hits = bruteforce_search(&base, &q, None, 5, r#"{"metric_type":"L2"}"#)
            .unwrap()
            .hits_for_query(0);
        assert_eq!(ivf_hits[0].0, 42);
        assert_eq!(bf_hits[0].0, 42);
    }

    #[test]
    fn diskann_build_and_search() {
        let tmp = std::env::temp_dir().join(format!(
            "milvus_knowhere_diskann_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let data_path = tmp.join("vectors.bin");
        let index_prefix = tmp.join("disk_idx");
        let base = sample_fp32_vectors(128, 16);
        base.write_diskann_data_file(&data_path).unwrap();

        let build_params = serde_json::json!({
            "metric_type": "L2",
            "data_path": data_path.to_string_lossy(),
            "index_prefix": index_prefix.to_string_lossy(),
            "max_degree": 16,
            "search_list_size": 32,
            "pq_code_budget_gb": 0.001,
            "build_dram_budget_gb": 0.5
        })
        .to_string();

        let builder = KnowhereIndex::create("DISKANN", KnowhereDType::Fp32, 0).unwrap();
        builder.build_diskann(&build_params).unwrap();
        let bs = builder.serialize().unwrap();
        let entries = bs.to_entries().unwrap();
        drop(builder);

        let load_params = serde_json::json!({
            "metric_type": "L2",
            "index_prefix": index_prefix.to_string_lossy(),
            "search_cache_budget_gb": 0.0,
            "beamwidth": 4
        })
        .to_string();
        let reader = KnowhereIndex::create("DISKANN", KnowhereDType::Fp32, 0).unwrap();
        reader
            .deserialize(
                &KnowhereBinarySet::from_entries(&entries).unwrap(),
                &load_params,
            )
            .unwrap();

        let q = VectorBuffer::Fp32 {
            data: (0..16).map(|d| 25.0 * 0.5 + (d as f32) * 0.1).collect(),
            rows: 1,
            dim: 16,
        };
        let hits = reader
            .search(
                &q,
                None,
                3,
                r#"{"metric_type":"L2","search_list":32,"beamwidth":4}"#,
            )
            .unwrap()
            .hits_for_query(0);
        assert_eq!(hits[0].0, 25);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
