//! Milvus 3.0 index artifact reader, `IndexFileEvent` binlog unwrapper,
//! `SLICE_META` reassembler, nullable `valid_data` mapper, and DiskANN staging cache.
//!
//! Matches Milvus C++:
//! - `internal/core/src/storage/LegacyIndexFileIO.cpp`
//! - `internal/core/src/common/Slice.cpp`
//! - `internal/core/src/index/vector/VectorIndexValidDataUtils.h`

use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::path::{Path, PathBuf};

use arrow_array::{Array, BinaryArray, Int8Array, LargeBinaryArray, StringArray};
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::io::StorageClient;
use crate::manifest::ManifestIndexInfo;

/// Milvus binlog magic header (`MAGIC_NUM` in `internal/core/src/storage/Types.h`).
pub const MILVUS_BINLOG_MAGIC: i32 = 0x00ff_fabc;

/// `EventType::DescriptorEvent` in `internal/core/src/storage/Event.h`.
const EVENT_TYPE_DESCRIPTOR: i8 = 0;
/// `EventType::DeleteEvent` in `internal/storage/event_writer.go`.
const EVENT_TYPE_DELETE: i8 = 2;
/// `EventType::IndexFileEvent` in `internal/core/src/storage/Event.h`.
const EVENT_TYPE_INDEX_FILE: i8 = 7;
/// `EventType::EventTypeEnd` (number of post-header-length entries in DescriptorEvent).
const EVENT_TYPE_END: usize = 8;

/// Milvus 3.0 packed V3 index archive magic (`MILVUS_V3_MAGIC` in `IndexEntryWriter.h`).
pub const MILVUS_V3_PACKED_MAGIC: &[u8; 8] = b"MVSIDXV3";
const MILVUS_V3_FOOTER_SIZE: usize = 32;
const MILVUS_V3_FORMAT_VERSION: u16 = 3;

/// `EventHeader`: timestamp(8) + event_type(1) + event_length(4) + next_position(4).
const EVENT_HEADER_BYTES: usize = 17;
/// `DescriptorEventDataFixPart`: 4*i64 + 2*u64 + i32 = 52 bytes.
const DESCRIPTOR_FIX_PART_BYTES: usize = 52;
/// `BaseEventData` fixed header: start_timestamp(8) + end_timestamp(8).
const BASE_EVENT_TS_BYTES: usize = 16;

pub const INDEX_FILE_SLICE_META: &str = "SLICE_META";
pub const VALID_DATA_KEY: &str = "valid_data";
pub const VALID_DATA_COUNT_KEY: &str = "valid_data_count";

/// Bidirectional mapping between Knowhere physical vector IDs and Milvus logical
/// segment row offsets when a vector column is nullable (`valid_data` sidecar present).
#[derive(Debug, Clone)]
pub struct NullableRowMap {
    /// Total logical rows in the segment (`valid_data_count`).
    pub logical_rows: usize,
    /// `phys_to_logical[phys_id] = logical_row`.
    pub phys_to_logical: Vec<usize>,
}

impl NullableRowMap {
    /// Decode from Milvus's `valid_data_count` (8-byte LE u64) and `valid_data` (LSB-first bitmap).
    pub fn decode(count_bytes: &[u8], bitmap_bytes: &[u8]) -> Result<Self> {
        if count_bytes.len() != 8 {
            return Err(Error::Integrity(format!(
                "invalid {VALID_DATA_COUNT_KEY} length: expected 8, got {}",
                count_bytes.len()
            )));
        }
        let logical_rows = u64::from_le_bytes(count_bytes.try_into().unwrap()) as usize;
        let required_bytes = logical_rows.div_ceil(8);
        if bitmap_bytes.len() < required_bytes {
            return Err(Error::Integrity(format!(
                "truncated {VALID_DATA_KEY} bitmap: need {required_bytes} bytes for {logical_rows} rows, got {}",
                bitmap_bytes.len()
            )));
        }
        let mut phys_to_logical = Vec::with_capacity(logical_rows);
        for row in 0..logical_rows {
            if (bitmap_bytes[row / 8] >> (row % 8)) & 1 == 1 {
                phys_to_logical.push(row);
            }
        }
        Ok(Self {
            logical_rows,
            phys_to_logical,
        })
    }

    pub fn physical_rows(&self) -> usize {
        self.phys_to_logical.len()
    }

    /// Translate a logical-domain exclusion bitset (1 = excluded) into Knowhere's
    /// physical-domain exclusion bitset (1 = excluded).
    pub fn project_excluded_bitset(&self, logical_excluded: &[u8]) -> Vec<u8> {
        let phys_n = self.phys_to_logical.len();
        let mut out = vec![0u8; phys_n.div_ceil(8)];
        for (phys_id, &logical_row) in self.phys_to_logical.iter().enumerate() {
            let excluded = logical_row / 8 < logical_excluded.len()
                && ((logical_excluded[logical_row / 8] >> (logical_row % 8)) & 1 == 1);
            if excluded {
                out[phys_id / 8] |= 1u8 << (phys_id % 8);
            }
        }
        out
    }

    /// Translate a Knowhere physical ID back to a logical segment row offset.
    pub fn to_logical(&self, phys_id: i64) -> Option<usize> {
        if phys_id < 0 {
            return None;
        }
        self.phys_to_logical.get(phys_id as usize).copied()
    }
}

/// Decoded Milvus in-memory vector index artifact ready to feed into Knowhere `BinarySet`.
#[derive(Debug, Clone)]
pub struct DecodedMemoryIndexArtifact {
    /// Logical Knowhere `BinarySet` entries (already unwrapped & slice-reassembled;
    /// `valid_data` / `valid_data_count` stripped out).
    pub entries: BTreeMap<String, Vec<u8>>,
    /// Present if the indexed vector field was nullable.
    pub nullable_map: Option<NullableRowMap>,
}

/// Staged Milvus DiskANN artifact on local filesystem ready for Knowhere `Deserialize`.
#[derive(Debug, Clone)]
pub struct StagedDiskIndexArtifact {
    pub stage_dir: PathBuf,
    /// Knowhere `index_prefix` parameter (e.g. `/tmp/.../disk_index`).
    pub index_prefix: String,
    pub nullable_map: Option<NullableRowMap>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SliceMetaDocument {
    meta: Vec<SliceMetaEntry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct SliceMetaEntry {
    name: String,
    slice_num: usize,
    total_len: usize,
}

/// Unwrap a Milvus `0x00fffabc` binlog event (`DeleteEventType` or `IndexFileEventType`)
/// returning its raw payload slice (which may itself be Parquet `PAR1` or raw binary).
/// Returns `raw` untouched if it does not begin with `MILVUS_BINLOG_MAGIC`.
pub fn unwrap_milvus_binlog_raw(raw: &[u8]) -> Result<&[u8]> {
    if raw.len() < 4 {
        return Ok(raw);
    }
    let magic = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    if magic != MILVUS_BINLOG_MAGIC {
        return Ok(raw);
    }

    if raw.len() < 4 + EVENT_HEADER_BYTES {
        return Err(Error::Integrity(
            "truncated Milvus binlog descriptor header".into(),
        ));
    }
    let desc_type = raw[4 + 8] as i8;
    let desc_len = i32::from_le_bytes(raw[4 + 9..4 + 13].try_into().unwrap());
    let desc_next = i32::from_le_bytes(raw[4 + 13..4 + 17].try_into().unwrap());
    if desc_type != EVENT_TYPE_DESCRIPTOR || desc_len < 0 {
        return Err(Error::Integrity(format!(
            "invalid Milvus binlog descriptor header: type={desc_type}, len={desc_len}"
        )));
    }
    let descriptor_bytes = 4usize
        .checked_add(desc_len as usize)
        .ok_or_else(|| Error::Integrity("descriptor_bytes overflow".into()))?;
    if descriptor_bytes > raw.len() || (desc_next != 0 && desc_next as usize != descriptor_bytes) {
        return Err(Error::Integrity(format!(
            "invalid Milvus binlog descriptor bounds: desc_bytes={descriptor_bytes}, next={desc_next}, file_len={}",
            raw.len()
        )));
    }

    // Check DescriptorEvent extras JSON for encryption (`edek`).
    let extra_len_offset = 4 + EVENT_HEADER_BYTES + DESCRIPTOR_FIX_PART_BYTES + EVENT_TYPE_END;
    if extra_len_offset + 4 <= descriptor_bytes {
        let extra_len = i32::from_le_bytes(
            raw[extra_len_offset..extra_len_offset + 4]
                .try_into()
                .unwrap(),
        );
        if extra_len > 0 && extra_len_offset + 4 + extra_len as usize <= descriptor_bytes {
            let extra_json_bytes =
                &raw[extra_len_offset + 4..extra_len_offset + 4 + extra_len as usize];
            if let Ok(extra_val) = serde_json::from_slice::<serde_json::Value>(extra_json_bytes)
                && let Some(edek) = extra_val.get("edek").and_then(|v| v.as_str())
                && !edek.is_empty()
            {
                return Err(Error::InvalidArgument(
                    "encrypted Milvus binlog files (edek present) are not supported without a cipher plugin".into(),
                ));
            }
        }
    }

    // Parse the payload event header following the descriptor.
    let ev_start = descriptor_bytes;
    if ev_start + EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES > raw.len() {
        return Err(Error::Integrity("truncated Milvus event header".into()));
    }
    let ev_type = raw[ev_start + 8] as i8;
    let ev_len = i32::from_le_bytes(raw[ev_start + 9..ev_start + 13].try_into().unwrap());
    if (ev_type != EVENT_TYPE_INDEX_FILE && ev_type != EVENT_TYPE_DELETE)
        || ev_len < (EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES) as i32
    {
        return Err(Error::Integrity(format!(
            "invalid Milvus binlog event: type={ev_type}, len={ev_len}"
        )));
    }
    let payload_start = ev_start + EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES;
    let payload_len = ev_len as usize - EVENT_HEADER_BYTES - BASE_EVENT_TS_BYTES;
    let payload_end = payload_start
        .checked_add(payload_len)
        .ok_or_else(|| Error::Integrity("Milvus event payload overflow".into()))?;
    if payload_end > raw.len() {
        return Err(Error::Integrity(format!(
            "truncated Milvus event payload: need {payload_end}, have {}",
            raw.len()
        )));
    }
    Ok(&raw[payload_start..payload_end])
}

/// Unwrap a single Milvus index file:
/// - If it begins with `MILVUS_BINLOG_MAGIC` (`0x00fffabc`), strips the `DescriptorEvent`
///   and `IndexFileEvent` headers (and decodes Parquet payload if present).
/// - Otherwise returns the raw bytes untouched.
pub fn unwrap_milvus_index_file(raw: &[u8]) -> Result<Vec<u8>> {
    if raw.len() < 4 || i32::from_le_bytes(raw[0..4].try_into().unwrap()) != MILVUS_BINLOG_MAGIC {
        return Ok(raw.to_vec());
    }
    let payload = unwrap_milvus_binlog_raw(raw)?;
    if payload.len() >= 8 && &payload[0..4] == b"PAR1" && &payload[payload.len() - 4..] == b"PAR1" {
        decode_parquet_index_payload(payload)
    } else {
        Ok(payload.to_vec())
    }
}

/// Unpack a Milvus 3.0 `MVSIDXV3` packed index archive (such as `milvus_packed_inverted_index.v3`),
/// matching `internal/core/src/storage/IndexEntryFormat.cpp`.
pub fn unpack_milvus_v3_packed_index(raw: &[u8]) -> Result<BTreeMap<String, Vec<u8>>> {
    let min_size = MILVUS_V3_PACKED_MAGIC.len() + MILVUS_V3_FOOTER_SIZE;
    if raw.len() < min_size || &raw[0..8] != MILVUS_V3_PACKED_MAGIC {
        return Err(Error::Integrity(
            "not a valid MVSIDXV3 packed index archive".into(),
        ));
    }
    let footer = &raw[raw.len() - MILVUS_V3_FOOTER_SIZE..];
    let version = u16::from_le_bytes(footer[0..2].try_into().unwrap());
    let dir_size = u32::from_le_bytes(footer[28..32].try_into().unwrap()) as usize;
    if version != MILVUS_V3_FORMAT_VERSION {
        return Err(Error::Integrity(format!(
            "unsupported MVSIDXV3 format version {version} (expected {MILVUS_V3_FORMAT_VERSION})"
        )));
    }
    if dir_size == 0 || dir_size + min_size > raw.len() {
        return Err(Error::Integrity(format!(
            "invalid MVSIDXV3 directory size {dir_size} for file of {} bytes",
            raw.len()
        )));
    }
    let dir_start = raw.len() - MILVUS_V3_FOOTER_SIZE - dir_size;
    let dir_json: serde_json::Value =
        serde_json::from_slice(&raw[dir_start..raw.len() - MILVUS_V3_FOOTER_SIZE]).map_err(|e| {
            Error::Integrity(format!("failed to parse MVSIDXV3 directory JSON: {e}"))
        })?;

    if dir_json.get("__edek__").is_some() {
        return Err(Error::InvalidArgument(
            "encrypted MVSIDXV3 packed index (__edek__ present) is not supported without a cipher plugin".into(),
        ));
    }

    let entries = dir_json
        .get("entries")
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error::Integrity("MVSIDXV3 directory missing entries array".into()))?;

    let mut out = BTreeMap::new();
    for entry in entries {
        let name = entry
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Integrity("MVSIDXV3 entry missing name".into()))?;
        let offset = entry
            .get("offset")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| Error::Integrity(format!("MVSIDXV3 entry {name:?} missing offset")))?
            as usize;
        let size = entry
            .get("size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| Error::Integrity(format!("MVSIDXV3 entry {name:?} missing size")))?
            as usize;
        let abs_start = MILVUS_V3_PACKED_MAGIC.len() + offset;
        let abs_end = abs_start
            .checked_add(size)
            .ok_or_else(|| Error::Integrity("MVSIDXV3 entry range overflow".into()))?;
        if abs_end > dir_start {
            return Err(Error::Integrity(format!(
                "MVSIDXV3 entry {name:?} range [{abs_start}..{abs_end}] exceeds data region {dir_start}"
            )));
        }
        out.insert(name.to_string(), raw[abs_start..abs_end].to_vec());
    }
    Ok(out)
}

/// Extract raw payload bytes from a Parquet-wrapped Milvus index binlog (INT8 or STRING/BINARY column).
fn decode_parquet_index_payload(parquet_bytes: &[u8]) -> Result<Vec<u8>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(Bytes::copy_from_slice(parquet_bytes))?
        .build()?;
    let mut out = Vec::new();
    for batch_res in reader {
        let batch = batch_res?;
        if batch.num_columns() == 0 {
            continue;
        }
        let col = batch.column(0);
        if let Some(arr) = col.as_any().downcast_ref::<Int8Array>() {
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(arr.values().as_ptr() as *const u8, arr.len()) };
            out.extend_from_slice(bytes);
        } else if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    out.extend_from_slice(arr.value(i).as_bytes());
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<BinaryArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    out.extend_from_slice(arr.value(i));
                }
            }
        } else if let Some(arr) = col.as_any().downcast_ref::<LargeBinaryArray>() {
            for i in 0..arr.len() {
                if !arr.is_null(i) {
                    out.extend_from_slice(arr.value(i));
                }
            }
        } else {
            return Err(Error::Integrity(format!(
                "unsupported Parquet index payload column type: {:?}",
                col.data_type()
            )));
        }
    }
    Ok(out)
}

/// Encode raw Knowhere entry bytes into a valid Milvus `IndexFileEvent` binlog
/// (exact wire format consumed by `LegacyIndexFileIO.cpp` and `unwrap_milvus_index_file`).
pub fn encode_milvus_index_binlog(payload: &[u8], build_id: i64) -> Vec<u8> {
    let extras_json = format!(
        r#"{{"original_size":"{}","index_build_id":"{}"}}"#,
        payload.len(),
        build_id
    );
    let extras = extras_json.as_bytes();
    let desc_data_len = DESCRIPTOR_FIX_PART_BYTES + EVENT_TYPE_END + 4 + extras.len();
    let desc_event_len = (EVENT_HEADER_BYTES + desc_data_len) as i32;
    let desc_next_pos = 4 + desc_event_len;

    let idx_event_len = (EVENT_HEADER_BYTES + BASE_EVENT_TS_BYTES + payload.len()) as i32;
    let idx_next_pos = desc_next_pos + idx_event_len;

    let mut buf = Vec::with_capacity(idx_next_pos as usize);
    // 1. Magic
    buf.extend_from_slice(&MILVUS_BINLOG_MAGIC.to_le_bytes());
    // 2. DescriptorEvent Header
    buf.extend_from_slice(&0u64.to_le_bytes()); // timestamp
    buf.push(EVENT_TYPE_DESCRIPTOR as u8);
    buf.extend_from_slice(&desc_event_len.to_le_bytes());
    buf.extend_from_slice(&desc_next_pos.to_le_bytes());
    // 3. DescriptorEventData fix_part (52 bytes) + post_header_lengths (8 bytes)
    buf.extend_from_slice(&[0u8; DESCRIPTOR_FIX_PART_BYTES]);
    buf.extend_from_slice(&[0u8; EVENT_TYPE_END]);
    // 4. DescriptorEventData extras
    buf.extend_from_slice(&(extras.len() as i32).to_le_bytes());
    buf.extend_from_slice(extras);
    // 5. IndexFileEvent Header
    buf.extend_from_slice(&0u64.to_le_bytes()); // timestamp
    buf.push(EVENT_TYPE_INDEX_FILE as u8);
    buf.extend_from_slice(&idx_event_len.to_le_bytes());
    buf.extend_from_slice(&idx_next_pos.to_le_bytes());
    // 6. BaseEventData timestamps + raw payload
    buf.extend_from_slice(&0u64.to_le_bytes()); // start_ts
    buf.extend_from_slice(&0u64.to_le_bytes()); // end_ts
    buf.extend_from_slice(payload);
    buf
}

/// Reassemble Milvus sliced index entries using `SLICE_META` (mirrors `milvus::Assemble`).
pub fn assemble_sliced_entries(mut entries: BTreeMap<String, Vec<u8>>) -> Result<BTreeMap<String, Vec<u8>>> {
    let Some(meta_bytes) = entries.remove(INDEX_FILE_SLICE_META) else {
        return Ok(entries);
    };
    // Milvus's AppendSliceMeta appends a trailing NUL byte.
    let trimmed = match meta_bytes.iter().position(|&b| b == 0) {
        Some(nul) => &meta_bytes[..nul],
        None => &meta_bytes[..],
    };
    let doc: SliceMetaDocument = serde_json::from_slice(trimmed)?;
    for item in doc.meta {
        let mut combined = Vec::with_capacity(item.total_len);
        for slice_idx in 0..item.slice_num {
            let slice_name = format!("{}_{slice_idx}", item.name);
            let slice = entries.remove(&slice_name).ok_or_else(|| {
                Error::Integrity(format!(
                    "missing index slice {slice_name:?} referenced by {INDEX_FILE_SLICE_META}"
                ))
            })?;
            combined.extend_from_slice(&slice);
        }
        if combined.len() != item.total_len {
            return Err(Error::Integrity(format!(
                "reassembled index entry {:?} length mismatch: expected {}, got {}",
                item.name,
                item.total_len,
                combined.len()
            )));
        }
        entries.insert(item.name, combined);
    }
    Ok(entries)
}

/// Disassemble any entry larger than `slice_size` into `{name}_0..N` + `SLICE_META`
/// (useful for generating authentic sliced Milvus index test fixtures).
pub fn disassemble_entries(
    entries: BTreeMap<String, Vec<u8>>,
    slice_size: usize,
) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut meta = Vec::new();
    for (name, data) in entries {
        if slice_size > 0 && data.len() > slice_size {
            let mut slice_num = 0usize;
            for chunk in data.chunks(slice_size) {
                out.insert(format!("{name}_{slice_num}"), chunk.to_vec());
                slice_num += 1;
            }
            meta.push(SliceMetaEntry {
                name,
                slice_num,
                total_len: data.len(),
            });
        } else {
            out.insert(name, data);
        }
    }
    if !meta.is_empty() {
        let mut json_bytes = serde_json::to_vec(&SliceMetaDocument { meta }).unwrap();
        json_bytes.push(0); // match Milvus trailing NUL convention
        out.insert(INDEX_FILE_SLICE_META.to_string(), json_bytes);
    }
    out
}

/// Download, unwrap, and reassemble a Milvus in-memory vector index artifact from `StorageClient`.
pub async fn load_memory_index_artifact(
    client: &StorageClient,
    info: &ManifestIndexInfo,
) -> Result<DecodedMemoryIndexArtifact> {
    let files = info.resolved_files();
    if files.is_empty() {
        return Err(Error::Manifest(format!(
            "manifest index {:?} (build_id={}) has no index_file_keys",
            info.index_name, info.build_id
        )));
    }

    let mut raw_entries = BTreeMap::new();
    for (key, full_path) in files {
        let bytes = client.get_bytes(&full_path).await?;
        let unwrapped = unwrap_milvus_index_file(&bytes)?;
        if unwrapped.starts_with(MILVUS_V3_PACKED_MAGIC) {
            for (inner_name, inner_bytes) in unpack_milvus_v3_packed_index(&unwrapped)? {
                if inner_name != "__meta__" {
                    raw_entries.insert(inner_name, inner_bytes);
                }
            }
        } else {
            raw_entries.insert(key, unwrapped);
        }
    }

    let mut entries = assemble_sliced_entries(raw_entries)?;

    let nullable_map = match (
        entries.remove(VALID_DATA_COUNT_KEY),
        entries.remove(VALID_DATA_KEY),
    ) {
        (Some(count), Some(bitmap)) => Some(NullableRowMap::decode(&count, &bitmap)?),
        (None, None) => None,
        _ => {
            return Err(Error::Integrity(format!(
                "incomplete nullable vector index validity sidecars for build_id={}",
                info.build_id
            )));
        }
    };

    Ok(DecodedMemoryIndexArtifact {
        entries,
        nullable_map,
    })
}

/// Stage a Milvus DiskANN index artifact into a local cache directory so Knowhere's
/// `LocalFileManager` can open it directly (`index_prefix`).
pub async fn stage_disk_index_artifact(
    client: &StorageClient,
    info: &ManifestIndexInfo,
    cache_root: &Path,
) -> Result<StagedDiskIndexArtifact> {
    let files = info.resolved_files();
    if files.is_empty() {
        return Err(Error::Manifest(format!(
            "disk index {:?} (build_id={}) has no index_file_keys",
            info.index_name, info.build_id
        )));
    }

    // Deterministic cache directory keyed by path + build_id + index_version.
    let cache_key = format!(
        "disk_{}_{}_{:016x}",
        info.build_id,
        info.index_version,
        fnv1a_64(info.path.as_bytes())
    );
    let stage_dir = cache_root.join(cache_key);
    let ready_marker = stage_dir.join(".milvus_duckdb_ready");

    let mut valid_count_bytes: Option<Vec<u8>> = None;
    let mut valid_data_bytes: Option<Vec<u8>> = None;
    let mut staged_names: Vec<String> = Vec::new();

    if !ready_marker.exists() {
        std::fs::create_dir_all(&stage_dir)?;
        let mut raw_entries = BTreeMap::new();
        for (key, full_path) in &files {
            let bytes = client.get_bytes(full_path).await?;
            let unwrapped = unwrap_milvus_index_file(&bytes)?;
            raw_entries.insert(key.clone(), unwrapped);
        }
        let mut entries = assemble_sliced_entries(raw_entries)?;
        valid_count_bytes = entries.remove(VALID_DATA_COUNT_KEY);
        valid_data_bytes = entries.remove(VALID_DATA_KEY);

        for (name, bytes) in &entries {
            let dst = stage_dir.join(name);
            std::fs::write(&dst, bytes)?;
            staged_names.push(name.clone());
        }
        if let (Some(cnt), Some(bits)) = (&valid_count_bytes, &valid_data_bytes) {
            std::fs::write(stage_dir.join(VALID_DATA_COUNT_KEY), cnt)?;
            std::fs::write(stage_dir.join(VALID_DATA_KEY), bits)?;
        }
        std::fs::write(&ready_marker, b"ok")?;
    } else {
        for entry in std::fs::read_dir(&stage_dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if name == ".milvus_duckdb_ready" {
                continue;
            }
            if name == VALID_DATA_COUNT_KEY {
                valid_count_bytes = Some(std::fs::read(entry.path())?);
            } else if name == VALID_DATA_KEY {
                valid_data_bytes = Some(std::fs::read(entry.path())?);
            } else {
                staged_names.push(name);
            }
        }
    }

    let nullable_map = match (valid_count_bytes, valid_data_bytes) {
        (Some(cnt), Some(bits)) => Some(NullableRowMap::decode(&cnt, &bits)?),
        (None, None) => None,
        _ => {
            return Err(Error::Integrity(
                "incomplete nullable DiskANN validity sidecars".into(),
            ));
        }
    };

    let prefix_stem = infer_diskann_prefix_stem(&staged_names, &info.properties);
    let index_prefix = stage_dir.join(prefix_stem).to_string_lossy().to_string();

    Ok(StagedDiskIndexArtifact {
        stage_dir,
        index_prefix,
        nullable_map,
    })
}

/// Stage a Milvus Tantivy index directory (`_index/` or `_stats/text_index.<fid>/`)
/// into a local cache directory, unwrapping any Milvus `IndexFileEvent` binlogs
/// and reassembling `SLICE_META` entries.
pub async fn stage_tantivy_directory(
    client: &StorageClient,
    cache_key: &str,
    files: &[(String, String)],
    cache_root: &Path,
) -> Result<PathBuf> {
    if files.is_empty() {
        return Err(Error::Manifest(format!(
            "tantivy index artifact {cache_key:?} has no files"
        )));
    }
    let dir_name = format!("tantivy_{:016x}", fnv1a_64(cache_key.as_bytes()));
    let stage_dir = cache_root.join(dir_name);
    let ready_marker = stage_dir.join(".milvus_duckdb_ready");
    if ready_marker.exists() {
        return Ok(stage_dir);
    }

    std::fs::create_dir_all(&stage_dir)?;
    let mut raw_entries = BTreeMap::new();
    for (name, full_path) in files {
        let bytes = client.get_bytes(full_path).await?;
        let unwrapped = unwrap_milvus_index_file(&bytes)?;
        if unwrapped.starts_with(MILVUS_V3_PACKED_MAGIC) {
            for (inner_name, inner_bytes) in unpack_milvus_v3_packed_index(&unwrapped)? {
                if inner_name != "__meta__" {
                    raw_entries.insert(inner_name, inner_bytes);
                }
            }
        } else {
            raw_entries.insert(name.clone(), unwrapped);
        }
    }
    let entries = assemble_sliced_entries(raw_entries)?;
    for (name, bytes) in entries {
        // Ignore Milvus metadata marker files that are not Tantivy files.
        if name == "index_type" || name == "index_non_exist_offset" || name == "__meta__" {
            continue;
        }
        let target = stage_dir.join(&name);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&target, bytes)?;
    }
    std::fs::write(&ready_marker, b"ok")?;
    Ok(stage_dir)
}

/// Infer Knowhere DiskANN `index_prefix` basename from staged filenames such as
/// `{stem}_disk.index`, `{stem}_pq_pivots.bin`, `{stem}_pq_compressed.bin`, etc.
fn infer_diskann_prefix_stem(names: &[String], properties: &HashMap<String, String>) -> String {
    if let Some(p) = properties.get("index_prefix_name")
        && !p.is_empty()
    {
        return p.clone();
    }
    const SUFFIXES: &[&str] = &[
        "_disk.index",
        "_pq_pivots.bin",
        "_pq_compressed.bin",
        "_mem.index",
        "_sample_data.bin",
    ];
    for name in names {
        for suffix in SUFFIXES {
            if let Some(stem) = name.strip_suffix(suffix) {
                return stem.to_string();
            }
        }
    }
    // Default stem used when files have bare `_disk.index` or standard names.
    String::new()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Keep `Cursor` imported only if needed in tests.
#[allow(dead_code)]
fn _cursor_anchor(_: Cursor<&[u8]>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binlog_roundtrip_and_slice_reassembly() {
        let big_blob: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let mut orig = BTreeMap::new();
        orig.insert("HNSW".to_string(), big_blob.clone());
        orig.insert("meta".to_string(), b"hello".to_vec());

        let sliced = disassemble_entries(orig, 1024);
        assert!(sliced.contains_key(INDEX_FILE_SLICE_META));
        assert!(sliced.contains_key("HNSW_0"));
        assert!(sliced.contains_key("HNSW_4"));

        // Wrap every file in Milvus IndexFileEvent binlog framing, then unwrap.
        let mut unwrapped = BTreeMap::new();
        for (k, v) in sliced {
            let binlog = encode_milvus_index_binlog(&v, 42);
            let decoded = unwrap_milvus_index_file(&binlog).unwrap();
            unwrapped.insert(k, decoded);
        }

        let assembled = assemble_sliced_entries(unwrapped).unwrap();
        assert_eq!(assembled.get("HNSW").unwrap(), &big_blob);
        assert_eq!(assembled.get("meta").unwrap(), b"hello");
    }

    #[test]
    fn nullable_row_map_projects_bitset_and_ids() {
        // 6 logical rows; rows 0, 2, 5 are valid (bits 0, 2, 5 -> 0b0010_0101 = 0x25)
        let count = 6u64.to_le_bytes();
        let bitmap = [0b0010_0101u8];
        let map = NullableRowMap::decode(&count, &bitmap).unwrap();
        assert_eq!(map.phys_to_logical, vec![0, 2, 5]);
        assert_eq!(map.to_logical(0), Some(0));
        assert_eq!(map.to_logical(1), Some(2));
        assert_eq!(map.to_logical(2), Some(5));

        // Exclude logical row 2 -> should exclude physical row 1 (bit 1 -> 0b010 = 0x02)
        let logical_excluded = [1u8 << 2];
        let phys_excluded = map.project_excluded_bitset(&logical_excluded);
        assert_eq!(phys_excluded, vec![1u8 << 1]);
    }

    #[test]
    fn unpacks_milvus_v3_packed_index_archive() {
        let mut buf = Vec::new();
        buf.extend_from_slice(MILVUS_V3_PACKED_MAGIC);
        let f1 = b"{\"segments\":[]}";
        let f2 = b"\x01\x02\x03\x04";
        buf.extend_from_slice(f1);
        buf.extend_from_slice(f2);
        let dir = serde_json::json!({
            "entries": [
                {"name": "meta.json", "offset": 0, "size": f1.len(), "crc32": "00000000"},
                {"name": "index_null_offset", "offset": f1.len(), "size": f2.len(), "crc32": "00000000"}
            ]
        });
        let dir_bytes = serde_json::to_vec(&dir).unwrap();
        buf.extend_from_slice(&dir_bytes);
        let mut footer = [0u8; MILVUS_V3_FOOTER_SIZE];
        footer[0..2].copy_from_slice(&MILVUS_V3_FORMAT_VERSION.to_le_bytes());
        footer[28..32].copy_from_slice(&(dir_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&footer);

        let unpacked = unpack_milvus_v3_packed_index(&buf).unwrap();
        assert_eq!(unpacked.get("meta.json").unwrap().as_slice(), f1);
        assert_eq!(unpacked.get("index_null_offset").unwrap().as_slice(), f2);
    }
}
