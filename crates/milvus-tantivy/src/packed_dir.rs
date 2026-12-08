//! Zero-unpack Tantivy `Directory` over Milvus 3.0 `MVSIDXV3` packed index archives
//! (`milvus_packed_inverted_index.v3`).
//!
//! Instead of downloading and unpacking the entire archive to `/tmp`, this directory
//! reads only the 32-byte footer + JSON entry table on open (matching Milvus C++
//! `IndexEntryFormat.cpp`) and serves every Tantivy `FileHandle::read_bytes(range)`
//! call via on-demand byte-range reads through the underlying `ObjectStore` / `t4` cache.

use std::collections::HashMap;
use std::fmt;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, OwnedBytes, WatchCallback, WatchHandle, WritePtr,
};
use tantivy::HasLen;

use crate::{Result, TantivyIndexError, INDEX_NULL_OFFSET_FILE};

const MILVUS_V3_MAGIC: &[u8; 8] = b"MVSIDXV3";
const MILVUS_V3_FOOTER_SIZE: usize = 32;
const MILVUS_V3_FORMAT_VERSION: u16 = 3;
const TAIL_READ_BYTES: u64 = 64 * 1024;

/// Synchronous random-access byte-range reader backing a remote or `t4`-cached
/// `MVSIDXV3` packed index object.
pub trait PackedRangeReader: fmt::Debug + Send + Sync + 'static {
    /// Total byte length of the `MVSIDXV3` archive.
    fn file_len(&self) -> u64;

    /// Read the exact byte slice `[start, end)` from the archive.
    fn read_range(&self, start: u64, end: u64) -> io::Result<Bytes>;
}

#[derive(Debug, Clone, Copy)]
struct PackedEntry {
    abs_offset: u64,
    size: usize,
}

/// Read-only Tantivy [`Directory`] backed directly by a Milvus 3.0 `MVSIDXV3`
/// packed index archive via on-demand range reads (zero local temp-dir unpacking).
#[derive(Clone)]
pub struct PackedV3Directory {
    reader: Arc<dyn PackedRangeReader>,
    entries: Arc<HashMap<String, PackedEntry>>,
}

impl fmt::Debug for PackedV3Directory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedV3Directory")
            .field("file_len", &self.reader.file_len())
            .field("entry_count", &self.entries.len())
            .finish()
    }
}

impl PackedV3Directory {
    /// Open a `MVSIDXV3` archive by reading only its tail footer and JSON directory.
    pub fn open(reader: Arc<dyn PackedRangeReader>) -> Result<Self> {
        let file_len = reader.file_len();
        let min_size = (MILVUS_V3_MAGIC.len() + MILVUS_V3_FOOTER_SIZE) as u64;
        if file_len < min_size {
            return Err(TantivyIndexError::InvalidArgument(format!(
                "MVSIDXV3 archive too small: {file_len} bytes"
            )));
        }

        // Verify 8-byte magic header.
        let magic = reader.read_range(0, MILVUS_V3_MAGIC.len() as u64)?;
        if magic.as_ref() != MILVUS_V3_MAGIC {
            return Err(TantivyIndexError::InvalidArgument(
                "object does not start with MVSIDXV3 magic".into(),
            ));
        }

        // Read up to 64 KiB tail (matches Milvus `kIndexEntryTailReadBytes`).
        let tail_len = file_len.min(TAIL_READ_BYTES);
        let tail_start = file_len - tail_len;
        let tail = reader.read_range(tail_start, file_len)?;
        if tail.len() < MILVUS_V3_FOOTER_SIZE {
            return Err(TantivyIndexError::InvalidArgument(
                "truncated MVSIDXV3 footer".into(),
            ));
        }

        let footer = &tail[tail.len() - MILVUS_V3_FOOTER_SIZE..];
        let version = u16::from_le_bytes(footer[0..2].try_into().unwrap());
        let dir_size = u32::from_le_bytes(footer[28..32].try_into().unwrap()) as u64;
        if version != MILVUS_V3_FORMAT_VERSION {
            return Err(TantivyIndexError::InvalidArgument(format!(
                "unsupported MVSIDXV3 format version {version} (expected {MILVUS_V3_FORMAT_VERSION})"
            )));
        }
        if dir_size == 0 || dir_size + min_size > file_len {
            return Err(TantivyIndexError::InvalidArgument(format!(
                "invalid MVSIDXV3 directory size {dir_size} for archive of {file_len} bytes"
            )));
        }

        let dir_abs_start = file_len - MILVUS_V3_FOOTER_SIZE as u64 - dir_size;
        let dir_abs_end = file_len - MILVUS_V3_FOOTER_SIZE as u64;
        let dir_bytes: Bytes = if dir_abs_start >= tail_start {
            let rel_start = (dir_abs_start - tail_start) as usize;
            let rel_end = (dir_abs_end - tail_start) as usize;
            tail.slice(rel_start..rel_end)
        } else {
            reader.read_range(dir_abs_start, dir_abs_end)?
        };

        let dir_json: serde_json::Value = serde_json::from_slice(&dir_bytes).map_err(|e| {
            TantivyIndexError::InvalidArgument(format!("invalid MVSIDXV3 directory JSON: {e}"))
        })?;
        if dir_json.get("__edek__").is_some() {
            return Err(TantivyIndexError::InvalidArgument(
                "encrypted MVSIDXV3 packed index (__edek__ present) is not supported without a cipher plugin".into(),
            ));
        }

        let raw_entries = dir_json
            .get("entries")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                TantivyIndexError::InvalidArgument("MVSIDXV3 directory missing entries".into())
            })?;

        let mut entries = HashMap::with_capacity(raw_entries.len());
        for entry in raw_entries {
            let name = entry
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    TantivyIndexError::InvalidArgument("MVSIDXV3 entry missing name".into())
                })?;
            let offset = entry
                .get("offset")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    TantivyIndexError::InvalidArgument(format!(
                        "MVSIDXV3 entry {name:?} missing offset"
                    ))
                })?;
            let size = entry
                .get("size")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    TantivyIndexError::InvalidArgument(format!(
                        "MVSIDXV3 entry {name:?} missing size"
                    ))
                })?;
            let abs_offset = MILVUS_V3_MAGIC.len() as u64 + offset;
            let abs_end = abs_offset.checked_add(size).ok_or_else(|| {
                TantivyIndexError::InvalidArgument("MVSIDXV3 entry offset overflow".into())
            })?;
            if abs_end > dir_abs_start {
                return Err(TantivyIndexError::InvalidArgument(format!(
                    "MVSIDXV3 entry {name:?} range [{abs_offset}..{abs_end}] exceeds data region {dir_abs_start}"
                )));
            }
            let normalized = name.trim_start_matches('/').to_string();
            entries.insert(
                normalized,
                PackedEntry {
                    abs_offset,
                    size: size as usize,
                },
            );
        }

        Ok(Self {
            reader,
            entries: Arc::new(entries),
        })
    }

    /// Decode Milvus's optional `index_null_offset` entry (little-endian `u64` array)
    /// directly via range read if present in the archive.
    pub fn read_null_offsets(&self) -> Result<Vec<u64>> {
        let Some(&entry) = self.entries.get(INDEX_NULL_OFFSET_FILE) else {
            return Ok(Vec::new());
        };
        if entry.size == 0 {
            return Ok(Vec::new());
        }
        let raw = self
            .reader
            .read_range(entry.abs_offset, entry.abs_offset + entry.size as u64)?;
        if raw.len() % 8 != 0 {
            return Err(TantivyIndexError::InvalidArgument(format!(
                "corrupted {INDEX_NULL_OFFSET_FILE}: byte len {} is not a multiple of 8",
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.chunks_exact(8) {
            out.push(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    fn normalize_path(path: &Path) -> String {
        path.to_string_lossy().trim_start_matches('/').to_string()
    }
}

#[derive(Debug)]
struct PackedV3FileHandle {
    reader: Arc<dyn PackedRangeReader>,
    abs_offset: u64,
    size: usize,
}

impl HasLen for PackedV3FileHandle {
    fn len(&self) -> usize {
        self.size
    }
}

#[async_trait]
impl FileHandle for PackedV3FileHandle {
    fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
        if range.start > range.end || range.end > self.size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "range {:?} out of bounds for packed entry of {} bytes",
                    range, self.size
                ),
            ));
        }
        if range.start == range.end {
            return Ok(OwnedBytes::empty());
        }
        let start = self.abs_offset + range.start as u64;
        let end = self.abs_offset + range.end as u64;
        let bytes = self.reader.read_range(start, end)?;
        Ok(OwnedBytes::new(bytes.to_vec()))
    }
}

impl Directory for PackedV3Directory {
    fn get_file_handle(&self, path: &Path) -> std::result::Result<Arc<dyn FileHandle>, OpenReadError> {
        let key = Self::normalize_path(path);
        let entry = self
            .entries
            .get(&key)
            .ok_or_else(|| OpenReadError::FileDoesNotExist(path.to_path_buf()))?;
        Ok(Arc::new(PackedV3FileHandle {
            reader: Arc::clone(&self.reader),
            abs_offset: entry.abs_offset,
            size: entry.size,
        }))
    }

    fn delete(&self, path: &Path) -> std::result::Result<(), DeleteError> {
        Err(DeleteError::IoError {
            io_error: Arc::new(io::Error::new(
                io::ErrorKind::ReadOnlyFilesystem,
                "PackedV3Directory is read-only",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn exists(&self, path: &Path) -> std::result::Result<bool, OpenReadError> {
        Ok(self.entries.contains_key(&Self::normalize_path(path)))
    }

    fn open_write(&self, path: &Path) -> std::result::Result<WritePtr, OpenWriteError> {
        Err(OpenWriteError::IoError {
            io_error: Arc::new(io::Error::new(
                io::ErrorKind::ReadOnlyFilesystem,
                "PackedV3Directory is read-only",
            )),
            filepath: path.to_path_buf(),
        })
    }

    fn atomic_read(&self, path: &Path) -> std::result::Result<Vec<u8>, OpenReadError> {
        let key = Self::normalize_path(path);
        let entry = self
            .entries
            .get(&key)
            .ok_or_else(|| OpenReadError::FileDoesNotExist(path.to_path_buf()))?;
        let bytes = self
            .reader
            .read_range(entry.abs_offset, entry.abs_offset + entry.size as u64)
            .map_err(|io_error| OpenReadError::IoError {
                io_error: Arc::new(io_error),
                filepath: path.to_path_buf(),
            })?;
        Ok(bytes.to_vec())
    }

    fn atomic_write(&self, _path: &Path, _data: &[u8]) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::ReadOnlyFilesystem,
            "PackedV3Directory is read-only",
        ))
    }

    fn sync_directory(&self) -> io::Result<()> {
        Ok(())
    }

    /// Immutable read-only archive: no writer contention, so lock acquisition is a no-op.
    fn acquire_lock(&self, _lock: &Lock) -> std::result::Result<DirectoryLock, LockError> {
        Ok(DirectoryLock::from(Box::new(())))
    }

    fn watch(&self, _watch_callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        Ok(WatchHandle::empty())
    }

    fn unwatch_callbacks(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MilvusTantivyIndex, TextSearchMode, build_milvus_text_index};

    #[derive(Debug)]
    struct MemRangeReader(Bytes);

    impl PackedRangeReader for MemRangeReader {
        fn file_len(&self) -> u64 {
            self.0.len() as u64
        }

        fn read_range(&self, start: u64, end: u64) -> io::Result<Bytes> {
            Ok(self.0.slice(start as usize..end as usize))
        }
    }

    fn pack_dir_to_mvsidv3(dir: &Path) -> Bytes {
        let mut buf = Vec::new();
        buf.extend_from_slice(MILVUS_V3_MAGIC);
        let mut entries = Vec::new();
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().is_file())
            .collect();
        files.sort_by_key(|e| e.file_name());
        for f in files {
            let name = f.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let data = std::fs::read(f.path()).unwrap();
            let offset = (buf.len() - MILVUS_V3_MAGIC.len()) as u64;
            buf.extend_from_slice(&data);
            entries.push(serde_json::json!({
                "name": name,
                "offset": offset,
                "size": data.len(),
                "crc32": "00000000"
            }));
        }
        let dir_bytes = serde_json::to_vec(&serde_json::json!({ "entries": entries })).unwrap();
        buf.extend_from_slice(&dir_bytes);
        let mut footer = [0u8; MILVUS_V3_FOOTER_SIZE];
        footer[0..2].copy_from_slice(&MILVUS_V3_FORMAT_VERSION.to_le_bytes());
        footer[28..32].copy_from_slice(&(dir_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&footer);
        Bytes::from(buf)
    }

    #[test]
    fn opens_and_searches_mvsidv3_packed_tantivy_zero_unpack() {
        let tmp = tempfile::tempdir().unwrap();
        build_milvus_text_index(
            tmp.path(),
            "body",
            &[
                Some("milvus vortex columnar database"),
                None,
                Some("milvus milvus hybrid search engine"),
            ],
        )
        .unwrap();
        let archive = pack_dir_to_mvsidv3(tmp.path());
        drop(tmp); // Prove zero dependency on any local directory!

        let idx = MilvusTantivyIndex::open_packed_v3(Arc::new(MemRangeReader(archive))).unwrap();
        assert_eq!(idx.null_offsets(), &[1]);
        let hits = idx
            .search_text("milvus hybrid", TextSearchMode::Bm25, None, 5)
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, 2);
        assert_eq!(hits[1].0, 0);
    }
}
