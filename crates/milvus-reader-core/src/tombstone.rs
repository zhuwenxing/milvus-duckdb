//! StorageV3 tombstone engine (`_delta/` and L0 `{pk, ts}` Parquet deltalogs).
//!
//! Milvus delete semantics: a row `(pk, insert_ts)` is suppressed if and only if
//! a tombstone `(pk, delete_ts)` exists with `delete_ts > insert_ts` (strict).
//!
//! Uses compact sorted arrays instead of `HashMap` to minimize memory overhead
//! and improve cache locality during vectorized batch filtering.

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::error::{Error, Result};
use crate::index_artifact::unwrap_milvus_binlog_raw;
use crate::io::StorageClient;

/// Compact, read-optimized tombstone index for a single segment/scope.
#[derive(Debug, Clone, Default)]
pub enum TombstoneIndex {
    #[default]
    Empty,
    /// Sorted by `pk`; each pk stores its maximum `delete_ts`.
    Int64(Vec<(i64, u64)>),
    /// Sorted by `pk`; each pk stores its maximum `delete_ts`.
    Utf8(Vec<(String, u64)>),
}

impl TombstoneIndex {
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            Self::Int64(v) => v.is_empty(),
            Self::Utf8(v) => v.is_empty(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Int64(v) => v.len(),
            Self::Utf8(v) => v.len(),
        }
    }

    /// Build a compact sorted index from raw `(pk, delete_ts)` int64 pairs.
    pub fn from_int64(mut entries: Vec<(i64, u64)>) -> Self {
        if entries.is_empty() {
            return Self::Empty;
        }
        entries.sort_unstable_by_key(|&(pk, _)| pk);
        let mut deduped: Vec<(i64, u64)> = Vec::with_capacity(entries.len());
        for (pk, ts) in entries {
            if let Some(last) = deduped.last_mut()
                && last.0 == pk
            {
                if ts > last.1 {
                    last.1 = ts;
                }
            } else {
                deduped.push((pk, ts));
            }
        }
        Self::Int64(deduped)
    }

    /// Build a compact sorted index from raw `(pk, delete_ts)` UTF-8 pairs.
    pub fn from_utf8(mut entries: Vec<(String, u64)>) -> Self {
        if entries.is_empty() {
            return Self::Empty;
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut deduped: Vec<(String, u64)> = Vec::with_capacity(entries.len());
        for (pk, ts) in entries {
            if let Some(last) = deduped.last_mut()
                && last.0 == pk
            {
                if ts > last.1 {
                    last.1 = ts;
                }
            } else {
                deduped.push((pk, ts));
            }
        }
        Self::Utf8(deduped)
    }

    /// Check Milvus delete semantics: strictly `delete_ts > insert_ts`.
    #[inline]
    pub fn is_deleted_i64(&self, pk: i64, insert_ts: u64) -> bool {
        match self {
            Self::Int64(entries) => entries
                .binary_search_by_key(&pk, |&(k, _)| k)
                .ok()
                .is_some_and(|idx| entries[idx].1 > insert_ts),
            _ => false,
        }
    }

    /// Check Milvus delete semantics for string primary keys.
    #[inline]
    pub fn is_deleted_str(&self, pk: &str, insert_ts: u64) -> bool {
        match self {
            Self::Utf8(entries) => entries
                .binary_search_by(|(k, _)| k.as_str().cmp(pk))
                .ok()
                .is_some_and(|idx| entries[idx].1 > insert_ts),
            _ => false,
        }
    }

    /// Load one or more StorageV3 `{pk, ts}` Parquet deltalogs or Milvus 3.0
    /// `0x00fffabc` binlog-wrapped L0 deltalog files into a compact index.
    pub async fn load_parquet_files(client: &StorageClient, paths: &[String]) -> Result<Self> {
        if paths.is_empty() {
            return Ok(Self::Empty);
        }

        let mut int_entries: Vec<(i64, u64)> = Vec::new();
        let mut str_entries: Vec<(String, u64)> = Vec::new();
        let mut detected_str: Option<bool> = None;

        for rel in paths {
            let raw = client.get_bytes(rel).await?;
            let payload = unwrap_milvus_binlog_raw(&raw)?;
            let parquet_bytes = Bytes::copy_from_slice(payload);
            let reader = ParquetRecordBatchReaderBuilder::try_new(parquet_bytes)?.build()?;

            for batch_res in reader {
                let batch = batch_res?;
                collect_delta_batch(
                    &batch,
                    &mut detected_str,
                    &mut int_entries,
                    &mut str_entries,
                )?;
            }
        }

        match detected_str {
            None => Ok(Self::Empty),
            Some(false) => Ok(Self::from_int64(int_entries)),
            Some(true) => Ok(Self::from_utf8(str_entries)),
        }
    }
}

fn collect_delta_batch(
    batch: &RecordBatch,
    detected_str: &mut Option<bool>,
    int_entries: &mut Vec<(i64, u64)>,
    str_entries: &mut Vec<(String, u64)>,
) -> Result<()> {
    // Support Milvus single-column JSON-string deltalog format: {"pk": <int|str>, "ts": <u64>}.
    if batch.num_columns() == 1 {
        let col = batch.column(0);
        match col.data_type() {
            DataType::Utf8 => {
                let arr = col.as_string::<i32>();
                for row in 0..arr.len() {
                    if !arr.is_null(row) {
                        parse_json_delta_entry(
                            arr.value(row),
                            detected_str,
                            int_entries,
                            str_entries,
                        )?;
                    }
                }
                return Ok(());
            }
            DataType::Utf8View => {
                let arr = col.as_string_view();
                for row in 0..arr.len() {
                    if !arr.is_null(row) {
                        parse_json_delta_entry(
                            arr.value(row),
                            detected_str,
                            int_entries,
                            str_entries,
                        )?;
                    }
                }
                return Ok(());
            }
            _ => {}
        }
    }
    if batch.num_columns() < 2 {
        return Err(Error::Integrity(format!(
            "StorageV3 deltalog must have at least 2 columns {{pk, ts}} (or 1 JSON string column), got {}",
            batch.num_columns()
        )));
    }
    let pk_col = batch.column(0);
    let ts_col = batch.column(1);
    let ts_values = extract_ts_column(ts_col.as_ref())?;

    match pk_col.data_type() {
        DataType::Int64 => {
            if *detected_str == Some(true) {
                return Err(Error::Integrity(
                    "mixed Int64 and Utf8 primary keys across deltalog files".into(),
                ));
            }
            *detected_str = Some(false);
            let arr = pk_col.as_primitive::<Int64Type>();
            for (row, &ts) in ts_values.iter().enumerate() {
                if arr.is_null(row) {
                    return Err(Error::Integrity("deltalog contains NULL pk".into()));
                }
                int_entries.push((arr.value(row), ts));
            }
        }
        DataType::Utf8 => {
            if *detected_str == Some(false) {
                return Err(Error::Integrity(
                    "mixed Int64 and Utf8 primary keys across deltalog files".into(),
                ));
            }
            *detected_str = Some(true);
            let arr = pk_col.as_string::<i32>();
            for (row, &ts) in ts_values.iter().enumerate() {
                if arr.is_null(row) {
                    return Err(Error::Integrity("deltalog contains NULL pk".into()));
                }
                str_entries.push((arr.value(row).to_string(), ts));
            }
        }
        DataType::Utf8View => {
            if *detected_str == Some(false) {
                return Err(Error::Integrity(
                    "mixed Int64 and Utf8 primary keys across deltalog files".into(),
                ));
            }
            *detected_str = Some(true);
            let arr = pk_col.as_string_view();
            for (row, &ts) in ts_values.iter().enumerate() {
                if arr.is_null(row) {
                    return Err(Error::Integrity("deltalog contains NULL pk".into()));
                }
                str_entries.push((arr.value(row).to_string(), ts));
            }
        }
        other => {
            return Err(Error::Integrity(format!(
                "unsupported deltalog pk type {other:?} (expected Int64 or Utf8)"
            )));
        }
    }
    Ok(())
}

fn extract_ts_column(col: &dyn Array) -> Result<Vec<u64>> {
    match col.data_type() {
        DataType::Int64 => {
            let arr = col.as_primitive::<Int64Type>();
            let mut out = Vec::with_capacity(arr.len());
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    return Err(Error::Integrity("deltalog contains NULL ts".into()));
                }
                out.push(arr.value(row) as u64);
            }
            Ok(out)
        }
        DataType::UInt64 => {
            let arr = col.as_primitive::<arrow_array::types::UInt64Type>();
            let mut out = Vec::with_capacity(arr.len());
            for row in 0..arr.len() {
                if arr.is_null(row) {
                    return Err(Error::Integrity("deltalog contains NULL ts".into()));
                }
                out.push(arr.value(row));
            }
            Ok(out)
        }
        other => Err(Error::Integrity(format!(
            "unsupported deltalog ts type {other:?} (expected Int64 or UInt64)"
        ))),
    }
}

fn parse_json_delta_entry(
    raw: &str,
    detected_str: &mut Option<bool>,
    int_entries: &mut Vec<(i64, u64)>,
    str_entries: &mut Vec<(String, u64)>,
) -> Result<()> {
    let val: serde_json::Value = serde_json::from_str(raw)
        .map_err(|e| Error::Integrity(format!("invalid JSON deltalog entry {raw:?}: {e}")))?;
    let ts = match val.get("ts") {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_i64().map(|v| v as u64))
            .ok_or_else(|| Error::Integrity(format!("invalid ts in deltalog entry {raw:?}")))?,
        Some(serde_json::Value::String(s)) => s
            .parse::<u64>()
            .map_err(|e| Error::Integrity(format!("invalid ts string in deltalog {raw:?}: {e}")))?,
        _ => {
            return Err(Error::Integrity(format!(
                "missing ts in JSON deltalog entry {raw:?}"
            )));
        }
    };
    match val.get("pk") {
        Some(serde_json::Value::Number(n)) => {
            let pk = n
                .as_i64()
                .ok_or_else(|| Error::Integrity(format!("invalid int pk in deltalog {raw:?}")))?;
            if *detected_str == Some(true) {
                return Err(Error::Integrity(
                    "mixed Int64 and Utf8 primary keys across deltalog files".into(),
                ));
            }
            *detected_str = Some(false);
            int_entries.push((pk, ts));
        }
        Some(serde_json::Value::String(s)) => {
            if *detected_str == Some(false) {
                return Err(Error::Integrity(
                    "mixed Int64 and Utf8 primary keys across deltalog files".into(),
                ));
            }
            *detected_str = Some(true);
            str_entries.push((s.clone(), ts));
        }
        _ => {
            return Err(Error::Integrity(format!(
                "missing or unsupported pk in JSON deltalog entry {raw:?}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_greater_than_delete_semantics() {
        let idx = TombstoneIndex::from_int64(vec![(10, 100), (10, 200), (10, 150), (20, 50)]);
        assert_eq!(idx.len(), 2);
        assert!(idx.is_deleted_i64(10, 199));
        assert!(!idx.is_deleted_i64(10, 200));
        assert!(!idx.is_deleted_i64(10, 201));
        assert!(idx.is_deleted_i64(20, 49));
        assert!(!idx.is_deleted_i64(99, 0));
    }
}
