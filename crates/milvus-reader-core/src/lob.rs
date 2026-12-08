//! Milvus 3.0 StorageV3 `TEXT` LOB decoder (inline + external Vortex `.vx` files).
//!
//! Binary layout verified against `milvus-storage` (`lob_reference.h`):
//! - Inline (`flag = 0x00`): `[0x00][UTF-8 bytes...]`
//! - External reference (`flag = 0x01`, fixed 24 bytes):
//!   `[0x01][3 bytes padding][16 bytes binary UUID][4 bytes i32 LE row_offset]`
//!   Stored in Vortex file: `{partition_base}/lobs/{field_id}/_data/{uuid}.vx`
//!   where `partition_base` is the parent directory of the segment manifest base path.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, RecordBatch};
use futures::TryStreamExt;
use milvus_vortex_layout::vortex_session;
use uuid::Uuid;
use vortex::array::arrow::ArrowSessionExt;
use vortex::array::{ArrayRef as VortexArrayRef, VortexSessionExecute};
use vortex::buffer::Buffer;
use vortex::file::OpenOptionsSessionExt;
use vortex::scan::selection::Selection;

use crate::error::{Error, Result};
use crate::io::StorageClient;
use crate::schema::extract_byte_rows;

pub const FLAG_INLINE_DATA: u8 = 0x00;
pub const FLAG_LOB_REFERENCE: u8 = 0x01;
pub const LOB_REFERENCE_SIZE: usize = 24;

/// Encode inline UTF-8 bytes in Milvus 3.0 LOB format (`[0x00][utf8]`).
pub fn encode_inline_lob(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + text.len());
    out.push(FLAG_INLINE_DATA);
    out.extend_from_slice(text.as_bytes());
    out
}

/// Encode a 24-byte Milvus 3.0 external LOB reference (`[0x01][0,0,0][uuid 16B][row_offset i32 LE]`).
pub fn encode_external_lob_ref(file_id: Uuid, row_offset: i32) -> [u8; LOB_REFERENCE_SIZE] {
    let mut out = [0u8; LOB_REFERENCE_SIZE];
    out[0] = FLAG_LOB_REFERENCE;
    out[4..20].copy_from_slice(file_id.as_bytes());
    out[20..24].copy_from_slice(&row_offset.to_le_bytes());
    out
}

/// Derive `{partition_base}/lobs/{field_id}/_data/{uuid}.vx` from a segment
/// manifest base path (e.g. `files/insert_log/<coll>/<part>/<seg>`).
pub fn build_lob_file_path(segment_base_path: &str, field_id: i64, file_id: Uuid) -> String {
    let trimmed = segment_base_path.trim_matches('/');
    let partition_base = match trimmed.rfind('/') {
        Some(idx) => &trimmed[..idx],
        None => "",
    };
    if partition_base.is_empty() {
        format!("lobs/{field_id}/_data/{file_id}.vx")
    } else {
        format!("{partition_base}/lobs/{field_id}/_data/{file_id}.vx")
    }
}

/// Decode a Milvus 3.0 `TEXT` column containing a mix of NULLs, inline LOBs,
/// and external Vortex `.vx` LOB references into a standard Arrow `Utf8` array.
///
/// External references are grouped by `file_id` UUID so each `.vx` file is
/// opened at most once and read via Vortex sparse `Selection::IncludeByIndex`.
pub async fn decode_lob_column(
    raw: ArrayRef,
    client: &StorageClient,
    segment_base_path: &str,
    field_id: i64,
) -> Result<ArrayRef> {
    let rows = raw.len();
    let mut resolved: Vec<Option<String>> = vec![None; rows];
    // file_id -> Vec<(output_row_idx, lob_row_offset)>
    let mut external_groups: BTreeMap<Uuid, Vec<(usize, u64)>> = BTreeMap::new();

    let mut row_idx = 0usize;
    extract_byte_rows(raw.as_ref(), |cell| {
        let cur = row_idx;
        row_idx += 1;
        let Some(bytes) = cell else {
            return Ok(());
        };
        if bytes.is_empty() {
            return Err(Error::Integrity(format!(
                "TEXT LOB column field {field_id} row {cur} is empty (missing 1-byte flag)"
            )));
        }
        match bytes[0] {
            FLAG_INLINE_DATA => {
                let text = std::str::from_utf8(&bytes[1..]).map_err(|e| {
                    Error::Integrity(format!(
                        "TEXT inline LOB field {field_id} row {cur} invalid UTF-8: {e}"
                    ))
                })?;
                resolved[cur] = Some(text.to_string());
            }
            FLAG_LOB_REFERENCE => {
                if bytes.len() != LOB_REFERENCE_SIZE {
                    return Err(Error::Integrity(format!(
                        "TEXT external LOB reference field {field_id} row {cur} has {} bytes, expected {LOB_REFERENCE_SIZE}",
                        bytes.len()
                    )));
                }
                let uuid_bytes: [u8; 16] = bytes[4..20].try_into().unwrap();
                let file_id = Uuid::from_bytes(uuid_bytes);
                let row_offset = i32::from_le_bytes(bytes[20..24].try_into().unwrap());
                if row_offset < 0 {
                    return Err(Error::Integrity(format!(
                        "negative LOB row_offset {row_offset} in field {field_id} row {cur}"
                    )));
                }
                external_groups
                    .entry(file_id)
                    .or_default()
                    .push((cur, row_offset as u64));
            }
            flag => {
                return Err(Error::Integrity(format!(
                    "unknown TEXT LOB flag 0x{flag:02x} in field {field_id} row {cur}"
                )));
            }
        }
        Ok(())
    })?;

    // Batch-resolve external Vortex LOB files with compressed random take.
    if !external_groups.is_empty() {
        let session = vortex_session();
        let store = client.store();

        for (file_id, mut requests) in external_groups {
            // Sort by lob row_offset for ordered Vortex Selection::IncludeByIndex.
            requests.sort_unstable_by_key(|&(_, off)| off);
            let mut unique_offsets: Vec<u64> = Vec::with_capacity(requests.len());
            for &(_, off) in &requests {
                if unique_offsets.last().copied() != Some(off) {
                    unique_offsets.push(off);
                }
            }

            let lob_rel = build_lob_file_path(segment_base_path, field_id, file_id);
            let file = if let Some(local_path) = client.resolve_local_path(&lob_rel) {
                session.open_options().open_path(local_path).await?
            } else {
                let obj_path = client.resolve(&lob_rel);
                session
                    .open_options()
                    .open_object_store(&store, obj_path.as_ref())
                    .await?
            };

            let selection =
                Selection::IncludeByIndex(Buffer::copy_from(unique_offsets.as_slice()));
            let stream = file
                .scan()?
                .with_selection(selection)
                .with_concurrency(64)
                .into_array_stream()?;
            futures::pin_mut!(stream);

            let mut fetched: Vec<String> = Vec::with_capacity(unique_offsets.len());
            while let Some(array) = stream.try_next().await? {
                if array.is_empty() {
                    continue;
                }
                let batch = vortex_lob_to_batch(array)?;
                let col = batch.column(0);
                extract_byte_rows(col.as_ref(), |val| {
                    let bytes = val.ok_or_else(|| {
                        Error::Integrity(format!("external LOB file {lob_rel} returned NULL payload"))
                    })?;
                    let text = std::str::from_utf8(bytes).map_err(|e| {
                        Error::Integrity(format!("external LOB {lob_rel} invalid UTF-8: {e}"))
                    })?;
                    fetched.push(text.to_string());
                    Ok(())
                })?;
            }

            if fetched.len() != unique_offsets.len() {
                return Err(Error::Integrity(format!(
                    "external LOB {lob_rel} returned {} rows for {} requested offsets",
                    fetched.len(),
                    unique_offsets.len()
                )));
            }

            for (out_row, off) in requests {
                let pos = unique_offsets
                    .binary_search(&off)
                    .expect("offset present in unique_offsets");
                resolved[out_row] = Some(fetched[pos].clone());
            }
        }
    }

    let mut builder = StringBuilder::with_capacity(rows, rows * 32);
    for item in resolved {
        match item {
            Some(s) => builder.append_value(s),
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn vortex_lob_to_batch(array: VortexArrayRef) -> Result<RecordBatch> {
    let session = vortex_session();
    let mut ctx = session.create_execution_ctx();
    let arrow_arr = session.arrow().execute_arrow(array, None, &mut ctx)?;
    Ok(RecordBatch::from(arrow_arr.as_struct().clone()))
}
