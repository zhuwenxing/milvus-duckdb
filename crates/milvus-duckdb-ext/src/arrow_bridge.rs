//! Zero-copy Arrow 58 -> DuckDB 2.0.1 C Data Interface bridge powered by
//! `duckdb_neo::arrow::ArrowImporter`.
//!
//! Handles ALL Arrow 58 types natively (scalars, `Utf8`/`Utf8View`, `Binary`,
//! `FixedSizeList` -> `FLOAT[dim]`/`TINYINT[dim]`, `List<T>` -> `T[]`,
//! `Struct<...>` -> `STRUCT(...)`, `Timestamp(Microsecond, UTC)` -> `TIMESTAMPTZ`,
//! nested combinations, etc.).

use std::mem::transmute;

use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{Array, RecordBatch, StructArray};
use arrow_schema::Schema;
use duckdb_neo::arrow::{ArrowArray, ArrowImporter, ArrowSchema};
use duckdb_neo::connection::Context;
use duckdb_neo::data_chunk::DataChunk;
use duckdb_neo::logical_type::LogicalType;
use duckdb_neo::vector::Unknown;
use duckdb_neo::{Error, Result};
use libduckdb_sys::v2 as ffi;

/// Convert an Arrow 58 [`Schema`] into DuckDB 2.0 `(name, LogicalType)` pairs
/// using DuckDB's native Arrow schema resolver.
pub(crate) fn arrow_schema_to_duckdb(
    ctx: &Context,
    schema: &Schema,
) -> Result<Vec<(String, LogicalType)>> {
    let ffi_schema = FFI_ArrowSchema::try_from(schema)
        .map_err(|e| Error::invalid_input(format!("Arrow FFI schema conversion failed: {e}")))?;
    // SAFETY: `arrow_array::ffi::FFI_ArrowSchema` and `libduckdb_sys::v2::ArrowSchema`
    // implement the identical C Data Interface ABI layout.
    let duck_schema = unsafe {
        ArrowSchema::from_raw(transmute::<FFI_ArrowSchema, ffi::ArrowSchema>(ffi_schema))
    };
    let importer = ArrowImporter::new(ctx, duck_schema, None)?;
    let resolved = importer.schema()?;

    let mut out = Vec::with_capacity(schema.fields().len());
    for i in 0..schema.fields().len() {
        let (name, logical) = resolved.get(i)?;
        out.push((name.to_string(), logical));
    }
    Ok(out)
}

/// Resize a single output column vector to `size`.
pub(crate) fn set_column_size(output: &mut DataChunk<'_>, col_idx: usize, size: usize) -> Result<()> {
    let mut vec = output.get_vector_at_mut::<Unknown>(col_idx)?;
    vec.set_size(size)
}

/// Zero-copy import of an Arrow 58 [`RecordBatch`] into DuckDB 2.0's callback
/// `output` [`DataChunk`] via [`ArrowImporter::append_consumed`] + [`Vector::reference`].
///
/// The imported [`DataChunk<'static>`] is stored inside `pinned_slot` (in
/// `LocalState`) so its Arrow-backed buffers remain alive and immutable until
/// the next `exec` call or scan teardown.
pub(crate) fn import_record_batch(
    ctx: &Context,
    batch: &RecordBatch,
    output: &mut DataChunk<'_>,
    pinned_slot: &mut Option<DataChunk<'static>>,
) -> Result<()> {
    let rows = batch.num_rows();
    if rows == 0 {
        for col in 0..output.col_count() {
            set_column_size(output, col, 0)?;
        }
        *pinned_slot = None;
        return Ok(());
    }

    let struct_arr: StructArray = batch.clone().into();
    let (ffi_arr, ffi_schema) = arrow_array::ffi::to_ffi(&struct_arr.into_data())
        .map_err(|e| Error::invalid_input(format!("Arrow FFI export failed: {e}")))?;

    // SAFETY: Identical Arrow C Data Interface ABI structs; ownership transfers to DuckDB.
    let duck_schema = unsafe {
        ArrowSchema::from_raw(transmute::<FFI_ArrowSchema, ffi::ArrowSchema>(ffi_schema))
    };
    let duck_array =
        unsafe { ArrowArray::from_raw(transmute::<FFI_ArrowArray, ffi::ArrowArray>(ffi_arr)) };

    let mut importer = ArrowImporter::new(ctx, duck_schema, Some(rows))?;
    importer.append_consumed(duck_array, true)?;
    let imported = importer
        .next_chunk()?
        .ok_or_else(|| Error::api_error("ArrowImporter produced no chunk for non-empty batch"))?;

    // Drop any previous chunk ONLY after building the replacement, then pin `imported`
    // in `LocalState` before referencing its vectors in `output`.
    *pinned_slot = Some(imported);
    let pinned = pinned_slot.as_ref().expect("just pinned");

    for col in 0..batch.num_columns() {
        let mut dst = output.get_vector_at_mut::<Unknown>(col)?;
        dst.set_size(rows)?;
        let src = pinned.get_vector_at::<Unknown>(col)?;
        // SAFETY: `pinned` lives in `LocalState` for the entire lifetime of DuckDB's
        // consumption of `output` (until the next `exec` call or `LocalState` drop),
        // and is never mutated.
        unsafe {
            dst.reference(src)?;
        }
    }
    Ok(())
}
