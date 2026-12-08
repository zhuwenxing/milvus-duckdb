//! `milvus_segment_scan(segment_path, manifest_ver := 1, apply_deletes := true, pk_column := '', ts_column := '')`
//!
//! Directly scans a Milvus 3.0 StorageV3 segment (Vortex, Parquet, or mixed
//! column groups) with DuckDB 2.0 projection/filter pushdown and zero-copy
//! Arrow C Data Interface (`ArrowImporter`) output.

use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use duckdb_neo::bind_arguments::BindArguments;
use duckdb_neo::connection::Context;
use duckdb_neo::data_chunk::DataChunk;
use duckdb_neo::extension::Extension;
use duckdb_neo::signature::{
    FunctionDocumentationBuilder, FunctionParameter, FunctionParameterKind, SignatureBuilder,
};
use duckdb_neo::table_function::{
    BindFunctionHandle, ExecColumnInfo, InitColumnData, OrderPreservation, PushdownData,
    TableFilterPushdownCallbacks, TableFunctionBuilder, TableFunctionCallbacks,
};
use duckdb_neo::{Error, Result};
use milvus_reader_core::{
    DEFAULT_BATCH_SIZE, FilterExpr, SegmentScanOptions, StorageClient, StorageOptions,
    StorageV3Manifest, TwoPhaseSegmentReader,
};

use crate::arrow_bridge::{arrow_schema_to_duckdb, import_record_batch, set_column_size};
use crate::functions::manifest_info::{
    optional_bool, optional_i64, optional_string, required_string,
};
use crate::pushdown::extract_pushdown_filter;
use crate::runtime::block_on;

struct SegmentScanFunction;

struct BindData {
    reader: Arc<TwoPhaseSegmentReader>,
    column_names: Vec<String>,
    apply_deletes: bool,
    pk_column: Option<String>,
    ts_column: Option<String>,
    pushed_filter: Mutex<Option<FilterExpr>>,
}

struct GlobalState {
    batches: Mutex<Option<std::vec::IntoIter<RecordBatch>>>,
}

struct LocalState {
    /// Pins the last `ArrowImporter` chunk so `Vector::reference` buffers stay valid.
    pinned_chunk: Option<DataChunk<'static>>,
}

impl TableFunctionCallbacks for SegmentScanFunction {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = LocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let segment_path = required_string(&arguments, 0, "segment_path")?;
        let manifest_ver = optional_i64(&arguments, 1, "manifest_ver", 1)?;
        let apply_deletes = optional_bool(&arguments, 2, "apply_deletes", true)?;
        let pk_column = optional_string(&arguments, 3, "pk_column")?;
        let ts_column = optional_string(&arguments, 4, "ts_column")?;

        let reader = block_on(async move {
            let client = StorageClient::open(&segment_path, &StorageOptions::default())?;
            let manifest = StorageV3Manifest::load(&client, "", manifest_ver).await?;
            TwoPhaseSegmentReader::open(&client, manifest, &[]).await
        })?;

        let schema = reader.schema();
        let resolved_cols = arrow_schema_to_duckdb(context, schema.as_ref())?;
        let mut column_names = Vec::with_capacity(resolved_cols.len());
        bind_handle.set_cardinality(reader.total_rows() as usize, false)?;
        bind_handle.set_order(OrderPreservation::None)?;
        for (name, logical) in resolved_cols {
            bind_handle.add_result_column(&name, &logical)?;
            column_names.push(name);
        }

        Ok(BindData {
            reader: Arc::new(reader),
            column_names,
            apply_deletes,
            pk_column,
            ts_column,
            pushed_filter: Mutex::new(None),
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(GlobalState {
            batches: Mutex::new(None),
        }))
    }

    fn init_local_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        Ok(Some(LocalState { pinned_chunk: None }))
    }

    fn exec(
        &self,
        context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let local = local_state.ok_or_else(|| Error::api_error("segment_scan local state missing"))?;
        let global =
            global_state.ok_or_else(|| Error::api_error("segment_scan global state missing"))?;

        let mut guard = global
            .batches
            .lock()
            .map_err(|_| Error::api_error("segment_scan state mutex poisoned"))?;

        if guard.is_none() {
            let col_count = column_info.count()?;
            let mut projected = Vec::with_capacity(col_count);
            for pos in 0..col_count {
                let idx = column_info.get_column_index(pos)?;
                projected.push(bind_data.column_names[idx].clone());
            }

            let pushed_filter = bind_data
                .pushed_filter
                .lock()
                .map_err(|_| Error::api_error("pushed_filter mutex poisoned"))?
                .clone();

            let reader = Arc::clone(&bind_data.reader);
            let opts = SegmentScanOptions {
                projection: Some(projected),
                filter: pushed_filter,
                apply_deletes: bind_data.apply_deletes,
                pk_column: bind_data.pk_column.clone(),
                ts_column: bind_data.ts_column.clone(),
                batch_size: DEFAULT_BATCH_SIZE,
            };
            let (batches, _stats) = block_on(async move { reader.scan(&opts).await })?;
            *guard = Some(batches.into_iter());
        }

        let iter = guard.as_mut().expect("initialized above");
        if let Some(batch) = iter.next() {
            import_record_batch(context, &batch, output, &mut local.pinned_chunk)?;
        } else {
            local.pinned_chunk = None;
            for pos in 0..column_info.count()? {
                set_column_size(output, pos, 0)?;
            }
        }
        Ok(())
    }
}

impl TableFilterPushdownCallbacks for SegmentScanFunction {
    fn pushdown_filter(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()> {
        if let Some(expr) = extract_pushdown_filter(&bind_data.column_names, &pushdown_data)? {
            let mut slot = bind_data
                .pushed_filter
                .lock()
                .map_err(|_| Error::api_error("pushed_filter mutex poisoned"))?;
            *slot = Some(match slot.take() {
                None => expr,
                Some(prev) => FilterExpr::and(prev, expr),
            });
        }
        Ok(())
    }
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_segment_scan",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("segment_path"))
            .param(
                FunctionParameter::with_default::<i64>("manifest_ver", 1)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("apply_deletes", true)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("pk_column", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("ts_column", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Scan a Milvus 3.0 StorageV3 segment directly (Vortex + Parquet column \
                         groups) with projection/filter pushdown, StorageV3 tombstone replay, and \
                         zero-copy Arrow C Data Interface import.",
                    )
                    .add_example(
                        "scan a StorageV3 segment",
                        "SELECT * FROM milvus_segment_scan('/path/to/segment', manifest_ver := 1)",
                    ),
            ),
        SegmentScanFunction,
    )
    .with_projection_pushdown(true)
    .with_filter_pushdown()
    .register(extension)?;
    Ok(())
}
