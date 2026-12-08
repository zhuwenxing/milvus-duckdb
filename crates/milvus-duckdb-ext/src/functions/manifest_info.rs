//! `milvus_manifest_info(segment_path, manifest_ver := 1)` — metadata-only
//! inspection of a Milvus 3.0 StorageV3 segment manifest (`_metadata/manifest-<ver>.avro`).

use std::sync::atomic::{AtomicBool, Ordering};

use duckdb_neo::bind_arguments::BindArguments;
use duckdb_neo::connection::Context;
use duckdb_neo::data_chunk::DataChunk;
use duckdb_neo::extension::Extension;
use duckdb_neo::signature::{
    FunctionDocumentationBuilder, FunctionParameter, FunctionParameterKind, SignatureBuilder,
};
use duckdb_neo::table_function::{
    BindFunctionHandle, ExecColumnInfo, InitColumnData, OrderPreservation, TableFunctionBuilder,
    TableFunctionCallbacks,
};
use duckdb_neo::types::List;
use duckdb_neo::{DuckDBType, Error, Result};
use milvus_reader_core::{StorageClient, StorageOptions, StorageV3Manifest};

use crate::arrow_bridge::set_column_size;
use crate::runtime::block_on;

struct ManifestInfoFunction;

struct BindData {
    rows: Vec<GroupRow>,
}

struct GroupRow {
    group_index: i64,
    format: String,
    columns: Vec<String>,
    file_count: i64,
    delta_log_count: i64,
}

struct GlobalState {
    emitted: AtomicBool,
}

impl TableFunctionCallbacks for ManifestInfoFunction {
    type BindData = BindData;
    type GlobalState = GlobalState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let segment_path = required_string(&arguments, 0, "segment_path")?;
        let manifest_ver = optional_i64(&arguments, 1, "manifest_ver", 1)?;

        let manifest = block_on(async move {
            let client = StorageClient::open(&segment_path, &StorageOptions::default())?;
            StorageV3Manifest::load(&client, "", manifest_ver).await
        })?;

        let delta_log_count = manifest.delta_logs.len() as i64;
        let rows: Vec<GroupRow> = manifest
            .column_groups
            .iter()
            .enumerate()
            .map(|(idx, cg)| GroupRow {
                group_index: idx as i64,
                format: cg.format.as_str().to_string(),
                columns: cg.columns.clone(),
                file_count: cg.files.len() as i64,
                delta_log_count,
            })
            .collect();

        bind_handle.set_cardinality(rows.len(), true)?;
        bind_handle.set_order(OrderPreservation::None)?;
        bind_handle.add_result_column("group_index", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("format", &String::logical_type(context)?)?;
        bind_handle.add_result_column("columns", &List::<String>::logical_type(context)?)?;
        bind_handle.add_result_column("file_count", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("delta_log_count", &i64::logical_type(context)?)?;

        Ok(BindData { rows })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(GlobalState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global = global_state
            .ok_or_else(|| Error::api_error("manifest_info global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.rows.is_empty() {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let n = bind_data.rows.len();
        {
            let mut v = output.get_vector_at_mut::<i64>(0)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, &r.group_index)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, r.format.as_str())?;
            }
        }
        {
            let total_cols: usize = bind_data.rows.iter().map(|r| r.columns.len()).sum();
            let mut v = output.get_vector_at_mut::<List<String>>(2)?;
            v.set_size(n)?;
            v.set_child_size(total_cols)?;
            let mut lw = v.list_writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                lw.set_elements(i, r.columns.iter().map(|s| Some(s.as_str())))?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(3)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, &r.file_count)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(4)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, &r.delta_log_count)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_manifest_info",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("segment_path"))
            .param(
                FunctionParameter::with_default::<i64>("manifest_ver", 1)
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Inspect a Milvus 3.0 StorageV3 segment manifest (column groups, physical \
                         formats vortex/parquet, file counts, and delta logs) without reading data files.",
                    )
                    .add_example(
                        "inspect segment manifest",
                        "SELECT * FROM milvus_manifest_info('/path/to/segment', manifest_ver := 1)",
                    ),
            ),
        ManifestInfoFunction,
    )
    .register(extension)?;
    Ok(())
}

pub(crate) fn required_string(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
) -> Result<String> {
    let arg = arguments.arg(index)?;
    let val = arg
        .value()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must be a constant string")))?;
    val.get::<String>()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must not be NULL")))
}

pub(crate) fn optional_i64(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
    default: i64,
) -> Result<i64> {
    if index >= arguments.len()? {
        return Ok(default);
    }
    let arg = arguments.arg(index)?;
    let Some(val) = arg.value()? else {
        return Ok(default);
    };
    val.get::<i64>()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must not be NULL")))
}

pub(crate) fn optional_bool(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
    default: bool,
) -> Result<bool> {
    if index >= arguments.len()? {
        return Ok(default);
    }
    let arg = arguments.arg(index)?;
    let Some(val) = arg.value()? else {
        return Ok(default);
    };
    val.get::<bool>()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must not be NULL")))
}

pub(crate) fn optional_string(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
) -> Result<Option<String>> {
    if index >= arguments.len()? {
        return Ok(None);
    }
    let arg = arguments.arg(index)?;
    let Some(val) = arg.value()? else {
        return Ok(None);
    };
    match val.get::<String>()? {
        Some(s) if !s.is_empty() => Ok(Some(s)),
        Some(_) => Ok(None),
        None => Err(Error::invalid_input(format!("{name} must not be NULL"))),
    }
}
