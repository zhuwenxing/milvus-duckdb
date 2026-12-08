//! Real-time (non-snapshot) DuckDB 2.0.1 CRUD functions over Milvus 3.0 REST v2:
//!
//! - `SELECT * FROM milvus_live_query(endpoint, collection, filter := '', limit := 1000, ...)`
//!   Real-time query seeing both Growing + Sealed segments (no Snapshot created!).
//! - `CALL milvus_insert(endpoint, collection, data_json, ...)`
//! - `CALL milvus_upsert(endpoint, collection, data_json, ...)`
//! - `CALL milvus_delete(endpoint, collection, filter, ...)`
//! - `CALL milvus_flush(endpoint, collection, ...)`

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use arrow_array::RecordBatch;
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
use duckdb_neo::{DuckDBType, Error, Result};
use milvus_reader_core::{MilvusRestClient, MilvusRestConfig};

use crate::arrow_bridge::{arrow_schema_to_duckdb, import_record_batch, set_column_size};
use crate::functions::manifest_info::{optional_i64, optional_string, required_string};
use crate::runtime::block_on;

struct SingleEmitState {
    emitted: AtomicBool,
}

// ===========================================================================
// 1. SELECT * FROM milvus_live_query(endpoint, collection, ...)
// ===========================================================================

struct LiveQueryFunction;

struct LiveQueryBindData {
    batch: RecordBatch,
    all_columns: Vec<String>,
}

struct LiveQueryLocalState {
    pinned_chunk: Option<DataChunk<'static>>,
}

impl TableFunctionCallbacks for LiveQueryFunction {
    type BindData = LiveQueryBindData;
    type GlobalState = SingleEmitState;
    type LocalState = LiveQueryLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let endpoint = required_string(&arguments, 0, "endpoint")?;
        let collection = required_string(&arguments, 1, "collection")?;
        let filter = optional_string(&arguments, 2, "filter")?.unwrap_or_default();
        let limit_i64 = optional_i64(&arguments, 3, "limit", 1000)?;
        let offset_i64 = optional_i64(&arguments, 4, "offset", 0)?;
        let db_name =
            optional_string(&arguments, 5, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 6, "token")?;
        let consistency = optional_string(&arguments, 7, "consistency")?;

        let batch = block_on(async move {
            let rest = MilvusRestClient::new(
                MilvusRestConfig::new(endpoint)
                    .with_db(db_name)
                    .with_token(token),
            )?;
            let desc = rest.describe_collection(&collection).await?;
            let output_fields: Vec<String> = desc
                .arrow_schema
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect();
            let lim = if limit_i64 > 0 {
                Some(limit_i64 as usize)
            } else {
                None
            };
            let off = if offset_i64 > 0 {
                Some(offset_i64 as usize)
            } else {
                None
            };
            rest.query_live(
                &collection,
                &filter,
                &output_fields,
                lim,
                off,
                consistency.as_deref(),
                &desc.arrow_schema,
            )
            .await
        })?;

        let resolved = arrow_schema_to_duckdb(context, batch.schema().as_ref())?;
        let mut all_columns = Vec::with_capacity(resolved.len());
        bind_handle.set_cardinality(batch.num_rows(), true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        for (name, logical) in resolved {
            bind_handle.add_result_column(&name, &logical)?;
            all_columns.push(name);
        }

        Ok(LiveQueryBindData { batch, all_columns })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn init_local_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        Ok(Some(LiveQueryLocalState { pinned_chunk: None }))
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
        let global = global_state
            .ok_or_else(|| Error::api_error("milvus_live_query global state missing"))?;
        let local = local_state
            .ok_or_else(|| Error::api_error("milvus_live_query local state missing"))?;

        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.batch.num_rows() == 0 {
            local.pinned_chunk = None;
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let out_col_count = column_info.count()?;
        let mut proj_fields = Vec::with_capacity(out_col_count);
        let mut proj_arrays = Vec::with_capacity(out_col_count);
        for pos in 0..out_col_count {
            let idx = column_info.get_column_index(pos)?;
            let _ = &bind_data.all_columns[idx];
            proj_fields.push(bind_data.batch.schema().field(idx).clone());
            proj_arrays.push(bind_data.batch.column(idx).clone());
        }
        let aligned = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(proj_fields)),
            proj_arrays,
        )
        .map_err(|e| Error::api_error(format!("projection failed: {e}")))?;

        import_record_batch(context, &aligned, output, &mut local.pinned_chunk)?;
        Ok(())
    }
}

// ===========================================================================
// 2. CALL milvus_insert / milvus_upsert(endpoint, collection, data_json, ...)
// ===========================================================================

struct WriteEntitiesFunction {
    upsert: bool,
}

struct WriteResultBindData {
    collection: String,
    operation: String,
    rows_affected: i64,
}

impl TableFunctionCallbacks for WriteEntitiesFunction {
    type BindData = WriteResultBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let endpoint = required_string(&arguments, 0, "endpoint")?;
        let collection = required_string(&arguments, 1, "collection")?;
        let data_json = required_string(&arguments, 2, "data_json")?;
        let db_name =
            optional_string(&arguments, 3, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 4, "token")?;

        let parsed: serde_json::Value = serde_json::from_str(&data_json)
            .map_err(|e| Error::invalid_input(format!("invalid data_json: {e}")))?;
        let rows: Vec<serde_json::Value> = match parsed {
            serde_json::Value::Array(arr) => arr,
            serde_json::Value::Object(_) => vec![parsed],
            _ => {
                return Err(Error::invalid_input(
                    "data_json must be a JSON object or array of objects",
                ));
            }
        };

        let upsert = self.upsert;
        let col_clone = collection.clone();
        let affected = block_on(async move {
            let rest = MilvusRestClient::new(
                MilvusRestConfig::new(endpoint)
                    .with_db(db_name)
                    .with_token(token),
            )?;
            if upsert {
                rest.upsert_json_rows(&col_clone, &rows).await
            } else {
                rest.insert_json_rows(&col_clone, &rows).await
            }
        })?;

        bind_handle.set_cardinality(1, true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("collection", &String::logical_type(context)?)?;
        bind_handle.add_result_column("operation", &String::logical_type(context)?)?;
        bind_handle.add_result_column("rows_affected", &i64::logical_type(context)?)?;

        Ok(WriteResultBindData {
            collection,
            operation: if upsert { "upsert" } else { "insert" }.into(),
            rows_affected: affected as i64,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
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
        let global =
            global_state.ok_or_else(|| Error::api_error("write global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.collection.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.operation.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(2)?;
            v.set_size(1)?;
            v.writer()?.set(0, &bind_data.rows_affected)?;
        }
        Ok(())
    }
}

// ===========================================================================
// 3. CALL milvus_delete(endpoint, collection, filter, ...)
// ===========================================================================

struct DeleteEntitiesFunction;

impl TableFunctionCallbacks for DeleteEntitiesFunction {
    type BindData = WriteResultBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let endpoint = required_string(&arguments, 0, "endpoint")?;
        let collection = required_string(&arguments, 1, "collection")?;
        let filter = required_string(&arguments, 2, "filter")?;
        let db_name =
            optional_string(&arguments, 3, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 4, "token")?;

        let col_clone = collection.clone();
        let deleted = block_on(async move {
            let rest = MilvusRestClient::new(
                MilvusRestConfig::new(endpoint)
                    .with_db(db_name)
                    .with_token(token),
            )?;
            rest.delete_by_filter(&col_clone, &filter).await
        })?;

        bind_handle.set_cardinality(1, true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("collection", &String::logical_type(context)?)?;
        bind_handle.add_result_column("operation", &String::logical_type(context)?)?;
        bind_handle.add_result_column("rows_affected", &i64::logical_type(context)?)?;

        Ok(WriteResultBindData {
            collection,
            operation: "delete".into(),
            rows_affected: deleted as i64,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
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
        let global =
            global_state.ok_or_else(|| Error::api_error("delete global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.collection.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.operation.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(2)?;
            v.set_size(1)?;
            v.writer()?.set(0, &bind_data.rows_affected)?;
        }
        Ok(())
    }
}

// ===========================================================================
// 4. CALL milvus_flush(endpoint, collection, ...)
// ===========================================================================

struct FlushCollectionFunction;

struct FlushBindData {
    collection: String,
    status: String,
}

impl TableFunctionCallbacks for FlushCollectionFunction {
    type BindData = FlushBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let endpoint = required_string(&arguments, 0, "endpoint")?;
        let collection = required_string(&arguments, 1, "collection")?;
        let db_name =
            optional_string(&arguments, 2, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 3, "token")?;

        let col_clone = collection.clone();
        block_on(async move {
            let rest = MilvusRestClient::new(
                MilvusRestConfig::new(endpoint)
                    .with_db(db_name)
                    .with_token(token),
            )?;
            rest.flush_collection(&col_clone).await
        })?;

        bind_handle.set_cardinality(1, true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("collection", &String::logical_type(context)?)?;
        bind_handle.add_result_column("status", &String::logical_type(context)?)?;

        Ok(FlushBindData {
            collection,
            status: "flushed".into(),
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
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
        let global =
            global_state.ok_or_else(|| Error::api_error("flush global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.collection.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.status.as_str())?;
        }
        Ok(())
    }
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_live_query",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("endpoint"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(
                FunctionParameter::with_default::<String>("filter", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("limit", 1000)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("offset", 0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("db_name", "default".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("token", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("consistency", "Strong".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Real-time (non-snapshot) query against a live Milvus 3.0 collection seeing \
                         both Growing and Sealed data with Strong consistency.",
                    )
                    .add_example(
                        "real-time live query",
                        "SELECT * FROM milvus_live_query('http://milvus:19530', 'docs', filter := 'category == \"infra\"', limit := 20)",
                    ),
            ),
        LiveQueryFunction,
    )
    .with_projection_pushdown(true)
    .register(extension)?;

    for (name, upsert, desc) in [
        (
            "milvus_insert",
            false,
            "Insert JSON row(s) into a live Milvus 3.0 collection through StreamingNode/WAL. Invoke with CALL.",
        ),
        (
            "milvus_upsert",
            true,
            "Upsert JSON row(s) into a live Milvus 3.0 collection through StreamingNode/WAL. Invoke with CALL.",
        ),
    ] {
        TableFunctionBuilder::new(
            name,
            SignatureBuilder::new()
                .param(FunctionParameter::new::<String>("endpoint"))
                .param(FunctionParameter::new::<String>("collection"))
                .param(FunctionParameter::new::<String>("data_json"))
                .param(
                    FunctionParameter::with_default::<String>("db_name", "default".to_string())
                        .kind(FunctionParameterKind::Named),
                )
                .param(
                    FunctionParameter::with_default::<String>("token", String::new())
                        .kind(FunctionParameterKind::Named),
                )
                .documentation(
                    FunctionDocumentationBuilder::new()
                        .add_category("milvus")
                        .description(desc),
                ),
            WriteEntitiesFunction { upsert },
        )
        .register(extension)?;
    }

    TableFunctionBuilder::new(
        "milvus_delete",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("endpoint"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(FunctionParameter::new::<String>("filter"))
            .param(
                FunctionParameter::with_default::<String>("db_name", "default".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("token", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Delete entities matching a Milvus filter expression from a live collection. Invoke with CALL.",
                    ),
            ),
        DeleteEntitiesFunction,
    )
    .register(extension)?;

    TableFunctionBuilder::new(
        "milvus_flush",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("endpoint"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(
                FunctionParameter::with_default::<String>("db_name", "default".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("token", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description("Flush Growing segments of a live Milvus 3.0 collection to StorageV3. Invoke with CALL."),
            ),
        FlushCollectionFunction,
    )
    .register(extension)?;

    Ok(())
}
