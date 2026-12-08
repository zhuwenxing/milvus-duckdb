//! `milvus_search(endpoint, collection, vector, ...)` — live indexed ANN search
//! via Milvus 3.0 REST v2 (`POST /v2/vectordb/entities/search`).
//!
//! Semantic contract: external SQL `WHERE` is strictly post-filtering over the
//! returned Top-K; pre-filtering MUST use the explicit `filter := '...'` named
//! parameter (no silent filter pushdown into Top-K).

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
use milvus_reader_core::{SearchHit, SearchRequest, execute_remote_search};

use crate::arrow_bridge::set_column_size;
use crate::functions::manifest_info::{optional_i64, optional_string, required_string};
use crate::runtime::block_on;

struct RemoteSearchFunction;

struct SearchBindData {
    hits: Vec<SearchHit>,
}

struct SearchGlobalState {
    emitted: AtomicBool,
}

impl TableFunctionCallbacks for RemoteSearchFunction {
    type BindData = SearchBindData;
    type GlobalState = SearchGlobalState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let endpoint = required_string(&arguments, 0, "endpoint")?;
        let collection = required_string(&arguments, 1, "collection")?;
        let vector = required_float_list(&arguments, 2, "vector")?;
        let anns_field = optional_string(&arguments, 3, "anns_field")?;
        let limit = optional_i64(&arguments, 4, "top_k", 10)?;
        let filter = optional_string(&arguments, 5, "filter")?;
        let metric_type = optional_string(&arguments, 6, "metric_type")?;
        let db_name =
            optional_string(&arguments, 7, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 8, "token")?;

        let req = SearchRequest {
            endpoint,
            db_name,
            collection_name: collection,
            vector,
            anns_field,
            limit,
            filter,
            metric_type,
            output_fields: vec!["*".into()],
            token,
        };

        let hits = block_on(async move { execute_remote_search(&req).await })?;

        bind_handle.set_cardinality(hits.len(), true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("rank", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("id", &String::logical_type(context)?)?;
        bind_handle.add_result_column("distance", &f64::logical_type(context)?)?;
        bind_handle.add_result_column("entity", &String::logical_type(context)?)?;

        Ok(SearchBindData { hits })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SearchGlobalState {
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
            global_state.ok_or_else(|| Error::api_error("milvus_search global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.hits.is_empty() {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let n = bind_data.hits.len();
        {
            let mut v = output.get_vector_at_mut::<i64>(0)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, h) in bind_data.hits.iter().enumerate() {
                w.set(i, &h.rank)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, h) in bind_data.hits.iter().enumerate() {
                w.set(i, h.id.as_str())?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<f64>(2)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, h) in bind_data.hits.iter().enumerate() {
                w.set(i, &h.distance)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(3)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, h) in bind_data.hits.iter().enumerate() {
                w.set(i, h.entity_json.as_str())?;
            }
        }
        Ok(())
    }
}

pub(crate) fn required_float_list(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
) -> Result<Vec<f32>> {
    let arg = arguments.arg(index)?;
    let val = arg
        .value()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must be a constant FLOAT[] list")))?;
    let children = val.children()?;
    let mut out = Vec::with_capacity(children.len());
    for child in children {
        if let Some(f) = child.get::<f32>()? {
            out.push(f);
        } else {
            return Err(Error::invalid_input(format!(
                "{name} elements must be non-NULL FLOAT values"
            )));
        }
    }
    Ok(out)
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    let float_list_ty = List::<f32>::logical_type(extension)?;
    TableFunctionBuilder::new(
        "milvus_search",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("endpoint"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(FunctionParameter::with_type("vector", float_list_ty))
            .param(
                FunctionParameter::with_default::<String>("anns_field", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("top_k", 10)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("filter", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("metric_type", String::new())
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
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Execute live indexed ANN vector search against a Milvus 3.0 cluster \
                         (POST /v2/vectordb/entities/search) and return ranked hits ready to JOIN \
                         with lake tables or StorageV3 scans. Use explicit `filter` for pre-filtering.",
                    )
                    .add_example(
                        "indexed ANN search joined with local table",
                        "SELECT rank, id, distance, entity->>'category' FROM milvus_search('http://milvus:19530', 'docs', [0.1, 0.2, 0.3]::FLOAT[], top_k := 10)",
                    ),
            ),
        RemoteSearchFunction,
    )
    .register(extension)?;
    Ok(())
}
