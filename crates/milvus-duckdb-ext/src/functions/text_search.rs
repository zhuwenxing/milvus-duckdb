//! In-process Milvus 3.0 Tantivy Full-Text (`milvus_text_search`) and Hybrid
//! Knowhere ANN + Tantivy BM25 RRF (`milvus_hybrid_search`) DuckDB 2.0.1 table functions.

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
use duckdb_neo::types::List;
use duckdb_neo::{DuckDBType, Error, Result};
use milvus_knowhere::VectorBuffer;
use milvus_reader_core::{
    FilterExpr, LocalHybridSearchRequest, LocalTextSearchRequest, TwoPhaseSegmentReader,
    float_query_to_vector_buffer, hybrid_search_output_schema, search_segments_hybrid,
    search_segments_text, text_search_output_schema,
};
use milvus_tantivy::TextSearchMode;

use crate::arrow_bridge::{arrow_schema_to_duckdb, import_record_batch, set_column_size};
use crate::functions::manifest_info::{
    optional_bool, optional_i64, optional_string, required_string,
};
use crate::functions::scan::extract_storage_options;
use crate::functions::search::required_float_list;
use crate::functions::vector_search::open_target_segments;
use crate::runtime::block_on;

fn parse_text_mode(mode: &str, slop: i64, max_edit_distance: i64) -> Result<TextSearchMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "" | "bm25" | "match" | "text_match" => Ok(TextSearchMode::Bm25),
        "phrase" | "phrase_match" => {
            if slop < 0 {
                return Err(Error::invalid_input("slop must be >= 0"));
            }
            Ok(TextSearchMode::Phrase { slop: slop as u32 })
        }
        "fuzzy" | "fuzzy_match" => {
            if !(0..=2).contains(&max_edit_distance) {
                return Err(Error::invalid_input(
                    "max_edit_distance must be between 0 and 2",
                ));
            }
            Ok(TextSearchMode::Fuzzy {
                max_edit_distance: max_edit_distance as u8,
            })
        }
        other => Err(Error::invalid_input(format!(
            "unsupported text search mode {other:?} (expected bm25, phrase, or fuzzy)"
        ))),
    }
}

fn optional_f64(arguments: &BindArguments<'_>, index: usize, name: &str, default: f64) -> Result<f64> {
    let arg = arguments.arg(index)?;
    let Some(val) = arg.value()? else {
        return Ok(default);
    };
    if let Some(v) = val.get::<f64>()? {
        return Ok(v);
    }
    Err(Error::invalid_input(format!(
        "{name} must be a DOUBLE value"
    )))
}

// ===========================================================================
// 1. milvus_text_search(path, text_column, query_text, ...)
// ===========================================================================

struct TextSearchFunction;

struct TextSearchBindData {
    segments: Arc<Vec<TwoPhaseSegmentReader>>,
    all_output_columns: Vec<String>,
    base_column_count: usize,
    text_column: String,
    query_text: String,
    top_k: usize,
    mode: TextSearchMode,
    analyzer: Option<String>,
    filter: Option<FilterExpr>,
    apply_deletes: bool,
    pk_column: Option<String>,
    ts_column: Option<String>,
}

struct TextSearchGlobalState {
    emitted: AtomicBool,
}

struct TextSearchLocalState {
    pinned_chunk: Option<DataChunk<'static>>,
}

impl TableFunctionCallbacks for TextSearchFunction {
    type BindData = TextSearchBindData;
    type GlobalState = TextSearchGlobalState;
    type LocalState = TextSearchLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let path = required_string(&arguments, 0, "path")?;
        let text_column = required_string(&arguments, 1, "text_column")?;
        let query_text = required_string(&arguments, 2, "query_text")?;
        let top_k_i64 = optional_i64(&arguments, 3, "top_k", 10)?;
        if top_k_i64 <= 0 {
            return Err(Error::invalid_input("top_k must be > 0"));
        }
        let top_k = top_k_i64 as usize;
        let mode_str = optional_string(&arguments, 4, "mode")?.unwrap_or_else(|| "bm25".into());
        let slop = optional_i64(&arguments, 5, "slop", 0)?;
        let max_edit_distance = optional_i64(&arguments, 6, "max_edit_distance", 1)?;
        let mode = parse_text_mode(&mode_str, slop, max_edit_distance)?;
        let filter_str = optional_string(&arguments, 7, "filter")?;
        let filter = match filter_str {
            Some(ref s) => Some(
                FilterExpr::parse_simple(s)
                    .map_err(|e| Error::invalid_input(format!("invalid filter {s:?}: {e}")))?,
            ),
            None => None,
        };
        let manifest_ver = optional_i64(&arguments, 8, "manifest_ver", 1)?;
        let apply_deletes = optional_bool(&arguments, 9, "apply_deletes", true)?;
        let pk_column = optional_string(&arguments, 10, "pk_column")?;
        let ts_column = optional_string(&arguments, 11, "ts_column")?;
        let storage_opts = extract_storage_options(&arguments, 12)?;
        let analyzer = optional_string(&arguments, 17, "analyzer")?;

        let (segments, resolved_pk) =
            open_target_segments(path, manifest_ver, pk_column, storage_opts)?;
        if segments.is_empty() {
            return Err(Error::invalid_input(
                "target path resolved to 0 segments for milvus_text_search",
            ));
        }

        let base_schema = segments[0].schema();
        let base_column_count = base_schema.fields().len();
        let out_schema = text_search_output_schema(base_schema.as_ref(), None);
        let resolved_cols = arrow_schema_to_duckdb(context, out_schema.as_ref())?;
        let mut all_output_columns = Vec::with_capacity(resolved_cols.len());

        bind_handle.set_cardinality(top_k, false)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        for (name, logical) in resolved_cols {
            bind_handle.add_result_column(&name, &logical)?;
            all_output_columns.push(name);
        }

        Ok(TextSearchBindData {
            segments: Arc::new(segments),
            all_output_columns,
            base_column_count,
            text_column,
            query_text,
            top_k,
            mode,
            analyzer,
            filter,
            apply_deletes,
            pk_column: resolved_pk,
            ts_column,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(TextSearchGlobalState {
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
        Ok(Some(TextSearchLocalState { pinned_chunk: None }))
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
            .ok_or_else(|| Error::api_error("milvus_text_search global state missing"))?;
        let local = local_state
            .ok_or_else(|| Error::api_error("milvus_text_search local state missing"))?;

        if global.emitted.swap(true, Ordering::SeqCst) {
            local.pinned_chunk = None;
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let (requested_output_indices, base_projection) =
            collect_projection(&column_info, bind_data.base_column_count, &bind_data.all_output_columns)?;

        let req = LocalTextSearchRequest {
            text_column: bind_data.text_column.clone(),
            query_text: bind_data.query_text.clone(),
            top_k: bind_data.top_k,
            mode: bind_data.mode,
            analyzer: bind_data.analyzer.clone(),
            filter: bind_data.filter.clone(),
            apply_deletes: bind_data.apply_deletes,
            pk_column: bind_data.pk_column.clone(),
            ts_column: bind_data.ts_column.clone(),
            projection: Some(base_projection.clone()),
        };

        let segments = Arc::clone(&bind_data.segments);
        let batch = block_on(async move { search_segments_text(&segments, &req).await })?;
        emit_projected_batch(
            context,
            batch,
            &requested_output_indices,
            &base_projection,
            bind_data.base_column_count,
            &bind_data.all_output_columns,
            output,
            &mut local.pinned_chunk,
        )
    }
}

// ===========================================================================
// 2. milvus_hybrid_search(path, vector_column, query_vector, text_column, query_text, ...)
// ===========================================================================

struct HybridSearchFunction;

struct HybridSearchBindData {
    segments: Arc<Vec<TwoPhaseSegmentReader>>,
    all_output_columns: Vec<String>,
    base_column_count: usize,
    vector_column: String,
    query_vector: VectorBuffer,
    text_column: String,
    query_text: String,
    top_k: usize,
    rrf_k: f32,
    vector_weight: f32,
    text_weight: f32,
    metric_type: Option<String>,
    search_params_json: Option<String>,
    text_mode: TextSearchMode,
    analyzer: Option<String>,
    filter: Option<FilterExpr>,
    apply_deletes: bool,
    pk_column: Option<String>,
    ts_column: Option<String>,
    use_index: bool,
}

struct HybridSearchGlobalState {
    emitted: AtomicBool,
}

struct HybridSearchLocalState {
    pinned_chunk: Option<DataChunk<'static>>,
}

impl TableFunctionCallbacks for HybridSearchFunction {
    type BindData = HybridSearchBindData;
    type GlobalState = HybridSearchGlobalState;
    type LocalState = HybridSearchLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let path = required_string(&arguments, 0, "path")?;
        let vector_column = required_string(&arguments, 1, "vector_column")?;
        let query_vec = required_float_list(&arguments, 2, "query_vector")?;
        if query_vec.is_empty() {
            return Err(Error::invalid_input("query_vector must not be empty"));
        }
        let text_column = required_string(&arguments, 3, "text_column")?;
        let query_text = required_string(&arguments, 4, "query_text")?;

        let top_k_i64 = optional_i64(&arguments, 5, "top_k", 10)?;
        if top_k_i64 <= 0 {
            return Err(Error::invalid_input("top_k must be > 0"));
        }
        let top_k = top_k_i64 as usize;
        let rrf_k = optional_f64(&arguments, 6, "rrf_k", 60.0)? as f32;
        let vector_weight = optional_f64(&arguments, 7, "vector_weight", 1.0)? as f32;
        let text_weight = optional_f64(&arguments, 8, "text_weight", 1.0)? as f32;
        let metric_type = optional_string(&arguments, 9, "metric_type")?;
        let search_params_json = optional_string(&arguments, 10, "search_params")?;
        let text_mode_str =
            optional_string(&arguments, 11, "text_mode")?.unwrap_or_else(|| "bm25".into());
        let text_mode = parse_text_mode(&text_mode_str, 0, 1)?;
        let filter_str = optional_string(&arguments, 12, "filter")?;
        let filter = match filter_str {
            Some(ref s) => Some(
                FilterExpr::parse_simple(s)
                    .map_err(|e| Error::invalid_input(format!("invalid filter {s:?}: {e}")))?,
            ),
            None => None,
        };
        let manifest_ver = optional_i64(&arguments, 13, "manifest_ver", 1)?;
        let apply_deletes = optional_bool(&arguments, 14, "apply_deletes", true)?;
        let pk_column = optional_string(&arguments, 15, "pk_column")?;
        let ts_column = optional_string(&arguments, 16, "ts_column")?;
        let use_index = optional_bool(&arguments, 17, "use_index", true)?;
        let storage_opts = extract_storage_options(&arguments, 18)?;
        let analyzer = optional_string(&arguments, 23, "analyzer")?;

        let (segments, resolved_pk) =
            open_target_segments(path, manifest_ver, pk_column, storage_opts)?;
        if segments.is_empty() {
            return Err(Error::invalid_input(
                "target path resolved to 0 segments for milvus_hybrid_search",
            ));
        }

        let query_vector = float_query_to_vector_buffer(&segments[0], &vector_column, query_vec)
            .map_err(|e| Error::invalid_input(e.to_string()))?;

        let base_schema = segments[0].schema();
        let base_column_count = base_schema.fields().len();
        let out_schema = hybrid_search_output_schema(base_schema.as_ref(), None);
        let resolved_cols = arrow_schema_to_duckdb(context, out_schema.as_ref())?;
        let mut all_output_columns = Vec::with_capacity(resolved_cols.len());

        bind_handle.set_cardinality(top_k, false)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        for (name, logical) in resolved_cols {
            bind_handle.add_result_column(&name, &logical)?;
            all_output_columns.push(name);
        }

        Ok(HybridSearchBindData {
            segments: Arc::new(segments),
            all_output_columns,
            base_column_count,
            vector_column,
            query_vector,
            text_column,
            query_text,
            top_k,
            rrf_k,
            vector_weight,
            text_weight,
            metric_type,
            search_params_json,
            text_mode,
            analyzer,
            filter,
            apply_deletes,
            pk_column: resolved_pk,
            ts_column,
            use_index,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(HybridSearchGlobalState {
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
        Ok(Some(HybridSearchLocalState { pinned_chunk: None }))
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
            .ok_or_else(|| Error::api_error("milvus_hybrid_search global state missing"))?;
        let local = local_state
            .ok_or_else(|| Error::api_error("milvus_hybrid_search local state missing"))?;

        if global.emitted.swap(true, Ordering::SeqCst) {
            local.pinned_chunk = None;
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let (requested_output_indices, base_projection) =
            collect_projection(&column_info, bind_data.base_column_count, &bind_data.all_output_columns)?;

        let req = LocalHybridSearchRequest {
            vector_column: bind_data.vector_column.clone(),
            query_vector: bind_data.query_vector.clone(),
            text_column: bind_data.text_column.clone(),
            query_text: bind_data.query_text.clone(),
            top_k: bind_data.top_k,
            rrf_k: bind_data.rrf_k,
            vector_weight: bind_data.vector_weight,
            text_weight: bind_data.text_weight,
            metric_type: bind_data.metric_type.clone(),
            search_params_json: bind_data.search_params_json.clone(),
            text_mode: bind_data.text_mode,
            analyzer: bind_data.analyzer.clone(),
            filter: bind_data.filter.clone(),
            apply_deletes: bind_data.apply_deletes,
            pk_column: bind_data.pk_column.clone(),
            ts_column: bind_data.ts_column.clone(),
            projection: Some(base_projection.clone()),
            use_index: bind_data.use_index,
        };

        let segments = Arc::clone(&bind_data.segments);
        let batch = block_on(async move { search_segments_hybrid(&segments, &req).await })?;
        emit_projected_batch(
            context,
            batch,
            &requested_output_indices,
            &base_projection,
            bind_data.base_column_count,
            &bind_data.all_output_columns,
            output,
            &mut local.pinned_chunk,
        )
    }
}

fn collect_projection(
    column_info: &ExecColumnInfo<'_>,
    base_column_count: usize,
    all_output_columns: &[String],
) -> Result<(Vec<usize>, Vec<String>)> {
    let out_col_count = column_info.count()?;
    let mut requested = Vec::with_capacity(out_col_count);
    let mut base_projection: Vec<String> = Vec::new();
    for pos in 0..out_col_count {
        let col_idx = column_info.get_column_index(pos)?;
        requested.push(col_idx);
        if col_idx < base_column_count {
            let name = &all_output_columns[col_idx];
            if !base_projection.iter().any(|existing| existing == name) {
                base_projection.push(name.clone());
            }
        }
    }
    Ok((requested, base_projection))
}

#[allow(clippy::too_many_arguments)]
fn emit_projected_batch(
    context: &Context,
    batch: RecordBatch,
    requested_output_indices: &[usize],
    base_projection: &[String],
    base_column_count: usize,
    all_output_columns: &[String],
    output: &mut DataChunk<'_>,
    pinned_chunk: &mut Option<DataChunk<'static>>,
) -> Result<()> {
    if batch.num_rows() == 0 {
        *pinned_chunk = None;
        for col in 0..requested_output_indices.len() {
            set_column_size(output, col, 0)?;
        }
        return Ok(());
    }

    let mut projected_fields = Vec::with_capacity(requested_output_indices.len());
    let mut projected_arrays = Vec::with_capacity(requested_output_indices.len());
    for &orig_col_idx in requested_output_indices {
        let batch_col = if orig_col_idx < base_column_count {
            let col_name = &all_output_columns[orig_col_idx];
            base_projection
                .iter()
                .position(|n| n == col_name)
                .ok_or_else(|| Error::api_error("projected column missing from result batch"))?
        } else {
            let extra_offset = orig_col_idx - base_column_count;
            base_projection.len() + extra_offset
        };
        projected_fields.push(batch.schema().field(batch_col).clone());
        projected_arrays.push(batch.column(batch_col).clone());
    }

    let aligned_batch = RecordBatch::try_new(
        Arc::new(arrow_schema::Schema::new(projected_fields)),
        projected_arrays,
    )
    .map_err(|e| Error::api_error(format!("failed to project result batch: {e}")))?;

    import_record_batch(context, &aligned_batch, output, pinned_chunk)?;
    Ok(())
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_text_search",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("path"))
            .param(FunctionParameter::new::<String>("text_column"))
            .param(FunctionParameter::new::<String>("query_text"))
            .param(
                FunctionParameter::with_default::<i64>("top_k", 10)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("mode", "bm25".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("slop", 0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("max_edit_distance", 1)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("filter", String::new())
                    .kind(FunctionParameterKind::Named),
            )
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
            .param(
                FunctionParameter::with_default::<String>("s3_endpoint", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_region", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_access_key", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_secret_key", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("s3_allow_http", false)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("analyzer", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example(
                        "in-process Tantivy BM25 full-text search",
                        "SELECT id, _score, _index_used FROM milvus_text_search('/path/to/snapshot.json', 'body', 'milvus vortex', top_k := 5, analyzer := 'chinese')",
                    )
                    .description(
                        "Execute in-process Milvus V7 Tantivy full-text search (BM25, Phrase, Fuzzy) against StorageV3 _stats/text_index or _index artifacts.",
                    ),
            ),
        TextSearchFunction,
    )
    .with_projection_pushdown(true)
    .register(extension)?;

    let float_list_ty = List::<f32>::logical_type(extension)?;
    TableFunctionBuilder::new(
        "milvus_hybrid_search",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("path"))
            .param(FunctionParameter::new::<String>("vector_column"))
            .param(FunctionParameter::with_type("query_vector", float_list_ty))
            .param(FunctionParameter::new::<String>("text_column"))
            .param(FunctionParameter::new::<String>("query_text"))
            .param(
                FunctionParameter::with_default::<i64>("top_k", 10)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<f64>("rrf_k", 60.0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<f64>("vector_weight", 1.0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<f64>("text_weight", 1.0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("metric_type", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("search_params", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("text_mode", "bm25".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("filter", String::new())
                    .kind(FunctionParameterKind::Named),
            )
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
            .param(
                FunctionParameter::with_default::<bool>("use_index", true)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_endpoint", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_region", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_access_key", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("s3_secret_key", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("s3_allow_http", false)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("analyzer", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example(
                        "in-process Hybrid Knowhere ANN + Tantivy BM25 with RRF",
                        "SELECT id, _rrf_score, _vector_distance, _bm25_score, _index_used FROM milvus_hybrid_search('/path/to/snapshot.json', 'embedding', [1.0, 2.0, ...], 'body', 'milvus vortex', top_k := 5, analyzer := 'chinese')",
                    )
                    .description(
                        "Execute in-process Hybrid Search fusing Knowhere ANN vector search and Tantivy BM25 full-text search via Reciprocal Rank Fusion (RRF).",
                    ),
            ),
        HybridSearchFunction,
    )
    .with_projection_pushdown(true)
    .register(extension)?;

    Ok(())
}
