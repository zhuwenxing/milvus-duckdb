//! Native in-process Milvus 3.0 vector index functions backed by `zilliztech/knowhere`:
//!
//! - `milvus_index_info(segment_path, manifest_ver := 1, ...)`:
//!   Inspects published StorageV3 `_index` artifacts recorded in `_metadata/manifest-<ver>.avro`.
//! - `milvus_vector_search(path, vector_column, query_vector: FLOAT[], ...)`:
//!   In-process Knowhere ANN search (`FP32`, plus auto-quantization to `FP16`/`BF16`
//!   when the target column schema is `Float16Vector` / `BFloat16Vector`).
//! - `milvus_vector_search_int8(path, vector_column, query_vector: TINYINT[], ...)`:
//!   In-process Knowhere ANN search for `Int8Vector` columns (`INT8`).
//! - `milvus_vector_search_bytes(path, vector_column, query_bytes: BLOB, dtype := '', ...)`:
//!   In-process Knowhere ANN search for `BinaryVector` (`BIN1`), `Float16Vector` (`FP16`),
//!   or `BFloat16Vector` (`BF16`) raw byte vectors (auto-infers dtype from schema when empty).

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
use duckdb_neo::types::{BlobValue, List};
use duckdb_neo::{DuckDBType, Error, Result};
use milvus_knowhere::{KnowhereDType, VectorBuffer};
use milvus_reader_core::{
    FilterExpr, LocalVectorSearchRequest, SnapshotOcfResolver, StorageClient,
    StorageCollectionTarget, StorageOptions, StorageRootResolver, StorageV3Manifest,
    TwoPhaseSegmentReader, float_query_to_vector_buffer, infer_vector_dtype,
    is_insert_log_collection_uri, local_search_output_schema, search_segments_local,
};

use crate::arrow_bridge::{arrow_schema_to_duckdb, import_record_batch, set_column_size};
use crate::functions::manifest_info::{
    optional_bool, optional_i64, optional_string, required_string,
};
use crate::functions::scan::extract_storage_options;
use crate::functions::search::required_float_list;
use crate::runtime::block_on;

/// Shared helper to open either a Milvus 3.0 Snapshot metadata `.json` (all segments)
/// OR a single StorageV3 segment directory.
pub(crate) fn open_target_segments(
    path: String,
    manifest_ver: i64,
    pk_column: Option<String>,
    storage_opts: StorageOptions,
) -> Result<(Vec<TwoPhaseSegmentReader>, Option<String>)> {
    block_on(async move {
        if path.ends_with(".json") {
            let (client, snapshot) =
                SnapshotOcfResolver::load_from_metadata_uri(&path, &storage_opts).await?;
            let inferred_pk = pk_column.or_else(|| {
                snapshot
                    .schema
                    .as_ref()
                    .and_then(|s| s.primary_key().map(|f| f.name.clone()))
            });
            let mut readers = Vec::with_capacity(snapshot.segments.len());
            for split in &snapshot.segments {
                let mut extra_deltas = split.segment_deltalogs.clone();
                extra_deltas.extend(snapshot.collection_l0_deltalogs.iter().cloned());
                let mut manifest = StorageV3Manifest::load(
                    &client,
                    &split.manifest_base_path,
                    split.manifest_version,
                )
                .await?;
                manifest.merge_external_indexes(&split.snapshot_indexes);
                let reader = TwoPhaseSegmentReader::open_with_schema(
                    &client,
                    manifest,
                    &extra_deltas,
                    snapshot.schema.as_ref(),
                    false,
                )
                .await?;
                readers.push(reader);
            }
            Ok::<_, milvus_reader_core::Error>((readers, inferred_pk))
        } else if is_insert_log_collection_uri(&path) {
            let (client, snapshot) = StorageRootResolver::resolve_collection(
                &path,
                StorageCollectionTarget::Auto,
                &storage_opts,
                None,
            )
            .await?;
            let inferred_pk = pk_column.or_else(|| {
                snapshot
                    .schema
                    .as_ref()
                    .and_then(|s| s.primary_key().map(|f| f.name.clone()))
            });
            let mut readers = Vec::with_capacity(snapshot.segments.len());
            for split in &snapshot.segments {
                let mut extra_deltas = split.segment_deltalogs.clone();
                extra_deltas.extend(snapshot.collection_l0_deltalogs.iter().cloned());
                let manifest = StorageV3Manifest::load(
                    &client,
                    &split.manifest_base_path,
                    split.manifest_version,
                )
                .await?;
                let reader = TwoPhaseSegmentReader::open_with_schema(
                    &client,
                    manifest,
                    &extra_deltas,
                    snapshot.schema.as_ref(),
                    false,
                )
                .await?;
                readers.push(reader);
            }
            Ok((readers, inferred_pk))
        } else {
            let client = StorageClient::open(&path, &storage_opts)?;
            if let Ok(manifest) = StorageV3Manifest::load(&client, "", manifest_ver).await {
                let reader = TwoPhaseSegmentReader::open(&client, manifest, &[]).await?;
                Ok((vec![reader], pk_column))
            } else {
                // Fall back to Milvus storage root (`s3://bucket/rootPath`) auto-discovery
                let (root_client, snapshot) = StorageRootResolver::resolve_collection(
                    &path,
                    StorageCollectionTarget::Auto,
                    &storage_opts,
                    None,
                )
                .await?;
                let inferred_pk = pk_column.or_else(|| {
                    snapshot
                        .schema
                        .as_ref()
                        .and_then(|s| s.primary_key().map(|f| f.name.clone()))
                });
                let mut readers = Vec::with_capacity(snapshot.segments.len());
                for split in &snapshot.segments {
                    let mut extra_deltas = split.segment_deltalogs.clone();
                    extra_deltas.extend(snapshot.collection_l0_deltalogs.iter().cloned());
                    let manifest = StorageV3Manifest::load(
                        &root_client,
                        &split.manifest_base_path,
                        split.manifest_version,
                    )
                    .await?;
                    let reader = TwoPhaseSegmentReader::open_with_schema(
                        &root_client,
                        manifest,
                        &extra_deltas,
                        snapshot.schema.as_ref(),
                        false,
                    )
                    .await?;
                    readers.push(reader);
                }
                Ok((readers, inferred_pk))
            }
        }
    })
}

// ===========================================================================
// 1. milvus_index_info(segment_path, manifest_ver := 1, s3_* := ...)
// ===========================================================================

struct IndexInfoFunction;

struct IndexInfoRow {
    column_name: String,
    index_name: String,
    index_type: String,
    build_id: i64,
    index_version: i64,
    num_rows: i64,
    serialized_size: i64,
    metric_type: String,
    path: String,
    file_keys: Vec<String>,
}

struct IndexInfoBindData {
    rows: Vec<IndexInfoRow>,
}

struct IndexInfoGlobalState {
    emitted: AtomicBool,
}

impl TableFunctionCallbacks for IndexInfoFunction {
    type BindData = IndexInfoBindData;
    type GlobalState = IndexInfoGlobalState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let segment_path = required_string(&arguments, 0, "segment_path")?;
        let manifest_ver = optional_i64(&arguments, 1, "manifest_ver", 1)?;
        let storage_opts = extract_storage_options(&arguments, 2)?;

        let manifests = block_on(async move {
            if segment_path.ends_with(".json") {
                let (client, snapshot) =
                    SnapshotOcfResolver::load_from_metadata_uri(&segment_path, &storage_opts)
                        .await?;
                let mut out = Vec::with_capacity(snapshot.segments.len());
                for split in &snapshot.segments {
                    let mut m = StorageV3Manifest::load(
                        &client,
                        &split.manifest_base_path,
                        split.manifest_version,
                    )
                    .await?;
                    m.merge_external_indexes(&split.snapshot_indexes);
                    out.push(m);
                }
                Ok::<_, milvus_reader_core::Error>(out)
            } else {
                let client = StorageClient::open(&segment_path, &storage_opts)?;
                let m = StorageV3Manifest::load(&client, "", manifest_ver).await?;
                Ok(vec![m])
            }
        })?;

        let mut rows: Vec<IndexInfoRow> = Vec::new();
        for manifest in manifests {
            for idx in manifest.indexes {
                let metric = idx.metric_type().unwrap_or("").to_string();
                rows.push(IndexInfoRow {
                    column_name: idx.column_name,
                    index_name: idx.index_name,
                    index_type: idx.index_type,
                    build_id: idx.build_id,
                    index_version: idx.index_version,
                    num_rows: idx.num_rows,
                    serialized_size: idx.serialized_size,
                    metric_type: metric,
                    path: idx.path,
                    file_keys: idx.index_file_keys,
                });
            }

            // Also surface StorageV3 `_stats/text_index.<field_id>` entries so users see full-text indexes too!
            for (stat_key, stat_entry) in manifest.stats {
                if let Some(col_or_fid) = stat_key.strip_prefix("text_index.") {
                    let keys: Vec<String> = stat_entry
                        .paths
                        .iter()
                        .map(|p| p.rsplit('/').next().unwrap_or(p.as_str()).to_string())
                        .collect();
                    rows.push(IndexInfoRow {
                        column_name: col_or_fid.to_string(),
                        index_name: stat_key.clone(),
                        index_type: "TANTIVY_BM25".to_string(),
                        build_id: 0,
                        index_version: 1,
                        num_rows: 0,
                        serialized_size: 0,
                        metric_type: "BM25".to_string(),
                        path: format!("_stats/{stat_key}"),
                        file_keys: keys,
                    });
                }
            }
        }

        bind_handle.set_cardinality(rows.len(), true)?;
        bind_handle.set_order(OrderPreservation::None)?;
        bind_handle.add_result_column("column_name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("index_name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("index_type", &String::logical_type(context)?)?;
        bind_handle.add_result_column("build_id", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("index_version", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("num_rows", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("serialized_size", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("metric_type", &String::logical_type(context)?)?;
        bind_handle.add_result_column("path", &String::logical_type(context)?)?;
        bind_handle.add_result_column("file_keys", &List::<String>::logical_type(context)?)?;

        Ok(IndexInfoBindData { rows })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(IndexInfoGlobalState {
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
            global_state.ok_or_else(|| Error::api_error("milvus_index_info global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.rows.is_empty() {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let n = bind_data.rows.len();
        macro_rules! write_str_col {
            ($col_idx:expr, $field:ident) => {{
                let mut v = output.get_vector_at_mut::<String>($col_idx)?;
                v.set_size(n)?;
                let mut w = v.writer()?;
                for (i, r) in bind_data.rows.iter().enumerate() {
                    w.set(i, r.$field.as_str())?;
                }
            }};
        }
        macro_rules! write_i64_col {
            ($col_idx:expr, $field:ident) => {{
                let mut v = output.get_vector_at_mut::<i64>($col_idx)?;
                v.set_size(n)?;
                let mut w = v.writer()?;
                for (i, r) in bind_data.rows.iter().enumerate() {
                    w.set(i, &r.$field)?;
                }
            }};
        }

        write_str_col!(0, column_name);
        write_str_col!(1, index_name);
        write_str_col!(2, index_type);
        write_i64_col!(3, build_id);
        write_i64_col!(4, index_version);
        write_i64_col!(5, num_rows);
        write_i64_col!(6, serialized_size);
        write_str_col!(7, metric_type);
        write_str_col!(8, path);

        {
            let total_keys: usize = bind_data.rows.iter().map(|r| r.file_keys.len()).sum();
            let mut v = output.get_vector_at_mut::<List<String>>(9)?;
            v.set_size(n)?;
            v.set_child_size(total_keys)?;
            let mut lw = v.list_writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                lw.set_elements(i, r.file_keys.iter().map(|s| Some(s.as_str())))?;
            }
        }
        Ok(())
    }
}

// ===========================================================================
// 2. Multi-DType Local Knowhere Vector Search Functions
// ===========================================================================

#[derive(Clone, Copy)]
enum QueryInputKind {
    /// `FLOAT[]`: FP32, or auto-converted to FP16 / BF16 when matching column schema.
    FloatAuto,
    /// `TINYINT[]`: INT8.
    Int8,
    /// `BLOB`: BIN1, FP16, or BF16 (with optional explicit `dtype` named parameter).
    RawBytes,
}

struct LocalVectorSearchFunction {
    input_kind: QueryInputKind,
}

struct LocalVectorSearchBindData {
    segments: Arc<Vec<TwoPhaseSegmentReader>>,
    all_output_columns: Vec<String>,
    base_column_count: usize,
    vector_column: String,
    query: VectorBuffer,
    top_k: usize,
    metric_type: Option<String>,
    search_params_json: Option<String>,
    filter: Option<FilterExpr>,
    apply_deletes: bool,
    pk_column: Option<String>,
    ts_column: Option<String>,
    use_index: bool,
}

struct LocalVectorSearchGlobalState {
    emitted: AtomicBool,
}

struct LocalVectorSearchLocalState {
    pinned_chunk: Option<DataChunk<'static>>,
}

impl TableFunctionCallbacks for LocalVectorSearchFunction {
    type BindData = LocalVectorSearchBindData;
    type GlobalState = LocalVectorSearchGlobalState;
    type LocalState = LocalVectorSearchLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let path = required_string(&arguments, 0, "path")?;
        let vector_column = required_string(&arguments, 1, "vector_column")?;

        // For RawBytes, an extra named parameter `dtype` sits at index 3 (shifting the rest by +1).
        let (explicit_dtype, named_offset) = match self.input_kind {
            QueryInputKind::RawBytes => (optional_string(&arguments, 3, "dtype")?, 4usize),
            QueryInputKind::FloatAuto | QueryInputKind::Int8 => (None, 3usize),
        };

        let top_k_i64 = optional_i64(&arguments, named_offset, "top_k", 10)?;
        if top_k_i64 <= 0 {
            return Err(Error::invalid_input("top_k must be > 0"));
        }
        let top_k = top_k_i64 as usize;
        let metric_type = optional_string(&arguments, named_offset + 1, "metric_type")?;
        let search_params_json = optional_string(&arguments, named_offset + 2, "search_params")?;
        let filter_str = optional_string(&arguments, named_offset + 3, "filter")?;
        let filter = match filter_str {
            Some(ref s) => Some(
                FilterExpr::parse_simple(s)
                    .map_err(|e| Error::invalid_input(format!("invalid filter {s:?}: {e}")))?,
            ),
            None => None,
        };
        let manifest_ver = optional_i64(&arguments, named_offset + 4, "manifest_ver", 1)?;
        let apply_deletes = optional_bool(&arguments, named_offset + 5, "apply_deletes", true)?;
        let pk_column = optional_string(&arguments, named_offset + 6, "pk_column")?;
        let ts_column = optional_string(&arguments, named_offset + 7, "ts_column")?;
        let use_index = optional_bool(&arguments, named_offset + 8, "use_index", true)?;
        let storage_opts = extract_storage_options(&arguments, named_offset + 9)?;

        let (segments, resolved_pk) =
            open_target_segments(path, manifest_ver, pk_column, storage_opts)?;
        if segments.is_empty() {
            return Err(Error::invalid_input(
                "target path resolved to 0 segments for milvus_vector_search",
            ));
        }

        let query = match self.input_kind {
            QueryInputKind::FloatAuto => {
                let query_vec = required_float_list(&arguments, 2, "query_vector")?;
                if query_vec.is_empty() {
                    return Err(Error::invalid_input("query_vector must not be empty"));
                }
                float_query_to_vector_buffer(&segments[0], &vector_column, query_vec)
                    .map_err(|e| Error::invalid_input(e.to_string()))?
            }
            QueryInputKind::Int8 => {
                let query_vec = required_i8_list(&arguments, 2, "query_vector")?;
                if query_vec.is_empty() {
                    return Err(Error::invalid_input("query_vector must not be empty"));
                }
                let dim = query_vec.len();
                VectorBuffer::Int8 {
                    data: query_vec,
                    rows: 1,
                    dim,
                }
            }
            QueryInputKind::RawBytes => {
                let bytes = required_blob(&arguments, 2, "query_bytes")?;
                if bytes.is_empty() {
                    return Err(Error::invalid_input("query_bytes must not be empty"));
                }
                let dtype = match explicit_dtype.as_deref() {
                    Some(raw) => parse_bytes_dtype(raw)?,
                    None => infer_vector_dtype(&segments[0], &vector_column, KnowhereDType::Bin1)
                        .map_err(|e| Error::invalid_input(e.to_string()))?,
                };
                bytes_to_vector_buffer(bytes, dtype)?
            }
        };

        let base_schema = segments[0].schema();
        let base_column_count = base_schema.fields().len();
        let out_schema = local_search_output_schema(base_schema.as_ref(), None);
        let resolved_cols = arrow_schema_to_duckdb(context, out_schema.as_ref())?;
        let mut all_output_columns = Vec::with_capacity(resolved_cols.len());

        bind_handle.set_cardinality(top_k, false)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        for (name, logical) in resolved_cols {
            bind_handle.add_result_column(&name, &logical)?;
            all_output_columns.push(name);
        }

        Ok(LocalVectorSearchBindData {
            segments: Arc::new(segments),
            all_output_columns,
            base_column_count,
            vector_column,
            query,
            top_k,
            metric_type,
            search_params_json,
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
        Ok(Some(LocalVectorSearchGlobalState {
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
        Ok(Some(LocalVectorSearchLocalState { pinned_chunk: None }))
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
            .ok_or_else(|| Error::api_error("milvus_vector_search global state missing"))?;
        let local = local_state
            .ok_or_else(|| Error::api_error("milvus_vector_search local state missing"))?;

        if global.emitted.swap(true, Ordering::SeqCst) {
            local.pinned_chunk = None;
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let out_col_count = column_info.count()?;
        let mut requested_output_indices = Vec::with_capacity(out_col_count);
        let mut base_projection: Vec<String> = Vec::new();
        for pos in 0..out_col_count {
            let col_idx = column_info.get_column_index(pos)?;
            requested_output_indices.push(col_idx);
            if col_idx < bind_data.base_column_count {
                let name = &bind_data.all_output_columns[col_idx];
                if !base_projection.iter().any(|existing| existing == name) {
                    base_projection.push(name.clone());
                }
            }
        }

        let req = LocalVectorSearchRequest {
            vector_column: bind_data.vector_column.clone(),
            query: bind_data.query.clone(),
            top_k: bind_data.top_k,
            metric_type: bind_data.metric_type.clone(),
            search_params_json: bind_data.search_params_json.clone(),
            filter: bind_data.filter.clone(),
            apply_deletes: bind_data.apply_deletes,
            pk_column: bind_data.pk_column.clone(),
            ts_column: bind_data.ts_column.clone(),
            projection: Some(base_projection.clone()),
            use_index: bind_data.use_index,
        };

        let segments = Arc::clone(&bind_data.segments);
        let batch = block_on(async move { search_segments_local(&segments, &req).await })?;

        if batch.num_rows() == 0 {
            local.pinned_chunk = None;
            for col in 0..out_col_count {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let dist_col_idx = base_projection.len();
        let idx_used_col_idx = base_projection.len() + 1;
        let mut projected_fields = Vec::with_capacity(out_col_count);
        let mut projected_arrays = Vec::with_capacity(out_col_count);
        for &orig_col_idx in &requested_output_indices {
            let batch_col = if orig_col_idx < bind_data.base_column_count {
                let col_name = &bind_data.all_output_columns[orig_col_idx];
                base_projection
                    .iter()
                    .position(|n| n == col_name)
                    .ok_or_else(|| Error::api_error("projected column missing from search batch"))?
            } else if orig_col_idx == bind_data.base_column_count {
                dist_col_idx
            } else {
                idx_used_col_idx
            };
            projected_fields.push(batch.schema().field(batch_col).clone());
            projected_arrays.push(batch.column(batch_col).clone());
        }

        let aligned_batch = RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(projected_fields)),
            projected_arrays,
        )
        .map_err(|e| Error::api_error(format!("failed to project search result batch: {e}")))?;

        import_record_batch(context, &aligned_batch, output, &mut local.pinned_chunk)?;
        Ok(())
    }
}

fn required_i8_list(arguments: &BindArguments<'_>, index: usize, name: &str) -> Result<Vec<i8>> {
    let arg = arguments.arg(index)?;
    let val = arg
        .value()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must be a constant TINYINT[] list")))?;
    let children = val.children()?;
    let mut out = Vec::with_capacity(children.len());
    for child in children {
        if let Some(v) = child.get::<i8>()? {
            out.push(v);
        } else {
            return Err(Error::invalid_input(format!(
                "{name} elements must be non-NULL TINYINT values"
            )));
        }
    }
    Ok(out)
}

fn required_blob(arguments: &BindArguments<'_>, index: usize, name: &str) -> Result<Vec<u8>> {
    let arg = arguments.arg(index)?;
    let val = arg
        .value()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must be a constant BLOB")))?;
    let blob = val
        .get::<BlobValue>()?
        .ok_or_else(|| Error::invalid_input(format!("{name} must not be NULL")))?;
    Ok(blob.0.to_vec())
}

fn parse_bytes_dtype(raw: &str) -> Result<KnowhereDType> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "BIN1" | "BINARY" | "BINARYVECTOR" => Ok(KnowhereDType::Bin1),
        "FP16" | "FLOAT16" | "FLOAT16VECTOR" => Ok(KnowhereDType::Fp16),
        "BF16" | "BFLOAT16" | "BFLOAT16VECTOR" => Ok(KnowhereDType::Bf16),
        "FP32" | "FLOAT32" | "FLOATVECTOR" => Ok(KnowhereDType::Fp32),
        "INT8" | "INT8VECTOR" => Ok(KnowhereDType::Int8),
        other => Err(Error::invalid_input(format!(
            "unsupported dtype {other:?} (expected BIN1, FP16, BF16, FP32, or INT8)"
        ))),
    }
}

fn bytes_to_vector_buffer(bytes: Vec<u8>, dtype: KnowhereDType) -> Result<VectorBuffer> {
    match dtype {
        KnowhereDType::Bin1 => {
            let dim_bits = bytes.len() * 8;
            Ok(VectorBuffer::Bin1 {
                data: bytes,
                rows: 1,
                dim_bits,
            })
        }
        KnowhereDType::Fp16 => {
            if bytes.len() % 2 != 0 {
                return Err(Error::invalid_input(format!(
                    "FP16 query_bytes length {} must be even",
                    bytes.len()
                )));
            }
            let data: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let dim = data.len();
            Ok(VectorBuffer::Fp16 { data, rows: 1, dim })
        }
        KnowhereDType::Bf16 => {
            if bytes.len() % 2 != 0 {
                return Err(Error::invalid_input(format!(
                    "BF16 query_bytes length {} must be even",
                    bytes.len()
                )));
            }
            let data: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let dim = data.len();
            Ok(VectorBuffer::Bf16 { data, rows: 1, dim })
        }
        KnowhereDType::Fp32 => {
            if bytes.len() % 4 != 0 {
                return Err(Error::invalid_input(format!(
                    "FP32 query_bytes length {} must be divisible by 4",
                    bytes.len()
                )));
            }
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let dim = data.len();
            Ok(VectorBuffer::Fp32 { data, rows: 1, dim })
        }
        KnowhereDType::Int8 => {
            let data: Vec<i8> = bytes.into_iter().map(|b| b as i8).collect();
            let dim = data.len();
            Ok(VectorBuffer::Int8 { data, rows: 1, dim })
        }
    }
}

fn add_common_vector_search_named_params(sig: SignatureBuilder) -> SignatureBuilder {
    sig.param(
        FunctionParameter::with_default::<i64>("top_k", 10).kind(FunctionParameterKind::Named),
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
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    TableFunctionBuilder::new(
        "milvus_index_info",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("segment_path"))
            .param(
                FunctionParameter::with_default::<i64>("manifest_ver", 1)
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
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example(
                        "inspect published segment indexes",
                        "SELECT * FROM milvus_index_info('/path/to/segment')",
                    )
                    .description(
                        "List StorageV3 segment-rooted _index and _stats/text_index artifacts from _metadata/manifest-<ver>.avro.",
                    ),
            ),
        IndexInfoFunction,
    )
    .register(extension)?;

    let float_list_ty = List::<f32>::logical_type(extension)?;
    TableFunctionBuilder::new(
        "milvus_vector_search",
        add_common_vector_search_named_params(
            SignatureBuilder::new()
                .param(FunctionParameter::new::<String>("path"))
                .param(FunctionParameter::new::<String>("vector_column"))
                .param(FunctionParameter::with_type("query_vector", float_list_ty)),
        )
        .documentation(
            FunctionDocumentationBuilder::new()
                .add_category("milvus")
                .add_example(
                    "in-process Knowhere ANN search (FP32 / auto FP16 / auto BF16)",
                    "SELECT id, _distance, _index_used FROM milvus_vector_search('/path/to/snapshot.json', 'embedding', [1.0, 2.0, 3.0, 4.0], top_k := 5)",
                )
                .description(
                    "Execute in-process Knowhere ANN search (FP32, auto-quantized FP16/BF16) on Milvus StorageV3 segments or snapshots.",
                ),
        ),
        LocalVectorSearchFunction {
            input_kind: QueryInputKind::FloatAuto,
        },
    )
    .with_projection_pushdown(true)
    .register(extension)?;

    let i8_list_ty = List::<i8>::logical_type(extension)?;
    TableFunctionBuilder::new(
        "milvus_vector_search_int8",
        add_common_vector_search_named_params(
            SignatureBuilder::new()
                .param(FunctionParameter::new::<String>("path"))
                .param(FunctionParameter::new::<String>("vector_column"))
                .param(FunctionParameter::with_type("query_vector", i8_list_ty)),
        )
        .documentation(
            FunctionDocumentationBuilder::new()
                .add_category("milvus")
                .add_example(
                    "in-process Knowhere INT8 vector search",
                    "SELECT id, _distance, _index_used FROM milvus_vector_search_int8('/path/to/snapshot.json', 'i8_vec', [1::TINYINT, -2::TINYINT, 3::TINYINT, 4::TINYINT], top_k := 5)",
                )
                .description(
                    "Execute in-process Knowhere ANN search on Milvus Int8Vector columns (HNSW / IVF / brute-force).",
                ),
        ),
        LocalVectorSearchFunction {
            input_kind: QueryInputKind::Int8,
        },
    )
    .with_projection_pushdown(true)
    .register(extension)?;

    let blob_ty = BlobValue::logical_type(extension)?;
    TableFunctionBuilder::new(
        "milvus_vector_search_bytes",
        add_common_vector_search_named_params(
            SignatureBuilder::new()
                .param(FunctionParameter::new::<String>("path"))
                .param(FunctionParameter::new::<String>("vector_column"))
                .param(FunctionParameter::with_type("query_bytes", blob_ty))
                .param(
                    FunctionParameter::with_default::<String>("dtype", String::new())
                        .kind(FunctionParameterKind::Named),
                ),
        )
        .documentation(
            FunctionDocumentationBuilder::new()
                .add_category("milvus")
                .add_example(
                    "in-process Knowhere BinaryVector / FP16 / BF16 raw-byte search",
                    "SELECT id, _distance, _index_used FROM milvus_vector_search_bytes('/path/to/snapshot.json', 'bin_vec', '\\xFF\\x00'::BLOB, top_k := 5)",
                )
                .description(
                    "Execute in-process Knowhere ANN search on BinaryVector (BIN1), Float16Vector (FP16), or BFloat16Vector (BF16) raw bytes.",
                ),
        ),
        LocalVectorSearchFunction {
            input_kind: QueryInputKind::RawBytes,
        },
    )
    .with_projection_pushdown(true)
    .register(extension)?;

    Ok(())
}
