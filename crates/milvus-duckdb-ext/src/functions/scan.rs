//! `milvus_scan` & `milvus_snapshot_info` — parallel multi-segment Milvus 3.0
//! Snapshot OCF (format >= 6, StorageV3) table functions with:
//! - Multi-threaded `TableClaimBatchCallbacks` (`claim_batch`) across segments
//! - DuckDB 2.0 `TableFilterPushdownCallbacks` -> Vortex ZoneMap + Two-Phase Late Materialization
//! - Projection pushdown + progress reporting + S3 `StorageOptions` parameters.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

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
    TableClaimBatchCallbacks, TableFilterPushdownCallbacks, TableFunctionBuilder,
    TableFunctionCallbacks,
};
use duckdb_neo::{DuckDBType, Error, Result};
use milvus_reader_core::{
    CollectionSnapshot, DEFAULT_BATCH_SIZE, FilterExpr, SegmentScanOptions, SegmentSplit,
    SnapshotOcfResolver, StorageClient, StorageOptions, StorageV3Manifest, TwoPhaseSegmentReader,
};

use crate::arrow_bridge::{arrow_schema_to_duckdb, import_record_batch, set_column_size};
use crate::functions::manifest_info::{optional_bool, optional_string, required_string};
use crate::pushdown::extract_pushdown_filter;
use crate::runtime::block_on;

// ---------------------------------------------------------------------------
// Shared helper for S3/object-store named parameters
// ---------------------------------------------------------------------------

pub(crate) fn extract_storage_options(
    arguments: &BindArguments<'_>,
    base_idx: usize,
) -> Result<StorageOptions> {
    Ok(StorageOptions {
        endpoint: optional_string(arguments, base_idx, "s3_endpoint")?,
        region: optional_string(arguments, base_idx + 1, "s3_region")?,
        access_key_id: optional_string(arguments, base_idx + 2, "s3_access_key")?,
        secret_access_key: optional_string(arguments, base_idx + 3, "s3_secret_key")?,
        session_token: None,
        allow_http: optional_bool(arguments, base_idx + 4, "s3_allow_http", false)?,
        virtual_hosted_style: false,
    })
}

// ---------------------------------------------------------------------------
// Reusable multi-segment parallel scan engine (used by both milvus_scan and milvus_live_scan)
// ---------------------------------------------------------------------------

pub(crate) struct MultiSegmentBindData {
    pub(crate) client: StorageClient,
    pub(crate) snapshot: CollectionSnapshot,
    pub(crate) column_names: Vec<String>,
    pub(crate) apply_deletes: bool,
    pub(crate) include_system: bool,
    pub(crate) pk_column: Option<String>,
    pub(crate) ts_column: Option<String>,
    pub(crate) pushed_filter: Mutex<Option<FilterExpr>>,
}

pub(crate) struct MultiSegmentGlobalState {
    next_split: AtomicUsize,
    rows_done: AtomicU64,
    estimated_rows: u64,
}

pub(crate) struct MultiSegmentLocalState {
    claimed_split: Option<usize>,
    batches: Option<std::vec::IntoIter<RecordBatch>>,
    pinned_chunk: Option<DataChunk<'static>>,
}

pub(crate) fn bind_collection_snapshot(
    context: &Context,
    client: StorageClient,
    snapshot: CollectionSnapshot,
    apply_deletes: bool,
    include_system: bool,
    explicit_pk: Option<String>,
    explicit_ts: Option<String>,
    bind_handle: BindFunctionHandle<'_>,
) -> Result<MultiSegmentBindData> {
    if snapshot.segments.is_empty() {
        return Err(Error::invalid_input(
            "snapshot contains zero sealed StorageV3 segments; cannot infer Arrow schema",
        ));
    }

    // Probe logical schema from the first segment's manifest + CollectionSchema (zero rows decoded).
    let first = &snapshot.segments[0];
    let first_base = first.manifest_base_path.clone();
    let first_ver = first.manifest_version;
    let probe_client = client.clone();
    let probe_schema = snapshot.schema.clone();
    let schema = block_on(async move {
        let manifest = StorageV3Manifest::load(&probe_client, &first_base, first_ver).await?;
        let reader = TwoPhaseSegmentReader::open_with_schema(
            &probe_client,
            manifest,
            &[],
            probe_schema.as_ref(),
            include_system,
        )
        .await?;
        Ok(reader.schema())
    })?;

    let resolved_cols = arrow_schema_to_duckdb(context, schema.as_ref())?;
    let mut column_names = Vec::with_capacity(resolved_cols.len());
    bind_handle.set_cardinality(snapshot.estimated_rows() as usize, false)?;
    bind_handle.set_order(OrderPreservation::None)?;
    for (name, logical) in resolved_cols {
        bind_handle.add_result_column(&name, &logical)?;
        column_names.push(name);
    }

    let pk_column = explicit_pk.or_else(|| snapshot.pk_column.clone());
    let ts_column = explicit_ts.or_else(|| snapshot.ts_column.clone());

    Ok(MultiSegmentBindData {
        client,
        snapshot,
        column_names,
        apply_deletes,
        include_system,
        pk_column,
        ts_column,
        pushed_filter: Mutex::new(None),
    })
}

pub(crate) fn init_multi_global(
    bind_data: &MultiSegmentBindData,
) -> Result<Option<MultiSegmentGlobalState>> {
    Ok(Some(MultiSegmentGlobalState {
        next_split: AtomicUsize::new(0),
        rows_done: AtomicU64::new(0),
        estimated_rows: bind_data.snapshot.estimated_rows(),
    }))
}

pub(crate) fn multi_max_threads(
    bind_data: &MultiSegmentBindData,
) -> Result<Option<NonZeroUsize>> {
    Ok(NonZeroUsize::new(bind_data.snapshot.segments.len()))
}

pub(crate) fn init_multi_local() -> Result<Option<MultiSegmentLocalState>> {
    Ok(Some(MultiSegmentLocalState {
        claimed_split: None,
        batches: None,
        pinned_chunk: None,
    }))
}

pub(crate) fn multi_progress(
    global_state: Option<&MultiSegmentGlobalState>,
) -> Result<Option<f64>> {
    let Some(g) = global_state else {
        return Ok(None);
    };
    if g.estimated_rows == 0 {
        return Ok(None);
    }
    let done = g.rows_done.load(Ordering::Relaxed);
    Ok(Some((done as f64 / g.estimated_rows as f64).min(1.0)))
}

pub(crate) fn multi_claim_batch(
    bind_data: &MultiSegmentBindData,
    local_state: Option<&mut MultiSegmentLocalState>,
    global_state: Option<&MultiSegmentGlobalState>,
) -> Result<bool> {
    let local = local_state.ok_or_else(|| Error::api_error("scan local state missing"))?;
    let global = global_state.ok_or_else(|| Error::api_error("scan global state missing"))?;
    let idx = global.next_split.fetch_add(1, Ordering::SeqCst);
    if idx >= bind_data.snapshot.segments.len() {
        local.claimed_split = None;
        local.batches = None;
        return Ok(false);
    }
    local.claimed_split = Some(idx);
    local.batches = None;
    Ok(true)
}

pub(crate) fn multi_exec(
    context: &Context,
    bind_data: &MultiSegmentBindData,
    local_state: Option<&mut MultiSegmentLocalState>,
    global_state: Option<&MultiSegmentGlobalState>,
    output: &mut DataChunk<'_>,
    column_info: ExecColumnInfo<'_>,
) -> Result<()> {
    let local = local_state.ok_or_else(|| Error::api_error("scan local state missing"))?;
    let global = global_state.ok_or_else(|| Error::api_error("scan global state missing"))?;

    let Some(split_idx) = local
        .claimed_split
        .filter(|&i| i < bind_data.snapshot.segments.len())
    else {
        local.pinned_chunk = None;
        for pos in 0..column_info.count()? {
            set_column_size(output, pos, 0)?;
        }
        return Ok(());
    };

    if local.batches.is_none() {
        let col_count = column_info.count()?;
        let mut projected = Vec::with_capacity(col_count);
        for pos in 0..col_count {
            let idx = column_info.get_column_index(pos)?;
            projected.push(bind_data.column_names[idx].clone());
        }

        let split: &SegmentSplit = &bind_data.snapshot.segments[split_idx];
        let mut extra_deltas = split.segment_deltalogs.clone();
        extra_deltas.extend(bind_data.snapshot.collection_l0_deltalogs.iter().cloned());

        let pushed_filter = bind_data
            .pushed_filter
            .lock()
            .map_err(|_| Error::api_error("pushed_filter mutex poisoned"))?
            .clone();

        let client = bind_data.client.clone();
        let base_path = split.manifest_base_path.clone();
        let manifest_ver = split.manifest_version;
        let snapshot_indexes = split.snapshot_indexes.clone();
        let milvus_schema = bind_data.snapshot.schema.clone();
        let include_system = bind_data.include_system;
        let opts = SegmentScanOptions {
            projection: Some(projected),
            filter: pushed_filter,
            apply_deletes: bind_data.apply_deletes,
            pk_column: bind_data.pk_column.clone(),
            ts_column: bind_data.ts_column.clone(),
            batch_size: DEFAULT_BATCH_SIZE,
        };

        let (batches, _stats) = block_on(async move {
            let mut manifest = StorageV3Manifest::load(&client, &base_path, manifest_ver).await?;
            manifest.merge_external_indexes(&snapshot_indexes);
            let reader = TwoPhaseSegmentReader::open_with_schema(
                &client,
                manifest,
                &extra_deltas,
                milvus_schema.as_ref(),
                include_system,
            )
            .await?;
            reader.scan(&opts).await
        })?;
        local.batches = Some(batches.into_iter());
    }

    let iter = local.batches.as_mut().expect("initialized above");
    if let Some(batch) = iter.next() {
        let rows = batch.num_rows() as u64;
        import_record_batch(context, &batch, output, &mut local.pinned_chunk)?;
        global.rows_done.fetch_add(rows, Ordering::Relaxed);
    } else {
        local.pinned_chunk = None;
        for pos in 0..column_info.count()? {
            set_column_size(output, pos, 0)?;
        }
    }
    Ok(())
}

pub(crate) fn multi_pushdown(
    bind_data: &MultiSegmentBindData,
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

// ---------------------------------------------------------------------------
// milvus_scan(snapshot_metadata_path, ...)
// ---------------------------------------------------------------------------

struct SnapshotScanFunction;

impl TableFunctionCallbacks for SnapshotScanFunction {
    type BindData = MultiSegmentBindData;
    type GlobalState = MultiSegmentGlobalState;
    type LocalState = MultiSegmentLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let snapshot_path = required_string(&arguments, 0, "snapshot_path")?;
        let apply_deletes = optional_bool(&arguments, 1, "apply_deletes", true)?;
        let include_system = optional_bool(&arguments, 2, "include_system", false)?;
        let pk_column = optional_string(&arguments, 3, "pk_column")?;
        let ts_column = optional_string(&arguments, 4, "ts_column")?;
        let storage_opts = extract_storage_options(&arguments, 5)?;

        let (client, snapshot) = block_on(async move {
            SnapshotOcfResolver::load_from_metadata_uri(&snapshot_path, &storage_opts).await
        })?;

        bind_collection_snapshot(
            context,
            client,
            snapshot,
            apply_deletes,
            include_system,
            pk_column,
            ts_column,
            bind_handle,
        )
    }

    fn init_global_state(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        init_multi_global(bind_data)
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        multi_max_threads(bind_data)
    }

    fn init_local_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::LocalState>> {
        init_multi_local()
    }

    fn progress(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<Option<f64>> {
        multi_progress(global_state)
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
        multi_exec(context, bind_data, local_state, global_state, output, column_info)
    }
}

impl TableClaimBatchCallbacks for SnapshotScanFunction {
    fn claim_batch(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool> {
        multi_claim_batch(bind_data, local_state, global_state)
    }
}

impl TableFilterPushdownCallbacks for SnapshotScanFunction {
    fn pushdown_filter(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()> {
        multi_pushdown(bind_data, pushdown_data)
    }
}

// ---------------------------------------------------------------------------
// milvus_snapshot_info(snapshot_metadata_path, ...) — metadata-only inspection
// ---------------------------------------------------------------------------

struct SnapshotInfoFunction;

struct SnapshotInfoBind {
    snapshot: CollectionSnapshot,
}

struct SnapshotInfoGlobal {
    emitted: AtomicBool,
}

impl TableFunctionCallbacks for SnapshotInfoFunction {
    type BindData = SnapshotInfoBind;
    type GlobalState = SnapshotInfoGlobal;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let snapshot_path = required_string(&arguments, 0, "snapshot_path")?;
        let storage_opts = extract_storage_options(&arguments, 1)?;
        let (_client, snapshot) = block_on(async move {
            SnapshotOcfResolver::load_from_metadata_uri(&snapshot_path, &storage_opts).await
        })?;

        bind_handle.set_cardinality(snapshot.segments.len(), true)?;
        bind_handle.set_order(OrderPreservation::None)?;
        bind_handle.add_result_column("collection_name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("segment_id", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("partition_id", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("num_rows", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("manifest_version", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("manifest_base_path", &String::logical_type(context)?)?;
        bind_handle.add_result_column("l0_delta_count", &i64::logical_type(context)?)?;

        Ok(SnapshotInfoBind { snapshot })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SnapshotInfoGlobal {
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
            .ok_or_else(|| Error::api_error("snapshot_info global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.snapshot.segments.is_empty() {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }

        let segs = &bind_data.snapshot.segments;
        let n = segs.len();
        let l0_cnt = bind_data.snapshot.collection_l0_deltalogs.len() as i64;
        let coll = bind_data.snapshot.collection_name.as_str();

        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for i in 0..n {
                w.set(i, coll)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(1)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, s) in segs.iter().enumerate() {
                w.set(i, &s.segment_id)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(2)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, s) in segs.iter().enumerate() {
                w.set(i, &s.partition_id)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(3)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, s) in segs.iter().enumerate() {
                let rows = s.num_rows as i64;
                w.set(i, &rows)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(4)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, s) in segs.iter().enumerate() {
                w.set(i, &s.manifest_version)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(5)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, s) in segs.iter().enumerate() {
                w.set(i, s.manifest_base_path.as_str())?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(6)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for i in 0..n {
                w.set(i, &l0_cnt)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn add_s3_params(sig: SignatureBuilder) -> SignatureBuilder {
    sig.param(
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
    let scan_sig = add_s3_params(
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("snapshot_path"))
            .param(
                FunctionParameter::with_default::<bool>("apply_deletes", true)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("include_system", false)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("pk_column", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("ts_column", String::new())
                    .kind(FunctionParameterKind::Named),
            ),
    )
    .documentation(
        FunctionDocumentationBuilder::new()
            .add_category("milvus")
            .description(
                "Parallel multi-segment scan of a Milvus 3.0 Snapshot (format_version >= 6, \
                 StorageV3 Vortex + Parquet) with DuckDB 2.0 filter/projection pushdown and \
                 collection L0 + segment _delta tombstone replay.",
            )
            .add_example(
                "scan a Milvus 3.0 snapshot",
                "SELECT * FROM milvus_scan('s3://bucket/snapshots/100/metadata/1.json') WHERE id > 10",
            ),
    );

    TableFunctionBuilder::new("milvus_scan", scan_sig, SnapshotScanFunction)
        .with_projection_pushdown(true)
        .with_filter_pushdown()
        .with_claim_batch()
        .with_progress()
        .register(extension)?;

    let info_sig = add_s3_params(
        SignatureBuilder::new().param(FunctionParameter::new::<String>("snapshot_path")),
    )
    .documentation(
        FunctionDocumentationBuilder::new()
            .add_category("milvus")
            .description(
                "Inspect segments and L0 delete overlays in a Milvus 3.0 Snapshot OCF without \
                 reading data files.",
            ),
    );

    TableFunctionBuilder::new("milvus_snapshot_info", info_sig, SnapshotInfoFunction)
        .register(extension)?;

    Ok(())
}
