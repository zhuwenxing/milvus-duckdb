//! `milvus_live_scan(endpoint, collection, ...)` — On-Demand cold-tier QueryNode
//! entry point for live Milvus 3.0 clusters.
//!
//! Acquires an RAII GC-protection pin via Milvus 3.0 REST v2 (`create`/`pin`/`describe`),
//! bypasses QueryNodes entirely to scan StorageV3 Vortex+Parquet segments in parallel
//! across DuckDB threads (`claim_batch` + Filter/Projection Pushdown), and releases
//! the pin (+ drops ephemeral snapshot) when the query completes or cancels.

use std::num::NonZeroUsize;

use duckdb_neo::bind_arguments::BindArguments;
use duckdb_neo::connection::Context;
use duckdb_neo::data_chunk::DataChunk;
use duckdb_neo::extension::Extension;
use duckdb_neo::signature::{
    FunctionDocumentationBuilder, FunctionParameter, FunctionParameterKind, SignatureBuilder,
};
use duckdb_neo::table_function::{
    BindFunctionHandle, ExecColumnInfo, InitColumnData, PushdownData, TableClaimBatchCallbacks,
    TableFilterPushdownCallbacks, TableFunctionBuilder, TableFunctionCallbacks,
};
use duckdb_neo::Result;
use milvus_reader_core::{LiveMilvusConfig, LiveMilvusResolver, SnapshotLease};

use crate::functions::manifest_info::{
    optional_bool, optional_i64, optional_string, required_string,
};
use crate::functions::scan::{
    MultiSegmentBindData, MultiSegmentGlobalState, MultiSegmentLocalState, add_s3_params,
    bind_collection_snapshot, extract_storage_options, init_multi_global, init_multi_local,
    multi_claim_batch, multi_exec, multi_max_threads, multi_progress, multi_pushdown,
};
use crate::runtime::block_on;

struct LiveScanFunction;

struct LiveBindData {
    inner: MultiSegmentBindData,
    /// Held for the entire DuckDB query lifetime; Drop unpins & cleans up ephemeral snapshot.
    _lease: SnapshotLease,
}

impl TableFunctionCallbacks for LiveScanFunction {
    type BindData = LiveBindData;
    type GlobalState = MultiSegmentGlobalState;
    type LocalState = MultiSegmentLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let endpoint = required_string(&arguments, 0, "endpoint")?;
        let collection = required_string(&arguments, 1, "collection")?;
        let db_name = optional_string(&arguments, 2, "db_name")?.unwrap_or_else(|| "default".into());
        let snapshot_name = optional_string(&arguments, 3, "snapshot_name")?;
        let token = optional_string(&arguments, 4, "token")?;
        let ttl_seconds = optional_i64(&arguments, 5, "ttl_seconds", 300)?;
        let apply_deletes = optional_bool(&arguments, 6, "apply_deletes", true)?;
        let include_system = optional_bool(&arguments, 7, "include_system", false)?;
        let pk_column = optional_string(&arguments, 8, "pk_column")?;
        let ts_column = optional_string(&arguments, 9, "ts_column")?;
        let storage_opts = extract_storage_options(&arguments, 10)?;

        let cfg = LiveMilvusConfig {
            endpoint,
            db_name,
            collection_name: collection,
            snapshot_name,
            token,
            ttl_seconds,
        };

        let (client, snapshot, lease) = block_on(async move {
            LiveMilvusResolver::resolve_with_lease(&cfg, &storage_opts).await
        })?;

        let inner = bind_collection_snapshot(
            context,
            client,
            snapshot,
            apply_deletes,
            include_system,
            pk_column,
            ts_column,
            bind_handle,
        )?;

        Ok(LiveBindData {
            inner,
            _lease: lease,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        init_multi_global(&bind_data.inner)
    }

    fn max_threads(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _global_state: Option<&Self::GlobalState>,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<NonZeroUsize>> {
        multi_max_threads(&bind_data.inner)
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
        multi_exec(context, &bind_data.inner, local_state, global_state, output, column_info)
    }
}

impl TableClaimBatchCallbacks for LiveScanFunction {
    fn claim_batch(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
    ) -> Result<bool> {
        multi_claim_batch(&bind_data.inner, local_state, global_state)
    }
}

impl TableFilterPushdownCallbacks for LiveScanFunction {
    fn pushdown_filter(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        pushdown_data: PushdownData<'_>,
    ) -> Result<()> {
        multi_pushdown(&bind_data.inner, pushdown_data)
    }
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    let sig = add_s3_params(
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("endpoint"))
            .param(FunctionParameter::new::<String>("collection"))
            .param(
                FunctionParameter::with_default::<String>("db_name", "default".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("snapshot_name", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("token", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("ttl_seconds", 300)
                    .kind(FunctionParameterKind::Named),
            )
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
                "On-demand cold-tier scan of a live Milvus 3.0 collection (flushed/sealed data). \
                 Acquires a GC-pinned snapshot via Milvus REST v2, bypasses QueryNodes to read \
                 StorageV3 Vortex+Parquet directly in parallel, and auto-releases the lease on drop.",
            )
            .add_example(
                "scan a live Milvus 3.0 collection without LoadCollection",
                "SELECT count(*) FROM milvus_live_scan('http://milvus:19530', 'products', s3_endpoint := 'http://minio:9000', s3_allow_http := true)",
            ),
    );

    TableFunctionBuilder::new("milvus_live_scan", sig, LiveScanFunction)
        .with_projection_pushdown(true)
        .with_filter_pushdown()
        .with_claim_batch()
        .with_progress()
        .register(extension)?;

    Ok(())
}
