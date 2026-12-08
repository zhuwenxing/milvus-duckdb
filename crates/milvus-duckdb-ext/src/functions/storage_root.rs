//! Direct Milvus 3.0 Storage Root (`bucket` + `rootPath`) DuckDB 2.0.1 table functions —
//! **ZERO Snapshot required!**
//!
//! - `milvus_storage_collections(root_uri, ...)` — discover all StorageV3 collections
//!   present under `{bucket}/{rootPath}/insert_log/<collection_id>/...`.
//! - `milvus_storage_scan(root_uri, collection_id := 0, collection := '', ...)` —
//!   parallel (`claim_batch`) StorageV3 scan directly from `{bucket}/{rootPath}` with
//!   DuckDB 2.0 Filter/Projection Pushdown, Vortex ZoneMap, Tantivy `INVERTED` pruning,
//!   and L0 + `_delta` tombstones.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};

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
    DiscoveredCollection, EtcdMetaConfig, MilvusRestConfig, StorageCollectionTarget,
    StorageRootResolver,
};

use crate::arrow_bridge::set_column_size;
use crate::functions::manifest_info::{
    optional_bool, optional_i64, optional_string, required_string,
};
use crate::functions::scan::{
    MultiSegmentBindData, MultiSegmentGlobalState, MultiSegmentLocalState, add_s3_params,
    bind_collection_snapshot, extract_storage_options, init_multi_global, init_multi_local,
    multi_claim_batch, multi_exec, multi_max_threads, multi_progress, multi_pushdown,
};
use crate::runtime::block_on;

// ===========================================================================
// 1. milvus_storage_collections(root_uri, ...)
// ===========================================================================

struct StorageCollectionsFunction;

struct CollectionsBindData {
    rows: Vec<DiscoveredCollection>,
}

struct CollectionsGlobalState {
    emitted: AtomicBool,
}

impl TableFunctionCallbacks for StorageCollectionsFunction {
    type BindData = CollectionsBindData;
    type GlobalState = CollectionsGlobalState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let root_uri = required_string(&arguments, 0, "root_uri")?;
        let milvus_endpoint = optional_string(&arguments, 1, "milvus_endpoint")?;
        let db_name =
            optional_string(&arguments, 2, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 3, "token")?;
        let storage_opts = extract_storage_options(&arguments, 4)?;
        let etcd_endpoints = optional_string(&arguments, 9, "etcd_endpoints")?;
        let etcd_root_path = optional_string(&arguments, 10, "etcd_root_path")?;
        let etcd_username = optional_string(&arguments, 11, "etcd_username")?;
        let etcd_password = optional_string(&arguments, 12, "etcd_password")?;

        let etcd_meta = match etcd_endpoints {
            Some(eps) => Some(
                EtcdMetaConfig::from_csv(&eps)
                    .map_err(|e| Error::api_error(e.to_string()))?
                    .with_root_path(etcd_root_path)
                    .with_db(&db_name)
                    .with_auth(etcd_username, etcd_password),
            ),
            None => None,
        };
        let milvus_meta = milvus_endpoint.map(|ep| {
            MilvusRestConfig::new(ep)
                .with_db(db_name)
                .with_token(token)
        });

        let rows = block_on(async move {
            StorageRootResolver::list_collections_with_etcd(
                &root_uri,
                &storage_opts,
                etcd_meta.as_ref(),
                milvus_meta.as_ref(),
            )
            .await
        })?;

        bind_handle.set_cardinality(rows.len(), true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("collection_id", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("collection_name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("segment_count", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("delta_log_count", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("max_manifest_version", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("has_schema", &bool::logical_type(context)?)?;
        bind_handle.add_result_column("schema_source", &String::logical_type(context)?)?;

        Ok(CollectionsBindData { rows })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(CollectionsGlobalState {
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
            .ok_or_else(|| Error::api_error("milvus_storage_collections global state missing"))?;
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
                w.set(i, &r.collection_id)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, r.collection_name.as_str())?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(2)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                let c = r.segment_count as i64;
                w.set(i, &c)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(3)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                let c = r.delta_log_count as i64;
                w.set(i, &c)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(4)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, &r.max_manifest_version)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<bool>(5)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, &r.has_schema)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(6)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, r.schema_source)?;
            }
        }
        Ok(())
    }
}

// ===========================================================================
// 2. milvus_storage_scan(root_uri, collection_id := 0, collection := '', ...)
// ===========================================================================

struct StorageScanFunction;

impl TableFunctionCallbacks for StorageScanFunction {
    type BindData = MultiSegmentBindData;
    type GlobalState = MultiSegmentGlobalState;
    type LocalState = MultiSegmentLocalState;

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let root_uri = required_string(&arguments, 0, "root_uri")?;
        let collection_id = optional_i64(&arguments, 1, "collection_id", 0)?;
        let collection = optional_string(&arguments, 2, "collection")?;
        let milvus_endpoint = optional_string(&arguments, 3, "milvus_endpoint")?;
        let db_name =
            optional_string(&arguments, 4, "db_name")?.unwrap_or_else(|| "default".into());
        let token = optional_string(&arguments, 5, "token")?;
        let apply_deletes = optional_bool(&arguments, 6, "apply_deletes", true)?;
        let include_system = optional_bool(&arguments, 7, "include_system", false)?;
        let pk_column = optional_string(&arguments, 8, "pk_column")?;
        let ts_column = optional_string(&arguments, 9, "ts_column")?;
        let storage_opts = extract_storage_options(&arguments, 10)?;
        let etcd_endpoints = optional_string(&arguments, 15, "etcd_endpoints")?;
        let etcd_root_path = optional_string(&arguments, 16, "etcd_root_path")?;
        let etcd_username = optional_string(&arguments, 17, "etcd_username")?;
        let etcd_password = optional_string(&arguments, 18, "etcd_password")?;

        let target = if collection_id > 0 {
            StorageCollectionTarget::ById(collection_id)
        } else if let Some(name) = collection {
            StorageCollectionTarget::ByName(name)
        } else {
            StorageCollectionTarget::Auto
        };
        let etcd_meta = match etcd_endpoints {
            Some(eps) => Some(
                EtcdMetaConfig::from_csv(&eps)
                    .map_err(|e| Error::api_error(e.to_string()))?
                    .with_root_path(etcd_root_path)
                    .with_db(&db_name)
                    .with_auth(etcd_username, etcd_password),
            ),
            None => None,
        };
        let milvus_meta = milvus_endpoint.map(|ep| {
            MilvusRestConfig::new(ep)
                .with_db(db_name)
                .with_token(token)
        });

        let (client, snapshot) = block_on(async move {
            StorageRootResolver::resolve_collection_with_etcd(
                &root_uri,
                target,
                &storage_opts,
                etcd_meta.as_ref(),
                milvus_meta.as_ref(),
            )
            .await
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

impl TableClaimBatchCallbacks for StorageScanFunction {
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

impl TableFilterPushdownCallbacks for StorageScanFunction {
    fn pushdown_filter(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        pushdown: PushdownData<'_>,
    ) -> Result<()> {
        multi_pushdown(bind_data, pushdown)
    }
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    let list_sig = add_s3_params(
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("root_uri"))
            .param(
                FunctionParameter::with_default::<String>("milvus_endpoint", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("db_name", "default".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("token", String::new())
                    .kind(FunctionParameterKind::Named),
            ),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_endpoints", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_root_path", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_username", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_password", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .documentation(
        FunctionDocumentationBuilder::new()
            .add_category("milvus")
            .description(
                "Discover all Milvus 3.0 StorageV3 collections directly under a storage bucket/rootPath \
                 (e.g. 's3://bucket/files') without creating any Snapshot.",
            )
            .add_example(
                "list collections in storage rootPath",
                "SELECT * FROM milvus_storage_collections('s3://my-bucket/files', s3_endpoint := 'http://minio:9000', s3_allow_http := true)",
            ),
    );
    TableFunctionBuilder::new("milvus_storage_collections", list_sig, StorageCollectionsFunction)
        .register(extension)?;

    let scan_sig = add_s3_params(
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("root_uri"))
            .param(
                FunctionParameter::with_default::<i64>("collection_id", 0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("collection", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("milvus_endpoint", String::new())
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
    .param(
        FunctionParameter::with_default::<String>("etcd_endpoints", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_root_path", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_username", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .param(
        FunctionParameter::with_default::<String>("etcd_password", String::new())
            .kind(FunctionParameterKind::Named),
    )
    .documentation(
        FunctionDocumentationBuilder::new()
            .add_category("milvus")
            .description(
                "Direct parallel StorageV3 scan from a Milvus bucket/rootPath (e.g. 's3://bucket/files') \
                 without requiring a Snapshot JSON. Automatically selects latest manifest versions, \
                 applies L0/_delta tombstones, and supports DuckDB 2.0 filter/projection pushdown.",
            )
            .add_example(
                "direct bucket/rootPath scan",
                "SELECT category, count(*) FROM milvus_storage_scan('s3://my-bucket/files', collection_id := 470979690969284654) GROUP BY category",
            ),
    );

    TableFunctionBuilder::new("milvus_storage_scan", scan_sig, StorageScanFunction)
        .with_projection_pushdown(true)
        .with_filter_pushdown()
        .with_claim_batch()
        .with_progress()
        .register(extension)?;

    Ok(())
}
