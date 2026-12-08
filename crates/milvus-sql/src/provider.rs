//! DataFusion 53 [`TableProvider`] & [`ExecutionPlan`] backed directly by
//! [`milvus_reader_core::TwoPhaseSegmentReader`] (Vortex v2 + Parquet 58 +
//! `t4` L2 cache + Tantivy scalar `INVERTED`/`NGRAM` + Tombstones).

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::{DataFusionError, Result as DfResult, ScalarValue};
use datafusion::datasource::{TableProvider, TableType};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, Operator, TableProviderFilterPushDown};
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use futures::{StreamExt, stream};
use milvus_reader_core::{
    CmpOp, EtcdMetaConfig, FilterExpr, LiteralValue, LiveMilvusConfig, LiveMilvusResolver,
    MilvusRestConfig, SegmentScanOptions, SnapshotLease, SnapshotOcfResolver, StorageClient,
    StorageCollectionTarget, StorageOptions, StorageRootResolver, StorageV3Manifest,
    TwoPhaseSegmentReader, is_insert_log_collection_uri,
};

/// Connection & table options for `CREATE EXTERNAL TABLE ... STORED AS MILVUS`.
#[derive(Debug, Clone)]
pub struct MilvusTableConfig {
    pub location: String,
    pub manifest_ver: i64,
    pub apply_deletes: bool,
    pub pk_column: Option<String>,
    pub ts_column: Option<String>,
    pub include_system: bool,
    pub token: Option<String>,
    pub snapshot_name: Option<String>,
    pub ttl_seconds: i64,
    /// Optional numeric Milvus collection ID when reading directly from `s3://bucket/rootPath`.
    pub collection_id: Option<i64>,
    /// Optional logical collection name when reading directly from `s3://bucket/rootPath`.
    pub collection_name: Option<String>,
    /// Optional Milvus REST v2 endpoint used ONLY for lightweight schema/ID metadata lookup
    /// when reading directly from `s3://bucket/rootPath` (never creates a Snapshot).
    pub milvus_endpoint: Option<String>,
    /// Optional Birdwatcher-protocol etcd v3 endpoints (comma-separated, e.g. `http://etcd:2379`)
    /// for 100% Proxy-free direct StorageV3 + Knowhere/Tantivy index reads.
    pub etcd_endpoints: Option<String>,
    /// Optional Milvus `etcd.rootPath` (auto-discovered from etcd if omitted).
    pub etcd_root_path: Option<String>,
    pub etcd_username: Option<String>,
    pub etcd_password: Option<String>,
    pub db_name: String,
    pub storage_options: StorageOptions,
}

impl MilvusTableConfig {
    pub fn etcd_meta_config(&self) -> DfResult<Option<EtcdMetaConfig>> {
        let Some(ref eps) = self.etcd_endpoints else {
            return Ok(None);
        };
        let cfg = EtcdMetaConfig::from_csv(eps)
            .map_err(|e| DataFusionError::External(Box::new(e)))?
            .with_root_path(self.etcd_root_path.clone())
            .with_db(&self.db_name)
            .with_auth(self.etcd_username.clone(), self.etcd_password.clone());
        Ok(Some(cfg))
    }

    pub fn from_location_and_options(
        location: impl Into<String>,
        options: &HashMap<String, String>,
    ) -> DfResult<Self> {
        let get = |k: &str| -> Option<String> {
            options
                .get(k)
                .or_else(|| options.get(&k.to_ascii_lowercase()))
                .filter(|v| !v.trim().is_empty())
                .cloned()
        };
        let get_bool = |k: &str, default: bool| -> bool {
            get(k)
                .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
                .unwrap_or(default)
        };
        let get_i64 = |k: &str, default: i64| -> i64 {
            get(k).and_then(|v| v.parse::<i64>().ok()).unwrap_or(default)
        };

        let storage_options = StorageOptions {
            endpoint: get("s3_endpoint").or_else(|| get("endpoint")),
            region: get("s3_region").or_else(|| get("region")),
            access_key_id: get("s3_access_key").or_else(|| get("access_key")),
            secret_access_key: get("s3_secret_key").or_else(|| get("secret_key")),
            allow_http: get_bool("s3_allow_http", false) || get_bool("allow_http", false),
            ..Default::default()
        };

        Ok(Self {
            location: location.into(),
            manifest_ver: get_i64("manifest_ver", 1),
            apply_deletes: get_bool("apply_deletes", true),
            pk_column: get("pk_column"),
            ts_column: get("ts_column"),
            include_system: get_bool("include_system", false),
            token: get("token"),
            snapshot_name: get("snapshot_name"),
            ttl_seconds: get_i64("ttl_seconds", 300),
            collection_id: get("collection_id").and_then(|s| s.parse::<i64>().ok()),
            collection_name: get("collection").or_else(|| get("collection_name")),
            milvus_endpoint: get("milvus_endpoint"),
            etcd_endpoints: get("etcd_endpoints").or_else(|| get("etcd_endpoint")),
            etcd_root_path: get("etcd_root_path"),
            etcd_username: get("etcd_username"),
            etcd_password: get("etcd_password"),
            db_name: get("db_name").unwrap_or_else(|| "default".into()),
            storage_options,
        })
    }
}

/// Live or Snapshot Milvus 3.0 table registered in DataFusion.
pub struct MilvusTableProvider {
    pub name: String,
    pub location: String,
    pub schema: SchemaRef,
    pub segments: Arc<Vec<TwoPhaseSegmentReader>>,
    pub pk_column: Option<String>,
    pub ts_column: Option<String>,
    pub apply_deletes: bool,
    /// Keeps any live Milvus GC-protection lease alive for the lifetime of the table.
    _lease: Option<Arc<SnapshotLease>>,
}

impl fmt::Debug for MilvusTableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MilvusTableProvider")
            .field("name", &self.name)
            .field("location", &self.location)
            .field("segments", &self.segments.len())
            .field("pk_column", &self.pk_column)
            .field("apply_deletes", &self.apply_deletes)
            .finish()
    }
}

impl MilvusTableProvider {
    /// Open a Milvus 3.0 table from:
    /// - a Snapshot OCF metadata URI (`*.json`)
    /// - a live Milvus 3.0 URI (`milvus://host:19530/db/collection` or `milvus+https://...`)
    /// - a single StorageV3 segment directory
    pub async fn open(name: impl Into<String>, cfg: &MilvusTableConfig) -> DfResult<Self> {
        let name = name.into();
        let location = cfg.location.trim().to_string();

        if location.starts_with("milvus://") || location.starts_with("milvus+https://") {
            let (endpoint, db_name, collection_name) = parse_milvus_uri(&location)?;
            let live_cfg = LiveMilvusConfig {
                endpoint,
                db_name,
                collection_name,
                snapshot_name: cfg.snapshot_name.clone(),
                token: cfg.token.clone(),
                ttl_seconds: cfg.ttl_seconds,
            };
            let (client, snapshot, lease) =
                LiveMilvusResolver::resolve_with_lease(&live_cfg, &cfg.storage_options)
                    .await
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
            let (readers, inferred_pk) =
                open_snapshot_readers(&client, &snapshot, cfg.pk_column.clone(), cfg.include_system)
                    .await?;
            let schema = readers
                .first()
                .map(|r| r.schema())
                .ok_or_else(|| DataFusionError::Execution("live Milvus collection has 0 segments".into()))?;
            return Ok(Self {
                name,
                location,
                schema,
                segments: Arc::new(readers),
                pk_column: inferred_pk,
                ts_column: cfg.ts_column.clone(),
                apply_deletes: cfg.apply_deletes,
                _lease: Some(Arc::new(lease)),
            });
        }

        if location.ends_with(".json") {
            let (client, snapshot) =
                SnapshotOcfResolver::load_from_metadata_uri(&location, &cfg.storage_options)
                    .await
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
            let (readers, inferred_pk) =
                open_snapshot_readers(&client, &snapshot, cfg.pk_column.clone(), cfg.include_system)
                    .await?;
            let schema = readers
                .first()
                .map(|r| r.schema())
                .ok_or_else(|| DataFusionError::Execution("Milvus snapshot has 0 segments".into()))?;
            return Ok(Self {
                name,
                location,
                schema,
                segments: Arc::new(readers),
                pk_column: inferred_pk,
                ts_column: cfg.ts_column.clone(),
                apply_deletes: cfg.apply_deletes,
                _lease: None,
            });
        }

        // Direct Milvus Storage Root (`s3://<bucket>/<rootPath>` with collection_id/collection,
        // `etcd_endpoints`, OR `.../insert_log/<collection_id>`) — ZERO Snapshot required!
        if cfg.collection_id.is_some()
            || cfg.collection_name.is_some()
            || cfg.etcd_endpoints.is_some()
            || is_insert_log_collection_uri(&location)
        {
            let target = if let Some(cid) = cfg.collection_id {
                StorageCollectionTarget::ById(cid)
            } else if let Some(ref cname) = cfg.collection_name {
                StorageCollectionTarget::ByName(cname.clone())
            } else {
                StorageCollectionTarget::Auto
            };
            let etcd_meta = cfg.etcd_meta_config()?;
            let milvus_meta = cfg.milvus_endpoint.as_ref().map(|ep| {
                MilvusRestConfig::new(ep)
                    .with_db(&cfg.db_name)
                    .with_token(cfg.token.clone())
            });
            let (client, snapshot) = StorageRootResolver::resolve_collection_with_etcd(
                &location,
                target,
                &cfg.storage_options,
                etcd_meta.as_ref(),
                milvus_meta.as_ref(),
            )
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
            return Self::from_resolved_snapshot(
                name,
                location,
                &client,
                &snapshot,
                cfg.pk_column.clone(),
                cfg.ts_column.clone(),
                cfg.apply_deletes,
                cfg.include_system,
            )
            .await;
        }

        // Single StorageV3 segment directory; if no _metadata/manifest-<ver>.avro exists directly,
        // automatically fall back to StorageRootResolver (e.g. `s3://bucket/files` with 1 collection).
        let client = StorageClient::open(&location, &cfg.storage_options)
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        if let Ok(manifest) = StorageV3Manifest::load(&client, "", cfg.manifest_ver).await {
            let reader = TwoPhaseSegmentReader::open(&client, manifest, &[])
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
            let schema = reader.schema();
            return Ok(Self {
                name,
                location,
                schema,
                segments: Arc::new(vec![reader]),
                pk_column: cfg.pk_column.clone(),
                ts_column: cfg.ts_column.clone(),
                apply_deletes: cfg.apply_deletes,
                _lease: None,
            });
        }

        let etcd_meta = cfg.etcd_meta_config()?;
        let milvus_meta = cfg.milvus_endpoint.as_ref().map(|ep| {
            MilvusRestConfig::new(ep)
                .with_db(&cfg.db_name)
                .with_token(cfg.token.clone())
        });
        let (root_client, snapshot) = StorageRootResolver::resolve_collection_with_etcd(
            &location,
            StorageCollectionTarget::Auto,
            &cfg.storage_options,
            etcd_meta.as_ref(),
            milvus_meta.as_ref(),
        )
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
        Self::from_resolved_snapshot(
            name,
            location,
            &root_client,
            &snapshot,
            cfg.pk_column.clone(),
            cfg.ts_column.clone(),
            cfg.apply_deletes,
            cfg.include_system,
        )
        .await
    }

    /// Construct a [`MilvusTableProvider`] directly from a resolved [`CollectionSnapshot`].
    #[allow(clippy::too_many_arguments)]
    pub async fn from_resolved_snapshot(
        name: String,
        location: String,
        client: &StorageClient,
        snapshot: &milvus_reader_core::CollectionSnapshot,
        pk_override: Option<String>,
        ts_column: Option<String>,
        apply_deletes: bool,
        include_system: bool,
    ) -> DfResult<Self> {
        let (readers, inferred_pk) =
            open_snapshot_readers(client, snapshot, pk_override, include_system).await?;
        let schema = readers
            .first()
            .map(|r| r.schema())
            .ok_or_else(|| DataFusionError::Execution("Milvus collection has 0 segments".into()))?;
        Ok(Self {
            name,
            location,
            schema,
            segments: Arc::new(readers),
            pk_column: inferred_pk,
            ts_column,
            apply_deletes,
            _lease: None,
        })
    }
}

async fn open_snapshot_readers(
    client: &StorageClient,
    snapshot: &milvus_reader_core::CollectionSnapshot,
    pk_override: Option<String>,
    include_system: bool,
) -> DfResult<(Vec<TwoPhaseSegmentReader>, Option<String>)> {
    let inferred_pk = pk_override.or_else(|| {
        snapshot
            .schema
            .as_ref()
            .and_then(|s| s.primary_key().map(|f| f.name.clone()))
    });
    let mut readers = Vec::with_capacity(snapshot.segments.len());
    for split in &snapshot.segments {
        let mut extra_deltas = split.segment_deltalogs.clone();
        extra_deltas.extend(snapshot.collection_l0_deltalogs.iter().cloned());
        let mut manifest =
            StorageV3Manifest::load(client, &split.manifest_base_path, split.manifest_version)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
        manifest.merge_external_indexes(&split.snapshot_indexes);
        let reader = TwoPhaseSegmentReader::open_with_schema(
            client,
            manifest,
            &extra_deltas,
            snapshot.schema.as_ref(),
            include_system,
        )
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;
        readers.push(reader);
    }
    Ok((readers, inferred_pk))
}

/// Parse `milvus://host:19530/db/collection` or `milvus://host:19530/collection`
/// (and `milvus+https://...`) into `(http_endpoint, db_name, collection_name)`.
pub fn parse_milvus_uri(uri: &str) -> DfResult<(String, String, String)> {
    let (scheme, rest) = if let Some(r) = uri.strip_prefix("milvus+https://") {
        ("https", r)
    } else if let Some(r) = uri.strip_prefix("milvus://") {
        ("http", r)
    } else {
        return Err(DataFusionError::Plan(format!(
            "invalid milvus URI {uri:?}: expected milvus://host:port/[db/]collection"
        )));
    };
    let mut parts = rest.splitn(2, '/');
    let authority = parts.next().unwrap_or_default().trim();
    let path = parts.next().unwrap_or_default().trim_matches('/');
    if authority.is_empty() || path.is_empty() {
        return Err(DataFusionError::Plan(format!(
            "invalid milvus URI {uri:?}: missing host or collection name"
        )));
    }
    let path_parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    let (db_name, collection_name) = match path_parts.as_slice() {
        [col] => ("default".to_string(), (*col).to_string()),
        [db, col] => ((*db).to_string(), (*col).to_string()),
        _ => {
            return Err(DataFusionError::Plan(format!(
                "invalid milvus URI {uri:?}: expected /[db/]collection"
            )));
        }
    };
    Ok((format!("{scheme}://{authority}"), db_name, collection_name))
}

#[async_trait]
impl TableProvider for MilvusTableProvider {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        // Conservative L1 pushdown (`Inexact`): drives Vortex ZoneMap pruning,
        // Parquet min/max pruning, and Tantivy scalar INVERTED/NGRAM pruning,
        // while letting DataFusion enforce exact residual SQL semantics.
        Ok(filters
            .iter()
            .map(|e| {
                if df_expr_to_filter(e).is_some() {
                    TableProviderFilterPushDown::Inexact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let (projected_schema, projected_cols) = match projection {
            Some(indices) if indices.is_empty() => {
                // `SELECT COUNT(*)` passes an empty projection; scan only the narrowest
                // column (PK if known, else column 0) so tombstones are applied accurately,
                // then emit 0-column RecordBatches carrying the exact surviving row count.
                let sentinel_col = self
                    .pk_column
                    .clone()
                    .or_else(|| self.schema.fields().first().map(|f| f.name().clone()));
                (
                    Arc::new(arrow_schema::Schema::empty()),
                    sentinel_col.map(|c| vec![c]),
                )
            }
            Some(indices) => {
                let fields: Vec<_> = indices
                    .iter()
                    .map(|&i| self.schema.field(i).clone())
                    .collect();
                let names: Vec<String> = fields.iter().map(|f| f.name().clone()).collect();
                (Arc::new(arrow_schema::Schema::new(fields)), Some(names))
            }
            None => (Arc::clone(&self.schema), None),
        };

        let pushed_filters: Vec<FilterExpr> =
            filters.iter().filter_map(df_expr_to_filter).collect();
        let combined_filter = pushed_filters
            .into_iter()
            .reduce(FilterExpr::and);

        Ok(Arc::new(MilvusScanExec::new(
            self.name.clone(),
            projected_schema,
            Arc::clone(&self.segments),
            projected_cols,
            combined_filter,
            self.apply_deletes,
            self.pk_column.clone(),
            self.ts_column.clone(),
            limit,
        )))
    }
}

/// Physical [`ExecutionPlan`] executing parallel per-segment Two-Phase StorageV3 scans.
struct MilvusScanExec {
    table_name: String,
    schema: SchemaRef,
    segments: Arc<Vec<TwoPhaseSegmentReader>>,
    projection: Option<Vec<String>>,
    filter: Option<FilterExpr>,
    apply_deletes: bool,
    pk_column: Option<String>,
    ts_column: Option<String>,
    limit: Option<usize>,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for MilvusScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MilvusScanExec")
            .field("table", &self.table_name)
            .field("segments", &self.segments.len())
            .field("filter", &self.filter)
            .field("limit", &self.limit)
            .finish()
    }
}

impl MilvusScanExec {
    #[allow(clippy::too_many_arguments)]
    fn new(
        table_name: String,
        schema: SchemaRef,
        segments: Arc<Vec<TwoPhaseSegmentReader>>,
        projection: Option<Vec<String>>,
        filter: Option<FilterExpr>,
        apply_deletes: bool,
        pk_column: Option<String>,
        ts_column: Option<String>,
        limit: Option<usize>,
    ) -> Self {
        let partitions = segments.len().max(1);
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&schema)),
            Partitioning::UnknownPartitioning(partitions),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Self {
            table_name,
            schema,
            segments,
            projection,
            filter,
            apply_deletes,
            pk_column,
            ts_column,
            limit,
            properties,
        }
    }
}

impl DisplayAs for MilvusScanExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MilvusScanExec: table={}, segments={}, filter={:?}, limit={:?}",
            self.table_name,
            self.segments.len(),
            self.filter,
            self.limit
        )
    }
}

impl ExecutionPlan for MilvusScanExec {
    fn name(&self) -> &str {
        "MilvusScanExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.schema);
        if partition >= self.segments.len() {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            )));
        }

        let segments = Arc::clone(&self.segments);
        let opts = SegmentScanOptions {
            projection: self.projection.clone(),
            filter: self.filter.clone(),
            apply_deletes: self.apply_deletes,
            pk_column: self.pk_column.clone(),
            ts_column: self.ts_column.clone(),
            ..Default::default()
        };
        let limit = self.limit;
        let target_schema = Arc::clone(&schema);

        let fut = async move {
            let (batches, _stats) = segments[partition]
                .scan(&opts)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;

            let mut out: Vec<DfResult<RecordBatch>> = Vec::with_capacity(batches.len());
            let mut remaining = limit;
            for batch in batches {
                if batch.num_rows() == 0 {
                    continue;
                }
                let batch = align_batch_to_schema(&batch, &target_schema)?;
                if let Some(rem) = remaining.as_mut() {
                    if *rem == 0 {
                        break;
                    }
                    if batch.num_rows() > *rem {
                        out.push(Ok(batch.slice(0, *rem)));
                        *rem = 0;
                        break;
                    } else {
                        *rem -= batch.num_rows();
                        out.push(Ok(batch));
                    }
                } else {
                    out.push(Ok(batch));
                }
            }
            Ok::<_, DataFusionError>(stream::iter(out))
        };

        let flat = futures::stream::once(fut)
            .flat_map(|res| match res {
                Ok(s) => futures::future::Either::Left(s),
                Err(e) => futures::future::Either::Right(stream::once(async move { Err(e) })),
            });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, flat)))
    }
}

/// Align a scanned RecordBatch to match the declared DataFusion plan schema
/// (e.g., harmonizing Vortex `Utf8View` and Parquet `Utf8` across mixed column groups).
fn align_batch_to_schema(batch: &RecordBatch, target: &SchemaRef) -> DfResult<RecordBatch> {
    if target.fields().is_empty() {
        return Ok(RecordBatch::try_new_with_options(
            Arc::clone(target),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )?);
    }
    if batch.schema().fields().len() == target.fields().len()
        && batch
            .schema()
            .fields()
            .iter()
            .zip(target.fields().iter())
            .all(|(a, b)| a.data_type() == b.data_type())
    {
        return Ok(batch.clone());
    }
    let mut cols = Vec::with_capacity(target.fields().len());
    for (idx, field) in target.fields().iter().enumerate() {
        let col = batch.column(idx);
        if col.data_type() == field.data_type() {
            cols.push(Arc::clone(col));
        } else {
            let casted = arrow::compute::cast(col, field.data_type())
                .map_err(|e| DataFusionError::ArrowError(Box::new(e), None))?;
            cols.push(casted);
        }
    }
    Ok(RecordBatch::try_new(Arc::clone(target), cols)?)
}

/// Translate a DataFusion logical [`Expr`] into a pushable [`FilterExpr`].
pub fn df_expr_to_filter(expr: &Expr) -> Option<FilterExpr> {
    match expr {
        Expr::BinaryExpr(bin) => match bin.op {
            Operator::And => {
                let l = df_expr_to_filter(&bin.left);
                let r = df_expr_to_filter(&bin.right);
                match (l, r) {
                    (Some(a), Some(b)) => Some(FilterExpr::and(a, b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            }
            Operator::Or => {
                let l = df_expr_to_filter(&bin.left)?;
                let r = df_expr_to_filter(&bin.right)?;
                Some(FilterExpr::or(l, r))
            }
            op => {
                let cmp = match op {
                    Operator::Eq => CmpOp::Eq,
                    Operator::NotEq => CmpOp::Ne,
                    Operator::Lt => CmpOp::Lt,
                    Operator::LtEq => CmpOp::Lte,
                    Operator::Gt => CmpOp::Gt,
                    Operator::GtEq => CmpOp::Gte,
                    _ => return None,
                };
                if let (Some(col), Some(lit)) =
                    (extract_col(&bin.left), extract_lit(&bin.right))
                {
                    return Some(FilterExpr::cmp(col, cmp, lit));
                }
                if let (Some(lit), Some(col)) =
                    (extract_lit(&bin.left), extract_col(&bin.right))
                {
                    let flipped = match cmp {
                        CmpOp::Eq => CmpOp::Eq,
                        CmpOp::Ne => CmpOp::Ne,
                        CmpOp::Lt => CmpOp::Gt,
                        CmpOp::Lte => CmpOp::Gte,
                        CmpOp::Gt => CmpOp::Lt,
                        CmpOp::Gte => CmpOp::Lte,
                    };
                    return Some(FilterExpr::cmp(col, flipped, lit));
                }
                None
            }
        },
        Expr::IsNull(inner) => Some(FilterExpr::IsNull(extract_col(inner)?)),
        Expr::IsNotNull(inner) => Some(FilterExpr::IsNotNull(extract_col(inner)?)),
        Expr::InList(in_list) => {
            let col = extract_col(&in_list.expr)?;
            if in_list.list.is_empty() {
                return None;
            }
            let mut vals = Vec::with_capacity(in_list.list.len());
            for item in &in_list.list {
                vals.push(extract_lit(item)?);
            }
            if in_list.negated {
                vals.into_iter()
                    .map(|v| FilterExpr::cmp(col.clone(), CmpOp::Ne, v))
                    .reduce(FilterExpr::and)
            } else {
                vals.into_iter()
                    .map(|v| FilterExpr::cmp(col.clone(), CmpOp::Eq, v))
                    .reduce(FilterExpr::or)
            }
        }
        Expr::Between(b) => {
            if b.negated {
                return None;
            }
            let col = extract_col(&b.expr)?;
            let low = extract_lit(&b.low)?;
            let high = extract_lit(&b.high)?;
            Some(FilterExpr::and(
                FilterExpr::cmp(col.clone(), CmpOp::Gte, low),
                FilterExpr::cmp(col, CmpOp::Lte, high),
            ))
        }
        _ => None,
    }
}

fn extract_col(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Column(c) => Some(c.name.clone()),
        Expr::Cast(c) => extract_col(&c.expr),
        Expr::Alias(a) => extract_col(&a.expr),
        _ => None,
    }
}

fn extract_lit(expr: &Expr) -> Option<LiteralValue> {
    match expr {
        Expr::Literal(sv, _) => scalar_to_literal(sv),
        Expr::Cast(c) => extract_lit(&c.expr),
        _ => None,
    }
}

fn scalar_to_literal(sv: &ScalarValue) -> Option<LiteralValue> {
    match sv {
        ScalarValue::Boolean(Some(b)) => Some(LiteralValue::Bool(*b)),
        ScalarValue::Int8(Some(v)) => Some(LiteralValue::Int64(*v as i64)),
        ScalarValue::Int16(Some(v)) => Some(LiteralValue::Int64(*v as i64)),
        ScalarValue::Int32(Some(v)) => Some(LiteralValue::Int64(*v as i64)),
        ScalarValue::Int64(Some(v)) => Some(LiteralValue::Int64(*v)),
        ScalarValue::UInt8(Some(v)) => Some(LiteralValue::Int64(*v as i64)),
        ScalarValue::UInt16(Some(v)) => Some(LiteralValue::Int64(*v as i64)),
        ScalarValue::UInt32(Some(v)) => Some(LiteralValue::Int64(*v as i64)),
        ScalarValue::UInt64(Some(v)) => i64::try_from(*v).ok().map(LiteralValue::Int64),
        ScalarValue::Float32(Some(v)) => Some(LiteralValue::Float64(*v as f64)),
        ScalarValue::Float64(Some(v)) => Some(LiteralValue::Float64(*v)),
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(LiteralValue::Utf8(s.clone())),
        _ => None,
    }
}
