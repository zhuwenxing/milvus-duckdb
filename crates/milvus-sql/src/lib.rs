//! **Milvus 3.0 FDAP SQL Engine** (**F**light SQL + **D**ataFusion 53 + **A**rrow 58
//! + **P**arquet 58 / **V**ortex + Knowhere C ABI + Tantivy V7 + `t4` Cache).
//!
//! Provides a 100% SQL-native **read-write + dual-mode (`live` real-time + `snapshot` lakehouse)**
//! interface over Milvus 3.0:
//!
//! - **Catalog Mounting**: `ATTACH 'milvus://host:19530/default' AS prod (TOKEN = 'root:Milvus')` / `DETACH prod`
//! - **Online DDL & DML (NO Snapshot required!)**:
//!   - `CREATE TABLE prod.articles (id BIGINT PRIMARY KEY, category VARCHAR, body TEXT, embedding FLOAT[16])`
//!   - `INSERT INTO prod.articles (...) VALUES (...) | SELECT ...`
//!   - `UPSERT INTO prod.articles (...) VALUES (...) | SELECT ...`
//!   - `DELETE FROM prod.articles WHERE id = 10`
//!   - `FLUSH TABLE prod.articles` / `LOAD TABLE prod.articles` / `DROP TABLE prod.articles`
//! - **Dual-Mode Reads**:
//!   - `READ_MODE = 'live'` (real-time Growing + Sealed via Milvus REST v2, zero snapshot!)
//!   - `READ_MODE = 'snapshot'` (Snapshot OCF + StorageV3 Vortex/Parquet + local Knowhere + Tantivy + `t4` cache)
//! - **Analyzer DDL**: `CREATE [OR REPLACE] ANALYZER`, `DROP ANALYZER`, `SHOW ANALYZERS`,
//!   `SET DEFAULT ANALYZER`, `ANALYZE TEXT ... USING ...`
//! - **Native Index Pushdown**: `ORDER BY vector_distance(...) LIMIT k`, `WHERE text_match(...)`,
//!   `bm25_score(...)`, `rrf_score(...)`
//! - **Apache Arrow Flight SQL 58 gRPC Server** ([`flight_sql::serve_flight_sql`])

pub mod admin;
pub mod config;
pub mod ddl;
pub mod flight_sql;
pub mod lazy_catalog;
pub mod live_provider;
pub mod metrics;
pub mod provider;
pub mod pushdown;
pub mod udfs;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use arrow_array::{BooleanArray, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::catalog::{MemorySchemaProvider, SchemaProvider};
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::datasource::TableProvider;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use milvus_reader_core::{
    MilvusRestClient, MilvusRestConfig, warmup_segment_text_indexes, warmup_segment_vector_indexes,
};
use tokio::sync::{RwLock, Semaphore};

use crate::config::{EngineConfig, ServerConfig};
use crate::ddl::{
    MilvusDdl, execute_analyzer_ddl, split_sql_statements, try_parse_milvus_ddl,
};
use crate::lazy_catalog::LazyStorageSchemaProvider;
use crate::live_provider::MilvusLiveTableProvider;
use crate::metrics::EngineMetrics;
use crate::provider::{MilvusTableConfig, MilvusTableProvider, parse_milvus_uri};
use crate::pushdown::{parse_sql_where_to_milvus_filter, try_execute_index_pushdown};
use crate::udfs::register_all_udfs;

#[derive(Clone)]
struct AttachedCatalog {
    alias: String,
    rest: MilvusRestClient,
    read_mode: String,
    consistency_level: Option<String>,
    options: HashMap<String, String>,
}

/// Stateful native FDAP SQL engine for Milvus 3.0 (Serverless Cold-Tier + Lakehouse + optional Live).
pub struct MilvusSqlEngine {
    ctx: SessionContext,
    /// StorageV3 / Snapshot / Lazy-opened tables (`read_mode = 'snapshot'` or `ATTACH STORAGE`).
    tables: Arc<RwLock<HashMap<String, Arc<MilvusTableProvider>>>>,
    /// Live real-time read-write Milvus tables (`read_mode = 'live'` or `ATTACH 'milvus://...'`).
    live_tables: RwLock<HashMap<String, Arc<MilvusLiveTableProvider>>>,
    /// Attached Milvus database catalogs (`ATTACH 'milvus://...' AS <alias>`).
    catalogs: RwLock<HashMap<String, AttachedCatalog>>,
    /// Mounted Milvus 3.0 storage roots (`ATTACH STORAGE 's3://...' AS <alias>`).
    storage_mounts: RwLock<HashMap<String, Arc<LazyStorageSchemaProvider>>>,
    /// Guardrails & observability.
    read_only: bool,
    concurrency: Option<Arc<Semaphore>>,
    query_timeout: Option<Duration>,
    metadata_ttl: Duration,
    lazy_table_evict: Duration,
    metrics: Arc<EngineMetrics>,
}

impl Default for MilvusSqlEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MilvusSqlEngine {
    /// Create a new DataFusion 53 SQL engine with default settings and all Milvus UDFs registered.
    pub fn new() -> Self {
        Self::with_config(EngineConfig::default()).expect("default MilvusSqlEngine config valid")
    }

    /// Create a production-configured [`MilvusSqlEngine`] with DataFusion `FairSpillPool`
    /// memory budgeting, disk spill, concurrency limit, query timeout, and read-only guard.
    pub fn with_config(cfg: EngineConfig) -> DfResult<Self> {
        let session_cfg = SessionConfig::new().with_information_schema(true);
        let mut rt_builder = RuntimeEnvBuilder::new();
        if cfg.max_memory_mb > 0 {
            let bytes = cfg.max_memory_mb.saturating_mul(1024 * 1024);
            rt_builder = rt_builder.with_memory_pool(Arc::new(FairSpillPool::new(bytes)));
        }
        if let Some(ref spill_dir) = cfg.spill_dir
            && !spill_dir.trim().is_empty()
        {
            let path = PathBuf::from(spill_dir);
            let _ = std::fs::create_dir_all(&path);
            let dm = DiskManagerBuilder::default()
                .with_mode(DiskManagerMode::Directories(vec![path]));
            rt_builder = rt_builder.with_disk_manager_builder(dm);
        }
        let runtime = Arc::new(rt_builder.build()?);
        let ctx = SessionContext::new_with_config_rt(session_cfg, runtime);
        register_all_udfs(&ctx);

        let concurrency = if cfg.max_concurrent_queries > 0 {
            Some(Arc::new(Semaphore::new(cfg.max_concurrent_queries)))
        } else {
            None
        };
        let query_timeout = if cfg.query_timeout_secs > 0 {
            Some(Duration::from_secs(cfg.query_timeout_secs))
        } else {
            None
        };

        Ok(Self {
            ctx,
            tables: Arc::new(RwLock::new(HashMap::new())),
            live_tables: RwLock::new(HashMap::new()),
            catalogs: RwLock::new(HashMap::new()),
            storage_mounts: RwLock::new(HashMap::new()),
            read_only: cfg.read_only,
            concurrency,
            query_timeout,
            metadata_ttl: Duration::from_secs(cfg.metadata_ttl_secs),
            lazy_table_evict: Duration::from_secs(cfg.lazy_table_evict_secs),
            metrics: Arc::new(EngineMetrics::new(cfg.audit_log)),
        })
    }

    /// Access the underlying DataFusion [`SessionContext`].
    pub fn context(&self) -> &SessionContext {
        &self.ctx
    }

    /// Access engine runtime metrics & readiness flag.
    pub fn metrics(&self) -> &Arc<EngineMetrics> {
        &self.metrics
    }

    /// Whether this engine enforces strict read-only lakehouse mode.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub async fn storage_mount_count(&self) -> usize {
        self.storage_mounts.read().await.len()
    }

    pub async fn loaded_table_count(&self) -> usize {
        self.tables.read().await.len() + self.live_tables.read().await.len()
    }

    /// List all registered schema names (default `public` plus mounted storage/catalog aliases).
    pub async fn list_schemas(&self) -> Vec<String> {
        let mut names = vec!["public".to_string()];
        names.extend(self.storage_mounts.read().await.keys().cloned());
        names.extend(self.catalogs.read().await.keys().cloned());
        names.sort();
        names.dedup();
        names
    }

    /// List all currently known Milvus table names (including lazily discovered storage tables).
    pub async fn list_tables(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tables.read().await.keys().cloned().collect();
        names.extend(self.live_tables.read().await.keys().cloned());
        let mounts: Vec<(String, Arc<LazyStorageSchemaProvider>)> = self
            .storage_mounts
            .read()
            .await
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();
        for (alias, mount) in mounts {
            for short in mount.table_names() {
                names.push(format!("{alias}.{short}"));
            }
        }
        names.sort();
        names.dedup();
        names
    }

    /// Apply declarative `[[storage]]` mounts and startup `warmup_tables` from [`ServerConfig`].
    pub async fn apply_server_config(&self, cfg: &ServerConfig) -> DfResult<()> {
        self.metrics.ready.store(false, Ordering::Relaxed);
        for mount in &cfg.storage {
            if mount.uri.trim().is_empty() || mount.alias.trim().is_empty() {
                continue;
            }
            let opts = mount.to_options_map();
            self.exec_attach_storage(&mount.uri, &mount.alias, opts)
                .await?;
            for tbl in &mount.warmup_tables {
                let qualified = if tbl.contains('.') {
                    tbl.clone()
                } else {
                    format!("{}.{tbl}", mount.alias)
                };
                let _ = self.exec_warmup_table(&qualified, None).await;
            }
        }
        self.metrics.ready.store(true, Ordering::Relaxed);
        Ok(())
    }

    /// Spawn a background Tokio task that periodically refreshes active storage metadata
    /// and evicts idle lazy table handles (keeping cold-tenant RAM near 0).
    pub fn spawn_background_maintenance(self: &Arc<Self>, interval_secs: u64) {
        if interval_secs == 0 {
            return;
        }
        let engine = Arc::clone(self);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs));
            ticker.tick().await; // skip immediate tick
            loop {
                ticker.tick().await;
                let mounts: Vec<Arc<LazyStorageSchemaProvider>> = engine
                    .storage_mounts
                    .read()
                    .await
                    .values()
                    .cloned()
                    .collect();
                for mount in mounts {
                    let _ = mount.evict_idle(engine.lazy_table_evict).await;
                    let _ = mount.refresh_catalog().await;
                }
            }
        });
    }

    /// Programmatically register a Milvus Snapshot, Segment, or Live Collection (snapshot mode).
    pub async fn register_milvus_table(
        &self,
        name: impl Into<String>,
        cfg: &MilvusTableConfig,
        replace: bool,
    ) -> DfResult<Arc<MilvusTableProvider>> {
        let name = name.into();
        let key = name.to_ascii_lowercase();
        if !replace && self.tables.read().await.contains_key(&key) {
            return Err(DataFusionError::Plan(format!(
                "table {name:?} already exists (use CREATE OR REPLACE EXTERNAL TABLE)"
            )));
        }
        let provider = Arc::new(MilvusTableProvider::open(name.clone(), cfg).await?);
        if replace {
            let _ = self.ctx.deregister_table(&name);
        }
        self.ctx
            .register_table(&name, Arc::clone(&provider) as Arc<dyn TableProvider>)?;
        self.tables.write().await.insert(key, Arc::clone(&provider));
        Ok(provider)
    }

    /// Register a live (non-snapshot) Milvus collection under `qualified_name` (`col` or `schema.col`).
    async fn register_live_table_in_df(
        &self,
        schema_name: Option<&str>,
        table_name: &str,
        provider: Arc<MilvusLiveTableProvider>,
    ) -> DfResult<()> {
        let qualified = match schema_name {
            Some(sc) => {
                let catalog = self.ctx.catalog("datafusion").ok_or_else(|| {
                    DataFusionError::Internal("default datafusion catalog missing".into())
                })?;
                let schema_provider: Arc<dyn SchemaProvider> = match catalog.schema(sc) {
                    Some(existing) => existing,
                    None => {
                        let mem = Arc::new(MemorySchemaProvider::new());
                        catalog.register_schema(sc, Arc::clone(&mem) as Arc<dyn SchemaProvider>)?;
                        mem
                    }
                };
                let _ = schema_provider.deregister_table(table_name);
                schema_provider.register_table(
                    table_name.to_string(),
                    Arc::clone(&provider) as Arc<dyn TableProvider>,
                )?;
                format!("{sc}.{table_name}")
            }
            None => {
                let _ = self.ctx.deregister_table(table_name);
                self.ctx.register_table(
                    table_name,
                    Arc::clone(&provider) as Arc<dyn TableProvider>,
                )?;
                table_name.to_string()
            }
        };
        self.live_tables
            .write()
            .await
            .insert(qualified.to_ascii_lowercase(), provider);
        Ok(())
    }

    async fn lookup_live_table(&self, name: &str) -> Option<Arc<MilvusLiveTableProvider>> {
        let key = name.to_ascii_lowercase();
        let guard = self.live_tables.read().await;
        if let Some(t) = guard.get(&key) {
            return Some(Arc::clone(t));
        }
        // Also allow matching short table name if unambiguous
        let suffix = format!(".{key}");
        let matches: Vec<_> = guard
            .iter()
            .filter(|(k, _)| k.ends_with(&suffix))
            .map(|(_, v)| Arc::clone(v))
            .collect();
        if matches.len() == 1 {
            Some(matches.into_iter().next().unwrap())
        } else {
            None
        }
    }

    /// Execute a single SQL statement with concurrency limiting, query timeout,
    /// read-only enforcement, lazy storage catalog resolution, and Prometheus metrics.
    pub async fn execute_sql(&self, sql: &str) -> DfResult<Vec<RecordBatch>> {
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return Ok(vec![]);
        }

        let _permit = match &self.concurrency {
            Some(sem) => Some(
                sem.acquire()
                    .await
                    .map_err(|_| DataFusionError::Execution("server concurrency limiter closed".into()))?,
            ),
            None => None,
        };

        self.metrics.queries_in_flight.fetch_add(1, Ordering::Relaxed);
        let started = Instant::now();

        let fut = self.execute_sql_inner(trimmed);
        let res = match self.query_timeout {
            Some(limit) => match tokio::time::timeout(limit, fut).await {
                Ok(inner) => inner,
                Err(_) => {
                    let secs = started.elapsed().as_secs_f64();
                    self.metrics.queries_in_flight.fetch_sub(1, Ordering::Relaxed);
                    self.metrics
                        .record_query_completion("timeout", secs, 0, trimmed);
                    return Err(DataFusionError::Execution(format!(
                        "SQL query timed out after {}s",
                        limit.as_secs()
                    )));
                }
            },
            None => fut.await,
        };

        let secs = started.elapsed().as_secs_f64();
        self.metrics.queries_in_flight.fetch_sub(1, Ordering::Relaxed);
        match &res {
            Ok(batches) => {
                let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
                self.metrics
                    .record_query_completion("ok", secs, rows, trimmed);
            }
            Err(_) => {
                self.metrics
                    .record_query_completion("error", secs, 0, trimmed);
            }
        }
        res
    }

    async fn execute_sql_inner(&self, trimmed: &str) -> DfResult<Vec<RecordBatch>> {
        // 1. Native Milvus DDL / DML / utility statements
        if let Some(ddl) = try_parse_milvus_ddl(trimmed)? {
            if self.read_only {
                let is_write = matches!(
                    ddl,
                    MilvusDdl::CreateLiveCollection { .. }
                        | MilvusDdl::InsertOrUpsert { .. }
                        | MilvusDdl::DeleteFrom { .. }
                        | MilvusDdl::FlushTable { .. }
                        | MilvusDdl::LoadTable { .. }
                        | MilvusDdl::DropTable { .. }
                        | MilvusDdl::AttachMilvus { .. }
                );
                if is_write {
                    return Err(DataFusionError::Plan(
                        "server is running in strict read-only lakehouse mode; mutating SQL is disabled"
                            .into(),
                    ));
                }
            }
            if let Some(batches) = execute_analyzer_ddl(&ddl)? {
                return Ok(batches);
            }
            match ddl {
                MilvusDdl::AttachMilvus {
                    uri,
                    alias,
                    options,
                } => return self.exec_attach(&uri, &alias, options).await,
                MilvusDdl::AttachStorage {
                    uri,
                    alias,
                    options,
                } => return self.exec_attach_storage(&uri, &alias, options).await,
                MilvusDdl::RefreshStorage { alias } => {
                    return self.exec_refresh_storage(alias.as_deref()).await;
                }
                MilvusDdl::WarmupTable { name, columns } => {
                    return self.exec_warmup_table(&name, columns).await;
                }
                MilvusDdl::DetachMilvus { alias } => return self.exec_detach(&alias).await,
                MilvusDdl::CreateMilvusTable {
                    name,
                    replace,
                    location,
                    options,
                } => {
                    let read_mode = options
                        .get("read_mode")
                        .map(|s| s.to_ascii_lowercase())
                        .unwrap_or_else(|| "snapshot".into());

                    // Live non-snapshot mode for `milvus://...`
                    if (location.starts_with("milvus://") || location.starts_with("milvus+https://"))
                        && read_mode == "live"
                    {
                        let (endpoint, db_name, col_name) = parse_milvus_uri(&location)?;
                        let token = options.get("token").cloned();
                        let consistency = options.get("consistency_level").cloned();
                        let rest = MilvusRestClient::new(
                            MilvusRestConfig::new(endpoint)
                                .with_db(db_name)
                                .with_token(token),
                        )
                        .map_err(|e| DataFusionError::External(Box::new(e)))?;
                        let provider = Arc::new(
                            MilvusLiveTableProvider::connect(&name, &col_name, rest, consistency)
                                .await?,
                        );
                        let ncols = provider.description.arrow_schema.fields().len() as i64;
                        self.register_live_table_in_df(None, &name, provider).await?;
                        let schema = Arc::new(Schema::new(vec![
                            Field::new("table_name", DataType::Utf8, false),
                            Field::new("location", DataType::Utf8, false),
                            Field::new("mode", DataType::Utf8, false),
                            Field::new("columns", DataType::Int64, false),
                        ]));
                        let batch = RecordBatch::try_new(
                            schema,
                            vec![
                                Arc::new(StringArray::from(vec![name.as_str()])),
                                Arc::new(StringArray::from(vec![location.as_str()])),
                                Arc::new(StringArray::from(vec!["live"])),
                                Arc::new(Int64Array::from(vec![ncols])),
                            ],
                        )?;
                        return Ok(vec![batch]);
                    }

                    let cfg = MilvusTableConfig::from_location_and_options(&location, &options)?;
                    let provider = self.register_milvus_table(&name, &cfg, replace).await?;
                    let schema = Arc::new(Schema::new(vec![
                        Field::new("table_name", DataType::Utf8, false),
                        Field::new("location", DataType::Utf8, false),
                        Field::new("segments", DataType::Int64, false),
                        Field::new("columns", DataType::Int64, false),
                    ]));
                    let batch = RecordBatch::try_new(
                        schema,
                        vec![
                            Arc::new(StringArray::from(vec![name.as_str()])),
                            Arc::new(StringArray::from(vec![location.as_str()])),
                            Arc::new(Int64Array::from(vec![provider.segments.len() as i64])),
                            Arc::new(Int64Array::from(vec![provider.schema.fields().len() as i64])),
                        ],
                    )?;
                    return Ok(vec![batch]);
                }
                MilvusDdl::CreateLiveCollection {
                    catalog_alias,
                    collection_name,
                    if_not_exists,
                    spec,
                } => {
                    return self
                        .exec_create_live_collection(
                            catalog_alias.as_deref(),
                            &collection_name,
                            if_not_exists,
                            &spec,
                        )
                        .await;
                }
                MilvusDdl::DropTable { name, if_exists } => {
                    return self.exec_drop_table(&name, if_exists).await;
                }
                MilvusDdl::FlushTable { name } => {
                    let tbl = self.lookup_live_table(&name).await.ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "FLUSH TABLE requires a live/attached Milvus table; {name:?} not found"
                        ))
                    })?;
                    tbl.rest
                        .flush_collection(&tbl.collection_name)
                        .await
                        .map_err(|e| DataFusionError::External(Box::new(e)))?;
                    return single_status_batch("table_name", &name, "status", "flushed");
                }
                MilvusDdl::LoadTable { name } => {
                    let tbl = self.lookup_live_table(&name).await.ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "LOAD TABLE requires a live/attached Milvus table; {name:?} not found"
                        ))
                    })?;
                    tbl.rest
                        .load_collection(&tbl.collection_name)
                        .await
                        .map_err(|e| DataFusionError::External(Box::new(e)))?;
                    return single_status_batch("table_name", &name, "status", "loaded");
                }
                MilvusDdl::InsertOrUpsert {
                    target_table,
                    columns,
                    source_sql,
                    upsert,
                } => {
                    if let Some(live_tbl) = self.lookup_live_table(&target_table).await {
                        return self
                            .exec_insert_or_upsert(live_tbl, columns, &source_sql, upsert)
                            .await;
                    }
                    // If not a live Milvus table and standard INSERT, fall through to DataFusion
                    if upsert {
                        return Err(DataFusionError::Plan(format!(
                            "UPSERT INTO requires a live/attached Milvus table; {target_table:?} not found"
                        )));
                    }
                }
                MilvusDdl::DeleteFrom {
                    target_table,
                    where_sql,
                } => {
                    let live_tbl = self.lookup_live_table(&target_table).await.ok_or_else(|| {
                        DataFusionError::Plan(format!(
                            "DELETE FROM requires a live/attached Milvus table; {target_table:?} not found"
                        ))
                    })?;
                    let milvus_filter = parse_sql_where_to_milvus_filter(&where_sql)?;
                    let deleted = live_tbl
                        .rest
                        .delete_by_filter(&live_tbl.collection_name, &milvus_filter)
                        .await
                        .map_err(|e| DataFusionError::External(Box::new(e)))?;
                    let schema = Arc::new(Schema::new(vec![
                        Field::new("table_name", DataType::Utf8, false),
                        Field::new("deleted_count", DataType::Int64, false),
                        Field::new("milvus_filter", DataType::Utf8, false),
                    ]));
                    let batch = RecordBatch::try_new(
                        schema,
                        vec![
                            Arc::new(StringArray::from(vec![target_table.as_str()])),
                            Arc::new(Int64Array::from(vec![deleted as i64])),
                            Arc::new(StringArray::from(vec![milvus_filter.as_str()])),
                        ],
                    )?;
                    return Ok(vec![batch]);
                }
                _ => {}
            }
        }

        // 2. Ensure any referenced lazy storage tables (`<alias>.<table>`) are resolved before index pushdown
        self.ensure_lazy_tables_for_sql(trimmed).await;

        // 3. Native SQL index pushdown (Knowhere ANN / Tantivy BM25 / Hybrid RRF / Live ANN)
        let tables_snapshot = self.tables.read().await.clone();
        let live_snapshot = self.live_tables.read().await.clone();
        if let Some(batches) =
            try_execute_index_pushdown(&self.ctx, &tables_snapshot, &live_snapshot, trimmed).await?
        {
            return Ok(batches);
        }

        // 4. General DataFusion 53 SQL
        let df = self.ctx.sql(trimmed).await?;
        df.collect().await
    }

    /// Scan `sql` for `<alias>.<table>` identifiers matching mounted lazy storage roots
    /// and resolve them on demand so AST index pushdown immediately sees them.
    async fn ensure_lazy_tables_for_sql(&self, sql: &str) {
        let mounts: Vec<(String, Arc<LazyStorageSchemaProvider>)> = self
            .storage_mounts
            .read()
            .await
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();
        if mounts.is_empty() {
            return;
        }
        let lower = sql.to_ascii_lowercase();
        for (alias, mount) in mounts {
            let needle = format!("{alias}.");
            let mut search_from = 0;
            while let Some(pos) = lower[search_from..].find(&needle) {
                let abs_pos = search_from + pos;
                // Ensure `alias` is not part of a longer identifier
                let prev_ok = abs_pos == 0
                    || !lower.as_bytes()[abs_pos - 1].is_ascii_alphanumeric()
                        && lower.as_bytes()[abs_pos - 1] != b'_';
                let start_tbl = abs_pos + needle.len();
                if prev_ok && start_tbl < lower.len() {
                    let rest = &sql[start_tbl..];
                    let tbl_name: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !tbl_name.is_empty() {
                        let _ = mount.resolve_table(&tbl_name).await;
                    }
                }
                search_from = start_tbl;
            }
        }
    }

    /// Execute a multi-statement SQL script (separated by `;`), returning the last
    /// statement's result batches.
    pub async fn execute_script(&self, script: &str) -> DfResult<Vec<RecordBatch>> {
        let stmts = split_sql_statements(script);
        let mut last = Vec::new();
        for stmt in stmts {
            last = self.execute_sql(&stmt).await?;
        }
        Ok(last)
    }

    // -----------------------------------------------------------------------
    // ATTACH / DETACH / CREATE TABLE / INSERT / UPSERT / DROP helpers
    // -----------------------------------------------------------------------

    async fn exec_attach(
        &self,
        uri: &str,
        alias: &str,
        options: HashMap<String, String>,
    ) -> DfResult<Vec<RecordBatch>> {
        let (endpoint, db_name) = parse_milvus_attach_uri(uri)?;
        let token = options.get("token").cloned();
        let read_mode = options
            .get("read_mode")
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "live".into());
        let consistency = options.get("consistency_level").cloned();

        let rest = MilvusRestClient::new(
            MilvusRestConfig::new(&endpoint)
                .with_db(&db_name)
                .with_token(token),
        )
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

        // Ensure schema exists in DataFusion catalog
        let catalog = self.ctx.catalog("datafusion").ok_or_else(|| {
            DataFusionError::Internal("default datafusion catalog missing".into())
        })?;
        if catalog.schema(alias).is_none() {
            catalog.register_schema(
                alias,
                Arc::new(MemorySchemaProvider::new()) as Arc<dyn SchemaProvider>,
            )?;
        }

        let collections = rest
            .list_collections()
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let mut mounted = 0i64;
        for col in &collections {
            let qualified = format!("{alias}.{col}");
            if let Ok(provider) =
                MilvusLiveTableProvider::connect(&qualified, col, rest.clone(), consistency.clone())
                    .await
            {
                self.register_live_table_in_df(Some(alias), col, Arc::new(provider))
                    .await?;
                mounted += 1;
            }
        }

        self.catalogs.write().await.insert(
            alias.to_ascii_lowercase(),
            AttachedCatalog {
                alias: alias.to_string(),
                rest,
                read_mode: read_mode.clone(),
                consistency_level: consistency,
                options,
            },
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("alias", DataType::Utf8, false),
            Field::new("endpoint", DataType::Utf8, false),
            Field::new("db_name", DataType::Utf8, false),
            Field::new("read_mode", DataType::Utf8, false),
            Field::new("collections_mounted", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![alias])),
                Arc::new(StringArray::from(vec![endpoint.as_str()])),
                Arc::new(StringArray::from(vec![db_name.as_str()])),
                Arc::new(StringArray::from(vec![read_mode.as_str()])),
                Arc::new(Int64Array::from(vec![mounted])),
            ],
        )?;
        Ok(vec![batch])
    }

    /// Mount an entire Milvus 3.0 storage root (`s3://<bucket>/<rootPath>` or local path)
    /// directly as a DataFusion schema `<alias>` — ZERO Snapshot created!
    ///
    /// Registers a [`LazyStorageSchemaProvider`] supporting `REFRESH STORAGE <alias>`,
    /// TTL auto-refresh, and idle eviction. When `LAZY = true`, zero segment manifests
    /// are opened at mount time (tables open lazily on first query).
    async fn exec_attach_storage(
        &self,
        uri: &str,
        alias: &str,
        options: HashMap<String, String>,
    ) -> DfResult<Vec<RecordBatch>> {
        let cfg = MilvusTableConfig::from_location_and_options(uri, &options)?;
        let etcd_meta = cfg.etcd_meta_config()?;
        let milvus_meta = cfg.milvus_endpoint.as_ref().map(|ep| {
            MilvusRestConfig::new(ep)
                .with_db(&cfg.db_name)
                .with_token(cfg.token.clone())
        });

        let include_dropped = options
            .get("include_dropped")
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
            .unwrap_or(false);
        let lazy = options
            .get("lazy")
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
            .unwrap_or(false);
        let ttl_secs = options
            .get("metadata_ttl_secs")
            .and_then(|v| v.parse::<u64>().ok())
            .map(Duration::from_secs)
            .unwrap_or(self.metadata_ttl);

        let provider = Arc::new(LazyStorageSchemaProvider::new(
            alias.to_string(),
            uri.to_string(),
            cfg,
            etcd_meta,
            milvus_meta,
            include_dropped,
            ttl_secs,
            Arc::clone(&self.tables),
            Arc::clone(&self.metrics),
        ));

        let discovered = provider.refresh_directory().await?;

        let catalog = self.ctx.catalog("datafusion").ok_or_else(|| {
            DataFusionError::Internal("default datafusion catalog missing".into())
        })?;
        let _ = catalog.deregister_schema(alias, true);
        catalog.register_schema(alias, Arc::clone(&provider) as Arc<dyn SchemaProvider>)?;

        let mut col_ids = Vec::with_capacity(discovered.len());
        let mut table_names = Vec::with_capacity(discovered.len());
        let mut seg_counts = Vec::with_capacity(discovered.len());
        let mut delta_counts = Vec::with_capacity(discovered.len());
        let mut schema_sources = Vec::with_capacity(discovered.len());

        for item in &discovered {
            let qualified = format!("{alias}.{}", item.collection_name);
            if !lazy {
                // Eagerly open segments when LAZY = false (interactive default)
                if provider.resolve_table(&item.collection_name).await.is_err() {
                    continue;
                }
            }
            col_ids.push(item.collection_id);
            table_names.push(qualified);
            seg_counts.push(item.segment_count as i64);
            delta_counts.push(item.delta_log_count as i64);
            schema_sources.push(item.schema_source);
        }

        self.storage_mounts
            .write()
            .await
            .insert(alias.to_ascii_lowercase(), provider);

        let out_schema = Arc::new(Schema::new(vec![
            Field::new("table_name", DataType::Utf8, false),
            Field::new("collection_id", DataType::Int64, false),
            Field::new("segments", DataType::Int64, false),
            Field::new("delta_logs", DataType::Int64, false),
            Field::new("schema_source", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            out_schema,
            vec![
                Arc::new(StringArray::from(table_names)),
                Arc::new(Int64Array::from(col_ids)),
                Arc::new(Int64Array::from(seg_counts)),
                Arc::new(Int64Array::from(delta_counts)),
                Arc::new(StringArray::from(schema_sources)),
            ],
        )?;
        Ok(vec![batch])
    }

    /// `REFRESH STORAGE [<alias>]` — re-syncs collection directory & active segments from etcd/S3.
    async fn exec_refresh_storage(&self, alias: Option<&str>) -> DfResult<Vec<RecordBatch>> {
        let targets: Vec<(String, Arc<LazyStorageSchemaProvider>)> = {
            let guard = self.storage_mounts.read().await;
            match alias {
                Some(a) => {
                    let key = a.to_ascii_lowercase();
                    match guard.get(&key) {
                        Some(m) => vec![(a.to_string(), Arc::clone(m))],
                        None => {
                            return Err(DataFusionError::Plan(format!(
                                "storage mount {a:?} not found"
                            )));
                        }
                    }
                }
                None => guard
                    .iter()
                    .map(|(k, v)| (k.clone(), Arc::clone(v)))
                    .collect(),
            }
        };

        let mut aliases = Vec::with_capacity(targets.len());
        let mut discovered_counts = Vec::with_capacity(targets.len());
        let mut refreshed_counts = Vec::with_capacity(targets.len());
        let mut elapsed_ms_vec = Vec::with_capacity(targets.len());

        for (a, mount) in targets {
            let t0 = Instant::now();
            let summary = mount.refresh_catalog().await?;
            aliases.push(a);
            discovered_counts.push(summary.collections_discovered as i64);
            refreshed_counts.push(summary.tables_refreshed as i64);
            elapsed_ms_vec.push(t0.elapsed().as_millis() as i64);
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("alias", DataType::Utf8, false),
            Field::new("collections_discovered", DataType::Int64, false),
            Field::new("tables_refreshed", DataType::Int64, false),
            Field::new("elapsed_ms", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(aliases)),
                Arc::new(Int64Array::from(discovered_counts)),
                Arc::new(Int64Array::from(refreshed_counts)),
                Arc::new(Int64Array::from(elapsed_ms_vec)),
            ],
        )?;
        Ok(vec![batch])
    }

    /// `WARMUP TABLE <name> [COLUMNS (c1, c2)]` — lazily opens the table and proactively
    /// pulls published Knowhere vector & Tantivy text/inverted indexes into L2 `t4` NVMe + L1 RAM.
    async fn exec_warmup_table(
        &self,
        name: &str,
        columns: Option<Vec<String>>,
    ) -> DfResult<Vec<RecordBatch>> {
        let t0 = Instant::now();
        let key = name.to_ascii_lowercase();

        // Trigger lazy load if table is inside a mounted storage root
        if let Some((alias, tbl)) = name.split_once('.') {
            let mount = self
                .storage_mounts
                .read()
                .await
                .get(&alias.to_ascii_lowercase())
                .cloned();
            if let Some(m) = mount {
                let _ = m.resolve_table(tbl).await?;
            }
        }

        let provider = self
            .tables
            .read()
            .await
            .get(&key)
            .cloned()
            .ok_or_else(|| {
                DataFusionError::Plan(format!(
                    "WARMUP TABLE: storage table {name:?} not found (attach storage or create external table first)"
                ))
            })?;

        let cols_slice = columns.as_deref();
        let vec_warmed = warmup_segment_vector_indexes(&provider.segments, cols_slice).await;
        let txt_warmed = warmup_segment_text_indexes(&provider.segments, cols_slice).await;
        self.metrics.warmups_total.fetch_add(1, Ordering::Relaxed);

        let schema = Arc::new(Schema::new(vec![
            Field::new("table_name", DataType::Utf8, false),
            Field::new("segments_warmed", DataType::Int64, false),
            Field::new("vector_indexes_warmed", DataType::Int64, false),
            Field::new("text_indexes_warmed", DataType::Int64, false),
            Field::new("elapsed_ms", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![name])),
                Arc::new(Int64Array::from(vec![provider.segments.len() as i64])),
                Arc::new(Int64Array::from(vec![vec_warmed as i64])),
                Arc::new(Int64Array::from(vec![txt_warmed as i64])),
                Arc::new(Int64Array::from(vec![t0.elapsed().as_millis() as i64])),
            ],
        )?;
        Ok(vec![batch])
    }

    async fn exec_detach(&self, alias: &str) -> DfResult<Vec<RecordBatch>> {
        let key = alias.to_ascii_lowercase();
        let removed_cat = self.catalogs.write().await.remove(&key).is_some();
        let removed_mount = self.storage_mounts.write().await.remove(&key).is_some();
        let prefix = format!("{key}.");
        let before_snap = self.tables.read().await.len();
        self.tables
            .write()
            .await
            .retain(|k, _| !k.starts_with(&prefix));
        let removed_snap = self.tables.read().await.len() < before_snap;
        self.live_tables
            .write()
            .await
            .retain(|k, _| !k.starts_with(&prefix));
        if let Some(catalog) = self.ctx.catalog("datafusion") {
            let _ = catalog.deregister_schema(alias, true);
        }
        let schema = Arc::new(Schema::new(vec![
            Field::new("alias", DataType::Utf8, false),
            Field::new("detached", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![alias])),
                Arc::new(BooleanArray::from(vec![
                    removed_cat || removed_mount || removed_snap,
                ])),
            ],
        )?;
        Ok(vec![batch])
    }

    async fn exec_create_live_collection(
        &self,
        catalog_alias: Option<&str>,
        collection_name: &str,
        if_not_exists: bool,
        spec: &milvus_reader_core::CreateCollectionSpec,
    ) -> DfResult<Vec<RecordBatch>> {
        let attached = {
            let guard = self.catalogs.read().await;
            match catalog_alias {
                Some(a) => guard.get(&a.to_ascii_lowercase()).cloned(),
                None if guard.len() == 1 => guard.values().next().cloned(),
                None => None,
            }
        }
        .ok_or_else(|| {
            DataFusionError::Plan(
                "CREATE TABLE requires an ATTACHed Milvus catalog (e.g. ATTACH 'milvus://host:19530/default' AS prod; CREATE TABLE prod.docs (...))"
                    .into(),
            )
        });
        let attached = attached?;
        let _ = (&attached.read_mode, &attached.options);

        let existing = attached
            .rest
            .list_collections()
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let already_exists = existing.iter().any(|c| c == collection_name);
        if already_exists {
            if !if_not_exists {
                return Err(DataFusionError::Plan(format!(
                    "Milvus collection {collection_name:?} already exists"
                )));
            }
        } else {
            attached
                .rest
                .create_collection(spec)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
        }

        let qualified = format!("{}.{collection_name}", attached.alias);
        let provider = Arc::new(
            MilvusLiveTableProvider::connect(
                &qualified,
                collection_name,
                attached.rest.clone(),
                attached.consistency_level.clone(),
            )
            .await?,
        );
        self.register_live_table_in_df(Some(&attached.alias), collection_name, provider)
            .await?;

        single_status_batch(
            "table_name",
            &qualified,
            "status",
            if already_exists { "exists" } else { "created" },
        )
    }

    async fn exec_drop_table(&self, name: &str, if_exists: bool) -> DfResult<Vec<RecordBatch>> {
        let key = name.to_ascii_lowercase();
        let mut dropped = false;

        // 1. Live / attached table: drop collection in Milvus + unregister from DataFusion
        if let Some(live_tbl) = self.live_tables.write().await.remove(&key) {
            live_tbl
                .rest
                .drop_collection(&live_tbl.collection_name)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
            if let Some((sc, tbl)) = name.split_once('.') {
                if let Some(schema) = self.ctx.catalog("datafusion").and_then(|c| c.schema(sc)) {
                    let _ = schema.deregister_table(tbl);
                }
            } else {
                let _ = self.ctx.deregister_table(name);
            }
            dropped = true;
        } else if let Some((alias, col)) = name.split_once('.')
            && let Some(cat) = self.catalogs.read().await.get(&alias.to_ascii_lowercase()).cloned()
        {
            // Collection might exist on server even if not in cache
            let cols = cat.rest.list_collections().await.unwrap_or_default();
            if cols.iter().any(|c| c == col) {
                cat.rest
                    .drop_collection(col)
                    .await
                    .map_err(|e| DataFusionError::External(Box::new(e)))?;
                dropped = true;
            }
        }

        // 2. Snapshot / local DataFusion table
        if self.tables.write().await.remove(&key).is_some() {
            dropped = true;
        }
        if self.ctx.deregister_table(name)?.is_some() {
            dropped = true;
        }

        if !dropped && !if_exists {
            return Err(DataFusionError::Plan(format!("table {name:?} does not exist")));
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("table_name", DataType::Utf8, false),
            Field::new("dropped", DataType::Boolean, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![name])),
                Arc::new(BooleanArray::from(vec![dropped])),
            ],
        )?;
        Ok(vec![batch])
    }

    async fn exec_insert_or_upsert(
        &self,
        live_tbl: Arc<MilvusLiveTableProvider>,
        explicit_cols: Option<Vec<String>>,
        source_sql: &str,
        upsert: bool,
    ) -> DfResult<Vec<RecordBatch>> {
        let df = self.ctx.sql(source_sql).await?;
        let raw_batches = df.collect().await?;
        if raw_batches.is_empty() {
            return Ok(vec![]);
        }

        let target_cols: Vec<String> = match explicit_cols {
            Some(cols) => cols,
            None => live_tbl
                .description
                .fields
                .iter()
                .filter(|f| !f.auto_id)
                .map(|f| f.name.clone())
                .collect(),
        };

        let mut named_batches = Vec::with_capacity(raw_batches.len());
        for batch in raw_batches {
            if batch.num_rows() == 0 {
                continue;
            }
            if batch.num_columns() != target_cols.len() {
                return Err(DataFusionError::Plan(format!(
                    "INSERT/UPSERT column count mismatch: query produced {} columns, expected {} ({target_cols:?})",
                    batch.num_columns(),
                    target_cols.len()
                )));
            }
            let renamed_fields: Vec<Field> = batch
                .schema()
                .fields()
                .iter()
                .zip(target_cols.iter())
                .map(|(f, target_name)| Field::new(target_name, f.data_type().clone(), f.is_nullable()))
                .collect();
            let renamed =
                RecordBatch::try_new(Arc::new(Schema::new(renamed_fields)), batch.columns().to_vec())?;
            named_batches.push(renamed);
        }

        let affected = if upsert {
            live_tbl
                .rest
                .upsert_batches(&live_tbl.collection_name, &named_batches)
                .await
        } else {
            live_tbl
                .rest
                .insert_batches(&live_tbl.collection_name, &named_batches)
                .await
        }
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let schema = Arc::new(Schema::new(vec![
            Field::new("table_name", DataType::Utf8, false),
            Field::new("operation", DataType::Utf8, false),
            Field::new("rows_affected", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![live_tbl.qualified_name.as_str()])),
                Arc::new(StringArray::from(vec![if upsert { "upsert" } else { "insert" }])),
                Arc::new(Int64Array::from(vec![affected as i64])),
            ],
        )?;
        Ok(vec![batch])
    }
}

fn parse_milvus_attach_uri(uri: &str) -> DfResult<(String, String)> {
    let (scheme, rest) = if let Some(r) = uri.strip_prefix("milvus+https://") {
        ("https", r)
    } else if let Some(r) = uri.strip_prefix("milvus://") {
        ("http", r)
    } else if uri.starts_with("http://") || uri.starts_with("https://") {
        return Ok((uri.trim_end_matches('/').to_string(), "default".into()));
    } else {
        return Err(DataFusionError::Plan(format!(
            "invalid ATTACH URI {uri:?}: expected milvus://host:19530[/db]"
        )));
    };
    let mut parts = rest.splitn(2, '/');
    let authority = parts.next().unwrap_or_default().trim();
    let db = parts.next().unwrap_or("default").trim_matches('/');
    if authority.is_empty() {
        return Err(DataFusionError::Plan(format!(
            "invalid ATTACH URI {uri:?}: missing host:port"
        )));
    }
    let db_name = if db.is_empty() { "default" } else { db };
    Ok((format!("{scheme}://{authority}"), db_name.to_string()))
}

fn single_status_batch(
    col1: &str,
    val1: &str,
    col2: &str,
    val2: &str,
) -> DfResult<Vec<RecordBatch>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new(col1, DataType::Utf8, false),
        Field::new(col2, DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(vec![val1])),
            Arc::new(StringArray::from(vec![val2])),
        ],
    )?;
    Ok(vec![batch])
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_flight::sql::client::FlightSqlServiceClient;
    use futures::TryStreamExt;
    use tokio::net::TcpListener;
    use tonic::transport::Channel;

    #[tokio::test]
    async fn native_sql_analyzer_ddl_and_tokenize_work() {
        let engine = MilvusSqlEngine::new();

        let res = engine
            .execute_sql(
                "CREATE OR REPLACE ANALYZER sql_cn_test (
                    TOKENIZER = 'jieba',
                    MODE = 'exact',
                    HMM = true,
                    DICT = ['_default_', '向量数据库', '混合检索'],
                    FILTERS = ['cnalphanumonly', 'lowercase'],
                    SYNONYMS = ['milvus => milvusdb']
                )",
            )
            .await
            .unwrap();
        assert_eq!(res[0].num_rows(), 1);
        assert_eq!(res[0].column(0).as_string::<i32>().value(0), "sql_cn_test");

        let listed = engine.execute_sql("SHOW ANALYZERS").await.unwrap();
        let names: Vec<&str> = (0..listed[0].num_rows())
            .map(|i| listed[0].column(0).as_string::<i32>().value(i))
            .collect();
        assert!(names.contains(&"chinese"));
        assert!(names.contains(&"sql_cn_test"));

        let analyzed = engine
            .execute_sql("ANALYZE TEXT 'Milvus 向量数据库支持混合检索！' USING sql_cn_test")
            .await
            .unwrap();
        let tokens: Vec<&str> = (0..analyzed[0].num_rows())
            .map(|i| analyzed[0].column(1).as_string::<i32>().value(i))
            .collect();
        assert!(tokens.contains(&"milvusdb"), "got tokens: {tokens:?}");
        assert!(tokens.contains(&"向量数据库"), "got tokens: {tokens:?}");
        assert!(tokens.contains(&"混合检索"), "got tokens: {tokens:?}");

        let tok_res = engine
            .execute_sql("SELECT milvus_tokenize('Milvus 向量数据库', 'sql_cn_test') AS toks")
            .await
            .unwrap();
        assert_eq!(tok_res[0].num_rows(), 1);

        let dropped = engine
            .execute_sql("DROP ANALYZER sql_cn_test")
            .await
            .unwrap();
        assert!(dropped[0].column(1).as_boolean().value(0));
    }

    #[tokio::test]
    async fn ddl_parses_attach_create_insert_upsert_delete() {
        assert!(matches!(
            try_parse_milvus_ddl("ATTACH 'milvus://127.0.0.1:19530/default' AS prod (TOKEN = 'root:Milvus')").unwrap(),
            Some(MilvusDdl::AttachMilvus { .. })
        ));
        assert!(matches!(
            try_parse_milvus_ddl("CREATE TABLE prod.docs (id BIGINT PRIMARY KEY, body TEXT, embedding FLOAT[16])").unwrap(),
            Some(MilvusDdl::CreateLiveCollection { .. })
        ));
        assert!(matches!(
            try_parse_milvus_ddl("INSERT INTO prod.docs (id, body) VALUES (1, 'hello')").unwrap(),
            Some(MilvusDdl::InsertOrUpsert { upsert: false, .. })
        ));
        assert!(matches!(
            try_parse_milvus_ddl("UPSERT INTO prod.docs (id, body) VALUES (1, 'world')").unwrap(),
            Some(MilvusDdl::InsertOrUpsert { upsert: true, .. })
        ));
        assert!(matches!(
            try_parse_milvus_ddl("DELETE FROM prod.docs WHERE id = 1 AND category = 'a'").unwrap(),
            Some(MilvusDdl::DeleteFrom { .. })
        ));
        let flt = parse_sql_where_to_milvus_filter("id = 1 AND category = 'infra'").unwrap();
        assert_eq!(flt, "(id == 1) && (category == \"infra\")");
    }

    #[tokio::test]
    async fn flight_sql_round_trip_executes_native_sql() {
        let engine = Arc::new(MilvusSqlEngine::new());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let engine_srv = Arc::clone(&engine);
        let server_task = tokio::spawn(async move {
            let _ = flight_sql::serve_flight_sql(engine_srv, addr).await;
        });

        let channel = loop {
            match Channel::from_shared(format!("http://{addr}"))
                .unwrap()
                .connect()
                .await
            {
                Ok(ch) => break ch,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(20)).await,
            }
        };
        let mut client = FlightSqlServiceClient::new(channel);

        let info = client
            .execute(
                "CREATE ANALYZER flight_cn (TOKENIZER = 'jieba', DICT = ['_default_', '飞箭传输'], FILTERS = ['cnalphanumonly'])".into(),
                None,
            )
            .await
            .unwrap();
        let ticket = info.endpoint[0].ticket.clone().unwrap();
        let stream = client.do_get(ticket).await.unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches[0].num_rows(), 1);

        let info2 = client
            .execute("ANALYZE TEXT '支持飞箭传输协议！' USING flight_cn".into(), None)
            .await
            .unwrap();
        let ticket2 = info2.endpoint[0].ticket.clone().unwrap();
        let stream2 = client.do_get(ticket2).await.unwrap();
        let batches2: Vec<RecordBatch> = stream2.try_collect().await.unwrap();
        let tokens: Vec<&str> = (0..batches2[0].num_rows())
            .map(|i| batches2[0].column(1).as_string::<i32>().value(i))
            .collect();
        assert!(tokens.contains(&"飞箭传输"), "got tokens: {tokens:?}");

        let _ = engine.execute_sql("DROP ANALYZER IF EXISTS flight_cn").await;
        server_task.abort();
    }

    #[tokio::test]
    async fn serverless_read_only_auth_metrics_and_admin_http() {
        use crate::config::EngineConfig;
        use crate::flight_sql::FlightServerOptions;
        use tonic::metadata::{MetadataMap, MetadataValue};

        // 1. DDL parsing for REFRESH STORAGE and WARMUP TABLE
        assert!(matches!(
            try_parse_milvus_ddl("REFRESH STORAGE lake").unwrap(),
            Some(MilvusDdl::RefreshStorage { alias: Some(ref a) }) if a == "lake"
        ));
        assert!(matches!(
            try_parse_milvus_ddl("REFRESH STORAGE").unwrap(),
            Some(MilvusDdl::RefreshStorage { alias: None })
        ));
        assert!(matches!(
            try_parse_milvus_ddl("WARMUP TABLE lake.docs COLUMNS (embedding, body)").unwrap(),
            Some(MilvusDdl::WarmupTable { ref name, columns: Some(ref cols) })
                if name == "lake.docs" && cols == &vec!["embedding".to_string(), "body".to_string()]
        ));

        // 2. Read-only mode + FairSpillPool memory budget + concurrency + metrics
        let engine = Arc::new(
            MilvusSqlEngine::with_config(EngineConfig {
                read_only: true,
                max_memory_mb: 256,
                max_concurrent_queries: 8,
                query_timeout_secs: 15,
                ..Default::default()
            })
            .unwrap(),
        );
        let ok = engine.execute_sql("SELECT 1 + 1 AS two").await.unwrap();
        assert_eq!(ok[0].num_rows(), 1);
        let write_err = engine
            .execute_sql("INSERT INTO lake.docs (id) VALUES (1)")
            .await
            .unwrap_err();
        assert!(
            write_err.to_string().contains("read-only"),
            "unexpected error: {write_err}"
        );

        let prom = engine.metrics().render_prometheus(0, 0);
        assert!(prom.contains("milvus_sql_queries_total{status=\"ok\"} 1"), "{prom}");
        assert!(prom.contains("milvus_sql_queries_total{status=\"error\"} 1"), "{prom}");

        // 3. Flight SQL Bearer + Basic auth verification
        let auth = FlightServerOptions {
            auth_token: Some("s3cr3t".into()),
            basic_auth_user: Some("analyst".into()),
            basic_auth_password: Some("pass123".into()),
            ..Default::default()
        };
        assert!(auth.authorize(&MetadataMap::new()).is_err());

        let mut bad = MetadataMap::new();
        bad.insert("authorization", MetadataValue::from_static("Bearer wrong"));
        assert!(auth.authorize(&bad).is_err());

        let mut good_bearer = MetadataMap::new();
        good_bearer.insert("authorization", MetadataValue::from_static("Bearer s3cr3t"));
        assert!(auth.authorize(&good_bearer).is_ok());

        let mut good_basic = MetadataMap::new();
        good_basic.insert(
            "authorization",
            MetadataValue::from_static("Basic YW5hbHlzdDpwYXNzMTIz"),
        );
        assert!(auth.authorize(&good_basic).is_ok());

        // 4. Admin HTTP server (/healthz, /readyz, /metrics)
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let admin_addr = listener.local_addr().unwrap();
        drop(listener);

        let eng_admin = Arc::clone(&engine);
        let admin_task = tokio::spawn(async move {
            let _ = crate::admin::serve_admin_http(eng_admin, admin_addr).await;
        });

        async fn http_get(addr: std::net::SocketAddr, path: &str) -> String {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = loop {
                match tokio::net::TcpStream::connect(addr).await {
                    Ok(s) => break s,
                    Err(_) => tokio::time::sleep(std::time::Duration::from_millis(20)).await,
                }
            };
            let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut buf = String::new();
            stream.read_to_string(&mut buf).await.unwrap();
            buf
        }

        let health = http_get(admin_addr, "/healthz").await;
        assert!(health.contains("200 OK") && health.contains("\"ok\""), "{health}");

        let ready = http_get(admin_addr, "/readyz").await;
        assert!(ready.contains("200 OK") && ready.contains("\"ready\""), "{ready}");

        let metrics_txt = http_get(admin_addr, "/metrics").await;
        assert!(
            metrics_txt.contains("200 OK")
                && metrics_txt.contains("milvus_sql_queries_total{status=\"ok\"} 1"),
            "{metrics_txt}"
        );

        admin_task.abort();
    }
}
