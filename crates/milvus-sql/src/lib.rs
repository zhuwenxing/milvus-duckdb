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

pub mod ddl;
pub mod flight_sql;
pub mod live_provider;
pub mod provider;
pub mod pushdown;
pub mod udfs;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{BooleanArray, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::catalog::{MemorySchemaProvider, SchemaProvider};
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::datasource::TableProvider;
use datafusion::prelude::{SessionConfig, SessionContext};
use milvus_reader_core::{
    MilvusRestClient, MilvusRestConfig, StorageCollectionTarget, StorageRootResolver,
};
use tokio::sync::RwLock;

use crate::ddl::{
    MilvusDdl, execute_analyzer_ddl, split_sql_statements, try_parse_milvus_ddl,
};
use crate::live_provider::MilvusLiveTableProvider;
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

/// Stateful native FDAP SQL engine for Milvus 3.0 (read-write + dual-mode).
pub struct MilvusSqlEngine {
    ctx: SessionContext,
    /// Snapshot / StorageV3 segment tables (`read_mode = 'snapshot'`).
    tables: RwLock<HashMap<String, Arc<MilvusTableProvider>>>,
    /// Live real-time read-write Milvus tables (`read_mode = 'live'` or `ATTACH`).
    live_tables: RwLock<HashMap<String, Arc<MilvusLiveTableProvider>>>,
    /// Attached Milvus database catalogs (`ATTACH 'milvus://...' AS <alias>`).
    catalogs: RwLock<HashMap<String, AttachedCatalog>>,
}

impl Default for MilvusSqlEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MilvusSqlEngine {
    /// Create a new DataFusion 53 SQL engine with all Milvus UDFs and UDTFs registered.
    pub fn new() -> Self {
        let cfg = SessionConfig::new().with_information_schema(true);
        let ctx = SessionContext::new_with_config(cfg);
        register_all_udfs(&ctx);
        Self {
            ctx,
            tables: RwLock::new(HashMap::new()),
            live_tables: RwLock::new(HashMap::new()),
            catalogs: RwLock::new(HashMap::new()),
        }
    }

    /// Access the underlying DataFusion [`SessionContext`].
    pub fn context(&self) -> &SessionContext {
        &self.ctx
    }

    /// List all currently mounted Milvus table names (both snapshot and live).
    pub async fn list_tables(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tables.read().await.keys().cloned().collect();
        names.extend(self.live_tables.read().await.keys().cloned());
        names.sort();
        names.dedup();
        names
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

    /// Execute a single SQL statement (DDL, DML, index-accelerated query, or general DataFusion SQL).
    pub async fn execute_sql(&self, sql: &str) -> DfResult<Vec<RecordBatch>> {
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return Ok(vec![]);
        }

        // 1. Native Milvus DDL / DML / utility statements
        if let Some(ddl) = try_parse_milvus_ddl(trimmed)? {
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

        // 2. Native SQL index pushdown (Knowhere ANN / Tantivy BM25 / Hybrid RRF / Live ANN)
        let tables_snapshot = self.tables.read().await.clone();
        let live_snapshot = self.live_tables.read().await.clone();
        if let Some(batches) =
            try_execute_index_pushdown(&self.ctx, &tables_snapshot, &live_snapshot, trimmed).await?
        {
            return Ok(batches);
        }

        // 3. General DataFusion 53 SQL
        let df = self.ctx.sql(trimmed).await?;
        df.collect().await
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

        let discovered = StorageRootResolver::list_collections_with_etcd(
            uri,
            &cfg.storage_options,
            etcd_meta.as_ref(),
            milvus_meta.as_ref(),
        )
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let catalog = self.ctx.catalog("datafusion").ok_or_else(|| {
            DataFusionError::Internal("default datafusion catalog missing".into())
        })?;
        let schema_provider: Arc<dyn SchemaProvider> = match catalog.schema(alias) {
            Some(existing) => existing,
            None => {
                let mem = Arc::new(MemorySchemaProvider::new());
                catalog.register_schema(alias, Arc::clone(&mem) as Arc<dyn SchemaProvider>)?;
                mem
            }
        };

        let mut col_ids = Vec::with_capacity(discovered.len());
        let mut table_names = Vec::with_capacity(discovered.len());
        let mut seg_counts = Vec::with_capacity(discovered.len());
        let mut delta_counts = Vec::with_capacity(discovered.len());
        let mut schema_sources = Vec::with_capacity(discovered.len());

        let include_dropped = options
            .get("include_dropped")
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "true" | "1" | "yes"))
            .unwrap_or(false);

        for item in &discovered {
            // When connected to Milvus/etcd metadata, skip orphaned dropped collections awaiting GC
            // unless explicitly requested via `include_dropped = true`.
            if (milvus_meta.is_some() || etcd_meta.is_some())
                && !include_dropped
                && !matches!(item.schema_source, "milvus_metadata" | "etcd_metadata")
            {
                continue;
            }
            let (client, snapshot) = match StorageRootResolver::resolve_collection_with_etcd(
                uri,
                StorageCollectionTarget::ById(item.collection_id),
                &cfg.storage_options,
                etcd_meta.as_ref(),
                milvus_meta.as_ref(),
            )
            .await
            {
                Ok(pair) => pair,
                Err(_) => continue,
            };

            let tbl_short = item.collection_name.clone();
            let qualified = format!("{alias}.{tbl_short}");
            let provider = match MilvusTableProvider::from_resolved_snapshot(
                qualified.clone(),
                uri.to_string(),
                &client,
                &snapshot,
                cfg.pk_column.clone(),
                cfg.ts_column.clone(),
                cfg.apply_deletes,
                cfg.include_system,
            )
            .await
            {
                Ok(p) => Arc::new(p),
                Err(_) => continue,
            };

            let _ = schema_provider.deregister_table(&tbl_short);
            schema_provider.register_table(
                tbl_short,
                Arc::clone(&provider) as Arc<dyn TableProvider>,
            )?;
            self.tables
                .write()
                .await
                .insert(qualified.to_ascii_lowercase(), provider);

            col_ids.push(item.collection_id);
            table_names.push(qualified);
            seg_counts.push(item.segment_count as i64);
            delta_counts.push(item.delta_log_count as i64);
            schema_sources.push(item.schema_source);
        }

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

    async fn exec_detach(&self, alias: &str) -> DfResult<Vec<RecordBatch>> {
        let key = alias.to_ascii_lowercase();
        let removed_cat = self.catalogs.write().await.remove(&key).is_some();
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
                Arc::new(BooleanArray::from(vec![removed_cat || removed_snap])),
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
}
