//! Lazy, TTL-refreshing DataFusion [`SchemaProvider`] for Milvus 3.0 storage roots.
//!
//! Designed for Turbopuffer-style high-tenant-density serverless workloads:
//! - Startup opens **zero** segment manifests and uses ~0 RAM for cold collections.
//! - First query touching `<alias>.<collection>` resolves metadata from etcd / S3 on demand,
//!   opens the [`MilvusTableProvider`], and caches it for `metadata_ttl`.
//! - Stale tables refresh lock-free by atomically swapping the cached `Arc<MilvusTableProvider>`.
//! - Idle cold tables are evicted after `idle_evict_after` so memory returns to ~0.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::catalog::SchemaProvider;
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::datasource::TableProvider;
use milvus_reader_core::{
    DiscoveredCollection, EtcdMetaConfig, MilvusRestConfig, StorageCollectionTarget,
    StorageRootResolver,
};
use tokio::sync::RwLock;

use crate::metrics::EngineMetrics;
use crate::provider::{MilvusTableConfig, MilvusTableProvider};

struct CachedTableEntry {
    collection_id: i64,
    provider: Arc<MilvusTableProvider>,
    opened_at: Instant,
    last_used_at: Instant,
}

/// Summary returned by [`LazyStorageSchemaProvider::refresh_catalog`].
#[derive(Debug, Clone)]
pub struct RefreshSummary {
    pub collections_discovered: usize,
    pub tables_refreshed: usize,
}

/// Lazily resolves Milvus 3.0 collections from a storage root (`s3://<bucket>/<rootPath>`)
/// with etcd MetaStore / REST metadata assist, TTL auto-refresh, and idle eviction.
pub struct LazyStorageSchemaProvider {
    pub alias: String,
    pub uri: String,
    pub cfg: MilvusTableConfig,
    pub etcd_meta: Option<EtcdMetaConfig>,
    pub milvus_meta: Option<MilvusRestConfig>,
    pub include_dropped: bool,
    pub metadata_ttl: Duration,
    /// Shared reference into `MilvusSqlEngine::tables` so AST index pushdown sees lazy tables.
    engine_tables: Arc<RwLock<HashMap<String, Arc<MilvusTableProvider>>>>,
    metrics: Arc<EngineMetrics>,
    /// Lightweight directory of discovered collections (`lowercase_name -> DiscoveredCollection`).
    directory: RwLock<HashMap<String, DiscoveredCollection>>,
    /// Timestamp when `directory` was last refreshed.
    directory_refreshed_at: RwLock<Option<Instant>>,
    /// Lazily opened table providers (`lowercase_name -> CachedTableEntry`).
    opened: RwLock<HashMap<String, CachedTableEntry>>,
}

impl fmt::Debug for LazyStorageSchemaProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyStorageSchemaProvider")
            .field("alias", &self.alias)
            .field("uri", &self.uri)
            .field("metadata_ttl", &self.metadata_ttl)
            .finish()
    }
}

impl LazyStorageSchemaProvider {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        alias: String,
        uri: String,
        cfg: MilvusTableConfig,
        etcd_meta: Option<EtcdMetaConfig>,
        milvus_meta: Option<MilvusRestConfig>,
        include_dropped: bool,
        metadata_ttl: Duration,
        engine_tables: Arc<RwLock<HashMap<String, Arc<MilvusTableProvider>>>>,
        metrics: Arc<EngineMetrics>,
    ) -> Self {
        Self {
            alias,
            uri,
            cfg,
            etcd_meta,
            milvus_meta,
            include_dropped,
            metadata_ttl,
            engine_tables,
            metrics,
            directory: RwLock::new(HashMap::new()),
            directory_refreshed_at: RwLock::new(None),
            opened: RwLock::new(HashMap::new()),
        }
    }

    /// Refresh the lightweight collection directory (without opening segment manifests).
    pub async fn refresh_directory(&self) -> DfResult<Vec<DiscoveredCollection>> {
        let discovered = StorageRootResolver::list_collections_with_etcd(
            &self.uri,
            &self.cfg.storage_options,
            self.etcd_meta.as_ref(),
            self.milvus_meta.as_ref(),
        )
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let filtered: Vec<DiscoveredCollection> = discovered
            .into_iter()
            .filter(|item| {
                if (self.milvus_meta.is_some() || self.etcd_meta.is_some())
                    && !self.include_dropped
                    && !matches!(item.schema_source, "milvus_metadata" | "etcd_metadata")
                {
                    return false;
                }
                true
            })
            .collect();

        let mut dir = self.directory.write().await;
        dir.clear();
        for item in &filtered {
            dir.insert(item.collection_name.to_ascii_lowercase(), item.clone());
        }
        *self.directory_refreshed_at.write().await = Some(Instant::now());
        Ok(filtered)
    }

    /// Refresh the collection directory AND reload all currently active (opened) tables
    /// so newly flushed or compacted segments become visible immediately.
    pub async fn refresh_catalog(&self) -> DfResult<RefreshSummary> {
        let discovered = self.refresh_directory().await?;
        let active_keys: Vec<(String, i64)> = {
            let guard = self.opened.read().await;
            guard
                .iter()
                .map(|(k, e)| (k.clone(), e.collection_id))
                .collect()
        };

        let mut refreshed = 0usize;
        for (key, _old_id) in active_keys {
            let entry = { self.directory.read().await.get(&key).cloned() };
            match entry {
                Some(meta) => {
                    if self.open_and_cache(&meta).await.is_ok() {
                        refreshed += 1;
                    }
                }
                None => {
                    // Collection dropped in Milvus — evict handle from memory.
                    self.opened.write().await.remove(&key);
                    let qualified = format!("{}.{key}", self.alias.to_ascii_lowercase());
                    self.engine_tables.write().await.remove(&qualified);
                }
            }
        }
        self.metrics.catalog_refreshes.fetch_add(1, Ordering::Relaxed);
        Ok(RefreshSummary {
            collections_discovered: discovered.len(),
            tables_refreshed: refreshed,
        })
    }

    /// Evict lazy-opened table handles that have been idle longer than `max_idle`.
    pub async fn evict_idle(&self, max_idle: Duration) -> usize {
        if max_idle.is_zero() {
            return 0;
        }
        let now = Instant::now();
        let mut evicted_keys = Vec::new();
        {
            let mut guard = self.opened.write().await;
            guard.retain(|k, entry| {
                if now.duration_since(entry.last_used_at) > max_idle {
                    evicted_keys.push(k.clone());
                    false
                } else {
                    true
                }
            });
        }
        if !evicted_keys.is_empty() {
            let prefix = self.alias.to_ascii_lowercase();
            let mut tbls = self.engine_tables.write().await;
            for k in &evicted_keys {
                tbls.remove(&format!("{prefix}.{k}"));
            }
            self.metrics
                .lazy_table_evictions
                .fetch_add(evicted_keys.len() as u64, Ordering::Relaxed);
        }
        evicted_keys.len()
    }

    /// Resolve a collection by short table name (`articles`), opening it lazily if cold or stale.
    pub async fn resolve_table(&self, name: &str) -> DfResult<Option<Arc<MilvusTableProvider>>> {
        let key = name.to_ascii_lowercase();
        let now = Instant::now();

        // 1. Fast path: fresh cached table provider (zero etcd / S3 RTT!)
        {
            let mut guard = self.opened.write().await;
            if let Some(entry) = guard.get_mut(&key) {
                let fresh = self.metadata_ttl.is_zero()
                    || now.duration_since(entry.opened_at) < self.metadata_ttl;
                if fresh {
                    entry.last_used_at = now;
                    return Ok(Some(Arc::clone(&entry.provider)));
                }
            }
        }

        // 2. Refresh lightweight directory if missing or past TTL
        let dir_stale = {
            let ts = self.directory_refreshed_at.read().await;
            match *ts {
                None => true,
                Some(t) => !self.metadata_ttl.is_zero() && now.duration_since(t) >= self.metadata_ttl,
            }
        };
        if dir_stale || !self.directory.read().await.contains_key(&key) {
            let _ = self.refresh_directory().await;
        }

        let meta = self.directory.read().await.get(&key).cloned();
        if let Some(item) = meta {
            let provider = self.open_and_cache(&item).await?;
            return Ok(Some(provider));
        }

        // 3. Direct by-name/by-id resolution fallback (in case directory wasn't populated yet)
        let target = if let Some(stripped) = key.strip_prefix("col_")
            && let Ok(cid) = stripped.parse::<i64>()
        {
            StorageCollectionTarget::ById(cid)
        } else {
            StorageCollectionTarget::ByName(name.to_string())
        };
        match StorageRootResolver::resolve_collection_with_etcd(
            &self.uri,
            target,
            &self.cfg.storage_options,
            self.etcd_meta.as_ref(),
            self.milvus_meta.as_ref(),
        )
        .await
        {
            Ok((client, snapshot)) => {
                let qualified = format!("{}.{}", self.alias, snapshot.collection_name);
                let provider = Arc::new(
                    MilvusTableProvider::from_resolved_snapshot(
                        qualified.clone(),
                        self.uri.clone(),
                        &client,
                        &snapshot,
                        self.cfg.pk_column.clone(),
                        self.cfg.ts_column.clone(),
                        self.cfg.apply_deletes,
                        self.cfg.include_system,
                    )
                    .await?,
                );
                let now = Instant::now();
                self.opened.write().await.insert(
                    key.clone(),
                    CachedTableEntry {
                        collection_id: snapshot.collection_id,
                        provider: Arc::clone(&provider),
                        opened_at: now,
                        last_used_at: now,
                    },
                );
                self.engine_tables
                    .write()
                    .await
                    .insert(qualified.to_ascii_lowercase(), Arc::clone(&provider));
                self.metrics.lazy_table_loads.fetch_add(1, Ordering::Relaxed);
                Ok(Some(provider))
            }
            Err(_) => Ok(None),
        }
    }

    async fn open_and_cache(
        &self,
        item: &DiscoveredCollection,
    ) -> DfResult<Arc<MilvusTableProvider>> {
        let (client, snapshot) = StorageRootResolver::resolve_collection_with_etcd(
            &self.uri,
            StorageCollectionTarget::ById(item.collection_id),
            &self.cfg.storage_options,
            self.etcd_meta.as_ref(),
            self.milvus_meta.as_ref(),
        )
        .await
        .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let qualified = format!("{}.{}", self.alias, item.collection_name);
        let provider = Arc::new(
            MilvusTableProvider::from_resolved_snapshot(
                qualified.clone(),
                self.uri.clone(),
                &client,
                &snapshot,
                self.cfg.pk_column.clone(),
                self.cfg.ts_column.clone(),
                self.cfg.apply_deletes,
                self.cfg.include_system,
            )
            .await?,
        );
        let key = item.collection_name.to_ascii_lowercase();
        let now = Instant::now();
        self.opened.write().await.insert(
            key,
            CachedTableEntry {
                collection_id: item.collection_id,
                provider: Arc::clone(&provider),
                opened_at: now,
                last_used_at: now,
            },
        );
        self.engine_tables
            .write()
            .await
            .insert(qualified.to_ascii_lowercase(), Arc::clone(&provider));
        self.metrics.lazy_table_loads.fetch_add(1, Ordering::Relaxed);
        Ok(provider)
    }

    /// Number of currently opened table handles held in RAM for this mount.
    pub async fn loaded_count(&self) -> usize {
        self.opened.read().await.len()
    }
}

#[async_trait]
impl SchemaProvider for LazyStorageSchemaProvider {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn table_names(&self) -> Vec<String> {
        if let Ok(guard) = self.directory.try_read() {
            let mut names: Vec<String> = guard
                .values()
                .map(|d| d.collection_name.clone())
                .collect();
            names.sort();
            return names;
        }
        Vec::new()
    }

    async fn table(&self, name: &str) -> DfResult<Option<Arc<dyn TableProvider>>> {
        Ok(self
            .resolve_table(name)
            .await?
            .map(|p| p as Arc<dyn TableProvider>))
    }

    fn table_exist(&self, name: &str) -> bool {
        let key = name.to_ascii_lowercase();
        if let Ok(guard) = self.opened.try_read()
            && guard.contains_key(&key)
        {
            return true;
        }
        if let Ok(guard) = self.directory.try_read() {
            return guard.contains_key(&key);
        }
        false
    }
}
