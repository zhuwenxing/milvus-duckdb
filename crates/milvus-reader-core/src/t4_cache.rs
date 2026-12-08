//! Tiered RAM + local NVMe/disk object-store cache powered directly by `spiraldb/t4` (`0.3.2`).
//!
//! `t4 0.3.2` implements our exact `object_store 0.13::ObjectStore` trait natively (zero bridge,
//! zero copying). Every S3/MinIO read — StorageV3 Avro manifests, Vortex v2 column groups, Parquet
//! deltalogs, TEXT LOBs, Knowhere index downloads, and zero-unpack Tantivy `MVSIDXV3` byte-range
//! reads — flows through a shared process-wide (or multi-process shared) `T4Caching` pool with
//! unified RAM + disk capacity limits and CLOCK eviction.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use t4::T4Caching;
use t4::policy::{
    Admit, BlockKey, BlockRead, ChunkId, ClockPolicy, DiskHit, MemoryVictim, PlacementPolicy, Tier,
    TierSizes,
};

use crate::error::{Error, Result};

static T4_INSTANCES: AtomicU64 = AtomicU64::new(0);
static T4_MEMORY_HITS: AtomicU64 = AtomicU64::new(0);
static T4_DISK_HITS: AtomicU64 = AtomicU64::new(0);
static T4_REMOTE_READS: AtomicU64 = AtomicU64::new(0);
static T4_MEMORY_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static T4_DISK_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static T4_FALLBACK_ERRORS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of process-wide `spiraldb/t4` L2 block-cache counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct T4CacheStats {
    pub enabled: bool,
    pub instances: u64,
    pub memory_hits: u64,
    pub disk_hits: u64,
    pub remote_reads: u64,
    pub memory_evictions: u64,
    pub disk_evictions: u64,
    pub fallback_errors: u64,
}

pub fn t4_cache_stats() -> T4CacheStats {
    T4CacheStats {
        enabled: !is_t4_disabled_by_env(),
        instances: T4_INSTANCES.load(Ordering::Relaxed),
        memory_hits: T4_MEMORY_HITS.load(Ordering::Relaxed),
        disk_hits: T4_DISK_HITS.load(Ordering::Relaxed),
        remote_reads: T4_REMOTE_READS.load(Ordering::Relaxed),
        memory_evictions: T4_MEMORY_EVICTIONS.load(Ordering::Relaxed),
        disk_evictions: T4_DISK_EVICTIONS.load(Ordering::Relaxed),
        fallback_errors: T4_FALLBACK_ERRORS.load(Ordering::Relaxed),
    }
}

pub fn reset_t4_cache_stats() {
    T4_MEMORY_HITS.store(0, Ordering::Relaxed);
    T4_DISK_HITS.store(0, Ordering::Relaxed);
    T4_REMOTE_READS.store(0, Ordering::Relaxed);
    T4_MEMORY_EVICTIONS.store(0, Ordering::Relaxed);
    T4_DISK_EVICTIONS.store(0, Ordering::Relaxed);
    T4_FALLBACK_ERRORS.store(0, Ordering::Relaxed);
}

fn is_t4_disabled_by_env() -> bool {
    matches!(
        std::env::var("MILVUS_DUCKDB_T4_DISABLE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn env_bool(key: &str, default: bool) -> bool {
    match std::env::var(key)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "1" | "true" | "yes" => true,
        "0" | "false" | "no" => false,
        _ => default,
    }
}

/// Configuration for a `spiraldb/t4` RAM + disk block cache instance.
#[derive(Debug, Clone)]
pub struct T4CacheConfig {
    /// RAM tier budget in bytes (rounded down to 1 MiB blocks, minimum 1 MiB).
    pub memory_capacity_bytes: u64,
    /// Local disk cache file capacity in bytes (minimum 1 MiB).
    pub disk_capacity_bytes: u64,
    /// Directory where `t4` stores its disk cache file (and optional persistence log).
    pub cache_dir: PathBuf,
    /// Bypass OS page cache (`O_DIRECT`). Defaults to `false` so overlayfs/tmpfs/ext4
    /// work universally; set `MILVUS_DUCKDB_T4_DIRECT_IO=1` on dedicated NVMe volumes.
    pub direct_io: bool,
    /// Enable `t4` multi-process shared cache (`memfd`/POSIX shm).
    pub multiprocess_sharing: bool,
    /// Enable `t4` CRC32C persistence log so disk blocks survive process restarts.
    pub persist_log: bool,
}

impl T4CacheConfig {
    pub fn from_env() -> Self {
        let mem_mb = env_u64("MILVUS_DUCKDB_T4_MEM_MB", 128);
        let disk_mb = env_u64("MILVUS_DUCKDB_T4_DISK_MB", 512);
        let cache_dir = if let Ok(dir) = std::env::var("MILVUS_DUCKDB_T4_DIR")
            && !dir.is_empty()
        {
            PathBuf::from(dir)
        } else if let Ok(base) = std::env::var("MILVUS_DUCKDB_CACHE_DIR")
            && !base.is_empty()
        {
            PathBuf::from(base).join("t4")
        } else {
            std::env::temp_dir().join("milvus-duckdb-index-cache").join("t4")
        };

        Self {
            memory_capacity_bytes: mem_mb.saturating_mul(1024 * 1024).max(1024 * 1024),
            disk_capacity_bytes: disk_mb.saturating_mul(1024 * 1024).max(1024 * 1024),
            cache_dir,
            direct_io: env_bool("MILVUS_DUCKDB_T4_DIRECT_IO", false),
            multiprocess_sharing: env_bool("MILVUS_DUCKDB_T4_SHARED", false),
            persist_log: env_bool("MILVUS_DUCKDB_T4_PERSIST", false),
        }
    }
}

/// Process-wide registry so every `StorageClient::open` against the same remote
/// bucket/endpoint reuses the exact same warm `T4Caching` pool across SQL queries.
fn global_t4_registry() -> &'static RwLock<HashMap<String, Arc<dyn ObjectStore>>> {
    static REGISTRY: OnceLock<RwLock<HashMap<String, Arc<dyn ObjectStore>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn clear_t4_cache_registry() {
    if let Ok(mut guard) = global_t4_registry().write() {
        guard.clear();
        T4_INSTANCES.store(0, Ordering::Relaxed);
    }
}

/// Wrap a remote `object_store 0.13` store in a shared process-wide `T4Caching`
/// instance keyed by `registry_key` (bucket + endpoint + region).
///
/// Falls back transparently to `inner` if `MILVUS_DUCKDB_T4_DISABLE=1` or if the
/// host environment cannot create the disk cache file.
pub fn wrap_remote_store_with_t4(
    registry_key: &str,
    inner: Arc<dyn ObjectStore>,
) -> Arc<dyn ObjectStore> {
    if is_t4_disabled_by_env() {
        return inner;
    }

    if let Ok(guard) = global_t4_registry().read()
        && let Some(cached) = guard.get(registry_key)
    {
        return Arc::clone(cached);
    }

    let cfg = T4CacheConfig::from_env();
    let hash = fnv1a_64(registry_key.as_bytes());
    match wrap_store_with_t4_config(inner.clone(), &cfg, hash) {
        Ok(wrapped) => {
            if let Ok(mut guard) = global_t4_registry().write() {
                if let Some(existing) = guard.get(registry_key) {
                    return Arc::clone(existing);
                }
                guard.insert(registry_key.to_string(), Arc::clone(&wrapped));
                T4_INSTANCES.fetch_add(1, Ordering::Relaxed);
            }
            wrapped
        }
        Err(_) => {
            T4_FALLBACK_ERRORS.fetch_add(1, Ordering::Relaxed);
            inner
        }
    }
}

/// Explicitly build a `T4Caching`-backed `object_store 0.13` wrapper with a custom
/// [`T4CacheConfig`] (used both by [`wrap_remote_store_with_t4`] and unit tests).
pub fn wrap_store_with_t4_config(
    inner: Arc<dyn ObjectStore>,
    cfg: &T4CacheConfig,
    slot_id: u64,
) -> Result<Arc<dyn ObjectStore>> {
    std::fs::create_dir_all(&cfg.cache_dir)?;

    let pid_tag = if cfg.multiprocess_sharing || cfg.persist_log {
        "shared".to_string()
    } else {
        format!("p{}", std::process::id())
    };
    let disk_file = cfg
        .cache_dir
        .join(format!("t4_{slot_id:016x}_{pid_tag}.cache"));

    let etag_inner: Arc<dyn ObjectStore> = Arc::new(EnsureEtagStore { inner });
    let mut builder = T4Caching::builder(etag_inner)
        .with_memory_capacity(cfg.memory_capacity_bytes)
        .with_disk_file(&disk_file, cfg.disk_capacity_bytes)
        .with_direct_io(cfg.direct_io)
        .with_placement_policy(|sizes| InstrumentedClockPolicy::new(sizes))
        .with_sleep(|after| Box::pin(tokio::time::sleep(after)));

    if cfg.persist_log {
        let log_file = cfg
            .cache_dir
            .join(format!("t4_{slot_id:016x}_{pid_tag}.log"));
        builder = builder.with_log_file(log_file);
    }
    if cfg.multiprocess_sharing {
        builder = builder.with_multiprocess_sharing();
    }

    let cached = builder
        .build()
        .map_err(|e| Error::InvalidArgument(format!("failed to initialize t4 cache: {e}")))?;

    Ok(Arc::new(cached))
}

/// CLOCK placement policy wrapping `t4::policy::ClockPolicy` with atomic observability.
struct InstrumentedClockPolicy {
    inner: ClockPolicy,
}

impl InstrumentedClockPolicy {
    fn new(sizes: TierSizes) -> Self {
        Self {
            inner: ClockPolicy::new(sizes.memory_chunks(), sizes.disk_chunks()),
        }
    }
}

impl PlacementPolicy for InstrumentedClockPolicy {
    fn on_memory_hit(&self, chunk: ChunkId, read: &BlockRead<'_>) {
        T4_MEMORY_HITS.fetch_add(1, Ordering::Relaxed);
        self.inner.on_memory_hit(chunk, read);
    }

    fn on_disk_hit(&self, chunk: ChunkId, read: &BlockRead<'_>) -> DiskHit {
        T4_DISK_HITS.fetch_add(1, Ordering::Relaxed);
        self.inner.on_disk_hit(chunk, read)
    }

    fn on_remote_read(&self, read: &BlockRead<'_>) -> Admit {
        T4_REMOTE_READS.fetch_add(1, Ordering::Relaxed);
        self.inner.on_remote_read(read)
    }

    fn on_admit(&self, tier: Tier, chunk: ChunkId, block: BlockKey) {
        self.inner.on_admit(tier, chunk, block);
    }

    fn pick_memory_victims(&self, count: usize) -> Vec<MemoryVictim> {
        let victims = self.inner.pick_memory_victims(count);
        T4_MEMORY_EVICTIONS.fetch_add(victims.len() as u64, Ordering::Relaxed);
        victims
    }

    fn pick_disk_victims(&self, count: usize) -> Vec<ChunkId> {
        let victims = self.inner.pick_disk_victims(count);
        T4_DISK_EVICTIONS.fetch_add(victims.len() as u64, Ordering::Relaxed);
        victims
    }
}

/// Thin pass-through that preserves S3/MinIO ETags verbatim and only synthesizes a
/// deterministic ETag when an upstream mock/local store returns `e_tag: None`
/// (`t4` requires `e_tag.is_some()` to admit objects into cache).
#[derive(Debug)]
struct EnsureEtagStore {
    inner: Arc<dyn ObjectStore>,
}

impl fmt::Display for EnsureEtagStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EnsureEtagStore({})", self.inner)
    }
}

fn ensure_etag(mut meta: ObjectMeta) -> ObjectMeta {
    if meta.e_tag.is_none() {
        meta.e_tag = Some(format!(
            "sz{}-ts{}",
            meta.size,
            meta.last_modified.timestamp_nanos_opt().unwrap_or(0)
        ));
    }
    meta
}

#[async_trait]
impl ObjectStore for EnsureEtagStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let mut res = self.inner.get_opts(location, options).await?;
        res.meta = ensure_etag(res.meta);
        Ok(res)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner
            .list(prefix)
            .map(|res| res.map(ensure_etag))
            .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner
            .list_with_offset(prefix, offset)
            .map(|res| res.map(ensure_etag))
            .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let mut res = self.inner.list_with_delimiter(prefix).await?;
        res.objects = res.objects.into_iter().map(ensure_etag).collect();
        Ok(res)
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use object_store::memory::InMemory;
    use object_store::{ObjectStoreExt, PutPayload};

    use super::*;

    #[tokio::test]
    async fn t4_caches_reads_natively_on_object_store_013_and_records_hits() {
        let dir = tempfile::tempdir().unwrap();
        let raw = Arc::new(InMemory::new());
        let path = Path::from("files/test_segment/data.bin");
        let payload: Vec<u8> = (0..(128 * 1024)).map(|i| (i % 251) as u8).collect();
        raw.put(&path, PutPayload::from_bytes(Bytes::from(payload.clone())))
            .await
            .unwrap();

        let cfg = T4CacheConfig {
            memory_capacity_bytes: 4 * 1024 * 1024,
            disk_capacity_bytes: 8 * 1024 * 1024,
            cache_dir: dir.path().to_path_buf(),
            direct_io: false,
            multiprocess_sharing: false,
            persist_log: false,
        };
        let cached = wrap_store_with_t4_config(raw, &cfg, 0x1234).unwrap();

        let before = t4_cache_stats();
        let r1 = cached.get_range(&path, 1024..8192).await.unwrap();
        assert_eq!(r1.as_ref(), &payload[1024..8192]);
        let after_cold = t4_cache_stats();
        assert!(
            after_cold.remote_reads > before.remote_reads,
            "first read should fetch from remote store: before={before:?} after={after_cold:?}"
        );

        let r2 = cached.get_range(&path, 2048..65536).await.unwrap();
        assert_eq!(r2.as_ref(), &payload[2048..65536]);
        let after_warm = t4_cache_stats();
        assert!(
            after_warm.memory_hits > after_cold.memory_hits,
            "second read within same 1MiB block should hit t4 RAM tier: cold={after_cold:?} warm={after_warm:?}"
        );
    }
}
