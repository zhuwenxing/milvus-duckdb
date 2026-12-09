//! Declarative serverless server configuration (`server.toml`) for `milvus-sql serve`.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Top-level `server.toml` configuration for the stateless serverless SQL engine.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub server: ServerListenConfig,
    pub limits: LimitsConfig,
    pub cache: CacheConfig,
    /// Declarative Milvus 3.0 storage roots mounted automatically at startup.
    pub storage: Vec<StorageMountConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerListenConfig {
    /// Arrow Flight SQL 58 gRPC listen address (default `0.0.0.0:50051`).
    pub listen: String,
    /// Optional HTTP admin listen address for `/healthz`, `/readyz`, `/metrics` (e.g. `0.0.0.0:9091`).
    pub admin_listen: Option<String>,
    /// Enforce strict read-only lakehouse mode (rejects INSERT/UPSERT/DELETE/CREATE TABLE/DROP TABLE).
    pub read_only: bool,
    /// Optional Bearer token required on all Flight SQL requests (also checks `MILVUS_SQL_AUTH_TOKEN`).
    pub auth_token: Option<String>,
    /// Optional HTTP Basic auth username (for JDBC / DBeaver / Flight SQL `do_handshake`).
    pub basic_auth_user: Option<String>,
    /// Optional HTTP Basic auth password.
    pub basic_auth_password: Option<String>,
    /// Optional PEM certificate path to enable TLS on the Flight SQL gRPC server.
    pub tls_cert: Option<String>,
    /// Optional PEM private key path to enable TLS on the Flight SQL gRPC server.
    pub tls_key: Option<String>,
    /// Emit structured JSON query audit logs to stderr.
    pub audit_log: bool,
}

impl Default for ServerListenConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:50051".into(),
            admin_listen: None,
            read_only: false,
            auth_token: None,
            basic_auth_user: None,
            basic_auth_password: None,
            tls_cert: None,
            tls_key: None,
            audit_log: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LimitsConfig {
    /// DataFusion `FairSpillPool` memory budget in MiB (`0` = unlimited).
    pub max_memory_mb: usize,
    /// Local directory used by DataFusion `DiskManager` when spilling large sorts/aggregations.
    pub spill_dir: Option<String>,
    /// Maximum concurrent executing SQL queries (`0` = unlimited).
    pub max_concurrent_queries: usize,
    /// Per-statement execution timeout in seconds (`0` = unlimited).
    pub query_timeout_secs: u64,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        Self {
            max_memory_mb: 0,
            spill_dir: None,
            max_concurrent_queries: 64,
            query_timeout_secs: 120,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    /// How long resolved collection metadata / segment lists stay fresh before re-checking etcd/S3.
    pub metadata_ttl_secs: u64,
    /// Evict lazy-opened table handles idle longer than this many seconds (`0` = never evict).
    pub lazy_table_evict_secs: u64,
    /// Interval in seconds for background metadata refresh + idle handle eviction (`0` = disabled).
    pub background_sweep_secs: u64,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            metadata_ttl_secs: 30,
            lazy_table_evict_secs: 600,
            background_sweep_secs: 30,
        }
    }
}

/// One declarative Milvus 3.0 storage root mounted as a DataFusion schema `<alias>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageMountConfig {
    pub alias: String,
    pub uri: String,
    pub etcd_endpoints: Option<String>,
    pub etcd_root_path: Option<String>,
    pub etcd_username: Option<String>,
    pub etcd_password: Option<String>,
    pub milvus_endpoint: Option<String>,
    pub token: Option<String>,
    pub db_name: String,
    pub s3_endpoint: Option<String>,
    pub s3_region: Option<String>,
    pub s3_access_key: Option<String>,
    pub s3_secret_key: Option<String>,
    pub s3_allow_http: bool,
    /// Lazy mount (default `true`): opens 0 segment manifests at startup; resolves tables on first query.
    pub lazy: bool,
    pub include_dropped: bool,
    pub include_system: bool,
    pub apply_deletes: bool,
    /// Optional per-mount metadata refresh TTL override in seconds.
    pub metadata_ttl_secs: Option<u64>,
    /// Optional list of collection names to proactively warm into L2 `t4` NVMe + L1 RAM at startup.
    pub warmup_tables: Vec<String>,
}

impl Default for StorageMountConfig {
    fn default() -> Self {
        Self {
            alias: "lake".into(),
            uri: String::new(),
            etcd_endpoints: None,
            etcd_root_path: None,
            etcd_username: None,
            etcd_password: None,
            milvus_endpoint: None,
            token: None,
            db_name: "default".into(),
            s3_endpoint: None,
            s3_region: None,
            s3_access_key: None,
            s3_secret_key: None,
            s3_allow_http: false,
            lazy: true,
            include_dropped: false,
            include_system: false,
            apply_deletes: true,
            metadata_ttl_secs: None,
            warmup_tables: Vec::new(),
        }
    }
}

impl StorageMountConfig {
    /// Convert into the standard lowercase options map accepted by `ATTACH STORAGE`.
    pub fn to_options_map(&self) -> HashMap<String, String> {
        let mut opts = HashMap::new();
        if let Some(v) = &self.etcd_endpoints {
            opts.insert("etcd_endpoints".into(), v.clone());
        }
        if let Some(v) = &self.etcd_root_path {
            opts.insert("etcd_root_path".into(), v.clone());
        }
        if let Some(v) = &self.etcd_username {
            opts.insert("etcd_username".into(), v.clone());
        }
        if let Some(v) = &self.etcd_password {
            opts.insert("etcd_password".into(), v.clone());
        }
        if let Some(v) = &self.milvus_endpoint {
            opts.insert("milvus_endpoint".into(), v.clone());
        }
        if let Some(v) = &self.token {
            opts.insert("token".into(), v.clone());
        }
        opts.insert("db_name".into(), self.db_name.clone());
        if let Some(v) = &self.s3_endpoint {
            opts.insert("s3_endpoint".into(), v.clone());
        }
        if let Some(v) = &self.s3_region {
            opts.insert("s3_region".into(), v.clone());
        }
        if let Some(v) = &self.s3_access_key {
            opts.insert("s3_access_key".into(), v.clone());
        }
        if let Some(v) = &self.s3_secret_key {
            opts.insert("s3_secret_key".into(), v.clone());
        }
        if self.s3_allow_http {
            opts.insert("s3_allow_http".into(), "true".into());
        }
        opts.insert("lazy".into(), self.lazy.to_string());
        if self.include_dropped {
            opts.insert("include_dropped".into(), "true".into());
        }
        if self.include_system {
            opts.insert("include_system".into(), "true".into());
        }
        opts.insert("apply_deletes".into(), self.apply_deletes.to_string());
        if let Some(ttl) = self.metadata_ttl_secs {
            opts.insert("metadata_ttl_secs".into(), ttl.to_string());
        }
        opts
    }
}

/// Runtime engine guardrails constructed from [`ServerConfig`] or programmatically.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub read_only: bool,
    pub max_memory_mb: usize,
    pub spill_dir: Option<String>,
    pub max_concurrent_queries: usize,
    pub query_timeout_secs: u64,
    pub metadata_ttl_secs: u64,
    pub lazy_table_evict_secs: u64,
    pub audit_log: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            read_only: false,
            max_memory_mb: 0,
            spill_dir: None,
            max_concurrent_queries: 0,
            query_timeout_secs: 0,
            metadata_ttl_secs: 30,
            lazy_table_evict_secs: 600,
            audit_log: false,
        }
    }
}

impl ServerConfig {
    /// Load and parse a TOML configuration file, applying standard `MILVUS_SQL_*` env fallbacks.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read config {:?}: {e}", path.as_ref()))?;
        let mut cfg: Self = toml::from_str(&raw)
            .map_err(|e| format!("failed to parse TOML config {:?}: {e}", path.as_ref()))?;
        cfg.apply_env_overrides();
        Ok(cfg)
    }

    pub fn apply_env_overrides(&mut self) {
        if self.server.auth_token.as_deref().unwrap_or("").is_empty()
            && let Ok(tok) = std::env::var("MILVUS_SQL_AUTH_TOKEN")
            && !tok.trim().is_empty()
        {
            self.server.auth_token = Some(tok);
        }
        if let Ok(ro) = std::env::var("MILVUS_SQL_READ_ONLY")
            && matches!(ro.to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        {
            self.server.read_only = true;
        }
    }

    pub fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            read_only: self.server.read_only,
            max_memory_mb: self.limits.max_memory_mb,
            spill_dir: self.limits.spill_dir.clone(),
            max_concurrent_queries: self.limits.max_concurrent_queries,
            query_timeout_secs: self.limits.query_timeout_secs,
            metadata_ttl_secs: self.cache.metadata_ttl_secs,
            lazy_table_evict_secs: self.cache.lazy_table_evict_secs,
            audit_log: self.server.audit_log,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_declarative_server_toml() {
        let raw = r#"
[server]
listen = "0.0.0.0:50051"
admin_listen = "0.0.0.0:9091"
read_only = true
auth_token = "secret-token"
audit_log = true

[limits]
max_memory_mb = 2048
max_concurrent_queries = 32
query_timeout_secs = 60

[cache]
metadata_ttl_secs = 15
lazy_table_evict_secs = 300

[[storage]]
alias = "lake"
uri = "s3://milvus-bucket/files"
etcd_endpoints = "http://etcd:2379"
s3_endpoint = "http://minio:9000"
s3_allow_http = true
lazy = true
warmup_tables = ["articles"]
"#;
        let cfg: ServerConfig = toml::from_str(raw).unwrap();
        assert_eq!(cfg.server.listen, "0.0.0.0:50051");
        assert_eq!(cfg.server.admin_listen.as_deref(), Some("0.0.0.0:9091"));
        assert!(cfg.server.read_only);
        assert_eq!(cfg.limits.max_memory_mb, 2048);
        assert_eq!(cfg.limits.max_concurrent_queries, 32);
        assert_eq!(cfg.limits.query_timeout_secs, 60);
        assert_eq!(cfg.storage.len(), 1);
        assert_eq!(cfg.storage[0].alias, "lake");
        assert!(cfg.storage[0].lazy);
        assert_eq!(cfg.storage[0].warmup_tables, vec!["articles"]);
    }
}
