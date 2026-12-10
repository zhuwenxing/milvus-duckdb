//! Unified object storage access built on `object_store 0.13`.

use std::path::Path as StdPath;
use std::sync::Arc;

use bytes::Bytes;
use object_store::aws::AmazonS3Builder;
use object_store::local::LocalFileSystem;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt};
use url::Url;

use crate::error::{Error, Result};

/// Optional S3/object-store configuration overrides (e.g., bridged from DuckDB
/// `CREATE SECRET (TYPE S3, ...)`).
#[derive(Debug, Clone, Default)]
pub struct StorageOptions {
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub session_token: Option<String>,
    pub allow_http: bool,
    pub virtual_hosted_style: bool,
}

/// Resolved object store handle paired with a normalized root prefix.
#[derive(Clone)]
pub struct StorageClient {
    store: Arc<dyn ObjectStore>,
    /// Underlying uncached object store (before `t4` 1 MiB block wrapping), used for
    /// tiny scattered point reads (e.g., 4 KiB binlog probes & 768 B IxRF refine rows)
    /// where 1 MiB block alignment would cause >100× read amplification and cache pollution.
    raw_store: Arc<dyn ObjectStore>,
    /// Root prefix inside `store` (no leading or trailing slash).
    root_prefix: String,
    /// Original URI/path string for diagnostics.
    root_uri: String,
    /// Whether backed by local filesystem (needed for Vortex local open path).
    local_root: Option<String>,
}

impl StorageClient {
    /// Open a local path or cloud URI (`s3://bucket/prefix`, `s3a://bucket/prefix`,
    /// `minio://host:port/bucket/prefix`, `file:///abs/path`).
    pub fn open(uri_or_path: &str, opts: &StorageOptions) -> Result<Self> {
        let trimmed = uri_or_path.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return Err(Error::InvalidArgument(
                "storage path cannot be empty".into(),
            ));
        }

        if let Some((bucket, prefix, uri_endpoint)) = parse_s3_compatible_uri(trimmed)? {
            let mut builder = AmazonS3Builder::from_env().with_bucket_name(&bucket);
            // Explicit opts.endpoint (e.g. external LoadBalancer) takes precedence over
            // an in-cluster authority embedded in `minio://host:port/bucket/...`.
            let effective_endpoint = opts.endpoint.as_deref().or(uri_endpoint.as_deref());
            if let Some(endpoint) = effective_endpoint {
                builder = builder.with_endpoint(endpoint);
            }
            if let Some(region) = &opts.region {
                builder = builder.with_region(region);
            } else if effective_endpoint.is_some() {
                builder = builder.with_region("us-east-1");
            }
            if let Some(key) = &opts.access_key_id {
                builder = builder.with_access_key_id(key);
            }
            if let Some(secret) = &opts.secret_access_key {
                builder = builder.with_secret_access_key(secret);
            }
            if let Some(token) = &opts.session_token {
                builder = builder.with_token(token);
            }
            if opts.allow_http || effective_endpoint.is_some_and(|e| e.starts_with("http://")) {
                builder = builder.with_allow_http(true);
            }
            if opts.virtual_hosted_style {
                builder = builder.with_virtual_hosted_style_request(true);
            }
            let raw_store: Arc<dyn ObjectStore> = Arc::new(builder.build()?);
            #[cfg(all(unix, feature = "t4-cache"))]
            let store = {
                let registry_key = format!(
                    "s3|{}|{}|{}|{}",
                    bucket,
                    effective_endpoint.unwrap_or(""),
                    opts.region.as_deref().unwrap_or(""),
                    opts.access_key_id.as_deref().unwrap_or(""),
                );
                crate::t4_cache::wrap_remote_store_with_t4(&registry_key, Arc::clone(&raw_store))
            };
            #[cfg(not(all(unix, feature = "t4-cache")))]
            let store = Arc::clone(&raw_store);
            return Ok(Self {
                store,
                raw_store,
                root_prefix: prefix,
                root_uri: trimmed.to_string(),
                local_root: None,
            });
        }

        let local_path = if trimmed.starts_with("file://") {
            let parsed = Url::parse(trimmed)?;
            parsed
                .to_file_path()
                .map_err(|()| Error::InvalidArgument(format!("invalid file URI: {uri_or_path}")))?
        } else {
            StdPath::new(trimmed).to_path_buf()
        };

        let canonical = if local_path.exists() {
            std::fs::canonicalize(&local_path)?
        } else {
            local_path
        };

        let store: Arc<dyn ObjectStore> = Arc::new(LocalFileSystem::new_with_prefix(&canonical)?);
        let raw_store = Arc::clone(&store);
        Ok(Self {
            store,
            raw_store,
            root_prefix: String::new(),
            root_uri: canonical.to_string_lossy().into_owned(),
            local_root: Some(canonical.to_string_lossy().into_owned()),
        })
    }

    pub fn store(&self) -> Arc<dyn ObjectStore> {
        Arc::clone(&self.store)
    }

    pub fn root_uri(&self) -> &str {
        &self.root_uri
    }

    pub fn local_root(&self) -> Option<&str> {
        self.local_root.as_deref()
    }

    /// Resolve a relative path under `root_prefix` into an [`ObjectPath`].
    pub fn resolve(&self, relative: &str) -> ObjectPath {
        let rel = relative.trim_start_matches('/');
        if self.root_prefix.is_empty() {
            ObjectPath::from(rel)
        } else if rel.is_empty() {
            ObjectPath::from(self.root_prefix.as_str())
        } else {
            ObjectPath::from(format!("{}/{}", self.root_prefix, rel))
        }
    }

    /// Resolve to an absolute local path if backed by local filesystem.
    pub fn resolve_local_path(&self, relative: &str) -> Option<String> {
        let root = self.local_root.as_deref()?;
        let rel = relative.trim_start_matches('/');
        if rel.is_empty() {
            Some(root.to_string())
        } else {
            Some(format!("{root}/{rel}"))
        }
    }

    /// Read a complete object into memory (for manifests and small metadata).
    pub async fn get_bytes(&self, relative: &str) -> Result<Bytes> {
        let path = self.resolve(relative);
        let result = self.store.get(&path).await?;
        Ok(result.bytes().await?)
    }

    /// Read a byte range `[start, end)` directly through the underlying store / `t4` cache.
    pub async fn get_range(&self, relative: &str, start: u64, end: u64) -> Result<Bytes> {
        let path = self.resolve(relative);
        Ok(self.store.get_range(&path, start..end).await?)
    }

    /// Read a tiny byte range `[start, end)` directly from the raw object store, bypassing
    /// `t4`'s 1 MiB block rounding to prevent read amplification & cache pollution on
    /// scattered point reads (e.g., 4 KiB binlog probes and 768 B IxRF refine rows).
    pub async fn get_range_direct(&self, relative: &str, start: u64, end: u64) -> Result<Bytes> {
        let path = self.resolve(relative);
        Ok(self.raw_store.get_range(&path, start..end).await?)
    }

    /// Check object existence and return its byte length.
    pub async fn head_size(&self, relative: &str) -> Result<u64> {
        let path = self.resolve(relative);
        let meta = self.store.head(&path).await?;
        Ok(meta.size)
    }

    /// List all object keys under `relative_prefix`, returning paths relative to
    /// this `StorageClient`'s `root_prefix`.
    pub async fn list_prefix(&self, relative_prefix: &str) -> Result<Vec<String>> {
        use futures::TryStreamExt;
        let prefix = self.resolve(relative_prefix);
        let prefix_opt = if prefix.as_ref().is_empty() {
            None
        } else {
            Some(&prefix)
        };
        let mut stream = self.store.list(prefix_opt);
        let strip = if self.root_prefix.is_empty() {
            None
        } else {
            Some(format!("{}/", self.root_prefix.trim_matches('/')))
        };
        let mut out = Vec::new();
        while let Some(meta) = stream.try_next().await? {
            let key = meta.location.to_string();
            let rel = match &strip {
                Some(p) => key.strip_prefix(p.as_str()).unwrap_or(&key).to_string(),
                None => key,
            };
            out.push(rel);
        }
        Ok(out)
    }
}

/// Parse Milvus 3.0 object storage URIs into `(bucket, key_prefix, optional_endpoint)`:
/// - `s3://<bucket>[/<prefix>]` -> `(bucket, prefix, None)`
/// - `s3a://<bucket>[/<prefix>]` -> `(bucket, prefix, None)`
/// - `minio://<host>:<port>/<bucket>[/<prefix>]` -> `(bucket, prefix, Some("http://<host>:<port>"))`
/// - `minio://<bucket>[/<prefix>]` (when authority has no `:` or `.`) -> `(bucket, prefix, None)`
pub(crate) fn parse_s3_compatible_uri(
    uri: &str,
) -> Result<Option<(String, String, Option<String>)>> {
    if let Some(rest) = uri
        .strip_prefix("s3://")
        .or_else(|| uri.strip_prefix("s3a://"))
    {
        let (bucket, prefix) = match rest.find('/') {
            Some(idx) => (&rest[..idx], rest[idx + 1..].trim_matches('/')),
            None => (rest, ""),
        };
        if bucket.is_empty() {
            return Err(Error::InvalidArgument(format!("missing bucket in {uri}")));
        }
        return Ok(Some((bucket.to_string(), prefix.to_string(), None)));
    }

    if let Some(rest) = uri.strip_prefix("minio://") {
        let mut parts = rest.splitn(3, '/');
        let first = parts.next().unwrap_or("");
        let second = parts.next();
        let third = parts.next();
        if first.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "missing authority/bucket in {uri}"
            )));
        }
        // Milvus 3.0 DescribeSnapshot returns `minio://<host>:<port>/<bucket>/<key>`
        // (e.g. `minio://milvus-minio.ns:9000/my-bucket/files/snapshots/...`).
        if first.contains(':') || first.contains('.') {
            let bucket = second.unwrap_or("").trim_matches('/');
            if bucket.is_empty() {
                return Err(Error::InvalidArgument(format!("missing bucket in {uri}")));
            }
            let prefix = third.unwrap_or("").trim_matches('/');
            let endpoint = format!("http://{first}");
            return Ok(Some((
                bucket.to_string(),
                prefix.to_string(),
                Some(endpoint),
            )));
        }
        let prefix = match (second, third) {
            (Some(s), Some(t)) => format!("{s}/{t}").trim_matches('/').to_string(),
            (Some(s), None) => s.trim_matches('/').to_string(),
            _ => String::new(),
        };
        return Ok(Some((first.to_string(), prefix, None)));
    }

    Ok(None)
}

/// If `uri` is an object-store URI (`s3://`, `s3a://`, `minio://`), split it into
/// `(bucket_root_uri, full_key_inside_bucket)`. Returns `None` for local paths.
pub(crate) fn split_object_store_uri_at_bucket(uri: &str) -> Result<Option<(String, String)>> {
    if let Some(rest) = uri.strip_prefix("s3://") {
        let Some(idx) = rest.find('/') else {
            return Err(Error::InvalidArgument(format!(
                "missing object key in {uri}"
            )));
        };
        let bucket = &rest[..idx];
        let key = rest[idx + 1..].trim_start_matches('/');
        return Ok(Some((format!("s3://{bucket}"), key.to_string())));
    }
    if let Some(rest) = uri.strip_prefix("s3a://") {
        let Some(idx) = rest.find('/') else {
            return Err(Error::InvalidArgument(format!(
                "missing object key in {uri}"
            )));
        };
        let bucket = &rest[..idx];
        let key = rest[idx + 1..].trim_start_matches('/');
        return Ok(Some((format!("s3a://{bucket}"), key.to_string())));
    }
    if let Some(rest) = uri.strip_prefix("minio://") {
        let mut parts = rest.splitn(3, '/');
        let first = parts.next().unwrap_or("");
        let second = parts.next();
        let third = parts.next();
        if first.contains(':') || first.contains('.') {
            let bucket = second.unwrap_or("");
            let key = third.unwrap_or("").trim_start_matches('/');
            if bucket.is_empty() || key.is_empty() {
                return Err(Error::InvalidArgument(format!("invalid minio URI: {uri}")));
            }
            return Ok(Some((format!("minio://{first}/{bucket}"), key.to_string())));
        }
        let Some(idx) = rest.find('/') else {
            return Err(Error::InvalidArgument(format!(
                "missing object key in {uri}"
            )));
        };
        let bucket = &rest[..idx];
        let key = rest[idx + 1..].trim_start_matches('/');
        return Ok(Some((format!("minio://{bucket}"), key.to_string())));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_milvus_v3_minio_and_s3_uris() {
        let uri =
            "minio://milvus-minio.default:9000/milvus-bucket/files/snapshots/4709/metadata/1.json";
        let (bucket, prefix, ep) = parse_s3_compatible_uri(uri).unwrap().unwrap();
        assert_eq!(bucket, "milvus-bucket");
        assert_eq!(prefix, "files/snapshots/4709/metadata/1.json");
        assert_eq!(ep.as_deref(), Some("http://milvus-minio.default:9000"));

        let (root, key) = split_object_store_uri_at_bucket(uri).unwrap().unwrap();
        assert_eq!(root, "minio://milvus-minio.default:9000/milvus-bucket");
        assert_eq!(key, "files/snapshots/4709/metadata/1.json");

        let s3_uri = "s3://my-bucket/files/snapshots/4709/metadata/1.json";
        let (s3_root, s3_key) = split_object_store_uri_at_bucket(s3_uri).unwrap().unwrap();
        assert_eq!(s3_root, "s3://my-bucket");
        assert_eq!(s3_key, "files/snapshots/4709/metadata/1.json");
    }
}
