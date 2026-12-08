# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` (`main`) | Yes |

## Production Security Recommendations

1. **Read-Only Object Storage Permissions**:
   - `milvus-duckdb` only reads StorageV3 artifacts and never mutates object storage. Scope IAM roles/policies strictly to `s3:GetObject` and `s3:HeadObject` on the Milvus bucket prefix (`s3:ListBucket` is not needed).
2. **Credential Hygiene**:
   - Prefer cloud workload identity (AWS IRSA / IMDS, GCP Workload Identity, Azure Managed Identity) or environment variables over passing static `s3_secret_key` literals in SQL statements.
   - Never check credentials, bearer tokens, or internal cluster URLs into SQL scripts or git history.
3. **Arrow Flight SQL Network Boundary**:
   - `milvus-sql serve` exposes an unencrypted gRPC endpoint by default (`--listen 127.0.0.1:50051`).
   - Bind to `127.0.0.1` for local use; in multi-host/Kubernetes deployments, place `milvus-sql` behind a TLS-terminating, authenticating gRPC proxy / service mesh (Envoy, Istio, NGINX Ingress) and restrict port `50051` via Kubernetes `NetworkPolicy`.
4. **DuckDB Extension Loading**:
   - Verify artifact integrity with `sha256sum -c SHA256SUMS.txt` from the official GitHub Release before loading `milvus.duckdb_extension`.
5. **Local Cache Directory Isolation**:
   - Set `MILVUS_DUCKDB_CACHE_DIR` / `MILVUS_DUCKDB_T4_DIR` to a dedicated directory with `0700` permissions (owned by the non-root service user) so cached object-storage blocks are not readable by other host users.

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, use [GitHub Private Vulnerability Reporting](../../security/advisories/new) on this repository with:
- A clear description of the vulnerability and affected component (`milvus-sql`, `milvus-duckdb-ext`, `milvus-reader-core`, etc.)
- Minimal reproduction steps or proof-of-concept SQL/payload
- Suggested impact assessment

We aim to acknowledge reports within **48 hours** and coordinate disclosure once a patched release is available.
