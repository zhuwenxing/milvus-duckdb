# Production Deployment & Client Integration

This guide covers deploying **`milvus-sql`** (Apache Arrow Flight SQL 58 server) and **`milvus.duckdb_extension`** in production Docker/Kubernetes environments, authenticating against S3/MinIO/Milvus 3.0, and connecting from Python, JDBC, and DuckDB clients.

---

## 1. Running `milvus-sql` Arrow Flight SQL Server (Docker)

The repository [`Dockerfile`](../Dockerfile) includes a minimal, non-root **`runtime`** stage (`debian:bookworm-slim`) bundling `milvus-sql`, `milvus.duckdb_extension`, and Knowhere C ABI shared libraries:

```bash
# Build the lean production container image
docker buildx build --target runtime --build-arg BUILD_PROFILE=release -t milvus-sql:v0.1.0 .

# Run stateless Arrow Flight SQL 58 server with declarative server.toml + NVMe L2 cache + Prometheus /metrics
docker run -d --name milvus-sql \
  -p 50051:50051 \
  -p 9091:9091 \
  -v /mnt/nvme/milvus-cache:/var/cache/milvus-sql \
  -v ./deploy/server.toml.example:/etc/milvus-sql/server.toml:ro \
  -e MILVUS_DUCKDB_CACHE_DIR=/var/cache/milvus-sql \
  -e MILVUS_DUCKDB_T4_MEM_MB=2048 \
  -e MILVUS_DUCKDB_T4_DISK_MB=32768 \
  -e MILVUS_DUCKDB_T4_PERSIST=1 \
  -e MILVUS_DUCKDB_L1_VECTOR_MB=4096 \
  -e MILVUS_SQL_AUTH_TOKEN=replace-with-secret \
  -e AWS_REGION=us-east-1 \
  milvus-sql:v0.1.0 \
  serve --config /etc/milvus-sql/server.toml
```

See [`deploy/server.toml.example`](../deploy/server.toml.example) for the complete declarative configuration schema:
- **Server & Security**: `listen`, `admin_listen` (`/healthz`, `/readyz`, Prometheus `/metrics`), `read_only = true`, `auth_token` (Bearer), `basic_auth_user`/`basic_auth_password` (JDBC/DBeaver), `tls_cert`/`tls_key`, and JSON `audit_log`.
- **Guardrails**: DataFusion `FairSpillPool` (`max_memory_mb` + `spill_dir`), `max_concurrent_queries`, and `query_timeout_secs`.
- **Cold/Warm/Hot Cache Lifecycle**: `lazy = true` (~0 startup RAM for cold collections), `metadata_ttl_secs`, `lazy_table_evict_secs`, `background_sweep_secs`, and startup `warmup_tables`.

---

## 2. Kubernetes Deployment Manifest (Example)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: milvus-sql-gateway
spec:
  replicas: 2
  selector:
    matchLabels:
      app: milvus-sql-gateway
  template:
    metadata:
      labels:
        app: milvus-sql-gateway
    spec:
      containers:
        - name: milvus-sql
          image: ghcr.io/<owner>/milvus-sql:v0.1.0
          args: ["serve", "--listen", "0.0.0.0:50051"]
          ports:
            - name: flight-sql
              containerPort: 50051
          env:
            - name: MILVUS_DUCKDB_CACHE_DIR
              value: /cache
            - name: MILVUS_DUCKDB_T4_MEM_MB
              value: "2048"
            - name: MILVUS_DUCKDB_T4_DISK_MB
              value: "32768"
            - name: MILVUS_DUCKDB_T4_PERSIST
              value: "1"
            - name: MILVUS_DUCKDB_L1_VECTOR_MB
              value: "4096"
            - name: MILVUS_DUCKDB_L1_TANTIVY_MB
              value: "1024"
          resources:
            requests:
              cpu: "2"
              memory: "8Gi"
            limits:
              cpu: "8"
              memory: "16Gi"
          volumeMounts:
            - name: cache-vol
              mountPath: /cache
      volumes:
        - name: cache-vol
          emptyDir:
            sizeLimit: 40Gi
---
apiVersion: v1
kind: Service
metadata:
  name: milvus-sql-gateway
spec:
  selector:
    app: milvus-sql-gateway
  ports:
    - name: flight-sql
      port: 50051
      targetPort: 50051
```

> **Security Note**: Arrow Flight SQL runs over gRPC (`50051`). In production, terminate TLS and enforce authentication (mTLS, OIDC, or network policy) via an ingress / service mesh (Envoy, Istio, NGINX gRPC) rather than exposing port `50051` directly to untrusted networks. See [SECURITY.md](../SECURITY.md).

---

## 3. Connecting Clients to Arrow Flight SQL 58

### Python (`adbc-driver-flightsql` — Recommended)

```python
import adbc_driver_flightsql.dbapi as flight_sql

with flight_sql.connect("grpc://127.0.0.1:50051") as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT id, title, bm25_score(body, 'Milvus 向量数据库', 'cn_domain') AS score
            FROM prod_docs
            WHERE text_match(body, 'Milvus 向量数据库', 'cn_domain')
            ORDER BY score DESC
            LIMIT 10
        """)
        arrow_table = cur.fetch_arrow_table()  # zero-copy PyArrow Table!
        print(arrow_table.to_pandas())
```

### JDBC / BI Tools (DBeaver, DataGrip, Tableau)

Use the official Apache Arrow Flight SQL JDBC Driver (`org.apache.arrow:flight-sql-jdbc-driver`):

```text
jdbc:arrow-flight-sql://127.0.0.1:50051?useEncryption=false
```

### DuckDB Python Client (In-Process Extension)

```python
import duckdb

con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
con.execute("LOAD './dist/milvus.duckdb_extension'")

df = con.execute("""
    SELECT id, category, _rrf_score
    FROM milvus_hybrid_search(
        's3://my-milvus-bucket/files/snapshots/100/metadata/1.json',
        'embedding', [0.1, 0.2, 0.3, 0.4]::FLOAT[],
        'body', 'milvus vortex',
        top_k := 10
    )
""").fetchdf()
```

---

## 4. Object Storage Credentials & IAM Best Practices

1. **Prefer IAM Roles / Instance Profiles / Workload Identity** over static keys whenever running on AWS EKS, GCP GKE, or Azure AKS (`object_store 0.13` resolves standard environment variables `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`, `AWS_ENDPOINT_URL`, and IMDS/IRSA automatically).
2. **Read-Only Least Privilege**: `milvus-duckdb` never writes to object storage. Grant strictly `s3:GetObject` and `s3:HeadObject` on the Milvus bucket prefix (`s3:ListBucket` is not even required because paths come from pinned manifests).
3. **Never Hardcode Credentials in SQL Scripts**: Inject secrets via environment variables or Kubernetes `Secret`s instead of embedding `s3_secret_key` in checked-in `.sql` files.

---

## 5. Deploying a Reference Milvus 3.0 Test Cluster

For integration testing against a real Milvus 3.0 StorageV3 cluster, see [`deploy/milvus-v3-standalone.yaml`](../deploy/milvus-v3-standalone.yaml) (Milvus Operator CR with Woodpecker MQ, in-cluster MinIO/etcd, and StorageV3 Vortex enabled) and run:

```bash
docker buildx build --target verify-live \
  --build-arg MILVUS_ENDPOINT=http://<milvus-endpoint>:19530 \
  --build-arg MILVUS_TOKEN=root:Milvus \
  --build-arg S3_ENDPOINT=http://<minio-endpoint>:9000 \
  --build-arg S3_BUCKET=<bucket> .
```
