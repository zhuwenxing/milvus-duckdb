# milvus-duckdb

[![CI](https://github.com/zhuwenxing/milvus-duckdb/actions/workflows/ci.yml/badge.svg)](https://github.com/zhuwenxing/milvus-duckdb/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.94%2B%20%28Edition%202024%29-orange.svg)](Cargo.toml)
[![Arrow](https://img.shields.io/badge/Apache%20Arrow-58.0-informational.svg)](Cargo.toml)
[![DataFusion](https://img.shields.io/badge/Apache%20DataFusion-53.0-informational.svg)](crates/milvus-sql/Cargo.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-v2.0.1%20C%20API%20v2-yellow.svg)](crates/milvus-duckdb-ext/Cargo.toml)

**A production-grade FDAP/FDAV SQL Engine & DuckDB `v2.0.1` Extension for Milvus 3.0 — supporting Direct `bucket` + `rootPath` StorageV3 Reading (zero Snapshot required), GC-Pinned Snapshot Analytics, and Real-Time Growing+Sealed SQL (`ATTACH` / `INSERT` / `UPSERT` / `DELETE`).**

Built natively on **Apache Arrow Flight SQL 58 + Apache DataFusion 53 + Apache Arrow 58 + Vortex v2 + Parquet 58 + `object_store 0.13` + `spiraldb/t4` + Knowhere C ABI v1 + Tantivy V7 + DuckDB 2.0 C API v2**.

---

## Why milvus-duckdb?

Milvus 3.0 stores collections in open **StorageV3** layouts (Vortex v2 + Parquet + Avro OCF manifests + published Knowhere vector indexes + Tantivy V7 full-text/inverted indexes) on S3/MinIO/GCS/Azure. `milvus-duckdb` lets you run analytical SQL, vector ANN search, BM25 full-text search, and Hybrid RRF search **directly against object storage** — either via a **native FDAP SQL engine & Arrow Flight SQL server** or inside **DuckDB 2.0.1**:

```mermaid
flowchart TB
    subgraph Clients["SQL Clients & BI Ecosystem"]
        CLI["milvus-sql CLI / REPL"]
        FSQL["ADBC / PyArrow / JDBC / DBeaver<br/>(Arrow Flight SQL 58 gRPC)"]
        DDB["DuckDB 2.0.1 CLI / Python / App"]
    end

    subgraph Engines["Two SQL Frontends (Zero Code Duplication)"]
        MSQL["crates/milvus-sql<br/>Apache DataFusion 53 + Arrow Flight SQL 58<br/>Native DDL + AST Index Pushdown"]
        DEXT["crates/milvus-duckdb-ext<br/>DuckDB 2.0 C API v2 + Zero-Copy ArrowImporter<br/>(Lean binary, zero DataFusion dependency)"]
    end

    subgraph Core["Shared Rust Execution Core (crates/milvus-reader-core)"]
        CAT["Snapshot v6+ OCF / Direct Segment / Live Milvus RAII Lease"]
        SCAN["Two-Phase Late Materialization<br/>Vortex v2 ZoneMap + Parquet + Tombstones + TEXT LOB"]
        VEC["In-Process Knowhere C ABI v1<br/>FP32 / INT8 / BIN1 / FP16 / BF16 + L1 LRU"]
        TXT["In-Process Tantivy V7 + Analyzers<br/>Zero-Unpack MVSIDXV3 + BM25 / Phrase / Fuzzy / INVERTED"]
        CACHE["L2 Block Cache (spiraldb/t4 0.3.2)<br/>RAM + Local NVMe/Disk CLOCK + Coalescing"]
    end

    OBJ[("Milvus 3.0 StorageV3 on Object Storage<br/>S3 / MinIO / GCS / Azure / Local")]

    CLI --> MSQL
    FSQL --> MSQL
    DDB --> DEXT
    MSQL --> Core
    DEXT --> Core
    CAT --> CACHE
    SCAN --> CACHE
    VEC --> CACHE
    TXT --> CACHE
    CACHE --> OBJ
```

---

## Choose Your Mode

| Capability | Native FDAP SQL (`milvus-sql`) | DuckDB Extension (`milvus.duckdb_extension`) |
| :--- | :--- | :--- |
| **SQL Engine** | Apache DataFusion 53 + custom DDL & AST pushdown | DuckDB `v2.0.1` (C API v2, zero DataFusion overhead) |
| **Table Mounting** | `ATTACH STORAGE 's3://<bucket>/<rootPath>' AS lake` (zero snapshot!), `ATTACH 'milvus://...' AS prod`, `CREATE EXTERNAL TABLE ... STORED AS MILVUS` | `milvus_storage_collections(...)` / `milvus_storage_scan(...)` (zero snapshot!), `milvus_scan(...)`, `milvus_live_query(...)` |
| **Read-Write DML / DDL** | Native SQL `CREATE TABLE`, `INSERT INTO`, `UPSERT INTO`, `DELETE FROM`, `FLUSH TABLE`, `DROP TABLE` | `CALL milvus_insert(...)`, `CALL milvus_upsert(...)`, `CALL milvus_delete(...)`, `CALL milvus_flush(...)` |
| **Three Read Modes** | 1) **Direct Storage (`s3://bucket/rootPath`)** (zero snapshot) · 2) **Snapshot OCF** · 3) **Live Growing+Sealed** | Identical: `milvus_storage_scan` · `milvus_scan` / `milvus_live_scan` · `milvus_live_query` / `milvus_search` |
| **Analyzer DDL** | `CREATE ANALYZER ...`, `SHOW ANALYZERS`, `ANALYZE TEXT ...` | `CALL milvus_create_analyzer(...)`, `milvus_analyzers()`, `milvus_analyze(...)` |
| **Vector / BM25 / Hybrid** | Native SQL (`ORDER BY vector_distance(...) LIMIT k`, `text_match`, `bm25_score`, `rrf_score`) | Table functions (`milvus_vector_search*`, `milvus_text_search`, `milvus_hybrid_search`) |
| **Remote Clients** | Built-in **Arrow Flight SQL 58** gRPC server (`milvus-sql serve`) | Embedded inside any DuckDB 2.0.1 host (CLI, Python, Go, Rust, C++) |
| **Shared Storage & Indexes** | Identical: Vortex v2 + Parquet 58 + Knowhere + Tantivy V7 + `t4` cache + Tombstones | Identical: Vortex v2 + Parquet 58 + Knowhere + Tantivy V7 + `t4` cache + Tombstones |

---

## Feature Matrix

- **Milvus 3.0 StorageV3 Native Reader**:
  - Vortex v2 (`milvus.v2_zoned_row_group` ZoneMap pruning + compressed random `take`) & Parquet 58 mixed column groups.
  - Two-Phase Late Materialization, inline & external Vortex TEXT LOB decoding, schema evolution (`default_value`), and full Milvus 3.0 type coverage (`FloatVector`, `Int8Vector`, `Float16Vector`, `BFloat16Vector`, `BinaryVector`, `SparseFloatVector`, `Timestamptz`, `JSON`, `Text`, `Array`, `Struct`, `Geometry`).
  - Strict tombstone visibility (`delete_ts > insert_ts`) across segment `_delta/` and collection L0 Parquet / `0x00fffabc` delete overlays.
- **In-Process Vector ANN (`zilliztech/knowhere` C ABI v1)**:
  - All 5 Milvus vector dtypes (**FP32**, **INT8**, **BIN1**, **FP16**, **BF16**) across `HNSW`, `IVF_FLAT`, `IVF_SQ8`, `IVF_PQ`, `SCANN`, `FLAT`, `BIN_*`, and `DISKANN`, with automatic SIMD/BLAS brute-force fallback on unindexed segments.
  - LSB-first tombstone + scalar pre-filter `Bitset` pruning and cross-segment Top-K merge.
- **In-Process Full-Text, Scalar Pushdown & Custom Analyzers (`zilliztech/tantivy` V7)**:
  - Zero-unpack `MVSIDXV3` (`PackedV3Directory`) reading `milvus_packed_inverted_index.v3` directly through `t4` without `/tmp` extraction.
  - BM25, Phrase (`slop`), Fuzzy (`0..=2`), automatic Phase 1 scalar `INVERTED`/`NGRAM` pushdown, and single-SQL Hybrid Knowhere + Tantivy RRF fusion.
  - Milvus 3.0-compatible built-in (`standard`, `chinese`/Jieba, `english`, `whitespace`, `raw`) and custom analyzer pipelines (`jieba` with inline/file dicts, `ngram`, `regex`, `char_group`, stop words, 18 Snowball stemmers, synonyms, regex replace, length filters) with automatic Snapshot `analyzer_params` inheritance.
- **Two-Tier Caching (`L1` LRU + `L2` `spiraldb/t4`)**:
  - Unified RAM + local disk/NVMe CLOCK block cache natively on `object_store 0.13`, with request coalescing, optional `io_uring`, multi-process shared cache, CRC32C persistence, and bounded L1 byte LRU eviction.
- **Live Milvus 3.0 On-Demand Cold Queries**:
  - `milvus://host:19530/db/collection` (and `milvus_live_scan`) acquires a GC-protected Snapshot lease (`create -> pin -> describe`) via Milvus 3.0 REST v2, scans object storage directly, and releases (`unpin -> drop`) via RAII `Drop`.

---

## 60-Second Quick Start

### Option A — Native FDAP SQL (`milvus-sql` CLI & Flight SQL Server)

#### 1. Direct `bucket` + `rootPath` Storage Reading (Zero Proxy, Zero Snapshot — Recommended)

Point directly at your Milvus 3.0 object-storage `bucket` + `rootPath` (`minio.rootPath`, e.g. `s3://my-bucket/files`). Choose your metadata mode:
- **Birdwatcher-Protocol Direct `etcd` + Storage (Zero Milvus Proxy, Zero Snapshot, Full Indexes)**: Pass `ETCD_ENDPOINTS` (`http://etcd:2379`). Reads Milvus 3.0's `db-info`, `collection-info`, `fields`, `datacoord-meta/s/` (`manifest_path`), `datacoord-meta/deltalog/`, and `field-index`/`segment-index` directly from etcd v3 — delivering exact logical schemas, active-only segments (zero S3 `ListObjects`, zero pre-compaction duplicates), L0 tombstones, and **full Knowhere HNSW/IVF/DISKANN + Tantivy `INVERTED`/BM25 index acceleration** without ever touching Milvus Proxy!
- **Pure S3/MinIO Only (Zero Proxy & Zero etcd)**: Omit both `ETCD_ENDPOINTS` and `MILVUS_ENDPOINT` to scan `{rootPath}/insert_log/` directly.
- **Optional Proxy Metadata Assist**: Or pass `MILVUS_ENDPOINT` for read-only `DescribeCollection` + `DescribeSegments` filtering (still zero Snapshot).

```sql
-- Mount the entire Milvus 3.0 storage root via etcd + S3 (ZERO Milvus Proxy, ZERO Snapshot!)
ATTACH STORAGE 's3://my-bucket/files' AS lake (
    ETCD_ENDPOINTS  = 'http://etcd:2379',        -- Birdwatcher protocol (auto-discovers etcd.rootPath!)
    -- ETCD_ROOT_PATH = 'by-dev',                -- optional override
    S3_ENDPOINT     = 'http://minio:9000',
    S3_ACCESS_KEY   = 'minioadmin',
    S3_SECRET_KEY   = 'minioadmin',
    S3_ALLOW_HTTP   = true
);

-- Register a custom Chinese + synonym BM25 analyzer (no raw JSON required)
CREATE ANALYZER cn_domain (
    TOKENIZER = 'jieba',
    MODE = 'exact',
    HMM = true,
    DICT = ['_default_', '向量数据库', '混合检索'],
    FILTERS = ['cnalphanumonly', 'lowercase'],
    STOP_WORDS = ['的', '了'],
    SYNONYMS = ['milvus => milvusdb']
);

-- Analytical SQL, Vector ANN, BM25 Full-Text, and Hybrid RRF directly on S3 StorageV3!
SELECT category, COUNT(*) AS cnt FROM lake.articles GROUP BY category;

SELECT id, category, vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]) AS dist
FROM lake.articles
WHERE category = 'infra'
ORDER BY dist ASC
LIMIT 10;

SELECT id, body, bm25_score(body, 'Milvus 向量数据库', 'cn_domain') AS score
FROM lake.articles
WHERE text_match(body, 'Milvus 向量数据库', 'cn_domain') AND category = 'infra'
ORDER BY score DESC
LIMIT 10;

SELECT id, body,
       rrf_score(
           vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]),
           bm25_score(body, 'Milvus 向量数据库', 'cn_domain'),
           60.0
       ) AS score
FROM lake.articles
WHERE category = 'infra'
ORDER BY score DESC
LIMIT 10;
```

#### 2. Real-Time Read-Write Mode (Growing + Sealed via Milvus REST v2)

```sql
-- Auto-mount an entire Milvus 3.0 database in live mode
ATTACH 'milvus://milvus-host:19530/default' AS prod (TOKEN = 'root:Milvus');

-- Create a Milvus 3.0 collection + AUTOINDEX with pure SQL DDL
CREATE TABLE prod.articles (
    id BIGINT PRIMARY KEY,
    category VARCHAR,
    score BIGINT,
    body TEXT,
    embedding FLOAT[4]
);

-- Insert & Upsert via Milvus StreamingNode/WAL (accepts VALUES or any SELECT/Parquet query!)
INSERT INTO prod.articles (id, category, score, body, embedding)
VALUES
    (1, 'infra', 100, 'milvus real-time sql', [1.0, 0.0, 0.0, 0.0]),
    (2, 'ai',    200, 'vector database',      [0.0, 1.0, 0.0, 0.0]);

UPSERT INTO prod.articles (id, category, score, body, embedding)
VALUES (1, 'infra', 999, 'updated real-time row', [1.0, 0.0, 0.0, 0.0]);

-- Real-time SQL query & vector ANN search immediately see Growing rows (no flush, no snapshot!)
SELECT id, category, score, body FROM prod.articles WHERE category = 'infra';
SELECT id, category, vector_distance(embedding, [0.0, 1.0, 0.0, 0.0]) AS dist
FROM prod.articles ORDER BY dist ASC LIMIT 5;

DELETE FROM prod.articles WHERE id = 1;
```

```bash
# Run SQL scripts, interactive REPL, or Arrow Flight SQL 58 gRPC server
./dist/milvus-sql -f query.sql
./dist/milvus-sql
./dist/milvus-sql serve --listen 0.0.0.0:50051
```

### Option B — DuckDB `v2.0.1` Extension

```sql
LOAD './dist/milvus.duckdb_extension';

-- 1. Discover collections directly under Milvus bucket + rootPath (ZERO Proxy, ZERO Snapshot!)
SELECT * FROM milvus_storage_collections(
    's3://my-bucket/files',
    etcd_endpoints := 'http://etcd:2379',        -- Birdwatcher protocol (or omit for pure S3-only)
    s3_endpoint := 'http://minio:9000',
    s3_access_key := 'minioadmin',
    s3_secret_key := 'minioadmin',
    s3_allow_http := true
);

-- 2. Scan StorageV3 directly from bucket + rootPath with filter/projection pushdown
SELECT category, COUNT(*) AS cnt
FROM milvus_storage_scan(
    's3://my-bucket/files',
    collection := 'articles',
    etcd_endpoints := 'http://etcd:2379',
    s3_endpoint := 'http://minio:9000',
    s3_access_key := 'minioadmin',
    s3_secret_key := 'minioadmin',
    s3_allow_http := true
)
GROUP BY category;

-- 3. Custom BM25 Analyzer + Hybrid Search (works on bucket/rootPath, insert_log/<col_id>, or Snapshot JSON)
CALL milvus_create_analyzer(
    'cn_domain',
    tokenizer := 'jieba',
    dict := ['_default_', '向量数据库'],
    filters := ['cnalphanumonly', 'lowercase'],
    synonyms := ['milvus => milvusdb']
);

SELECT id, _rrf_score, _vector_distance, _bm25_score, _index_used
FROM milvus_hybrid_search(
    's3://my-bucket/files/snapshots/100/metadata/1.json',
    'embedding', [0.1, 0.2, 0.3, 0.4]::FLOAT[],
    'body', 'Milvus 向量数据库',
    top_k := 10,
    analyzer := 'cn_domain',
    filter := 'category = ''infra''',
    s3_endpoint := 'http://minio:9000',
    s3_access_key := 'minioadmin',
    s3_secret_key := 'minioadmin',
    s3_allow_http := true
);
```

---

## Build, Test & Export

All builds are reproducible via multi-stage Docker Buildx / BuildKit (pre-building `zilliztech/knowhere` with C API + DiskANN in a cached stage):

```bash
# 1. Run full Rust unit tests (incl. Arrow Flight SQL), DuckDB 2.0.1 E2E, and milvus-sql E2E
docker buildx build --target test .
# Or against a remote BuildKit daemon:
BUILDKIT_ADDR=tcp://<buildkit-host>:1234 make test

# 2. Build release binaries and export ./dist/{milvus.duckdb_extension,milvus-sql,knowhere/}
docker buildx build --target export --build-arg BUILD_PROFILE=release --output type=local,dest=./dist .

# 3. Run live E2E verification against a real Milvus 3.0 + MinIO S3 cluster
docker buildx build --target verify-live \
  --build-arg MILVUS_ENDPOINT=http://<milvus-endpoint>:19530 \
  --build-arg MILVUS_TOKEN=root:Milvus \
  --build-arg S3_ENDPOINT=http://<minio-endpoint>:9000 \
  --build-arg S3_BUCKET=<bucket> .
```

---

## Documentation

| Document | Scope |
| :--- | :--- |
| [**Architecture Guide**](docs/architecture.md) | 6-crate FDAP/FDAV architecture, StorageV3/Vortex/Parquet two-phase scan, Knowhere C ABI, Tantivy V7 zero-unpack, DataFusion pushdown, tombstone & GC lease contracts |
| [**SQL Reference**](docs/sql-reference.md) | Complete reference for both Native FDAP SQL (`milvus-sql` / Flight SQL) and DuckDB 2.0.1 Extension functions, DDL, pushdown semantics, and recipes |
| [**BM25 Analyzers & Custom Pipelines**](docs/analyzers.md) | Built-in presets, Jieba custom dictionaries, tokenizers, 11 token filters (18 stemmers, synonyms, regex), precedence rules, and debugging |
| [**Caching, Observability & Tuning**](docs/caching-and-tuning.md) | L1 LRU + L2 `spiraldb/t4` RAM/NVMe configuration, all environment variables, `io_uring`, multi-process shared cache, metrics, sizing, and troubleshooting |
| [**Production Deployment & Clients**](docs/deployment.md) | Deploying `milvus-sql serve` (Flight SQL 58) on Docker/Kubernetes, Python ADBC / PyArrow / JDBC / DuckDB clients, S3/IAM auth, and Milvus 3.0 live integration |
| [**Release Process & Versioning**](docs/release-process.md) | SemVer policy, automated GitHub Releases & GHCR container publishing, SHA256SUMS verification, and hotfix/rollback rules |
| [**Contributing**](CONTRIBUTING.md) | Development workflow, coding standards, DCO sign-off, and testing guidelines |
| [**Security Policy**](SECURITY.md) | Credential hygiene, read-only IAM best practices, network boundaries, and vulnerability reporting |
| [**Changelog**](CHANGELOG.md) | Release history |

---

## Workspace Layout

```text
milvus-duckdb/
├── crates/
│   ├── milvus-vortex-layout/   # Milvus custom `milvus.v2_zoned_row_group` Vortex v2 layout + ZoneMap pruning
│   ├── milvus-knowhere/        # Safe Rust bindings to zilliztech/knowhere C ABI v1 (FP32/INT8/BIN1/FP16/BF16 + DiskANN)
│   ├── milvus-tantivy/         # Pure-Rust Milvus 3.0 V7 Tantivy reader, PackedV3Directory, Jieba & custom analyzers
│   ├── milvus-reader-core/     # Engine-neutral StorageV3 reader, Tombstones, TEXT LOB, t4 L2 cache, L1 LRU, Hybrid RRF
│   ├── milvus-duckdb-ext/      # Lean DuckDB v2.0.1 C Extension API v2 cdylib (`milvus.duckdb_extension`)
│   └── milvus-sql/             # Native FDAP SQL engine (DataFusion 53), CLI/REPL, and Arrow Flight SQL 58 server
├── deploy/                     # Reference Milvus 3.0 Standalone Kubernetes CR (`milvus-v3-standalone.yaml`)
├── docs/                       # Production architecture, SQL reference, analyzers, caching, and deployment guides
└── scripts/                    # Extension metadata packager and local/live Milvus 3.0 E2E verification harnesses
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
