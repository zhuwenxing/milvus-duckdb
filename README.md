# milvus-duckdb

[![CI](https://github.com/zhuwenxing/milvus-duckdb/actions/workflows/ci.yml/badge.svg)](https://github.com/zhuwenxing/milvus-duckdb/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.94%2B%20%28Edition%202024%29-orange.svg)](Cargo.toml)
[![Arrow](https://img.shields.io/badge/Apache%20Arrow-58.0-informational.svg)](Cargo.toml)
[![DataFusion](https://img.shields.io/badge/Apache%20DataFusion-53.0-informational.svg)](crates/milvus-sql/Cargo.toml)
[![DuckDB](https://img.shields.io/badge/DuckDB-v2.0.1%20C%20API%20v2-yellow.svg)](crates/milvus-duckdb-ext/Cargo.toml)

**A Serverless Cold-Tier & Lakehouse SQL Engine for Milvus 3.0 — Object-Storage-First (S3/MinIO + etcd MetaStore, zero QueryNode RAM, zero Proxy load, zero Snapshot), 3-tier S3 → NVMe (`t4`) → RAM caching, in-process Knowhere vector ANN + Tantivy V7 BM25/inverted search, exposed over stateless Apache Arrow Flight SQL 58 and DuckDB `v2.0.1`.**

Built natively on **Apache Arrow Flight SQL 58 + Apache DataFusion 53 + Apache Arrow 58 + Vortex v2 + Parquet 58 + `object_store 0.13` + `spiraldb/t4` + Knowhere C ABI v1 + Tantivy V7 + DuckDB 2.0 C API v2**.

---

## Why milvus-duckdb?

Milvus 3.0 persists collections in open **StorageV3** layouts (Vortex v2 + Parquet + Avro OCF manifests + published Knowhere vector indexes + Tantivy V7 full-text/inverted indexes) on S3/MinIO/GCS/Azure. Running analytical SQL, cold-tier vector/BM25 search, or multi-table lakehouse JOINs inside RAM-resident QueryNodes is expensive.

`milvus-duckdb` provides a **stateless Serverless SQL compute layer** directly over Milvus 3.0 object storage + etcd MetaStore:
- **Zero QueryNode Memory & Zero Proxy Load**: Cold collections consume ~0 RAM (`LAZY = true` + idle handle eviction); warm collections hit local NVMe (`spiraldb/t4`) and hot collections hit L1 RAM (`WARMUP TABLE`).
- **Full Index Acceleration Without Snapshots**: Reads active segments, L0 deltalogs, and published Knowhere (`HNSW`, `IVF_*`, `SCANN`, `DISKANN`) + Tantivy V7 (`INVERTED`, BM25) indexes directly from S3 + etcd MetaStore.
- **Standard SQL Ecosystem**: Connect any BI/data client via **Arrow Flight SQL 58** (`milvus-sql serve`) or embed directly inside **DuckDB `v2.0.1`** (`milvus.duckdb_extension`).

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
- **In-Process Vector ANN (`zilliztech/knowhere` C ABI v1 + 2-RTT/3-RTT Cold IVF Range-Read)**:
  - **2-RTT / 3-RTT Object-Storage Cold Vector Search (`IVF_FLAT`, `IVF_SQ8`, `IVF_RABITQ` + `Refine`)**: Parses Faiss `IwFl` (including Knowhere `IndexIVFFlatCosine` `with_norm`), `IwSq`, `IxPT(rrot) + IwrQ/Iwrq/Iwrr` (1-bit & multi-bit `2..=9` RaBitQ), and optional outer `IxRF` (`IndexRefine`: `FLAT` / `SQ8` / `SQ8U` / `FP16` / `BF16` / `INT8`) directly across single Milvus binlogs (`0x00fffabc`) and multi-slice `SLICE_META` objects. Caches only lightweight rotation matrices + centroids + offset tables in L1 RAM (`MILVUS_DUCKDB_L1_COLD_IVF_MB`), executes parallel `Range GET`s of only the top `nprobe` inverted lists through `spiraldb/t4`, and (when `IxRF` is present) coalesces a 3rd-RTT `Range GET` of only the top `top_k * refine_k` candidate vectors — avoiding full-index downloads on cold queries.
  - All 5 Milvus vector dtypes (**FP32**, **INT8**, **BIN1**, **FP16**, **BF16**) across `HNSW`, `IVF_FLAT`, `IVF_SQ8`, `IVF_RABITQ`, `IVF_PQ`, `SCANN`, `FLAT`, `BIN_*`, and `DISKANN`, with automatic SIMD/BLAS brute-force fallback on unindexed segments.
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

### Option A — Serverless Flight SQL Server (`milvus-sql serve --config server.toml`)

Mount one or more Milvus 3.0 storage roots declaratively via [`deploy/server.toml.example`](deploy/server.toml.example) — with **lazy collection loading (~0 startup RAM)**, **read-only protection**, **DataFusion `FairSpillPool` memory caps & query timeouts**, **Bearer/Basic Auth + TLS**, and **HTTP `/healthz`, `/readyz`, Prometheus `/metrics`**:

```bash
milvus-sql serve --config deploy/server.toml.example
```

Or mount and query interactively via `milvus-sql` / any Arrow Flight SQL client (ADBC, PyArrow, JDBC, DBeaver):

```sql
-- 1. Mount Milvus 3.0 storage root via Direct etcd MetaStore + S3 (ZERO Proxy, ZERO Snapshot!)
ATTACH STORAGE 's3://my-bucket/files' AS lake (
    ETCD_ENDPOINTS  = 'http://etcd:2379',        -- auto-discovers etcd.rootPath
    LAZY            = true,                      -- 0 manifests opened at mount time
    S3_ENDPOINT     = 'http://minio:9000',
    S3_ACCESS_KEY   = 'minioadmin',
    S3_SECRET_KEY   = 'minioadmin',
    S3_ALLOW_HTTP   = true
);

-- 2. Optional: proactively warm a hot collection's Knowhere & Tantivy indexes into NVMe t4 + L1 RAM
WARMUP TABLE lake.articles;

-- 3. Analytical SQL, Vector ANN, BM25 Full-Text, and Hybrid RRF directly on S3 StorageV3!
SELECT category, COUNT(*) AS cnt FROM lake.articles GROUP BY category;

SELECT id, category, vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]) AS dist
FROM lake.articles
WHERE category = 'infra'
ORDER BY dist ASC
LIMIT 10;

SELECT id, body, bm25_score(body, 'milvus lakehouse hybrid') AS score
FROM lake.articles
WHERE text_match(body, 'milvus lakehouse hybrid') AND category = 'infra'
ORDER BY score DESC
LIMIT 10;

SELECT id, body,
       rrf_score(
           vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]),
           bm25_score(body, 'milvus lakehouse hybrid'),
           60.0
       ) AS score
FROM lake.articles
WHERE category = 'infra'
ORDER BY score DESC
LIMIT 10;

-- 4. Re-sync newly flushed / compacted segments from etcd on demand (also runs automatically by TTL)
REFRESH STORAGE lake;
```

> **Three Direct-Storage Metadata Modes**: Pass `ETCD_ENDPOINTS` (recommended: zero Proxy, zero S3 `ListObjects`, full Knowhere/Tantivy indexes), omit both `ETCD_ENDPOINTS` and `MILVUS_ENDPOINT` for pure S3-only scanning, or pass `MILVUS_ENDPOINT` for read-only Proxy metadata assist. For real-time Growing+Sealed read-write mode (`ATTACH 'milvus://...'`), see [`docs/sql-reference.md`](docs/sql-reference.md).

```bash
# Run SQL scripts, interactive REPL, or production Serverless Flight SQL server
./dist/milvus-sql serve --config deploy/server.toml.example
./dist/milvus-sql -f query.sql
./dist/milvus-sql
```

### Option B — DuckDB `v2.0.1` Embedded Extension

```sql
LOAD './dist/milvus.duckdb_extension';

-- 1. Discover collections directly under Milvus bucket + rootPath (ZERO Proxy, ZERO Snapshot!)
SELECT * FROM milvus_storage_collections(
    's3://my-bucket/files',
    etcd_endpoints := 'http://etcd:2379',        -- direct etcd MetaStore (or omit for pure S3-only)
    s3_endpoint := 'http://minio:9000',
    s3_access_key := 'minioadmin',
    s3_secret_key := 'minioadmin',
    s3_allow_http := true
);

-- 2. Parallel StorageV3 scan with DuckDB 2.0 filter/projection pushdown & L0 tombstones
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

-- 3. In-process Hybrid Vector ANN + BM25 RRF search
SELECT id, _rrf_score, _vector_distance, _bm25_score, _index_used
FROM milvus_hybrid_search(
    's3://my-bucket/files/snapshots/100/metadata/1.json',
    'embedding', [0.1, 0.2, 0.3, 0.4]::FLOAT[],
    'body', 'milvus lakehouse hybrid',
    top_k := 10,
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

## Cold-Tier Benchmarks (`1,000,000 × 768-D`, Direct S3 + etcd)

Measured directly against in-cluster Milvus 3.0 MinIO S3 + etcd MetaStore (**zero Proxy traffic, zero Snapshots, zero QueryNode RAM**, 3 segments, `nlist=1024, nprobe=32, top_k=10`). See [**Cold-Tier Benchmarks**](docs/benchmarks.md) for the full 1M & 50K tables, Nibble-LUT & `t4` A/B analysis, and reproduction commands.

| Index | Mode | Cold S3 (ms) | Warm NVMe (ms) | Hot P50 (ms) | Read / Q | I/O Saved | Peak RSS | Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | **2/3-RTT Range-Read** | **2,863.2** | **769.9** | **72.36** | **18.1 MiB** | **97.9%** | **729.1 MiB** | **96.0%** |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | Full Knowhere Load | 3,188.6 | 3,876.3 | 792.43 | Full (858.8 MiB) | 0.0% | 2,319.4 MiB | 96.0% |
| `IVF_RABITQ (1-bit)` | **2/3-RTT Range-Read** | **551.6** | **524.2** | **53.27** | **17.9 MiB** | **85.8%** | **551.5 MiB** | 33.5% |
| `IVF_SQ8` | **2/3-RTT Range-Read** | **1,218.2** | **1,225.2** | 231.83 | **119.3 MiB** | **84.1%** | **832.7 MiB** | **98.0%** |
| `IVF_FLAT` | **2/3-RTT Range-Read** | **5,235.9** | **1,921.9** | 189.70 | **473.6 MiB** | **83.9%** | **1,383.3 MiB** | **100.0%** |
| `IVF_FLAT` | Full Knowhere Load | 18,887.2 | 7,537.9 | 124.94 | Full (2.88 GiB) | 0.0% | 5,590.2 MiB | 100.0% |
| `HNSW (M=16, efC=128)` | Full Knowhere Load | 23,526.7 | 6,867.5 | 103.82 | Full (~3.2 GiB) | 0.0% | 7,591.1 MiB | 96.5% |

> On 1M × 768-D, `IVF_RABITQ (1-bit + SQ8 Refine)` saves **97.9% S3 I/O**, uses **10.4× less RAM** than `HNSW` (`729 MiB` vs `7.4 GiB`, or `551 MiB` / **13.8× less** with `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE=1`), cuts Warm NVMe latency by **8.9×**, and beats `HNSW` on Hot P50 (`72.4 ms` vs `103.8 ms`) at **96.0% Recall@10**.

---

## Documentation

| Document | Scope |
| :--- | :--- |
| [**Cold-Tier Benchmarks**](docs/benchmarks.md) | Reproducible `50K × 768-D` BulkImport benchmark comparing 2/3-RTT `IVF_FLAT`/`IVF_SQ8`/`IVF_RABITQ` vs full Knowhere & `HNSW`, plus Nibble-LUT optimization analysis |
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
