# milvus-duckdb

A zero-legacy-debt **FDAP/FDAV SQL Engine & DuckDB `v2.0.1` Extension** aligned with **Milvus 3.0 StorageV3** (`milvus-storage`), built on **Arrow Flight SQL 58 + Apache DataFusion 53 + Arrow 58 + Vortex + Parquet 58 + `object_store 0.13` + `spiraldb/t4` + Knowhere C ABI v1 + Tantivy V7 + DuckDB 2.0 C API v2**.

Two first-class ways to query Milvus 3.0 StorageV3 directly from SQL with zero QueryNode involvement:
1. **Native FDAP SQL Engine & Arrow Flight SQL Server (`milvus-sql`)** — powered by **Apache DataFusion 53** + **Arrow Flight SQL 58**, providing native SQL DDL (`CREATE ANALYZER`, `CREATE EXTERNAL TABLE ... STORED AS MILVUS`), automatic AST index pushdown (`ORDER BY vector_distance(...) LIMIT k`, `WHERE text_match(...)`, `bm25_score(...)`, `rrf_score(...)`), interactive REPL, and Flight SQL gRPC serving for ADBC / `pyarrow` / JDBC / BI tools.
2. **DuckDB `v2.0.1` Loadable Extension (`milvus.duckdb_extension`)** — lean C API v2 extension (zero DataFusion overhead) with `ArrowImporter` zero-copy streaming, `CALL milvus_create_analyzer(...)`, and full vector/BM25/hybrid table functions.

---

## Highlights

- **Full FDAP Native SQL (`crates/milvus-sql`, DataFusion 53 + Arrow Flight SQL 58)**:
  - Native SQL DDL for custom analyzers (`CREATE [OR REPLACE] ANALYZER`, `DROP ANALYZER`, `SHOW ANALYZERS`, `SET DEFAULT ANALYZER`, `ANALYZE TEXT ... USING ...`) and Milvus table mounting (`CREATE EXTERNAL TABLE ... STORED AS MILVUS LOCATION '...' OPTIONS (...)` supporting Snapshot JSON, StorageV3 segment, and live `milvus://host:19530/db/collection` URIs with RAII GC leases).
  - Automatic SQL index pushdown: `ORDER BY vector_distance(...) LIMIT k` -> in-process **Knowhere ANN**; `WHERE text_match/phrase_match/fuzzy_match(...)` / `bm25_score(...)` -> in-process **Tantivy V7**; `rrf_score(vector_distance(...), bm25_score(...), 60.0)` -> in-process **Hybrid RRF**.
  - Interactive CLI (`milvus-sql`), script execution (`milvus-sql -c` / `-f`), and **Apache Arrow Flight SQL 58** gRPC server (`milvus-sql serve --listen 0.0.0.0:50051`).
- **Milvus 3.0-Aligned Local & Custom BM25 Analyzers (`crates/milvus-tantivy`)**:
  - Built-ins: `standard`, `chinese` (`jieba-rs` + `cnalphanumonly`), `english` (`lowercase` + Snowball stemmer + English stop words), `whitespace`, `raw`.
  - Custom pipelines: `jieba` (`mode: exact|search`, `hmm`, inline `dict`, local `dict_path`), `ngram`, `regex`, `char_group` tokenizers + `lowercase`, `asciifolding`, `alphanumonly`, `cnalphanumonly`, `cncharonly`, `removepunct`, `length`, `stop`, `stemmer` (18 languages), `synonym` (`a => b` / `a,b,c`), and `regex` replace filters.
  - Automatic `analyzer_params` inheritance from Milvus 3.0 Snapshot `metadata.json` schema, with explicit per-query or default override.
- **Zero-Copy Arrow C Data Interface (`ArrowImporter`) & Full Milvus 3.0 StorageV3 Alignment**:
  - Automatic physical `field_id` / `external_field` → logical field mapping, **Vortex v2** (`zilliztech/vortex` + custom `milvus.v2_zoned_row_group` ZoneMap pruning + compressed random `take`) & **Parquet** (`arrow-rs 58`) mixed column groups, Two-Phase Late Materialization, inline/external Vortex TEXT LOB decoding, all Milvus 3.0 data types, and StorageV3 `_delta/` + L0 `0x00fffabc` tombstone replay (`delete_ts > insert_ts`).
- **In-Process Milvus Native Vector Indexes (`zilliztech/knowhere` C ABI v1 — All 5 DTypes)**:
  - **FP32**, **INT8**, **BIN1**, **FP16**, and **BF16** across `HNSW`, `IVF_FLAT`, `IVF_SQ8`, `IVF_PQ`, `SCANN`, `FLAT`, `BIN_*`, and `DISKANN`, plus automatic SIMD/BLAS brute-force fallback, LSB-first tombstone + scalar pre-filter `Bitset` pruning, and Phase 2 Vortex/Parquet late materialization.
- **In-Process Milvus 3.0 V7 Tantivy Full-Text, Scalar `INVERTED`/`NGRAM` Pushdown & Hybrid RRF**:
  - Pure-Rust `zilliztech/tantivy` V7 reader (`user_specified_doc_id` + `"doc_id"` fast field + `index_null_offset` + zero-unpack `MVSIDXV3` `PackedV3Directory`), automatic Phase 1 scalar `INVERTED`/`NGRAM` pushdown, and single-SQL Hybrid Knowhere + Tantivy RRF fusion.
- **Two-Tier Caching Stack (`L1` LRU + `L2` `spiraldb/t4` + Zero-Unpack Tantivy `MVSIDXV3`)**:
  - **L2 (`spiraldb/t4 0.3.2`)** natively on `object_store 0.13` with unified RAM + local disk/NVMe CLOCK caching, request coalescing/splitting/racing, optional `io_uring` (`--features t4-io-uring`), multi-process shared cache (`MILVUS_DUCKDB_T4_SHARED=1`), and CRC32C persistence (`MILVUS_DUCKDB_T4_PERSIST=1`).
  - **L1 Bounded Byte LRU**: Caps in-process Knowhere (`MILVUS_DUCKDB_L1_VECTOR_MB=512`) and Tantivy (`MILVUS_DUCKDB_L1_TANTIVY_MB=256`) handles.

---

## Native FDAP SQL Quick Start (`milvus-sql`)

```sql
-- 1. Define a custom Chinese / synonym analyzer with pure SQL DDL (no raw JSON!)
CREATE ANALYZER cn_domain (
    TOKENIZER = 'jieba',
    MODE = 'exact',
    HMM = true,
    DICT = ['_default_', '向量数据库', '混合检索'],
    FILTERS = ['cnalphanumonly', 'lowercase'],
    STOP_WORDS = ['的', '了'],
    SYNONYMS = ['milvus => milvusdb']
);

SHOW ANALYZERS;
ANALYZE TEXT 'Milvus 向量数据库支持微秒级混合检索！' USING cn_domain;

-- 2. Mount a Milvus 3.0 Snapshot (or live `milvus://host:19530/default/my_col`) as a SQL table
CREATE EXTERNAL TABLE docs
STORED AS MILVUS
LOCATION 's3://my-bucket/files/snapshots/100/metadata/1.json'
OPTIONS (
    's3_endpoint' 'http://minio:9000',
    's3_access_key' 'minioadmin',
    's3_secret_key' 'minioadmin',
    's3_allow_http' 'true'
);

-- 3. Analytical SQL (Vortex ZoneMap + Tantivy INVERTED pushdown + Tombstones)
SELECT category, COUNT(*) AS cnt
FROM docs
WHERE category = 'infra'
GROUP BY category;

-- 4. Native Vector ANN Search (automatically pushed down to Knowhere C ABI!)
SELECT id, category, vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]) AS dist
FROM docs
WHERE category = 'infra'
ORDER BY dist ASC
LIMIT 10;

-- 5. Native BM25 Full-Text Search (automatically pushed down to Tantivy V7 + custom analyzer!)
SELECT id, body, bm25_score(body, 'Milvus 向量数据库', 'cn_domain') AS score
FROM docs
WHERE text_match(body, 'Milvus 向量数据库', 'cn_domain')
  AND category = 'infra'
ORDER BY score DESC
LIMIT 10;

-- 6. Native Hybrid RRF Search (Knowhere ANN + Tantivy BM25 in one SQL query!)
SELECT id, body,
       rrf_score(
           vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]),
           bm25_score(body, 'Milvus 向量数据库', 'cn_domain'),
           60.0
       ) AS score
FROM docs
WHERE category = 'infra'
ORDER BY score DESC
LIMIT 10;
```

Run as CLI, interactive REPL, or **Apache Arrow Flight SQL 58** server:

```bash
# Run SQL script directly
./dist/milvus-sql -f query.sql

# Start interactive SQL REPL
./dist/milvus-sql

# Serve Arrow Flight SQL 58 gRPC endpoint (for ADBC / pyarrow / JDBC / BI tools)
./dist/milvus-sql serve --listen 0.0.0.0:50051
```

---

## DuckDB 2.0.1 Extension Quick Start

```sql
LOAD './dist/milvus.duckdb_extension';

-- Register a custom analyzer with typed SQL parameters (no raw JSON!)
CALL milvus_create_analyzer(
    'cn_domain',
    tokenizer := 'jieba',
    dict := ['_default_', '向量数据库'],
    filters := ['cnalphanumonly', 'lowercase'],
    synonyms := ['milvus => milvusdb']
);

SELECT * FROM milvus_analyzers();
SELECT * FROM milvus_analyze('Milvus 向量数据库', analyzer := 'cn_domain');
SELECT milvus_tokenize('Milvus 向量数据库', 'cn_domain');

-- Run in-process BM25 / Hybrid search with the named analyzer
SELECT id, _score, _index_used
FROM milvus_text_search('s3://bucket/snapshots/1.json', 'body', 'Milvus 向量数据库', top_k := 5, analyzer := 'cn_domain');
```

## DuckDB SQL Functions

| Function | Kind | Purpose |
| :--- | :---: | :--- |
| `milvus_version()` | Scalar | Extension version & StorageV3 stack info |
| `milvus_pruning_stats()` | Scalar | Vortex `milvus.v2_zoned_row_group` ZoneMap pruning counters |
| `milvus_index_stats()` | Scalar | In-process Knowhere `IndexCache` and execution counters |
| `milvus_text_index_stats()` | Scalar | In-process Tantivy V7 cache, BM25, `INVERTED` prune, zero-unpack, and hybrid search counters |
| `milvus_cache_stats()` | Scalar | Unified L2 `spiraldb/t4` block-cache and L1 LRU eviction/memory counters |
| `milvus_tokenize(text, analyzer)` | Scalar | Tokenize text into `VARCHAR[]` with a built-in, custom, or Milvus JSON analyzer |
| `milvus_sparse_ip(a, b)` | Scalar | Exact inner product on Milvus `SparseFloatVector` (`STRUCT(indices UINTEGER[], values FLOAT[])`) |
| `milvus_hamming_distance(a, b)` | Scalar | Exact bit-level Hamming distance on `BinaryVector` (`BLOB`) |
| `milvus_f16_cosine(a, b)` | Scalar | Cosine similarity on IEEE 754 `Float16Vector` (`BLOB`) |
| `milvus_bf16_cosine(a, b)` | Scalar | Cosine similarity on `BFloat16Vector` (`BLOB`) |
| `CALL milvus_create_analyzer(name, ...)` | Table/DDL | Register a named custom analyzer with typed SQL params (`tokenizer`, `dict`, `filters`, `stop_words`, `stemmer`, `synonyms`, etc.) |
| `CALL milvus_drop_analyzer(name)` | Table/DDL | Drop a registered custom analyzer |
| `CALL milvus_set_default_analyzer(name)` | Table/DDL | Set or reset (`''`) the fallback default BM25 analyzer |
| `milvus_analyzers()` | Table | List built-in and custom registered analyzers |
| `milvus_analyze(text, analyzer := '')` | Table | Inspect `(position, token, offset_from, offset_to)` tokenization output |
| `milvus_manifest_info(segment_path, manifest_ver := 1)` | Table | Metadata-only inspection of a StorageV3 segment manifest |
| `milvus_index_info(segment_or_snapshot_path, manifest_ver := 1, ...)` | Table | Inspect published vector, scalar `INVERTED`, and `_stats/text_index.*` artifacts |
| `milvus_vector_search(path, vector_column, query_vector, top_k := 10, ...)` | Table | In-process Knowhere ANN search (`FP32` / `FP16` / `BF16` via `FLOAT[]`) |
| `milvus_vector_search_int8(path, vector_column, query_vector, top_k := 10, ...)` | Table | In-process Knowhere `INT8` ANN search (`TINYINT[]`) |
| `milvus_vector_search_bytes(path, vector_column, query_bytes, top_k := 10, ...)` | Table | In-process Knowhere raw-byte ANN search (`BIN1` / `FP16` / `BF16` via `BLOB`) |
| `milvus_text_search(path, text_column, query_text, mode := 'bm25', analyzer := '', top_k := 10, ...)` | Table | In-process Milvus 3.0 V7 Tantivy BM25 / Phrase / Fuzzy search |
| `milvus_hybrid_search(path, vector_column, query_vector, text_column, query_text, analyzer := '', top_k := 10, ...)` | Table | In-process Knowhere ANN + Tantivy BM25 + RRF hybrid search |
| `milvus_segment_scan(segment_path, ...)` | Table | Direct StorageV3 segment scan (Filter/Projection Pushdown + `_delta`) |
| `milvus_snapshot_info(snapshot_path, ...)` | Table | Metadata-only inspection of a Milvus 3.0 Snapshot v6+ OCF |
| `milvus_scan(snapshot_path, ...)` | Table | Parallel (`claim_batch`) multi-segment Snapshot OCF scan with full Milvus schema decoding |
| `milvus_live_scan(endpoint, collection, ...)` | Table | On-demand cold-tier scan of a live Milvus 3.0 collection with RAII GC pin lease |
| `milvus_search(endpoint, collection, vector, top_k := 10, filter := '', ...)` | Table | Live indexed ANN vector search (explicit `filter` for pre-filtering; SQL `WHERE` is post-filter) |

## Build & Test (Docker Buildx / BuildKit)

```bash
# Run all Rust tests (including Arrow Flight SQL) + DuckDB 2.0.1 & milvus-sql E2E verification
BUILDKIT_ADDR=tcp://<your-buildkit-host>:1234 make test
# Or with local Docker Buildx:
docker buildx build --target test .

# Run live E2E verification against a real Milvus 3.0 + MinIO S3 cluster
docker buildx build --target verify-live \
  --build-arg MILVUS_ENDPOINT=http://<milvus-endpoint>:19530 \
  --build-arg MILVUS_TOKEN=root:Milvus \
  --build-arg S3_ENDPOINT=http://<minio-endpoint>:9000 \
  --build-arg S3_BUCKET=<bucket> .

# Build release artifacts and export ./dist/milvus.duckdb_extension + ./dist/milvus-sql + ./dist/knowhere/
docker buildx build --target export --build-arg BUILD_PROFILE=release --output type=local,dest=./dist .
```

See [docs/architecture.md](docs/architecture.md) for the full design specification.
