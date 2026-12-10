# Changelog

All notable changes to **`milvus-duckdb`** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **2-RTT / 3-RTT Object-Storage Cold Vector Search (`IVF_FLAT`, `IVF_SQ8`, `IVF_RABITQ` + `Refine` Range-Read through `spiraldb/t4`)**:
  - `ColdIvfIndex` (`crates/milvus-reader-core/src/cold_ivf.rs`) implementing Turbopuffer / Lakebase-style lazy range-read search over Milvus 3.0 `IVF_FLAT` (`IwFl`, including Knowhere `IndexIVFFlatCosine` `with_norm` L2 norms), `IVF_SQ8` (`IwSq`, `QT_8bit`/`QT_8bit_uniform`, `by_residual = true/false`), and `IVF_RABITQ` (`IxPT(rrot/LTra)` + `IwrQ`/`Iwrq` 1-bit & `Iwrr` multi-bit `2..=9`, with optional outer `IxRF` `IndexRefine` in `FLAT`/`SQ8`/`SQ8U`/`FP16`/`BF16`/`INT8`) across single `0x00fffabc` binlogs and multi-slice `SLICE_META` objects.
  - RTT 1 fetches only the header, optional rotation matrix, coarse centroids, `ilar` list size table, and optional `IxRF` refine header into a bounded L1 RAM LRU (`MILVUS_DUCKDB_L1_COLD_IVF_MB`, default `256 MB`); RTT 2 executes parallel `Range GET`s of only the top `nprobe` inverted lists through `spiraldb/t4`; optional RTT 3 coalesces `<= 4 KiB` nearby rows to range-read ONLY the top `top_k * refine_k` refine vectors, preserving exact LSB-first tombstone/pre-filter bitset and `NullableRowMap` semantics and falling back transparently to full Knowhere C ABI load for unsupported variants.
  - Wired into `search_segments_local_hits`, `WARMUP TABLE`, `milvus_index_stats()`, and Prometheus `/metrics` (`milvus_cold_ivf_searches_total`, `milvus_cold_ivf_bytes_read_total`, `milvus_cold_ivf_bytes_saved_total`), with live Milvus 3.0 E2E proof (`[11/11]`, exact Knowhere C++ parity and 63.1% I/O saved even on a 16-cluster index).
  - **Hot-Path Optimization & 1M / 50K × 768-D Benchmark Suite**: Added an L1-resident 4-bit Nibble-LUT kernel for 1-bit `IVF_RABITQ` (3.4–3.5× faster Hot P50 at 50K; 7.1–10.9× faster than full Knowhere and 1.43× faster than HNSW at 1M), 4-way accumulator unrolling across FP32/SQ8/rotation kernels, concurrent multi-segment vector search (`try_join_all`), `StorageClient::get_range_direct` for zero-amplification 4 KiB `SLICE_META` binlog probes (plus optional `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE=1`), adaptive 1-bit `refine_k=10` default, `milvus-sql --timing` (per-statement latency + Linux `VmHWM` Peak RSS), streaming multi-shard BulkImport Parquet generator (`gen_bench_parquet`, <700 MiB RAM for 1M × 768-D), Kubernetes-ready `bench-image`/`bench-live` Docker stages, and full 1M + 50K benchmark report ([`docs/benchmarks.md`](docs/benchmarks.md)).
- **Serverless Cold-Tier Engine Foundation (`milvus-sql` Step 1)**:
  - Declarative [`server.toml`](deploy/server.toml.example) configuration (`milvus-sql serve --config server.toml`) with automatic multi-storage mounting, startup index warmup, and CLI/env overrides.
  - Lazy, TTL-refreshing storage catalog (`LazyStorageSchemaProvider` with `LAZY = true`, `REFRESH STORAGE [<alias>]`, background metadata refresh, and idle cold-table eviction).
  - Proactive cache warming (`WARMUP TABLE <tbl> [COLUMNS (...)]`) populating L2 `t4` NVMe and L1 RAM Knowhere & Tantivy caches.
  - Server hardening: Flight SQL Bearer + Basic auth + optional TLS (`tonic` `tls-ring`), ticket TTL cleanup, `--read-only` lakehouse enforcement, DataFusion `FairSpillPool` memory budget + disk spill, concurrency semaphore, per-query timeout, and structured JSON query audit logging.
  - Zero-dependency HTTP admin server (`--admin-listen`) exposing `/healthz`, `/readyz`, and Prometheus `/metrics` (query latency histogram, `t4` RAM/NVMe/S3 counters, Knowhere/Tantivy/ZoneMap stats).
- **Direct Milvus `etcd` MetaStore + Object-Storage Reading (Zero Milvus Proxy, Zero Snapshot, Full Indexes)**:
  - `EtcdMetaResolver` (`crates/milvus-reader-core/src/etcd_meta.rs`) connecting read-only to etcd v3 HTTP/JSON (`/v3/kv/range` + optional `/v3/auth/authenticate`) with automatic `etcd.rootPath` discovery and pure-Rust `prost` decoding of Milvus 3.0 `DatabaseInfo`, `CollectionInfo`, `FieldSchema`, `SegmentInfo` (`manifest_path`), separated `datacoord-meta/deltalog` `FieldBinlog`, `FieldIndex`, and `SegmentIndex` across all 3 `IndexStorePathVersion` layouts (`v0` `index_files/`, `v1` `index_v1/`, `v2` `_index/`).
  - Exposed via `ETCD_ENDPOINTS` / `ETCD_ROOT_PATH` / `ETCD_USERNAME` / `ETCD_PASSWORD` in `milvus-sql` (`ATTACH STORAGE`, `CREATE EXTERNAL TABLE`) and DuckDB (`milvus_storage_collections`, `milvus_storage_scan`), verified live with Knowhere HNSW + Tantivy `INVERTED`/BM25 index acceleration and zero Proxy traffic.
- **Direct Milvus 3.0 `bucket` + `rootPath` Storage Reading (Zero Snapshot Required)**:
  - `StorageRootResolver` (`crates/milvus-reader-core/src/storage_root.rs`) discovering StorageV3 collections, highest-version `_metadata/manifest-<ver>.avro` segments, and L0 deltalogs directly under `s3://<bucket>/<rootPath>` or `.../insert_log/<collection_id>`.
  - Read-only Milvus REST v2 `POST /v2/vectordb/segments/describe` (`MilvusRestClient::describe_segments`) integration that automatically excludes pre-compaction `Dropped` (`state = 6`) segments awaiting Milvus GC without creating any Snapshot.
  - Native FDAP SQL (`milvus-sql`): `ATTACH STORAGE 's3://<bucket>/<rootPath>' AS <alias> (...)` (and auto-routed `ATTACH 's3://...'`) plus `CREATE EXTERNAL TABLE ... LOCATION 's3://<bucket>/<rootPath>' OPTIONS ('collection' '...' | 'collection_id' '...')`.
  - DuckDB `v2.0.1` table functions: `milvus_storage_collections(root_uri, ...)` and `milvus_storage_scan(root_uri, ...)`, plus direct `insert_log/<col_id>` / storage-root support in vector/text/hybrid search functions.
- **Full Read-Write & Non-Snapshot Real-Time Dual-Mode SQL**:
  - Engine-neutral `MilvusRestClient` (`crates/milvus-reader-core/src/rest_client.rs`) for Milvus 3.0 REST v2 Catalog (`list`/`describe`/`create`/`drop`/`flush`/`load`), real-time Growing+Sealed `query`/`search` (zero snapshot), `insert`/`upsert`/`delete`, and BulkImport (`jobs/import/create`).
  - Native FDAP SQL (`milvus-sql`): `ATTACH 'milvus://...' AS <alias>`, `DETACH`, `CREATE TABLE ... (FLOAT[dim], TEXT, PRIMARY KEY)`, `INSERT INTO ... VALUES|SELECT`, `UPSERT INTO`, `DELETE FROM ... WHERE`, `FLUSH TABLE`, `LOAD TABLE`, `READ_MODE = 'live'` on `CREATE EXTERNAL TABLE`, and real-time live vector ANN pushdown.
  - DuckDB `v2.0.1` real-time CRUD functions: `milvus_live_query`, `CALL milvus_insert`, `CALL milvus_upsert`, `CALL milvus_delete`, `CALL milvus_flush`.
- Production documentation suite ([`docs/architecture.md`](docs/architecture.md), [`docs/sql-reference.md`](docs/sql-reference.md), [`docs/analyzers.md`](docs/analyzers.md), [`docs/caching-and-tuning.md`](docs/caching-and-tuning.md), [`docs/deployment.md`](docs/deployment.md), [`docs/release-process.md`](docs/release-process.md)).
- GitHub Actions CI/CD workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`), Dependabot configuration, issue/PR templates, and `scripts/release.sh`.
- Minimal non-root `runtime` Docker stage (`milvus-sql` Arrow Flight SQL 58 server + `milvus.duckdb_extension` + bundled Knowhere libraries).

## [0.1.0] - 2026-12-08

### Added
- **Milvus 3.0 StorageV3 Core (`milvus-reader-core`, `milvus-vortex-layout`)**:
  - Zero-copy Arrow 58 reader over Vortex v2 (`milvus.v2_zoned_row_group` ZoneMap pruning + compressed random `take`) and Parquet 58 mixed column groups.
  - Two-Phase Late Materialization, inline & external Vortex TEXT LOB decoding, schema evolution `default_value`, full Milvus 3.0 type coverage, and `_delta/` + L0 `0x00fffabc` tombstone visibility (`delete_ts > insert_ts`).
  - Live Milvus 3.0 REST v2 Snapshot acquisition with RAII GC-protection leases (`create -> pin -> describe -> unpin -> drop`).
- **In-Process Knowhere Vector Search (`milvus-knowhere`)**:
  - Native C ABI v1 bindings across all 5 Milvus vector dtypes (`FP32`, `INT8`, `BIN1`, `FP16`, `BF16`) and `HNSW`, `IVF_*`, `SCANN`, `FLAT`, `BIN_*`, `DISKANN` indexes with LSB-first bitset pre-filtering and SIMD/BLAS fallback.
- **In-Process Tantivy V7 Full-Text, Scalar Pushdown & Custom Analyzers (`milvus-tantivy`)**:
  - Zero-unpack `MVSIDXV3` (`PackedV3Directory`), BM25 / Phrase / Fuzzy search, scalar `INVERTED`/`NGRAM` pushdown, and Hybrid Knowhere + Tantivy RRF fusion.
  - Milvus 3.0-compatible built-in (`standard`, `chinese`/Jieba, `english`, `whitespace`, `raw`) and custom analyzer pipelines (`jieba` inline/file dicts, `ngram`, `regex`, `char_group`, stop words, 18 Snowball stemmers, synonyms, regex replace, length filters) with automatic Snapshot schema `analyzer_params` inheritance.
- **Two-Tier Caching Stack**:
  - L2 `spiraldb/t4 0.3.2` RAM + local disk/NVMe CLOCK cache on `object_store 0.13` + L1 bounded byte LRU for Knowhere and Tantivy handles + observability SQL functions.
- **Dual SQL Frontends**:
  - **DuckDB `v2.0.1` Extension (`milvus-duckdb-ext`)**: C Extension API v2 `ArrowImporter`, `claim_batch` parallel scans, filter/projection pushdown, `CALL milvus_create_analyzer(...)`, and full vector/text/hybrid table functions.
  - **Native FDAP SQL Engine & Arrow Flight SQL 58 Server (`milvus-sql`)**: Apache DataFusion 53 engine with native DDL (`CREATE ANALYZER`, `CREATE EXTERNAL TABLE ... STORED AS MILVUS`), automatic AST index pushdown (`vector_distance`, `text_match`/`bm25_score`, `rrf_score`), interactive CLI/REPL, and Arrow Flight SQL 58 gRPC server.
