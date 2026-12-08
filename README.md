# milvus-duckdb

A zero-legacy-debt DuckDB `v2.0.1` extension aligned with **Milvus 3.0 StorageV3** (`milvus-storage`), built on the lightweight **FDAV/P** stack (**Arrow 58 + Vortex + Parquet + `object_store` + DuckDB 2.0 C API v2 `ArrowImporter`**).

## Highlights

- **Zero-copy Arrow C Data Interface (`ArrowImporter`)**: All Arrow 58 types (`FLOAT[dim]`, `TINYINT[dim]`, `STRUCT`, `LIST`, `TIMESTAMPTZ`, `VARCHAR`, `BLOB`, nested combinations) stream directly into DuckDB via `ArrowImporter::append_consumed` + `Vector::reference`.
- **Full Milvus 3.0 StorageV3 Alignment**:
  - Automatic physical `field_id` (`"0"`, `"1"`, `"100"`, ...) / `external_field` → logical field mapping (`include_system := true` exposes `__row_id` & `__timestamp`)
  - **Vortex v2** (`zilliztech/vortex` + custom `milvus.v2_zoned_row_group` ZoneMap pruning + compressed random `take`) & **Parquet** (`arrow-rs 58`) mixed column groups
  - **Two-Phase Late Materialization** driven by DuckDB 2.0 `TableFilterPushdownCallbacks`
  - **TEXT LOB Decoder**: Inline (`0x00`) + batched external Vortex `.vx` LOB files (`0x01`, `{partition}/lobs/{field_id}/_data/{uuid}.vx`)
  - **All Milvus 3.0 Data Types**: `FloatVector`, `Int8Vector`, `Float16Vector`, `BFloat16Vector`, `BinaryVector`, `SparseFloatVector`, `Timestamptz`, `JSON` / `$meta`, `Text` (LOB), `Array`, `Struct`, `Geometry`, plus schema-evolution `default_value`
  - **Tombstones**: StorageV3 `_delta/` + collection L0 Parquet & `0x00fffabc` binlog-wrapped delete overlays with strict `delete_ts > insert_ts` semantics
- **In-Process Milvus Native Vector Indexes (`zilliztech/knowhere` C ABI v1 — All 5 DTypes)**:
  - Reads both StorageV3 segment-rooted `_index/<buildID>/<indexVersion>/` manifests and Snapshot v6+ OCF `index_files` (`files/index_files/...`), with Milvus `IndexFileEvent` binlog unwrapping, `MVSIDXV3` packed archive unpacking, `SLICE_META` reassembly, nullable `valid_data` row remapping, and DiskANN local staging cache.
  - Supports all 5 Milvus vector data types: **FP32**, **INT8**, **BIN1** (BinaryVector), **FP16** (`Float16Vector`), and **BF16** (`BFloat16Vector`) across `HNSW`, `IVF_FLAT`, `IVF_SQ8`, `IVF_PQ`, `SCANN`, `FLAT`, `BIN_*`, and `DISKANN`, plus automatic SIMD/BLAS brute-force fallback on unindexed segments.
  - `milvus_vector_search` / `milvus_vector_search_int8` / `milvus_vector_search_bytes`: LSB-first tombstone + scalar pre-filter `Bitset` pruning, process-wide `IndexCache`, cross-segment Top-K merge, and Phase 2 Vortex/Parquet late materialization.
- **In-Process Milvus 3.0 V7 Tantivy Full-Text, Scalar `INVERTED`/`NGRAM` Pushdown & Hybrid Search**:
  - Pure-Rust `zilliztech/tantivy` V7 reader (`user_specified_doc_id` + `"doc_id"` fast field + `index_null_offset` + `MVSIDXV3` `milvus_packed_inverted_index.v3` unpacking).
  - `milvus_text_search`: Native BM25, Phrase (with `slop`), and Fuzzy (`0..=2`) full-text search directly against `_stats/text_index.<field_id>` with tombstone + scalar filter exclusion.
  - Automatic Phase 1 scalar `INVERTED` / `NGRAM` index pushdown during `milvus_scan`, `milvus_live_scan`, `milvus_vector_search*`, `milvus_text_search`, and `milvus_hybrid_search`.
  - `milvus_hybrid_search`: Single-SQL in-process Knowhere ANN + Tantivy BM25 + RRF fusion (`1 / (k + rank)`) with zero QueryNode involvement.
- **Two-Tier Caching Stack (`L1` LRU + `L2` `spiraldb/t4` + Zero-Unpack Tantivy `MVSIDXV3`)**:
  - **L2 (`spiraldb/t4 0.3.2`)**: Wraps remote `s3://` / `s3a://` / `minio://` stores natively on `object_store 0.13` with unified RAM + local disk/NVMe CLOCK caching, request coalescing/splitting/racing reads, optional `io_uring` (`--features t4-io-uring`), multi-process shared cache (`MILVUS_DUCKDB_T4_SHARED=1`), and CRC32C persistence log (`MILVUS_DUCKDB_T4_PERSIST=1`).
  - **Zero-Unpack Tantivy (`PackedV3Directory`)**: Opens Milvus 3.0 `milvus_packed_inverted_index.v3` archives directly via byte-range reads through `t4` with zero `/tmp` extraction.
  - **L1 Bounded Byte LRU**: Caps in-process Knowhere (`MILVUS_DUCKDB_L1_VECTOR_MB=512`) and Tantivy (`MILVUS_DUCKDB_L1_TANTIVY_MB=256`) deserialized index handles with automatic LRU eviction.
  - Configurable via `MILVUS_DUCKDB_T4_MEM_MB` (default `128`), `MILVUS_DUCKDB_T4_DISK_MB` (default `512`), `MILVUS_DUCKDB_T4_DIR`, `MILVUS_DUCKDB_T4_DIRECT_IO`, `MILVUS_DUCKDB_T4_DISABLE=1`.
- **Live Milvus 3.0 On-Demand Cold Scan & Remote ANN Search**:
  - `milvus_live_scan`: Acquires a GC-pinned snapshot via Milvus 3.0 REST v2 (`create -> pin -> describe`), parses `minio://` / `s3://` / `s3a://` URIs, scans StorageV3 in parallel (`claim_batch`) bypassing QueryNodes entirely, and releases (`unpin -> drop`) via RAII `Drop`.
  - `milvus_search`: Live indexed ANN vector search (`POST /v2/vectordb/entities/search`) ready to `JOIN` with StorageV3 scans or external lake tables.

## SQL Functions

| Function | Kind | Purpose |
| :--- | :---: | :--- |
| `milvus_version()` | Scalar | Extension version & StorageV3 stack info |
| `milvus_pruning_stats()` | Scalar | Vortex `milvus.v2_zoned_row_group` ZoneMap pruning counters |
| `milvus_index_stats()` | Scalar | In-process Knowhere `IndexCache` and execution counters |
| `milvus_text_index_stats()` | Scalar | In-process Tantivy V7 cache, BM25, `INVERTED` prune, zero-unpack, and hybrid search counters |
| `milvus_cache_stats()` | Scalar | Unified L2 `spiraldb/t4` block-cache and L1 LRU eviction/memory counters |
| `milvus_sparse_ip(a, b)` | Scalar | Exact inner product on Milvus `SparseFloatVector` (`STRUCT(indices UINTEGER[], values FLOAT[])`) |
| `milvus_hamming_distance(a, b)` | Scalar | Exact bit-level Hamming distance on `BinaryVector` (`BLOB`) |
| `milvus_f16_cosine(a, b)` | Scalar | Cosine similarity on IEEE 754 `Float16Vector` (`BLOB`) |
| `milvus_bf16_cosine(a, b)` | Scalar | Cosine similarity on `BFloat16Vector` (`BLOB`) |
| `milvus_manifest_info(segment_path, manifest_ver := 1)` | Table | Metadata-only inspection of a StorageV3 segment manifest |
| `milvus_index_info(segment_or_snapshot_path, manifest_ver := 1, ...)` | Table | Inspect published vector, scalar `INVERTED`, and `_stats/text_index.*` artifacts |
| `milvus_vector_search(path, vector_column, query_vector, top_k := 10, ...)` | Table | In-process Knowhere ANN search (`FP32` / `FP16` / `BF16` via `FLOAT[]`) |
| `milvus_vector_search_int8(path, vector_column, query_vector, top_k := 10, ...)` | Table | In-process Knowhere `INT8` ANN search (`TINYINT[]`) |
| `milvus_vector_search_bytes(path, vector_column, query_bytes, top_k := 10, ...)` | Table | In-process Knowhere raw-byte ANN search (`BIN1` / `FP16` / `BF16` via `BLOB`) |
| `milvus_text_search(path, text_column, query_text, mode := 'bm25', slop := 0, fuzziness := 1, top_k := 10, ...)` | Table | In-process Milvus 3.0 V7 Tantivy BM25 / Phrase / Fuzzy search |
| `milvus_hybrid_search(path, vector_column, query_vector, text_column, query_text, top_k := 10, rrf_k := 60.0, ...)` | Table | In-process Knowhere ANN + Tantivy BM25 + RRF hybrid search |
| `milvus_segment_scan(segment_path, ...)` | Table | Direct StorageV3 segment scan (Filter/Projection Pushdown + `_delta`) |
| `milvus_snapshot_info(snapshot_path, ...)` | Table | Metadata-only inspection of a Milvus 3.0 Snapshot v6+ OCF |
| `milvus_scan(snapshot_path, ...)` | Table | Parallel (`claim_batch`) multi-segment Snapshot OCF scan with full Milvus schema decoding |
| `milvus_live_scan(endpoint, collection, ...)` | Table | On-demand cold-tier scan of a live Milvus 3.0 collection with RAII GC pin lease |
| `milvus_search(endpoint, collection, vector, top_k := 10, filter := '', ...)` | Table | Live indexed ANN vector search (explicit `filter` for pre-filtering; SQL `WHERE` is post-filter) |

## Build & Test (Docker Buildx / BuildKit)

```bash
# Run all Rust tests + DuckDB 2.0.1 full E2E SQL verification
BUILDKIT_ADDR=tcp://<your-buildkit-host>:1234 make test
# Or with local Docker Buildx:
docker buildx build --target test .

# Run live E2E verification against a real Milvus 3.0 + MinIO S3 cluster
docker buildx build --target verify-live \
  --build-arg MILVUS_ENDPOINT=http://<milvus-endpoint>:19530 \
  --build-arg MILVUS_TOKEN=root:Milvus \
  --build-arg S3_ENDPOINT=http://<minio-endpoint>:9000 \
  --build-arg S3_BUCKET=<bucket> .

# Build release extension and export ./dist/milvus.duckdb_extension (linux_amd64)
docker buildx build --target export --build-arg BUILD_PROFILE=release --output type=local,dest=./dist .
```

See [docs/architecture.md](docs/architecture.md) for the full design specification.
