# Architecture Guide

This document describes the production architecture of **`milvus-duckdb`** — a zero-legacy-debt **FDAP/FDAV SQL Engine and DuckDB `v2.0.1` Extension** aligned with **Milvus 3.0 StorageV3**.

## 1. Design Principles & Explicit Cut-Line

To avoid decades of legacy format complexity, `milvus-duckdb` targets the latest Milvus 3.0 and Apache Arrow standards directly:

| Dimension | Explicitly Excluded (Legacy) | Production Standard |
| :--- | :--- | :--- |
| **Storage Layout** | Storage V1 (`0xfffabc` event envelopes), Storage V2 scattered binlogs | **StorageV3** (`_metadata/manifest-<ver>.avro` self-describing Avro OCF) |
| **Columnar Formats** | Hand-rolled Parquet/Thrift decoders | **Vortex v2** (`zilliztech/vortex` + `milvus.v2_zoned_row_group`) + **`arrow-rs` Parquet 58** |
| **Snapshot Protocol** | Format `< 6` static Avro schemas, `milvus-backup` JSON | **Snapshot format `>= 6` Avro OCF** + Milvus 3.0 REST v2 Snapshot API |
| **Delete Overlays** | Legacy v1 JSON deltalogs | StorageV3 `_delta/` + L0 `{pk, ts}` Parquet & `0x00fffabc` binlog-wrapped deltalogs |
| **Vector Indexes** | QueryNode-only ANN | **In-process `zilliztech/knowhere` C ABI v1** across all 5 Milvus vector dtypes (`FP32`, `INT8`, `BIN1`, `FP16`, `BF16`) + DiskANN |
| **Full-Text & Scalar Indexes** | Full-scan string filtering | **In-process `zilliztech/tantivy` V7** with zero-unpack `MVSIDXV3` (`PackedV3Directory`), BM25/Phrase/Fuzzy, scalar `INVERTED`/`NGRAM`, and Milvus 3.0-compatible custom analyzers |
| **Caching** | Naive `/tmp` file downloads | **Two-tier cache**: L1 bounded byte LRU + L2 **`spiraldb/t4 0.3.2`** unified RAM+NVMe CLOCK cache on `object_store 0.13` |
| **SQL Frontends** | Single locked-in engine | **Dual SQL frontends** sharing one engine-neutral core: **Native FDAP SQL (`DataFusion 53` + `Arrow Flight SQL 58`)** AND lean **DuckDB `v2.0.1` C API v2 Extension** |

---

## 2. Six-Crate Workspace Architecture

Strict unidirectional DAG — storage, index, and caching crates have **zero** DuckDB or DataFusion dependencies:

```mermaid
flowchart TB
    subgraph Frontends["SQL Frontends"]
        SQL["crates/milvus-sql<br/>DataFusion 53 + Arrow Flight SQL 58<br/>Native DDL · AST Index Pushdown · CLI/Server"]
        EXT["crates/milvus-duckdb-ext<br/>DuckDB 2.0.1 C API v2 cdylib<br/>ArrowImporter · claim_batch · FilterPushdown"]
    end

    subgraph Core["crates/milvus-reader-core (Engine-Neutral Rust Core)"]
        CAT["Catalog & Live Lease<br/>SnapshotOcfResolver · LiveMilvusResolver (RAII)"]
        SEG["TwoPhaseSegmentReader<br/>Vortex v2 + Parquet 58 + TEXT LOB + Schema Evolution"]
        TOMB["TombstoneEngine<br/>Segment _delta + Scoped L0 (delete_ts > insert_ts)"]
        LSEARCH["In-Process Search Engine<br/>Knowhere ANN · Tantivy BM25 · Hybrid RRF · INVERTED Prune"]
        CACHE["Caching Layer<br/>L1 Bounded Byte LRU + L2 spiraldb/t4 (RAM + Disk)"]
    end

    subgraph Engines["Specialized Format & Index Crates"]
        VTX["crates/milvus-vortex-layout<br/>milvus.v2_zoned_row_group ZoneMap VTable"]
        KH["crates/milvus-knowhere<br/>Safe Rust FFI to Knowhere C ABI v1"]
        TV["crates/milvus-tantivy<br/>Tantivy V7 · PackedV3Directory · Jieba & Custom Analyzers"]
    end

    SQL --> Core
    EXT --> Core
    Core --> VTX
    Core --> KH
    Core --> TV
```

### Crate Responsibilities

| Crate | Purpose | Key Dependencies |
| :--- | :--- | :--- |
| **`milvus-vortex-layout`** | Registers Milvus's custom `milvus.v2_zoned_row_group` (`RowGroupZoneMap`) layout into `VortexSession` and tracks ZoneMap pruning counters. | `vortex` (`zilliztech/vortex`), `vortex-btrblocks`, `vortex-compressor` |
| **`milvus-knowhere`** | Safe Rust bindings to `zilliztech/knowhere` C ABI v1 supporting `FP32`, `INT8`, `BIN1`, `FP16`, `BF16`, LSB-first `Bitset` pre-filtering, and DiskANN. | `libknowhere_c.so`, `libknowhere.so` |
| **`milvus-tantivy`** | Pure-Rust Milvus 3.0 Tantivy V7 reader (`user_specified_doc_id`, `"doc_id"` fast field, `index_null_offset`), zero-unpack `PackedV3Directory` (`MVSIDXV3`), and Milvus-compatible analyzer engine. | `tantivy` (`zilliztech/tantivy`), `jieba-rs`, `regex` |
| **`milvus-reader-core`** | StorageV3 manifest & Snapshot OCF resolution, RAII live Milvus GC leases, Two-Phase Late Materialization, Tombstones, TEXT LOB decoding, L1 LRU, L2 `t4` block cache, Knowhere/Tantivy/Hybrid search. | `arrow 58`, `parquet 58`, `object_store 0.13`, `t4 0.3.2`, `apache-avro` |
| **`milvus-duckdb-ext`** | Thin DuckDB `v2.0.1` C Extension API v2 bridge (`ArrowImporter` zero-copy import, `claim_batch` parallelism, filter/projection pushdown, `CALL` analyzer DDL). Zero DataFusion dependency. | `duckdb-neo ~0.20001.0`, `milvus-reader-core` |
| **`milvus-sql`** | Native FDAP SQL engine (`MilvusSqlEngine`), custom DDL parser (`CREATE ANALYZER`, `CREATE EXTERNAL TABLE ... STORED AS MILVUS`), AST pushdown for vector/BM25/hybrid queries, CLI/REPL, and Arrow Flight SQL 58 gRPC server. | `datafusion 53.0.0`, `arrow-flight 58.0.0`, `tonic 0.14`, `milvus-reader-core` |

---

## 3. Data-Plane Execution Flows

### 3.1 Two-Phase Late Materialization (Analytical Scans)

Milvus collections typically pair narrow scalar columns with very wide vector/text payload columns. All column groups within a StorageV3 segment share exact row alignment `[0, num_rows)`.

```mermaid
flowchart LR
    M["StorageV3 Manifest OCF"] --> P1
    subgraph P1["Phase 1: Narrow Pruning & Surviving Row IDs"]
        INV["Tantivy Scalar INVERTED / NGRAM Index<br/>(if published on filter columns)"]
        ZM["Vortex milvus.v2_zoned_row_group ZoneMap<br/>& Parquet RowGroup Min/Max Pruning"]
        NARROW["Read filter cols + (if deletes exist) PK & __timestamp"]
        EVAL["Evaluate FilterExpr ∧ Tombstone(delete_ts > insert_ts)"]
        INV --> ZM --> NARROW --> EVAL
    end
    EVAL -- "0 rows" --> SKIP["Skip all wide column groups (0 bytes I/O)"]
    EVAL -- "Sparse hits" --> TAKE["Phase 2A: Vortex compressed random take(row_indices)"]
    EVAL -- "Dense hits" --> STREAM["Phase 2B: Streaming Vortex / Parquet scan"]
    TAKE --> OUT["Zero-Copy Arrow 58 RecordBatch<br/>(Vortex LOB decoded on demand)"]
    STREAM --> OUT
```

- **Schema Evolution with Zero I/O**: Columns added after a segment was sealed are materialized directly from Milvus schema `default_value` (or Arrow `NullArray`) without object-store reads.
- **Empty Projection Fast Path (`SELECT COUNT(*)`)**: Scans only the primary key column to enforce tombstone visibility, then emits 0-column Arrow batches with exact `RecordBatchOptions::with_row_count(n)` — skipping all vector and text column groups.

### 3.2 In-Process Vector ANN, BM25 & Hybrid RRF

1. **Pre-filter & Tombstone Mask**:
   - Evaluates scalar `FilterExpr` (using Tantivy `INVERTED`/`NGRAM` indexes whenever available, otherwise narrow Phase 1 column scans) and tombstones (`delete_ts > insert_ts`) to construct a compact **LSB-first bitset** (`1 = filtered out`, matching Knowhere/Milvus convention).
2. **Vector Search (`Knowhere` + 2-RTT / 3-RTT Cold IVF Range-Read)**:
   - **2-RTT / 3-RTT Cold IVF Fast Path (`crates/milvus-reader-core/src/cold_ivf.rs`)**: For FP32 `IVF_FLAT` (`IwFl`, including Knowhere `IndexIVFFlatCosine` `with_norm` L2 norms), `IVF_SQ8` (`IwSq`, `QT_8bit` / `QT_8bit_uniform`, `by_residual = true/false`), and `IVF_RABITQ` (`IxPT(rrot/LTra)` + `IwrQ`/`Iwrq` 1-bit or `Iwrr` multi-bit `2..=9`, with optional outer `IxRF` `IndexRefine` in `FLAT`/`SQ8`/`SQ8U`/`FP16`/`BF16`/`INT8`) stored as uncompressed Milvus `0x00fffabc` binlogs or `SLICE_META` slices:
     - **RTT 1 (Cached in L1 RAM LRU)**: Reads only the Faiss header + optional `RandomRotationMatrix` + coarse centroids + `ilar` list size table (plus a small header probe at `base_end` when `IxRF` refine is present) via `Range GET`.
     - **In-Memory Centroid Search**: Applies optional orthogonal rotation to the query, ranks all `nlist` centroids (< 0.2 ms), and picks top `nprobe` clusters (adaptive `ceil(sqrt(nlist))`, capped at 32, overridable via `search_params` or `MILVUS_DUCKDB_COLD_IVF_NPROBE`).
     - **RTT 2 (Parallel `Range GET` via `spiraldb/t4`)**: Concurrently fetches only the `nprobe` inverted lists (`[codes | ids | optional norms]`), applies the LSB-first tombstone/pre-filter bitset + `NullableRowMap`, and scores exact FP32 / SQ8 / 1-bit & multi-bit RaBitQ distances.
     - **Optional RTT 3 (Coalesced `Range GET` Refine via `spiraldb/t4`)**: When `IxRF` is present, sorts the top `top_k * refine_k` candidate physical IDs (overridable via `search_params` or `MILVUS_DUCKDB_COLD_IVF_REFINE_K`), coalesces nearby rows within `4 KiB`, fetches ONLY those candidate vectors from `refine_index`, and re-ranks against the un-rotated query — avoiding full-index downloads on cold queries (and transparently falling back to full Knowhere C ABI load for unsupported/encrypted/Parquet-wrapped variants).
   - **Full Knowhere C ABI v1 Path**: Resolves published `_index/<buildID>/<indexVersion>/` or Snapshot OCF `index_files`, unwraps Milvus binlog headers (`0x00fffabc`), reassembles `SLICE_META` entries, maps nullable `valid_data` offsets, and executes native Knowhere search across `HNSW`, `IVF_*`, `SCANN`, `FLAT`, `BIN_*`, and `DISKANN` (with automatic SIMD/BLAS brute-force fallback on unindexed segments).
   - Memory-based indexes are cached in the L1 bounded byte LRU; `DISKANN` indexes stage immutable local files under `MILVUS_DUCKDB_CACHE_DIR`.
3. **Full-Text Search (`Tantivy V7`)**:
   - Opens Milvus 3.0 `milvus_packed_inverted_index.v3` (`MVSIDXV3`) archives directly via **`PackedV3Directory`** (zero `/tmp` extraction) backed by the L2 `t4` block cache.
   - Resolves query analyzer in strict precedence: explicit query override → Snapshot schema `field.analyzer_params` → session default analyzer → index `meta.json` tokenizer.
4. **Hybrid RRF Fusion**:
   - Runs Knowhere ANN and Tantivy BM25 in parallel across all segments, merges via Reciprocal Rank Fusion (`weight / (rrf_k + rank)`), and performs a single Phase 2 Vortex/Parquet random `take` only for the winning `top_k` rows.

---

## 4. Consistency, Direct Storage Discovery, Tombstones & GC Safety Contracts

1. **Three Storage Access Modes (Explicit Consistency Boundaries)**:
   - **Direct `bucket` + `rootPath` Storage Read (`StorageRootResolver` + `EtcdMetaResolver` — Zero Proxy & Zero Snapshot)**:
     - **With `etcd_endpoints` (Direct etcd MetaStore — Recommended Proxy-Free Mode)**: Connects read-only to etcd v3 (`POST /v3/kv/range`) and decodes Milvus 3.0 protobufs (`db-info`, `collection-info`, `fields`, `datacoord-meta/s/` with `manifest_path`, `datacoord-meta/deltalog/`, `field-index`, `segment-index`). Yields exact logical schema + `analyzer_params`, active-only `Flushed`/`Flushing`/`Sealed` segments (zero S3 `ListObjects`, zero pre-compaction `Dropped` duplicates), L0 deltalogs, and published Knowhere/Tantivy index paths across all 3 `IndexStorePathVersion` layouts (`v0` `index_files/`, `v1` `index_v1/`, `v2` `_index/`) — **without touching Milvus Proxy or creating any Snapshot**.
     - **With `milvus_endpoint` (Read-Only Proxy Metadata Assist)**: Performs read-only `DescribeCollection` + `POST /v2/vectordb/segments/describe` (never creates a Snapshot) to resolve logical column names / `analyzer_params` and strictly filter to active data segments.
     - **Pure Offline S3-Only (Neither `etcd_endpoints` nor `milvus_endpoint`)**: Scans all `{rootPath}/insert_log/` manifests and `{rootPath}/delta_log/` files directly, falling back to existing `snapshots/<col_id>/metadata/*.json` schema hints or physical manifest columns (`"0"`, `"1"`, `"100"`, ...). Note: if compaction ran recently and Milvus GC has not yet purged old `Dropped` segments, duplicate pre-compaction rows may appear until GC completes.
   - **Snapshot OCF Read (`SnapshotOcfResolver`) & RAII Live Lease (`LiveMilvusResolver`)**:
     - Zero bucket listing; reads only committed paths referenced by a Snapshot v6+ Avro OCF.
     - Both `milvus_live_scan(...)` (DuckDB) and `CREATE EXTERNAL TABLE ... LOCATION 'milvus://...' OPTIONS ('read_mode' 'snapshot')` (`milvus-sql`) execute `create -> pin -> describe` via Milvus 3.0 REST v2 before reading any S3 object. While alive, Milvus DataCoord will not GC pinned segment files; `Drop` automatically runs `unpin -> drop`.
   - **Real-Time Growing+Sealed Mode (`MilvusLiveTableProvider` / `milvus_live_query`)**:
     - Executes queries, vector ANN search, and DML (`INSERT`/`UPSERT`/`DELETE`) directly against Milvus 3.0 REST v2 so un-flushed Growing segments are visible immediately with `Strong` consistency.
2. **Strict Tombstone Visibility**: A row `(pk, insert_ts)` is suppressed if and only if a matching tombstone `(pk, delete_ts)` exists with **`delete_ts > insert_ts`** (equality retains the row, matching Milvus segcore).
3. **Conservative Filter Pushdown (`L1 Inexact`)**:
   - Both DuckDB `TableFilterPushdownCallbacks` and DataFusion `TableProvider::supports_filters_pushdown` classify pushed filters as `Inexact` so the SQL engine always retains residual predicate verification for NULL 3-valued logic, `NaN/-0.0`, and collation edge cases.

---

## 5. Arrow 58 & SQL Type Mapping

| Milvus 3.0 DataType | Arrow 58 `DataType` | DuckDB 2.0 Type | DataFusion 53 Type |
| :--- | :--- | :--- | :--- |
| `Bool` / `Int8..64` / `Float` / `Double` | Primitive equivalents | `BOOLEAN` / `TINYINT..BIGINT` / `FLOAT` / `DOUBLE` | Primitive equivalents |
| `VarChar` / `String` | `Utf8View` / `Utf8` | `VARCHAR` | `Utf8` (harmonized across mixed Vortex/Parquet segments) |
| `Text` (Milvus LOB) | `Utf8` (inline `0x00` + batched Vortex `.vx` external `0x01`) | `VARCHAR` | `Utf8` |
| `JSON` / `$meta` | `Utf8` | `VARCHAR` (usable with `::JSON`, `->>`) | `Utf8` |
| `Timestamptz` | `Timestamp(Microsecond, Some("UTC"))` | `TIMESTAMPTZ` | `Timestamp(Microsecond, Some("UTC"))` |
| `FloatVector(dim)` | `FixedSizeList(Float32, dim)` | `FLOAT[dim]` | `FixedSizeList(Float32, dim)` |
| `Int8Vector(dim)` | `FixedSizeList(Int8, dim)` | `TINYINT[dim]` | `FixedSizeList(Int8, dim)` |
| `Float16Vector(dim)` | `FixedSizeBinary(2 * dim)` | `BLOB` | `FixedSizeBinary(2 * dim)` |
| `BFloat16Vector(dim)` | `FixedSizeBinary(2 * dim)` | `BLOB` | `FixedSizeBinary(2 * dim)` |
| `BinaryVector(dim)` | `FixedSizeBinary((dim + 7) / 8)` | `BLOB` | `FixedSizeBinary((dim + 7) / 8)` |
| `SparseFloatVector` | `Struct { indices: List<UInt32>, values: List<Float32> }` | `STRUCT(indices UINTEGER[], values FLOAT[])` | `Struct(indices, values)` |
| `Array<T>` / `Struct` | `List<T>` / `Struct` | `T[]` / `STRUCT(...)` | `List<T>` / `Struct(...)` |
