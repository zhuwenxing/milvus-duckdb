# Caching, Observability & Performance Tuning

When querying Milvus 3.0 StorageV3 directly from object storage (S3 / MinIO / GCS / Azure), cold index downloads and repeated Parquet/Vortex range reads dominate latency. `milvus-duckdb` solves this with a **two-tier caching stack + zero-unpack Tantivy archive reader** that accelerates both `milvus-sql` and `milvus.duckdb_extension` transparently.

---

## 1. Three-Layer Caching Architecture

```mermaid
flowchart LR
    Q["SQL Query<br/>(DuckDB / DataFusion)"] --> L1
    subgraph L1["L1: Bounded Byte LRU (In-Process Deserialized Handles)"]
        KV["Knowhere Index Handles<br/>(MILVUS_DUCKDB_L1_VECTOR_MB=512)"]
        TV["Tantivy Index Handles<br/>(MILVUS_DUCKDB_L1_TANTIVY_MB=256)"]
    end
    L1 -- "miss / byte-range read" --> ZU["Zero-Unpack PackedV3Directory<br/>(MVSIDXV3 byte-range reader, 0 /tmp unpack)"]
    ZU --> L2
    L1 -- "Vortex / Parquet / Manifest / Index bytes" --> L2
    subgraph L2["L2: spiraldb/t4 0.3.2 Unified Block Cache (object_store 0.13)"]
        RAM["RAM CLOCK Tier<br/>(MILVUS_DUCKDB_T4_MEM_MB=128)"]
        DISK["Local Disk / NVMe Tier<br/>(MILVUS_DUCKDB_T4_DISK_MB=512)"]
        RAM <--> DISK
    end
    L2 -- "coalesced / split range GET" --> S3[("Remote Object Storage<br/>S3 / MinIO / GCS / Azure")]
```

1. **L1 Bounded Byte LRU (`crates/milvus-reader-core/src/l1_lru.rs`)**:
   - Caches deserialized Knowhere vector indexes (HNSW, IVF, SCANN, FLAT, BIN_*) and Tantivy V7 index handles in memory with strict byte budgets and automatic LRU eviction — preventing unbounded memory growth on multi-tenant / multi-segment servers.
2. **Zero-Unpack Tantivy `MVSIDXV3` (`crates/milvus-tantivy/src/packed_dir.rs`)**:
   - Milvus 3.0 packs Tantivy files into a single `milvus_packed_inverted_index.v3` archive (`MVSIDXV3` format). `PackedV3Directory` parses the archive footer once and reads only the touched postings/dictionary byte ranges through `t4` — eliminating `/tmp` archive extraction completely.
3. **L2 `spiraldb/t4 0.3.2` Block Cache (`crates/milvus-reader-core/src/t4_cache.rs`)**:
   - Wraps every remote `object_store 0.13` bucket in a shared, process-wide `T4Caching` pool (keyed by bucket + endpoint + region) with unified RAM + local disk/NVMe CLOCK eviction, concurrent request coalescing/splitting, optional `io_uring`, multi-process shared memory (`memfd`/POSIX shm), and CRC32C persistence logs.
   - Local filesystem paths (`file://` / `/path`) bypass `t4` automatically and use OS page cache directly.

---

## 2. Environment Variables (Verified Reference)

All variables apply identically to both `milvus-sql` and `milvus.duckdb_extension`:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `MILVUS_DUCKDB_T4_DISABLE` | `false` (`0`) | Set to `1` / `true` to bypass L2 `t4` caching and read directly from `object_store`. |
| `MILVUS_DUCKDB_T4_MEM_MB` | `128` | L2 `t4` RAM tier budget in MiB (rounded to 1 MiB blocks, min `1`). |
| `MILVUS_DUCKDB_T4_DISK_MB` | `512` | L2 `t4` local disk cache file capacity in MiB (min `1`). |
| `MILVUS_DUCKDB_T4_DIR` | `${MILVUS_DUCKDB_CACHE_DIR}/t4` | Dedicated directory for `t4` disk cache files & persistence logs. |
| `MILVUS_DUCKDB_T4_DIRECT_IO` | `false` (`0`) | Set to `1` to enable `O_DIRECT` on dedicated NVMe volumes (leave `0` on overlayfs/tmpfs). |
| `MILVUS_DUCKDB_T4_SHARED` | `false` (`0`) | Set to `1` to enable `t4` multi-process shared cache across worker processes. |
| `MILVUS_DUCKDB_T4_PERSIST` | `false` (`0`) | Set to `1` to enable `t4` CRC32C persistence log so cached disk blocks survive restarts. |
| `MILVUS_DUCKDB_L1_VECTOR_MB` | `512` | L1 LRU byte cap (MiB) for deserialized Knowhere vector indexes in RAM. |
| `MILVUS_DUCKDB_L1_COLD_IVF_MB` | `256` | L1 LRU byte cap (MiB) for lightweight Cold IVF headers (rotation matrices + centroids + cluster/refine byte-offset tables). |
| `MILVUS_DUCKDB_COLD_IVF` | `true` (`1`) | Enable 2-RTT / 3-RTT object-storage Range-Read fast path for FP32 `IVF_FLAT`, `IVF_SQ8`, and `IVF_RABITQ` (+ `Refine`) indexes (`0` forces full Knowhere load). |
| `MILVUS_DUCKDB_COLD_IVF_NPROBE` | adaptive (`ceil(sqrt(nlist))`, max `32`) | Optional global `nprobe` override for Cold IVF queries when `search_params` does not specify `nprobe`. |
| `MILVUS_DUCKDB_COLD_IVF_REFINE_K` | `max(index.k_factor, 10.0)` (1-bit RaBitQ) / `4.0` (multi-bit) | Optional global `refine_k` multiplier override for 3rd-RTT `IxRF` candidate refinement when `search_params` does not specify `refine_k`. |
| `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE` | `false` (`0`) | Set to `1` on strict low-RAM cold-only pods to bypass `t4` 1 MiB block caching for small (`< 128 KiB`) 3rd-RTT `IxRF` refine point reads (cuts Peak RSS by ~24% at 1M scale in exchange for uncached S3 point reads on hot queries). |
| `MILVUS_DUCKDB_L1_TANTIVY_MB` | `256` | L1 LRU byte cap (MiB) for open Tantivy V7 index handles in RAM. |
| `MILVUS_DUCKDB_CACHE_DIR` | `/tmp/milvus-duckdb-index-cache` | Base directory for DiskANN staged local index files and default `t4` cache dir. |
| `KNOWHERE_DIR` / `KNOWHERE_LIB_DIR` | `/opt/knowhere` | Build-time path to bundled Knowhere C ABI libraries (`libknowhere_c.so`, `libknowhere.so`). |

### Optional Linux `io_uring` Compilation Feature

On Linux kernels `>= 5.10` with local NVMe cache drives, compile with `--features t4-io-uring` on `milvus-reader-core` for asynchronous kernel-bypass disk cache I/O.

---

## 3. Observability SQL Functions

Inspect live cache hit rates, index usage, and ZoneMap pruning inside any SQL session:

```sql
SELECT milvus_cache_stats();
SELECT milvus_index_stats();
SELECT milvus_text_index_stats();
SELECT milvus_pruning_stats();
```

### Key Counters to Monitor

| Function | Field | Production Target / Meaning |
| :--- | :--- | :--- |
| `milvus_cache_stats()` | `t4_enabled` | Should be `true` on remote object-storage deployments |
| `milvus_cache_stats()` | `t4_mem_hits` / `t4_disk_hits` vs `t4_remote_reads` | Steady-state hit ratio `> 85%` indicates properly sized `T4_MEM_MB` / `T4_DISK_MB` |
| `milvus_cache_stats()` | `t4_fallbacks` | Must be `0` — non-zero indicates disk cache directory permission or disk-full errors |
| `milvus_cache_stats()` | `l1_vec_evictions` / `l1_tantivy_evictions` | Frequent evictions indicate `L1_VECTOR_MB` / `L1_TANTIVY_MB` is smaller than the active working set |
| `milvus_index_stats()` | `indexed_searches` vs `bruteforce_fallbacks` | High `bruteforce_fallbacks` means segments lack published `_index` artifacts or `use_index := false` |
| `milvus_index_stats()` | `cold_ivf_searches`, `cold_ivf_bytes_read`, `cold_ivf_bytes_saved` | Tracks 2-RTT Cold IVF Range-Read executions and exact object-storage bytes skipped vs full-index downloads (also exported on `/metrics` as `milvus_cold_ivf_*`) |
| `milvus_text_index_stats()` | `zero_unpack_opens` | Counts Milvus 3.0 `MVSIDXV3` indexes opened with zero `/tmp` extraction |
| `milvus_text_index_stats()` | `inverted_prunes` | Counts scalar `WHERE` clauses accelerated via published Tantivy `INVERTED` / `NGRAM` indexes |
| `milvus_pruning_stats()` | `pruned_row_groups` / `evals` | Vortex `milvus.v2_zoned_row_group` ZoneMap pruning efficiency |

---

## 4. Production Sizing Recommendations

| Deployment Profile | `L1_VECTOR_MB` | `L1_TANTIVY_MB` | `T4_MEM_MB` | `T4_DISK_MB` | Extra Flags |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Developer Laptop / CI** | `256` | `128` | `128` | `512` | Defaults |
| **Analytics / BI Node (16 GB RAM, NVMe)** | `4096` | `1024` | `2048` | `32768` | `T4_DIRECT_IO=1`, `T4_PERSIST=1` |
| **High-Concurrency Flight SQL Pod (64 GB RAM, NVMe)** | `16384` | `4096` | `8192` | `131072` | `T4_DIRECT_IO=1`, `T4_PERSIST=1`, `T4_SHARED=1` |

---

## 5. Troubleshooting Runbook

- **`t4_fallbacks > 0` or cache init warning**: Verify `MILVUS_DUCKDB_T4_DIR` is writable and has at least `MILVUS_DUCKDB_T4_DISK_MB` free space. On Docker `overlayfs` or Kubernetes `emptyDir` (`medium: Memory`), keep `MILVUS_DUCKDB_T4_DIRECT_IO=0`.
- **High S3 egress on analytical `WHERE` queries**: Confirm the segment uses Vortex v2 (`milvus_manifest_info`) or has published scalar `INVERTED` indexes (`milvus_index_info`), and check `milvus_pruning_stats()` / `milvus_text_index_stats()`.
- **HTTP `418` or TLS errors on cloud load balancers**: Some cloud LBs reject unfiled HTTP domains; pass `s3_endpoint` with the direct IPv4/HTTPS endpoint and set `s3_allow_http := true` only on trusted private networks.
- **Unexpected empty BM25 results on Chinese text**: Inspect tokens with `ANALYZE TEXT '...' USING <analyzer>` (or `SELECT * FROM milvus_analyze(...)`) to verify query tokenization matches Milvus's indexing `analyzer_params`.
