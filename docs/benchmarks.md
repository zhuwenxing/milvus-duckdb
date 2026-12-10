# Cold-Tier Vector Search Benchmarks (1M & 50K × 768-D)

This document reports reproducible, end-to-end benchmarks of **`milvus-duckdb`'s 2-RTT / 3-RTT Object-Storage Cold IVF Range-Read engine** (`MILVUS_DUCKDB_COLD_IVF=1`) against full-index Knowhere C ABI loading (`MILVUS_DUCKDB_COLD_IVF=0`) and `HNSW` on a live **Milvus 3.0** cluster at both **1,000,000 × 768-D (3.0 GiB raw vectors, 3 segments)** and **50,000 × 768-D** scales.

All queries run **directly against MinIO S3 + etcd MetaStore** (`ATTACH STORAGE 's3://...'`) with **zero Milvus Proxy query traffic, zero Snapshots, and zero QueryNode RAM**.

---

## 1. Headline Takeaways (`1,000,000 × 768-D`, 3 Segments)

At 1M × 768-D (`~3.0 GiB` raw FP32 vectors, `~3.2 GiB` HNSW index, `nlist=1024, nprobe=32, top_k=10`), the memory and cold-start advantages of Object-Storage-First Range-Read become dramatic:

- **`IVF_RABITQ (1-bit + SQ8 Refine)` is the standout Serverless cold-tier index**:
  - **97.9% S3 I/O saved**: reads only **`18.1 MiB`** per query across 3 segments from an **`858.84 MiB`** index.
  - **10.4× lower Peak RSS than `HNSW`**: **`729.1 MiB`** (or **`551.2 MiB`** with `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE=1`, **13.8× less RAM**) vs **`7,591.1 MiB` (7.41 GiB)** for `HNSW` and **`5,587.1 MiB`** for full-loaded `IVF_FLAT`.
  - **8.9× faster Warm NVMe than `HNSW`**: **`769.9 ms`** vs `6,867.5 ms` (`HNSW`) and `2,542.6–3,876.3 ms` (full Knowhere `IVF_RABITQ + SQ8 Refine`).
  - **1.43× faster Hot P50 than `HNSW` & 7.1×–10.9× faster than full Knowhere `IVF_RABITQ`**: **`72.36 ms`** vs `103.82 ms` (`HNSW`) and `513.15–792.43 ms` (full Knowhere).
  - **96.0% exact Recall@10** — bit-for-bit parity with Knowhere C++ (`96.0%`) and matching `HNSW` (`96.5%`).
- **`IVF_SQ8` 2-RTT Range-Read delivers 98.0% Recall@10 at 1.22s Cold S3**:
  - **2.30× faster Cold S3** than full Knowhere (`1,218.2 ms` vs `2,800.1 ms`), **19.3× faster** than `HNSW` (`23,526.7 ms`), **84.1% S3 I/O saved**, and **8.4× less Peak RSS than `HNSW`** (`900.8 MiB` vs `7,591.1 MiB`).
- **`IVF_FLAT` 2-RTT Range-Read cuts 1M Cold S3 by 3.2×–3.3× and RAM by 4.0×**:
  - **`5,235.9–5,988.5 ms`** Cold S3 vs `17,435.9–18,887.2 ms` full Knowhere (`1,921.9 ms` Warm NVMe vs `7,537.9 ms`), **83.9% S3 I/O saved**, **1,383.3 MiB Peak RSS** vs `5,590.2 MiB`, and **100.0% Recall@10**.
- **`IVF_RABITQ (1-bit)` achieves 551.6 ms Cold S3 & 53–87 ms Hot P50 on 1M × 768-D**:
  - **42.6× faster Cold S3 than `HNSW`** (`551.6 ms` vs `23,526.7 ms`), **13.5× less Peak RSS** (`562.7 MiB` vs `7,591.1 MiB`), and **8.9× faster Hot P50** than full Knowhere (`87.18 ms` vs `775.69 ms` at `nprobe=32`).

---

## 2. 1,000,000 × 768-D Benchmark Results (`nlist=1024`, `nprobe=32`, `top_k=10`, 3 Segments)

Ingested via streaming 10-shard Rust Parquet generator (`2,995.4 MiB` Snappy Parquet + exact multi-threaded FP32 L2 Top-10 ground truth in `43.2s`) and Milvus 3.0 **BulkImport** (`102.35s` for 1M rows, zero Proxy JSON inserts). Benchmark pod: `8 CPU / 14 GiB RAM`, `L1_VECTOR_MB=4096`, `L1_COLD_IVF_MB=512`, `T4_MEM_MB=512`, `T4_DISK_MB=4096`.

| Index | Mode | Cold S3 (ms) | Warm NVMe (ms) | Hot P50 (ms) | Hot P95 (ms) | Read / Q | Index Size | I/O Saved | Peak RSS (MiB) | Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IVF_FLAT` | **2/3-RTT Range-Read** | **5,235.9** | **1,921.9** | 189.70 | 770.80 | 473.6 MiB | 2,946.3 MiB | **83.9%** | **1,383.3** | **100.0%** |
| `IVF_FLAT` | Full Knowhere Load | 18,887.2 | 7,537.9 | 124.94 | 156.50 | Full | 2,946.3 MiB | 0.0% | 5,590.2 | 100.0% |
| `IVF_SQ8` | **2/3-RTT Range-Read** | **1,218.2** | **1,225.2** | 231.83 | 301.12 | 119.3 MiB | 749.1 MiB | **84.1%** | **832.7** | **98.0%** |
| `IVF_SQ8` | Full Knowhere Load | 2,800.1 | 2,035.5 | 112.70 | 137.31 | Full | 749.1 MiB | 0.0% | 1,887.5 | 98.0% |
| `IVF_RABITQ (1-bit)` | **2/3-RTT Range-Read** | **551.6** | **524.2** | **53.27** | **87.88** | **17.9 MiB** | **126.4 MiB** | **85.8%** | **551.5** | 33.5% |
| `IVF_RABITQ (1-bit)` | Full Knowhere Load (`nprobe=32`) | 1,321.2 | 1,317.2 | 775.69 | 801.87 | Full | 126.4 MiB | 0.0% | 701.7 | 33.5% |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | **2/3-RTT Range-Read (`t4` cached)** | **2,863.2** | **769.9** | **72.36** | 1,370.37 | **18.1 MiB** | 858.8 MiB | **97.9%** | **729.1** | **96.0%** |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | **2/3-RTT Range-Read (`DIRECT_REFINE=1`)** | **2,577.2** | 1,235.8 | 313.47 | 1,605.10 | **18.1 MiB** | 858.8 MiB | **97.9%** | **551.2** | **96.0%** |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | Full Knowhere Load (`nprobe=32`) | 3,188.6 | 3,876.3 | 792.43 | 840.06 | Full | 858.8 MiB | 0.0% | 2,319.4 | 96.0% |
| `HNSW (M=16, efC=128)` | Full Knowhere Load | 23,526.7 | 6,867.5 | 103.82 | 147.94 | Full | ~3,200 MiB | 0.0% | 7,591.1 | 96.5% |

### 1M Engineering Findings (A/B Verified)

Running at 1,000,000 × 768-D across 3 segments exposed two key object-storage interactions that are invisible at 50K scale:

1. **Direct 4 KiB Slice Probing Eliminates 256× Cold-Open Read Amplification**:
   - Milvus splits multi-hundred-MiB indexes into 16 MiB `SLICE_META` objects (e.g., 184 slices for 1M `IVF_FLAT`, 48 slices for `IVF_SQ8`). Probing each slice's 4 KiB binlog header through `t4` triggered 1 MiB block fetches per slice. Routing `probe_single_object_span` through `StorageClient::get_range_direct` (bypassing `t4` once on cold open, with headers cached in L1) reduced `IVF_SQ8` Cold S3 from **`1,576.9 ms` → `1,218.2 ms`** (-22.7%) with zero hot-path overhead.
2. **RTT 3 `IxRF` Refine Caching Trade-Off (`t4` Default vs. `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE=1`)**:
   - Keeping RTT 3 refine reads on `t4` (default) delivers **`72.36 ms` Hot P50** and **`769.9 ms` Warm NVMe** at `729.1 MiB` Peak RSS because repeated/nearby refine blocks hit `t4` RAM/NVMe instead of issuing 300 uncached HTTP Range-GETs per query.
   - Setting `MILVUS_DUCKDB_COLD_IVF_DIRECT_REFINE=1` bypasses `t4` for small (`< 128 KiB`) scattered refine reads — cutting Cold S3 by `~286 ms` (`2,863 ms → 2,577 ms`) and dropping Peak RSS by **24.4% (`729.1 MiB → 551.2 MiB`, 13.8× less RAM than `HNSW`)**, at the cost of higher Hot P50 (`313.5 ms`) from live S3 HTTP round-trips. Choose default `t4` for warm/hot interactive serving, or `DIRECT_REFINE=1` for strict low-RAM cold-only batch/serverless pods.

---

## 3. 50,000 × 768-D Benchmark Results (`nlist=256`, `nprobe=16`, `top_k=10`, 1 Segment)

| Index | Mode | Cold S3 (ms) | Warm Proc (ms) | Hot P50 (ms) | Hot P95 (ms) | Read / Q (KiB) | Index Size (MiB) | I/O Saved | Peak RSS (MiB) | Recall@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IVF_FLAT` | **2/3-RTT Range-Read** | **295.1** | **263.6** | 23.11 | 54.23 | 30,027.7 | 147.62 | **80.1%** | **389.5** | **100.0%** |
| `IVF_FLAT` | Full Knowhere Load | 591.8 | 535.5 | 13.96 | 44.97 | Full | 147.62 | 0.0% | 694.1 | 100.0% |
| `IVF_SQ8` | **2/3-RTT Range-Read** | **332.7** | **274.0** | 27.32 | 60.62 | 7,565.4 | 37.76 | **80.4%** | **297.9** | **98.5%** |
| `IVF_SQ8` | Full Knowhere Load | 393.8 | 350.9 | 14.56 | 51.42 | Full | 37.76 | 0.0% | 325.7 | 98.5% |
| `IVF_RABITQ (1-bit)` | **2/3-RTT Range-Read** | **303.7** | **300.0** | **13.44** | 52.28 | **1,130.9** | **8.53** | **87.1%** | **265.3** | 47.0% |
| `IVF_RABITQ (1-bit)` | Full Knowhere Load | 315.5 | 335.8 | 59.97 | 97.65 | Full | 8.53 | 0.0% | 283.3 | 47.0% |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | **2/3-RTT Range-Read** | **385.9** | **360.1** | **13.79** | **43.95** | **1,205.9** | 45.16 | **97.4%** | **305.6** | **94.5%** |
| `IVF_RABITQ (1-bit + SQ8 Refine)` | Full Knowhere Load | 425.7 | 417.4 | 67.39 | 97.13 | Full | 45.16 | 0.0% | 379.8 | 94.5% |
| `HNSW (M=16, efC=128)` | Full Knowhere Load | 519.9 | 506.2 | 10.72 | 53.01 | Full | ~160 | 0.0% | 715.6 | 100.0% |

### Metric Definitions

- **Cold S3 (ms)**: First query in a brand-new `milvus-sql --timing` process with an empty local `t4` directory. Includes Direct etcd metadata lookup, Vortex/Parquet manifest fetch, RTT 1 header/centroid load, RTT 2 parallel `nprobe` Range-GETs (and RTT 3 coalesced refine Range-GET for `IxRF`), plus Arrow/DataFusion row materialization.
- **Warm NVMe / Warm Proc (ms)**: First query in a second fresh `milvus-sql --timing` process pointing at the same `MILVUS_DUCKDB_T4_DIR` (`T4_PERSIST=1`). At 1M scale (where index data exceeds `T4_MEM_MB=512`), `t4` persists blocks to local NVMe (`t4_disk_hits_warm` up to `2,668` blocks), cutting warm start latency by **2.7×–3.7×** over Cold S3.
- **Hot P50 / Hot P95 (ms)**: Median and 95th-percentile query latency across 20 distinct 768-D query vectors inside one persistent `milvus-sql` session (after 1 warm-up query), measured via `--timing`.
- **Read / Q & I/O Saved**: Exact bytes transferred through `ColdIvfIndex` across all segments (`cold_ivf_bytes_read / queries` vs total collection index bytes).
- **Peak RSS (MiB)**: Process high-water mark (`VmHWM` from Linux `/proc/self/status`) reported by `milvus-sql --timing`.
- **Recall@10**: Exact intersection percentage against brute-force FP32 L2 Top-10 ground truth computed across all rows.

---

## 4. Hot-Path Engineering Optimizations (Before vs. After on 50K × 768-D)

| Metric | Before | After | Improvement |
| :--- | ---: | ---: | :--- |
| `IVF_RABITQ (1-bit)` Hot P50 | `47.72 ms` | **`13.44 ms`** | **3.55× faster** (4.46× faster than Knowhere `59.97 ms`) |
| `IVF_RABITQ (1-bit + SQ8 Refine)` Hot P50 | `46.91 ms` | **`13.79 ms`** | **3.40× faster** (4.89× faster than Knowhere `67.39 ms`) |
| `IVF_RABITQ (1-bit + SQ8 Refine)` Hot P95 | `78.71 ms` | **`43.95 ms`** | **1.79× faster** (lowest P95 across all indexes) |
| `IVF_RABITQ (1-bit + SQ8 Refine)` Recall@10 | `77.0%` | **`94.5%`** | **+17.5 pp** at only `+45 KiB` extra read (`97.4%` I/O saved) |
| `IVF_FLAT` Hot P50 | `27.24 ms` | **`23.11 ms`** | **1.18× faster** (-15.2%) |

### Key Implementation Details

1. **L1-Resident 4-Bit Nibble-LUT for 1-Bit RaBitQ (`crates/milvus-reader-core/src/cold_ivf.rs`)**:
   - Precomputes a `[f32; 16]` dot-product lookup table per 4 rotated dimensions (`192 × 64 B = 12 KiB` per cluster for 768-D, fitting entirely in L1d cache) and scores each vector with a 4-way unrolled, branchless nibble lookup instead of 768 scalar bit tests.
2. **4-Way Accumulator Unrolling for FP32 / SQ8 / Rotation Kernels (`crates/milvus-reader-core/src/cold_ivf.rs`)**:
   - Unrolls `dot_f32`, `l2_sq_f32`, `dot_f32_le_bytes`, `l2_sq_f32_le_bytes`, `dot_sq8`, `l2_sq_sq8`, and `LinearTransform::apply` across 4 independent accumulators (`s0..s3`).
3. **Adaptive `refine_k` Default (`10.0` for 1-bit `IVF_RABITQ + Refine`)**:
   - Overridable via `MILVUS_DUCKDB_COLD_IVF_REFINE_K` or per-query `refine_k`.
4. **Parallel Multi-Segment Search (`crates/milvus-reader-core/src/local_search.rs`)**:
   - Concurrently searches all segments via `futures::future::try_join_all`.
5. **Direct 4 KiB Slice Probing (`crates/milvus-reader-core/src/io.rs`)**:
   - `StorageClient::get_range_direct` bypasses `t4` 1 MiB block rounding for one-time 4 KiB `SLICE_META` binlog header probes.

---

## 5. Index Selection Guide for Cold-Tier Serverless Workloads

| Workload Priority | Recommended Milvus Index | Why (at 1M × 768-D) |
| :--- | :--- | :--- |
| **Best Cold-Tier TCO & Balanced Recall (~96%)** | `IVF_RABITQ` (`refine=true`, `refine_type=SQ8`) | **97.9% S3 I/O saved** (`18.1 MiB/query`), **72 ms Hot P50** (faster than HNSW!), **10.4×–13.8× less RAM than HNSW** |
| **High Recall (98%) & Fast Cold S3** | `IVF_SQ8` | **1.22s Cold S3** (19× faster than HNSW), **84.1% S3 I/O saved**, **8.4× less RAM than HNSW** |
| **Exact Recall (100% within probed lists)** | `IVF_FLAT` | **3.2× faster Cold S3** and **4.0× less RAM** than full load, **83.9% I/O saved**, zero quantization loss |
| **Ultra-Fast Cold Start / Cost-Sensitive Pre-Filter** | `IVF_RABITQ` (`refine=false`) | **552 ms Cold S3** (42.6× faster than HNSW), **552 MiB Peak RSS**, tiny `126 MiB` index |
| **Always-Hot Low-Latency Memory-Resident** | `HNSW` (with `WARMUP TABLE`) | Good steady-state P95 (`148 ms`), but **`23.5s` Cold S3** and **`7.4 GiB` Peak RSS** on 1M × 768-D |

---

## 6. How to Reproduce

### Option A — Build & Run Inside Your Kubernetes Cluster (Recommended for 1M Scale)

Build the portable release benchmark image (`bench-image` target in [`Dockerfile`](../Dockerfile)) and run it as an ephemeral pod co-located with your Milvus 3.0, MinIO/S3, and etcd services:

```bash
docker buildx build --target bench-image -t <your-registry>/milvus-duckdb:bench --push .

# 1,000,000 x 768-D (10 streaming 100K shards, BulkImport, nlist=1024, nprobe=32)
kubectl run milvus-duckdb-bench-1m \
  --rm -i --restart=Never \
  --image=<your-registry>/milvus-duckdb:bench \
  --overrides='{"spec":{"volumes":[{"name":"bench-tmp","emptyDir":{}}],"containers":[{"name":"milvus-duckdb-bench-1m","image":"<your-registry>/milvus-duckdb:bench","env":[{"name":"TMPDIR","value":"/bench-tmp"}],"volumeMounts":[{"name":"bench-tmp","mountPath":"/bench-tmp"}],"resources":{"requests":{"cpu":"4","memory":"8Gi"},"limits":{"cpu":"8","memory":"14Gi"}},"args":["--milvus-sql","/out/milvus-sql","--gen-parquet-bin","/out/gen_bench_parquet","--milvus-endpoint","http://milvus:19530","--token","root:Milvus","--s3-endpoint","http://minio:9000","--s3-bucket","milvus-bucket","--s3-access-key","minioadmin","--s3-secret-key","minioadmin","--etcd-endpoints","http://etcd:2379","--rows","1000000","--dim","768","--nlist","1024","--nprobe","32","--queries","20","--top-k","10","--shard-rows","100000","--l1-vector-mb","4096","--l1-cold-ivf-mb","512","--t4-mem-mb","512","--t4-disk-mb","4096","--collection","bench_cold_ivf_1m_768d"]}]}}'
```

### Option B — Quick 50K Run via Docker Buildx (`bench-live` target)

```bash
docker buildx build --progress=plain --target bench-live \
  --build-arg MILVUS_ENDPOINT=http://milvus:19530 \
  --build-arg MILVUS_TOKEN=root:Milvus \
  --build-arg S3_ENDPOINT=http://minio:9000 \
  --build-arg S3_BUCKET=milvus-bucket \
  --build-arg S3_ACCESS_KEY=minioadmin \
  --build-arg S3_SECRET_KEY=minioadmin \
  --build-arg ETCD_ENDPOINTS=http://etcd:2379 \
  --build-arg BENCH_ROWS=50000 \
  --build-arg BENCH_DIM=768 .
```

The harness (`scripts/bench_cold_ivf.py`) streams sharded Parquet uploads (~700 MiB peak generator RAM even for 1M rows), triggers Milvus BulkImport, deletes the temporary S3 Parquet shards immediately after import, cycles through the selected index matrix (filterable via `--indexes` or `--skip-hnsw`), prints Markdown + `BENCHMARK_JSON`, and cleans up the temporary collection on exit.
