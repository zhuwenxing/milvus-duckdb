# Cold-Tier Vector Search Benchmarks (50,000 × 768-D)

This document reports reproducible, end-to-end benchmarks of **`milvus-duckdb`'s 2-RTT / 3-RTT Object-Storage Cold IVF Range-Read engine** (`MILVUS_DUCKDB_COLD_IVF=1`) against full-index Knowhere C ABI loading (`MILVUS_DUCKDB_COLD_IVF=0`) and `HNSW` on a live **Milvus 3.0** cluster.

All queries run **directly against MinIO S3 + etcd MetaStore** (`ATTACH STORAGE 's3://...'`) with **zero Milvus Proxy query traffic, zero Snapshots, and zero QueryNode RAM**.

---

## 1. Headline Takeaways

- **`IVF_RABITQ (1-bit + SQ8 Refine)` is the best all-around Serverless cold-tier index**:
  - **97.4% S3 I/O saved**: reads only **`1,205.9 KiB` (~1.18 MiB)** per query from a **`45.16 MiB`** index.
  - **4.89× faster Hot P50** than full Knowhere C++ load (`13.79 ms` vs `67.39 ms`) and **lowest Hot P95 (`43.95 ms`)** across all 9 configurations — including `HNSW` (`53.01 ms`).
  - **57.3% lower Peak RSS** than `HNSW` (`305.6 MiB` vs `715.6 MiB`) and **56.0% lower** than full-loaded `IVF_FLAT` (`694.1 MiB`).
  - **94.5% exact Recall@10** — bit-for-bit parity with Knowhere C++ (`94.5%`).
- **`IVF_FLAT` 2-RTT Range-Read cuts Cold S3 latency in half**:
  - **2.01× faster Cold S3** (`295.1 ms` vs `591.8 ms`), **80.1% S3 I/O saved**, **43.9% lower Peak RSS** (`389.5 MiB` vs `694.1 MiB`), and **100.0% Recall@10**.
- **`IVF_SQ8` 2-RTT Range-Read balances recall and footprint**:
  - **1.18× faster Cold S3** (`332.7 ms` vs `393.8 ms`), **80.4% S3 I/O saved**, **297.9 MiB Peak RSS**, and **98.5% Recall@10** (exact Knowhere parity).

---

## 2. Benchmark Results (`50,000 × 768-D`, `nlist=256`, `nprobe=16`, `top_k=10`)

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

- **Cold S3 (ms)**: First query in a brand-new `milvus-sql --timing` process with an empty local `t4` directory. Includes Direct etcd metadata lookup, Vortex/Parquet manifest fetch, RTT 1 header/centroid load, RTT 2 parallel `nprobe=16` Range-GETs (and RTT 3 coalesced refine Range-GET for `IxRF`), plus Arrow/DataFusion row materialization.
- **Warm Proc (ms)**: First query in a second fresh `milvus-sql --timing` process pointing at the same `MILVUS_DUCKDB_T4_DIR` (`T4_PERSIST=1`, `T4_MEM_MB=256`, `T4_DISK_MB=1024`). Because `t4`'s CLOCK policy admits working sets smaller than `T4_MEM_MB` directly into RAM without spilling to disk, cold-IVF indexes (`< 30 MiB` touched) incur a fresh S3 read across short-lived CLI processes, whereas long-running `milvus-sql serve` pods keep both L1 RAM and L2 `t4` NVMe warm.
- **Hot P50 / Hot P95 (ms)**: Median and 95th-percentile query latency across 20 distinct 768-D query vectors inside one persistent `milvus-sql` session (after 1 warm-up query), measured via `--timing`.
- **Read / Q (KiB) & I/O Saved**: Exact bytes transferred through `ColdIvfIndex` (`milvus_index_stats()` `cold_ivf_bytes_read` / `cold_ivf_bytes_saved`) averaged across the 20 queries.
- **Peak RSS (MiB)**: Process high-water mark (`VmHWM` from Linux `/proc/self/status`) reported by `milvus-sql --timing`.
- **Recall@10**: Exact intersection percentage against brute-force FP32 L2 Top-10 ground truth computed across all 50,000 vectors.

---

## 3. Hot-Path Engineering Optimizations (Before vs. After)

Profiling the initial 50K × 768-D run revealed that bit-by-bit `IVF_RABITQ` scoring and sequential segment scanning dominated hot-query CPU time. Four targeted optimizations yielded the following gains on the exact same cluster and dataset:

| Metric | Before | After | Improvement |
| :--- | ---: | ---: | :--- |
| `IVF_RABITQ (1-bit)` Hot P50 | `47.72 ms` | **`13.44 ms`** | **3.55× faster** (4.46× faster than Knowhere `59.97 ms`) |
| `IVF_RABITQ (1-bit + SQ8 Refine)` Hot P50 | `46.91 ms` | **`13.79 ms`** | **3.40× faster** (4.89× faster than Knowhere `67.39 ms`) |
| `IVF_RABITQ (1-bit + SQ8 Refine)` Hot P95 | `78.71 ms` | **`43.95 ms`** | **1.79× faster** (lowest P95 across all indexes) |
| `IVF_RABITQ (1-bit + SQ8 Refine)` Recall@10 | `77.0%` | **`94.5%`** | **+17.5 pp** at only `+45 KiB` extra read (`97.4%` I/O saved) |
| `IVF_FLAT` Hot P50 | `27.24 ms` | **`23.11 ms`** | **1.18× faster** (-15.2%) |

### What Changed

1. **L1-Resident 4-Bit Nibble-LUT for 1-Bit RaBitQ (`crates/milvus-reader-core/src/cold_ivf.rs`)**:
   - Precomputes a `[f32; 16]` dot-product lookup table per 4 rotated dimensions (`192 × 64 B = 12 KiB` per cluster for 768-D, fitting entirely in L1d cache) and scores each vector with a 4-way unrolled, branchless nibble lookup instead of 768 scalar bit tests.
2. **4-Way Accumulator Unrolling for FP32 / SQ8 / Rotation Kernels (`crates/milvus-reader-core/src/cold_ivf.rs`)**:
   - Unrolls `dot_f32`, `l2_sq_f32`, `dot_f32_le_bytes`, `l2_sq_f32_le_bytes`, `dot_sq8`, `l2_sq_sq8`, and `LinearTransform::apply` across 4 independent accumulators (`s0..s3`) to unlock SIMD/FMA pipelining.
3. **Adaptive `refine_k` Default (`10.0` for 1-bit `IVF_RABITQ + Refine`)**:
   - Raises the default candidate oversampling factor for 1-bit `IxRF` refinement from `4.0` to `10.0` (overridable via `MILVUS_DUCKDB_COLD_IVF_REFINE_K` or per-query `refine_k`), reading only `~76 KiB` more per query while lifting Recall@10 from `77.0%` to `94.5%`.
4. **Parallel Multi-Segment Search (`crates/milvus-reader-core/src/local_search.rs`)**:
   - Replaces sequential per-segment iteration in `search_segments_local_hits` with concurrent `futures::future::try_join_all`.

---

## 4. Methodology & Environment

- **Dataset**: 50,000 × 768-D L2-normalized clustered Gaussian vectors (64 synthetic cluster centers, `id: INT64`, `category: VARCHAR`, `embedding: FLOAT_VECTOR[768]`) generated in release Rust (`crates/milvus-reader-core/examples/gen_bench_parquet.rs`, `0.40s` Parquet encoding, `149.8 MiB` Snappy Parquet) with exact FP32 L2 Top-10 ground truth (`0.74s` for 20 queries).
- **Ingestion**: Milvus 3.0 **BulkImport** (`POST /v2/vectordb/jobs/import/create` from S3 Parquet) — `50,000` rows ingested in `28.75s` with zero REST JSON inserts.
- **Deployment**: In-cluster Kubernetes benchmark pod (`4 CPU` request / `8 CPU` limit, `4 GiB` / `8 GiB` RAM) running against co-located Milvus 3.0 Standalone, MinIO S3, and etcd cluster Services.
- **Query Path**: `milvus-sql --timing` mounting the bucket via `ATTACH STORAGE 's3://<bucket>/files' AS lake (ETCD_ENDPOINTS = '...', LAZY = true, ...)` and executing `SELECT id, vector_distance(embedding, [...]) AS dist FROM lake.bench_cold_ivf_768d ORDER BY dist ASC LIMIT 10;`.

---

## 5. Index Selection Guide for Cold-Tier Serverless Workloads

| Workload Priority | Recommended Milvus Index | Why |
| :--- | :--- | :--- |
| **Best Cold-Tier TCO & Balanced Recall (94–97%)** | `IVF_RABITQ` (`refine=true`, `refine_type=SQ8`) | **97.4% S3 I/O saved** (`~1.2 MiB/query`), fastest Hot P50/P95 (`13.8 / 44.0 ms`), half the RAM of HNSW |
| **High Recall (98–99%) with Low Footprint** | `IVF_SQ8` | **80.4% S3 I/O saved**, `~300 MiB` Peak RSS, 4× smaller S3 footprint than `IVF_FLAT` |
| **Exact Recall (100% within probed lists)** | `IVF_FLAT` | **2× faster Cold S3** than full load, **80.1% I/O saved**, zero quantization loss |
| **Ultra-Compact / Cost-Sensitive Pre-Filter** | `IVF_RABITQ` (`refine=false`) | Tiny `8.5 MiB` index, lowest Peak RSS (`265 MiB`), pair with higher `nprobe` or multi-bit (`nb_bits=4`) |
| **Always-Hot Low-Latency Memory-Resident** | `HNSW` (with `WARMUP TABLE`) | Lowest Hot P50 (`10.7 ms`) once loaded, but highest Cold S3 (`520 ms`) and Peak RSS (`716 MiB`) |

---

## 6. How to Reproduce

### Option A — Build & Run Inside Your Kubernetes Cluster (Recommended)

Build the portable release benchmark image (`bench-image` target in [`Dockerfile`](../Dockerfile)) and run it as an ephemeral pod co-located with your Milvus 3.0, MinIO/S3, and etcd services:

```bash
docker buildx build --target bench-image -t <your-registry>/milvus-duckdb:bench --push .

kubectl run milvus-duckdb-bench \
  --rm -i --restart=Never \
  --image=<your-registry>/milvus-duckdb:bench \
  --overrides='{"spec":{"containers":[{"name":"milvus-duckdb-bench","image":"<your-registry>/milvus-duckdb:bench","resources":{"requests":{"cpu":"4","memory":"4Gi"},"limits":{"cpu":"8","memory":"8Gi"}},"args":["--milvus-sql","/out/milvus-sql","--gen-parquet-bin","/out/gen_bench_parquet","--milvus-endpoint","http://milvus:19530","--token","root:Milvus","--s3-endpoint","http://minio:9000","--s3-bucket","milvus-bucket","--s3-access-key","minioadmin","--s3-secret-key","minioadmin","--etcd-endpoints","http://etcd:2379","--rows","50000","--dim","768","--nlist","256","--nprobe","16","--queries","20","--top-k","10"]}]}}'
```

### Option B — Run Directly via Docker Buildx (`bench-live` target)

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

The harness (`scripts/bench_cold_ivf.py`) automatically uploads the generated Parquet file, runs BulkImport, cycles through all 5 index types, outputs both the Markdown summary table and `BENCHMARK_JSON`, and cleans up the temporary collection and S3 Parquet object on exit.
