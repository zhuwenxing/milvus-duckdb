//! Streaming multi-shard Rust Parquet dataset generator + S3 uploader + parallel exact Top-K
//! ground truth builder for Milvus 3.0 BulkImport benchmarks (`scripts/bench_cold_ivf.py`).
//!
//! Streams one shard at a time (`--shard-rows`, default 100,000 rows ≈ 300 MiB for 768-D),
//! keeping peak RAM under ~700 MiB even for 1,000,000+ × 768-D datasets while computing
//! exact multi-threaded FP32 L2 Top-K ground truth across all shards.
//!
//! Usage:
//!   gen_bench_parquet \
//!     --rows 1000000 --dim 768 --clusters 1024 --queries 20 --top-k 10 --shard-rows 100000 \
//!     --s3-endpoint http://minio:9000 --s3-bucket my-bucket --s3-key bench_import/col/data.parquet \
//!     --s3-access-key minioadmin --s3-secret-key minioadmin --s3-region us-east-1 \
//!     --queries-out /tmp/bench_queries.json --shards-out /tmp/bench_shards.json
//!
//!   gen_bench_parquet --delete --s3-endpoint ... --s3-bucket ... --s3-key ... [--shards 10]

use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Instant;

use arrow_array::types::Float32Type;
use arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use object_store::ObjectStoreExt;
use object_store::aws::AmazonS3Builder;
use object_store::path::Path as ObjPath;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde::Serialize;

/// Simple fast deterministic xorshift64* PRNG (no extra crate dependency).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    #[inline]
    fn gauss(&mut self, std_dev: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        z * std_dev
    }
}

#[derive(Serialize)]
struct BenchQuerySpec {
    query: Vec<f32>,
    gt_l2_ids: Vec<i64>,
}

#[derive(Debug, Clone, Copy)]
struct TopEntry {
    dist: f32,
    id: i64,
}
impl PartialEq for TopEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.id == other.id
    }
}
impl Eq for TopEntry {}
impl PartialOrd for TopEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.id.cmp(&other.id))
    }
}

#[inline]
fn l2_sq_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    while i < n {
        let d = a[i] - b[i];
        s0 += d * d;
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

fn shard_s3_key(base_key: &str, shard_idx: usize, num_shards: usize) -> String {
    if num_shards <= 1 {
        return base_key.to_string();
    }
    if let Some(stem) = base_key.strip_suffix(".parquet") {
        format!("{stem}_part_{shard_idx:04}.parquet")
    } else {
        format!("{base_key}_part_{shard_idx:04}.parquet")
    }
}

fn parse_arg(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let delete_mode = args.iter().any(|a| a == "--delete");

    let s3_endpoint = parse_arg(&args, "--s3-endpoint").expect("--s3-endpoint required");
    let s3_bucket = parse_arg(&args, "--s3-bucket").expect("--s3-bucket required");
    let s3_key = parse_arg(&args, "--s3-key").expect("--s3-key required");
    let s3_access_key = parse_arg(&args, "--s3-access-key").unwrap_or_else(|| "minioadmin".into());
    let s3_secret_key = parse_arg(&args, "--s3-secret-key").unwrap_or_else(|| "minioadmin".into());
    let s3_region = parse_arg(&args, "--s3-region").unwrap_or_else(|| "us-east-1".into());

    let store = AmazonS3Builder::new()
        .with_endpoint(&s3_endpoint)
        .with_bucket_name(&s3_bucket)
        .with_region(&s3_region)
        .with_access_key_id(&s3_access_key)
        .with_secret_access_key(&s3_secret_key)
        .with_allow_http(s3_endpoint.starts_with("http://"))
        .build()?;

    if delete_mode {
        let num_shards: usize = parse_arg(&args, "--shards")
            .unwrap_or_else(|| "1".into())
            .parse()?;
        for s in 0..num_shards.max(1) {
            let key = shard_s3_key(&s3_key, s, num_shards);
            let obj_path = ObjPath::from(key.trim_start_matches('/'));
            let _ = store.delete(&obj_path).await;
            println!("Deleted s3://{s3_bucket}/{key}");
        }
        return Ok(());
    }

    let rows: usize = parse_arg(&args, "--rows")
        .unwrap_or_else(|| "50000".into())
        .parse()?;
    let dim: usize = parse_arg(&args, "--dim")
        .unwrap_or_else(|| "768".into())
        .parse()?;
    let clusters: usize = parse_arg(&args, "--clusters")
        .unwrap_or_else(|| "256".into())
        .parse()?;
    let n_queries: usize = parse_arg(&args, "--queries")
        .unwrap_or_else(|| "20".into())
        .parse()?;
    let top_k: usize = parse_arg(&args, "--top-k")
        .unwrap_or_else(|| "10".into())
        .parse()?;
    let shard_rows: usize = parse_arg(&args, "--shard-rows")
        .unwrap_or_else(|| "100000".into())
        .parse::<usize>()?
        .max(10_000);
    let queries_out =
        parse_arg(&args, "--queries-out").unwrap_or_else(|| "/tmp/bench_queries.json".into());
    let shards_out = parse_arg(&args, "--shards-out");

    let t_total = Instant::now();
    let mut rng = Rng::new(20261210);

    // Build well-separated cluster centers in R^dim
    let mut centers = vec![0.0f32; clusters * dim];
    let block = (dim / clusters).max(1);
    for c in 0..clusters {
        let base = c * dim;
        for d in 0..dim {
            centers[base + d] = rng.gauss(0.25);
        }
        let start = (c * block) % dim;
        for k in 0..block {
            centers[base + (start + k) % dim] += 2.5;
        }
    }

    // Pre-generate `n_queries` realistic perturbed queries around sampled cluster centers
    let mut q_rng = Rng::new(987654321);
    let mut query_vecs: Vec<Vec<f32>> = Vec::with_capacity(n_queries);
    for q_idx in 0..n_queries {
        let c_idx = (q_idx * 997 + 42) % clusters;
        let c_off = c_idx * dim;
        let mut qv = vec![0.0f32; dim];
        for d in 0..dim {
            qv[d] = centers[c_off + d] + q_rng.gauss(0.20);
        }
        query_vecs.push(qv);
    }

    let mut heaps: Vec<BinaryHeap<TopEntry>> = (0..n_queries)
        .map(|_| BinaryHeap::with_capacity(top_k + 1))
        .collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
            false,
        ),
    ]));
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .set_max_row_group_row_count(Some(10_000))
        .build();

    let num_shards = rows.div_ceil(shard_rows).max(1);
    let mut shard_keys = Vec::with_capacity(num_shards);
    let mut total_pq_bytes = 0usize;
    let mut total_gen_s = 0.0f64;
    let mut total_gt_s = 0.0f64;
    let mut total_pq_s = 0.0f64;
    let mut total_up_s = 0.0f64;

    // Reusable shard buffer (~300 MiB for 100k x 768-D)
    let max_shard = rows.min(shard_rows);
    let mut shard_vecs = vec![0.0f32; max_shard * dim];

    for shard_idx in 0..num_shards {
        let start = shard_idx * shard_rows;
        let end = (start + shard_rows).min(rows);
        let n = end - start;
        let active = &mut shard_vecs[..n * dim];

        // 1. Generate shard vectors
        let t_g = Instant::now();
        for local_i in 0..n {
            let global_i = start + local_i;
            let c_off = (global_i % clusters) * dim;
            let out_off = local_i * dim;
            for d in 0..dim {
                active[out_off + d] = centers[c_off + d] + rng.gauss(0.18);
            }
        }
        total_gen_s += t_g.elapsed().as_secs_f64();

        // 2. Parallel exact L2 Top-K ground truth update across all queries for this shard
        let t_gt = Instant::now();
        let active_ref: &[f32] = active;
        std::thread::scope(|scope| {
            for (qv, heap) in query_vecs.iter().zip(heaps.iter_mut()) {
                scope.spawn(move || {
                    for local_r in 0..n {
                        let row_slice = &active_ref[local_r * dim..(local_r + 1) * dim];
                        let dist = l2_sq_unrolled(qv, row_slice);
                        if heap.len() < top_k {
                            heap.push(TopEntry {
                                dist,
                                id: (start + local_r) as i64,
                            });
                        } else if let Some(worst) = heap.peek()
                            && dist < worst.dist
                        {
                            heap.pop();
                            heap.push(TopEntry {
                                dist,
                                id: (start + local_r) as i64,
                            });
                        }
                    }
                });
            }
        });
        total_gt_s += t_gt.elapsed().as_secs_f64();

        // 3. Encode shard to Parquet and upload to S3 via multipart
        let t_pq = Instant::now();
        let mut pq_bytes = Vec::with_capacity(n * dim * 4);
        {
            let mut writer =
                ArrowWriter::try_new(&mut pq_bytes, Arc::clone(&schema), Some(props.clone()))?;
            let chunk_rows = 10_000usize;
            for local_s in (0..n).step_by(chunk_rows) {
                let local_e = (local_s + chunk_rows).min(n);
                let ids = Int64Array::from_iter_values(
                    ((start + local_s) as i64)..((start + local_e) as i64),
                );
                let values = Float32Array::from(active_ref[local_s * dim..local_e * dim].to_vec());
                let fsl = FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::Float32, false)),
                    dim as i32,
                    Arc::new(values),
                    None,
                )?;
                let batch =
                    RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(fsl)])?;
                writer.write(&batch)?;
            }
            writer.close()?;
        }
        total_pq_s += t_pq.elapsed().as_secs_f64();
        total_pq_bytes += pq_bytes.len();

        let key = shard_s3_key(&s3_key, shard_idx, num_shards);
        let obj_path = ObjPath::from(key.trim_start_matches('/'));
        let t_up = Instant::now();
        let mut upload = store.put_multipart(&obj_path).await?;
        for part in pq_bytes.chunks(16 * 1024 * 1024) {
            upload
                .put_part(bytes::Bytes::copy_from_slice(part).into())
                .await?;
        }
        upload.complete().await?;
        total_up_s += t_up.elapsed().as_secs_f64();
        shard_keys.push(key);
        eprintln!(
            "[gen_bench_parquet] shard {}/{num_shards} ({n} rows, {:.1} MiB) uploaded",
            shard_idx + 1,
            pq_bytes.len() as f64 / (1024.0 * 1024.0),
        );
    }

    // Write exact Top-K ground truth JSON + optional shard key list
    let mut q_specs = Vec::with_capacity(n_queries);
    for (qv, heap) in query_vecs.into_iter().zip(heaps.into_iter()) {
        let mut hits: Vec<TopEntry> = heap.into_iter().collect();
        hits.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id)));
        q_specs.push(BenchQuerySpec {
            query: qv,
            gt_l2_ids: hits.into_iter().map(|h| h.id).collect(),
        });
    }
    std::fs::write(&queries_out, serde_json::to_vec(&q_specs)?)?;
    if let Some(ref so) = shards_out {
        std::fs::write(so, serde_json::to_vec(&shard_keys)?)?;
    }

    let total_mib = total_pq_bytes as f64 / (1024.0 * 1024.0);
    eprintln!(
        "[gen_bench_parquet] DONE {rows} x {dim}-D ({num_shards} shards, {total_mib:.1} MiB Parquet) in {:.2}s (gen={total_gen_s:.2}s, gt={total_gt_s:.2}s, pq={total_pq_s:.2}s, s3_up={total_up_s:.2}s)",
        t_total.elapsed().as_secs_f64(),
    );
    let _ = std::marker::PhantomData::<Float32Type>;
    Ok(())
}
