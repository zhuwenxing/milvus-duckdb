//! Fast Rust Parquet dataset generator + S3 uploader + exact Top-K ground truth builder
//! for Milvus 3.0 BulkImport benchmarks (`scripts/bench_cold_ivf.py`).
//!
//! Usage:
//!   gen_bench_parquet \
//!     --rows 50000 --dim 768 --clusters 256 --queries 20 --top-k 10 \
//!     --s3-endpoint http://minio:9000 --s3-bucket my-bucket --s3-key bench_import/col/data.parquet \
//!     --s3-access-key minioadmin --s3-secret-key minioadmin --s3-region us-east-1 \
//!     --queries-out /tmp/bench_queries.json
//!
//!   gen_bench_parquet --delete --s3-endpoint ... --s3-bucket ... --s3-key ...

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
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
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
    let obj_path = ObjPath::from(s3_key.trim_start_matches('/'));

    if delete_mode {
        let _ = store.delete(&obj_path).await;
        println!("Deleted s3://{s3_bucket}/{s3_key}");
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
    let queries_out =
        parse_arg(&args, "--queries-out").unwrap_or_else(|| "/tmp/bench_queries.json".into());

    let t0 = Instant::now();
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

    // Generate `rows x dim` FP32 dataset
    let mut all_vecs = vec![0.0f32; rows * dim];
    for i in 0..rows {
        let c_off = (i % clusters) * dim;
        let out_off = i * dim;
        for d in 0..dim {
            all_vecs[out_off + d] = centers[c_off + d] + rng.gauss(0.18);
        }
    }
    eprintln!(
        "[gen_bench_parquet] generated {rows} x {dim}-D ({:.1} MiB) in {:.2}s",
        (rows * dim * 4) as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    // Generate `n_queries` perturbed query vectors + exact L2 Top-K ground truth
    let t_gt = Instant::now();
    let mut q_specs = Vec::with_capacity(n_queries);
    for q_idx in 0..n_queries {
        let src_row = (q_idx * 997 + 42) % rows;
        let mut qv = vec![0.0f32; dim];
        for d in 0..dim {
            qv[d] = all_vecs[src_row * dim + d] + rng.gauss(0.10);
        }

        let mut heap: BinaryHeap<TopEntry> = BinaryHeap::with_capacity(top_k + 1);
        for r in 0..rows {
            let row_slice = &all_vecs[r * dim..(r + 1) * dim];
            let mut dist = 0.0f32;
            for (&a, &b) in qv.iter().zip(row_slice.iter()) {
                let diff = a - b;
                dist += diff * diff;
            }
            if heap.len() < top_k {
                heap.push(TopEntry { dist, id: r as i64 });
            } else if let Some(worst) = heap.peek()
                && dist < worst.dist
            {
                heap.pop();
                heap.push(TopEntry { dist, id: r as i64 });
            }
        }
        let mut hits: Vec<TopEntry> = heap.into_iter().collect();
        hits.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| a.id.cmp(&b.id)));
        q_specs.push(BenchQuerySpec {
            query: qv,
            gt_l2_ids: hits.into_iter().map(|h| h.id).collect(),
        });
    }
    std::fs::write(&queries_out, serde_json::to_vec(&q_specs)?)?;
    eprintln!(
        "[gen_bench_parquet] computed exact L2 Top-{top_k} ground truth for {n_queries} queries in {:.2}s",
        t_gt.elapsed().as_secs_f64()
    );

    // Write Parquet file (`id: Int64`, `emb: FixedSizeList<Float32, dim>`)
    let t_pq = Instant::now();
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
    let mut pq_bytes = Vec::with_capacity(rows * dim * 4);
    {
        let mut writer = ArrowWriter::try_new(&mut pq_bytes, Arc::clone(&schema), Some(props))?;
        let chunk_rows = 10_000usize;
        for start in (0..rows).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(rows);
            let n = end - start;
            let ids = Int64Array::from_iter_values((start as i64)..(end as i64));
            let values = Float32Array::from(all_vecs[start * dim..end * dim].to_vec());
            let fsl = FixedSizeListArray::try_new(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
                Arc::new(values),
                None,
            )?;
            let batch =
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(fsl)])?;
            let _ = n;
            writer.write(&batch)?;
        }
        writer.close()?;
    }
    let pq_mib = pq_bytes.len() as f64 / (1024.0 * 1024.0);
    eprintln!(
        "[gen_bench_parquet] encoded Parquet ({pq_mib:.1} MiB) in {:.2}s; uploading to s3://{s3_bucket}/{s3_key}",
        t_pq.elapsed().as_secs_f64()
    );

    let t_up = Instant::now();
    let mut upload = store.put_multipart(&obj_path).await?;
    for part in pq_bytes.chunks(16 * 1024 * 1024) {
        upload
            .put_part(bytes::Bytes::copy_from_slice(part).into())
            .await?;
    }
    upload.complete().await?;
    eprintln!(
        "[gen_bench_parquet] uploaded {pq_mib:.1} MiB to S3 in {:.2}s",
        t_up.elapsed().as_secs_f64()
    );
    let _ = std::marker::PhantomData::<Float32Type>;
    Ok(())
}
