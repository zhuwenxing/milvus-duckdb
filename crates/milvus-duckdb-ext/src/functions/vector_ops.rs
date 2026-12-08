//! Native DuckDB SQL distance/similarity scalar functions for Milvus vector
//! types not natively built into DuckDB:
//! - `milvus_sparse_ip(a, b)` -> inner product on `STRUCT(indices UINTEGER[], values FLOAT[])`
//! - `milvus_hamming_distance(a, b)` -> bit-level Hamming distance on `BinaryVector` `BLOB`
//! - `milvus_f16_cosine(a, b)` -> cosine similarity on `Float16Vector` `BLOB`
//! - `milvus_bf16_cosine(a, b)` -> cosine similarity on `BFloat16Vector` `BLOB`

use duckdb_neo::extension::Extension;
use duckdb_neo::scalar::MicroScalar;
use duckdb_neo::signature::{FunctionDocumentationBuilder, FunctionParameter, SignatureBuilder};
use duckdb_neo::types::{BlobValue, List};
use duckdb_neo::vector::{RowReader, Vector};
use duckdb_neo::{AsDuckDB, DuckDBType, Error, Result};
use half::{bf16, f16};

#[derive(AsDuckDB)]
#[duckdb(reader)]
struct SparseVec {
    indices: List<u32>,
    values: List<f32>,
}

pub(crate) fn register(extension: &Extension) -> Result<()> {
    register_sparse_ip(extension)?;
    register_hamming_distance(extension)?;
    register_f16_cosine(extension)?;
    register_bf16_cosine(extension)?;
    Ok(())
}

fn register_sparse_ip(extension: &Extension) -> Result<()> {
    let sparse_ty = SparseVec::logical_type(extension)?;
    MicroScalar::with_signature(
        "milvus_sparse_ip",
        SignatureBuilder::new()
            .param(FunctionParameter::with_type("a", sparse_ty.clone()))
            .param(FunctionParameter::with_type("b", sparse_ty))
            .return_type(f32::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example(
                        "sparse inner product",
                        "SELECT milvus_sparse_ip({'indices': [1::UINTEGER, 3::UINTEGER], 'values': [0.5::FLOAT, 2.0::FLOAT]}, {'indices': [3::UINTEGER], 'values': [4.0::FLOAT]})",
                    )
                    .description("Compute exact inner product between two Milvus SparseFloatVectors."),
            ),
        |_ctx, input, mut output: Vector<'_, f32>| {
            let a_vec = input.get_vector_at::<SparseVec>(0)?;
            let b_vec = input.get_vector_at::<SparseVec>(1)?;
            let a_reader = a_vec.row_reader()?;
            let b_reader = b_vec.row_reader()?;
            let mut out = output.writer()?;

            for row in 0..out.len() {
                let (Some(a), Some(b)) = (a_reader.get(row)?, b_reader.get(row)?) else {
                    out.set_null(row)?;
                    continue;
                };
                let a_idx: Vec<u32> = a
                    .indices
                    .map(|l| l.iter().flatten().copied().collect())
                    .unwrap_or_default();
                let a_val: Vec<f32> = a
                    .values
                    .map(|l| l.iter().flatten().copied().collect())
                    .unwrap_or_default();
                let b_idx: Vec<u32> = b
                    .indices
                    .map(|l| l.iter().flatten().copied().collect())
                    .unwrap_or_default();
                let b_val: Vec<f32> = b
                    .values
                    .map(|l| l.iter().flatten().copied().collect())
                    .unwrap_or_default();
                if a_idx.len() != a_val.len() || b_idx.len() != b_val.len() {
                    return Err(Error::invalid_input(
                        "sparse vector indices/values length mismatch",
                    ));
                }
                let ip = sparse_dot(&a_idx, &a_val, &b_idx, &b_val);
                out.set(row, &ip)?;
            }
            Ok(())
        },
    )
    .register(extension)?;
    Ok(())
}

/// Sparse inner product supporting both sorted (O(m+n) merge) and unsorted inputs.
fn sparse_dot(a_idx: &[u32], a_val: &[f32], b_idx: &[u32], b_val: &[f32]) -> f32 {
    let is_sorted = |s: &[u32]| s.windows(2).all(|w| w[0] <= w[1]);
    if is_sorted(a_idx) && is_sorted(b_idx) {
        let (mut i, mut j) = (0usize, 0usize);
        let mut sum = 0.0f32;
        while i < a_idx.len() && j < b_idx.len() {
            match a_idx[i].cmp(&b_idx[j]) {
                std::cmp::Ordering::Equal => {
                    sum += a_val[i] * b_val[j];
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        return sum;
    }
    let mut a_pairs: Vec<(u32, f32)> = a_idx.iter().copied().zip(a_val.iter().copied()).collect();
    let mut b_pairs: Vec<(u32, f32)> = b_idx.iter().copied().zip(b_val.iter().copied()).collect();
    a_pairs.sort_unstable_by_key(|&(k, _)| k);
    b_pairs.sort_unstable_by_key(|&(k, _)| k);
    let (mut i, mut j) = (0usize, 0usize);
    let mut sum = 0.0f32;
    while i < a_pairs.len() && j < b_pairs.len() {
        match a_pairs[i].0.cmp(&b_pairs[j].0) {
            std::cmp::Ordering::Equal => {
                sum += a_pairs[i].1 * b_pairs[j].1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    sum
}

fn register_hamming_distance(extension: &Extension) -> Result<()> {
    let blob_ty = BlobValue::logical_type(extension)?;
    MicroScalar::with_signature(
        "milvus_hamming_distance",
        SignatureBuilder::new()
            .param(FunctionParameter::with_type("a", blob_ty.clone()))
            .param(FunctionParameter::with_type("b", blob_ty))
            .return_type(i64::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description("Compute bit-level Hamming distance between two Milvus BinaryVectors (BLOB)."),
            ),
        |_ctx, input, mut output: Vector<'_, i64>| {
            let a = input.get_vector_at::<BlobValue>(0)?.reader()?;
            let b = input.get_vector_at::<BlobValue>(1)?.reader()?;
            let mut out = output.writer()?;
            for row in 0..out.len() {
                let (Some(ab), Some(bb)) = (a.get(row)?, b.get(row)?) else {
                    out.set_null(row)?;
                    continue;
                };
                if ab.len() != bb.len() {
                    return Err(Error::invalid_input(format!(
                        "BinaryVector length mismatch: {} vs {} bytes",
                        ab.len(),
                        bb.len()
                    )));
                }
                let dist: i64 = ab
                    .iter()
                    .zip(bb.iter())
                    .map(|(&x, &y)| i64::from((x ^ y).count_ones()))
                    .sum();
                out.set(row, &dist)?;
            }
            Ok(())
        },
    )
    .register(extension)?;
    Ok(())
}

fn register_f16_cosine(extension: &Extension) -> Result<()> {
    let blob_ty = BlobValue::logical_type(extension)?;
    MicroScalar::with_signature(
        "milvus_f16_cosine",
        SignatureBuilder::new()
            .param(FunctionParameter::with_type("a", blob_ty.clone()))
            .param(FunctionParameter::with_type("b", blob_ty))
            .return_type(f32::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description("Compute cosine similarity between two Milvus Float16Vectors (little-endian BLOB)."),
            ),
        |_ctx, input, mut output: Vector<'_, f32>| {
            let a = input.get_vector_at::<BlobValue>(0)?.reader()?;
            let b = input.get_vector_at::<BlobValue>(1)?.reader()?;
            let mut out = output.writer()?;
            for row in 0..out.len() {
                let (Some(ab), Some(bb)) = (a.get(row)?, b.get(row)?) else {
                    out.set_null(row)?;
                    continue;
                };
                let sim = half_cosine(ab, bb, |bytes| f16::from_le_bytes(bytes).to_f32())?;
                out.set(row, &sim)?;
            }
            Ok(())
        },
    )
    .register(extension)?;
    Ok(())
}

fn register_bf16_cosine(extension: &Extension) -> Result<()> {
    let blob_ty = BlobValue::logical_type(extension)?;
    MicroScalar::with_signature(
        "milvus_bf16_cosine",
        SignatureBuilder::new()
            .param(FunctionParameter::with_type("a", blob_ty.clone()))
            .param(FunctionParameter::with_type("b", blob_ty))
            .return_type(f32::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description("Compute cosine similarity between two Milvus BFloat16Vectors (little-endian BLOB)."),
            ),
        |_ctx, input, mut output: Vector<'_, f32>| {
            let a = input.get_vector_at::<BlobValue>(0)?.reader()?;
            let b = input.get_vector_at::<BlobValue>(1)?.reader()?;
            let mut out = output.writer()?;
            for row in 0..out.len() {
                let (Some(ab), Some(bb)) = (a.get(row)?, b.get(row)?) else {
                    out.set_null(row)?;
                    continue;
                };
                let sim = half_cosine(ab, bb, |bytes| bf16::from_le_bytes(bytes).to_f32())?;
                out.set(row, &sim)?;
            }
            Ok(())
        },
    )
    .register(extension)?;
    Ok(())
}

fn half_cosine(a: &[u8], b: &[u8], decode: impl Fn([u8; 2]) -> f32) -> Result<f32> {
    if a.len() != b.len() || a.len() % 2 != 0 {
        return Err(Error::invalid_input(format!(
            "half-precision vector byte length mismatch or odd: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (ac, bc) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        let av = f64::from(decode([ac[0], ac[1]]));
        let bv = f64::from(decode([bc[0], bc[1]]));
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        Ok(0.0)
    } else {
        Ok((dot / denom) as f32)
    }
}
