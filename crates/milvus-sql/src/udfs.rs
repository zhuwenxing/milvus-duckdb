//! DataFusion 53 Scalar UDFs and Table Functions for native Milvus 3.0 SQL:
//!
//! Scalar UDFs:
//! - `milvus_tokenize(text[, analyzer]) -> List<Utf8>`
//! - `vector_distance(vec, query[, metric]) -> Float32` (L2 / COSINE / IP; also pushdown marker)
//! - `l2_distance(vec, query) -> Float32`
//! - `cosine_distance(vec, query) -> Float32`
//! - `inner_product(vec, query) -> Float32`
//! - `bm25_score(text_col, query[, analyzer]) -> Float32` (Tantivy pushdown marker + fallback)
//! - `text_match(text_col, query[, analyzer]) -> Boolean` (Tantivy pushdown marker + fallback)
//! - `phrase_match(text_col, query[, slop[, analyzer]]) -> Boolean`
//! - `fuzzy_match(text_col, query[, max_edit_distance[, analyzer]]) -> Boolean`
//! - `rrf_score(vec_score, text_score[, k]) -> Float32` (Hybrid RRF pushdown marker)
//! - `milvus_sparse_ip(a, b) -> Float32`
//! - `milvus_hamming_distance(a, b) -> Int32`
//! - `milvus_f16_cosine(a, b) -> Float32`
//! - `milvus_bf16_cosine(a, b) -> Float32`
//! - `milvus_cache_stats() -> Utf8`
//! - `milvus_index_stats() -> Utf8`
//! - `milvus_text_index_stats() -> Utf8`
//! - `milvus_pruning_stats() -> Utf8`
//!
//! Table Functions (`SELECT * FROM ...`):
//! - `milvus_analyzers()`
//! - `milvus_analyze(text[, analyzer])`

use std::any::Any;
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeBinaryArray, Float32Array, Int32Array, Int64Array,
    RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::catalog::TableFunctionImpl;
use datafusion::common::{DataFusionError, Result as DfResult, ScalarValue};
use datafusion::datasource::MemTable;
use datafusion::datasource::TableProvider;
use datafusion::logical_expr::{
    ColumnarValue, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use datafusion::prelude::SessionContext;
use half::{bf16, f16};
use milvus_reader_core::{
    analyze_text, get_default_analyzer, list_analyzers, local_index_search_stats,
    row_group_zone_map_pruning_stats, t4_cache_stats, tantivy_search_stats,
};

/// Register all Milvus 3.0 scalar UDFs and table functions on a DataFusion [`SessionContext`].
pub fn register_all_udfs(ctx: &SessionContext) {
    ctx.register_udf(ScalarUDF::from(MilvusTokenizeUdf::new()));
    ctx.register_udf(ScalarUDF::from(VectorDistanceUdf::new("vector_distance", None)));
    ctx.register_udf(ScalarUDF::from(VectorDistanceUdf::new("l2_distance", Some("L2"))));
    ctx.register_udf(ScalarUDF::from(VectorDistanceUdf::new("cosine_distance", Some("COSINE"))));
    ctx.register_udf(ScalarUDF::from(VectorDistanceUdf::new("inner_product", Some("IP"))));

    ctx.register_udf(ScalarUDF::from(TextMatchUdf::new("text_match")));
    ctx.register_udf(ScalarUDF::from(TextMatchUdf::new("phrase_match")));
    ctx.register_udf(ScalarUDF::from(TextMatchUdf::new("fuzzy_match")));
    ctx.register_udf(ScalarUDF::from(Bm25ScoreUdf::new()));
    ctx.register_udf(ScalarUDF::from(RrfScoreUdf::new()));

    ctx.register_udf(ScalarUDF::from(SparseIpUdf::new()));
    ctx.register_udf(ScalarUDF::from(HammingDistanceUdf::new()));
    ctx.register_udf(ScalarUDF::from(HalfCosineUdf::new("milvus_f16_cosine", false)));
    ctx.register_udf(ScalarUDF::from(HalfCosineUdf::new("milvus_bf16_cosine", true)));

    ctx.register_udf(ScalarUDF::from(StatsJsonUdf::new("milvus_cache_stats")));
    ctx.register_udf(ScalarUDF::from(StatsJsonUdf::new("milvus_index_stats")));
    ctx.register_udf(ScalarUDF::from(StatsJsonUdf::new("milvus_text_index_stats")));
    ctx.register_udf(ScalarUDF::from(StatsJsonUdf::new("milvus_pruning_stats")));

    ctx.register_udtf("milvus_analyzers", Arc::new(MilvusAnalyzersUdtf));
    ctx.register_udtf("milvus_analyze", Arc::new(MilvusAnalyzeUdtf));
}

// ===========================================================================
// 1. milvus_tokenize(text[, analyzer]) -> List<Utf8>
// ===========================================================================

#[derive(Debug, PartialEq, Eq, Hash)]
struct MilvusTokenizeUdf {
    sig: Signature,
}

impl MilvusTokenizeUdf {
    fn new() -> Self {
        Self {
            sig: Signature::variadic_any(Volatility::Volatile),
        }
    }
}

impl ScalarUDFImpl for MilvusTokenizeUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        "milvus_tokenize"
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::List(Arc::new(Field::new(
            "item",
            DataType::Utf8,
            true,
        ))))
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        if args.args.is_empty() || args.args.len() > 2 {
            return Err(DataFusionError::Plan(
                "milvus_tokenize expects 1 or 2 arguments: milvus_tokenize(text[, analyzer])"
                    .into(),
            ));
        }
        let n = args.number_rows;
        let text_arr = args.args[0].to_array(n)?;
        let analyzer_arr = if args.args.len() == 2 {
            Some(args.args[1].to_array(n)?)
        } else {
            None
        };

        let mut builder = ListBuilder::new(StringBuilder::new());
        for row in 0..n {
            let Some(text) = get_string_at(&text_arr, row)? else {
                builder.append_null();
                continue;
            };
            let spec = if let Some(ref aa) = analyzer_arr {
                get_string_at(aa, row)?
                    .filter(|s| !s.trim().is_empty())
                    .or_else(get_default_analyzer)
                    .unwrap_or_else(|| "standard".to_string())
            } else {
                get_default_analyzer().unwrap_or_else(|| "standard".to_string())
            };
            let tokens = analyze_text(&text, &spec)
                .map_err(|e| DataFusionError::Execution(e.to_string()))?;
            for t in tokens {
                builder.values().append_value(&t.text);
            }
            builder.append(true);
        }
        Ok(ColumnarValue::Array(Arc::new(builder.finish())))
    }
}

// ===========================================================================
// 2. vector_distance / l2_distance / cosine_distance / inner_product
// ===========================================================================

#[derive(Debug, PartialEq, Eq, Hash)]
struct VectorDistanceUdf {
    name: &'static str,
    fixed_metric: Option<&'static str>,
    sig: Signature,
}

impl VectorDistanceUdf {
    fn new(name: &'static str, fixed_metric: Option<&'static str>) -> Self {
        Self {
            name,
            fixed_metric,
            sig: Signature::variadic_any(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for VectorDistanceUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Float32)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        if args.args.len() < 2 || args.args.len() > 3 {
            return Err(DataFusionError::Plan(format!(
                "{} expects 2 or 3 arguments: {}(vec, query[, metric])",
                self.name, self.name
            )));
        }
        let n = args.number_rows;
        let left = args.args[0].to_array(n)?;
        let right = args.args[1].to_array(n)?;
        let metric_arr = if args.args.len() == 3 {
            Some(args.args[2].to_array(n)?)
        } else {
            None
        };

        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let (Some(a), Some(b)) = (extract_f32_vec(&left, row)?, extract_f32_vec(&right, row)?)
            else {
                out.push(None);
                continue;
            };
            if a.len() != b.len() {
                return Err(DataFusionError::Execution(format!(
                    "vector dimension mismatch: {} vs {}",
                    a.len(),
                    b.len()
                )));
            }
            let metric = if let Some(m) = self.fixed_metric {
                m.to_string()
            } else if let Some(ref ma) = metric_arr {
                get_string_at(ma, row)?.unwrap_or_else(|| "L2".into())
            } else {
                "L2".into()
            };
            out.push(Some(compute_distance(&a, &b, &metric)?));
        }
        Ok(ColumnarValue::Array(Arc::new(Float32Array::from(out))))
    }
}

fn compute_distance(a: &[f32], b: &[f32], metric: &str) -> DfResult<f32> {
    match metric.trim().to_ascii_uppercase().as_str() {
        "" | "L2" | "EUCLIDEAN" => {
            let sum: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            Ok(sum)
        }
        "COSINE" => {
            let mut dot = 0.0f32;
            let mut na = 0.0f32;
            let mut nb = 0.0f32;
            for (x, y) in a.iter().zip(b) {
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            let denom = na.sqrt() * nb.sqrt();
            if denom == 0.0 {
                Ok(1.0)
            } else {
                Ok(1.0 - dot / denom)
            }
        }
        "IP" | "INNER_PRODUCT" => {
            let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            Ok(dot)
        }
        other => Err(DataFusionError::Plan(format!(
            "unsupported vector metric {other:?} (expected L2, COSINE, or IP)"
        ))),
    }
}

// ===========================================================================
// 3. text_match / phrase_match / fuzzy_match / bm25_score / rrf_score
//    (Pushdown markers; also provide token-based fallback if not pushed down)
// ===========================================================================

#[derive(Debug, PartialEq, Eq, Hash)]
struct TextMatchUdf {
    name: &'static str,
    sig: Signature,
}

impl TextMatchUdf {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            sig: Signature::variadic_any(Volatility::Volatile),
        }
    }
}

impl ScalarUDFImpl for TextMatchUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Boolean)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        if args.args.len() < 2 {
            return Err(DataFusionError::Plan(format!(
                "{} requires at least (text, query)",
                self.name
            )));
        }
        let n = args.number_rows;
        let text_arr = args.args[0].to_array(n)?;
        let query_arr = args.args[1].to_array(n)?;
        let analyzer_idx = match self.name {
            "text_match" => (args.args.len() >= 3).then_some(2),
            _ => (args.args.len() >= 4).then_some(3),
        };
        let analyzer_arr = match analyzer_idx {
            Some(i) => Some(args.args[i].to_array(n)?),
            None => None,
        };

        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let (Some(doc), Some(q)) =
                (get_string_at(&text_arr, row)?, get_string_at(&query_arr, row)?)
            else {
                out.push(Some(false));
                continue;
            };
            let spec = analyzer_arr
                .as_ref()
                .and_then(|a| get_string_at(a, row).ok().flatten())
                .filter(|s| !s.trim().is_empty())
                .or_else(get_default_analyzer)
                .unwrap_or_else(|| "standard".into());
            let doc_tokens: Vec<String> = analyze_text(&doc, &spec)
                .map_err(|e| DataFusionError::Execution(e.to_string()))?
                .into_iter()
                .map(|t| t.text)
                .collect();
            let q_tokens: Vec<String> = analyze_text(&q, &spec)
                .map_err(|e| DataFusionError::Execution(e.to_string()))?
                .into_iter()
                .map(|t| t.text)
                .collect();
            let matched = !q_tokens.is_empty()
                && q_tokens.iter().any(|qt| doc_tokens.iter().any(|dt| dt == qt));
            out.push(Some(matched));
        }
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(out))))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Bm25ScoreUdf {
    sig: Signature,
}

impl Bm25ScoreUdf {
    fn new() -> Self {
        Self {
            sig: Signature::variadic_any(Volatility::Volatile),
        }
    }
}

impl ScalarUDFImpl for Bm25ScoreUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        "bm25_score"
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Float32)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        if args.args.len() < 2 || args.args.len() > 3 {
            return Err(DataFusionError::Plan(
                "bm25_score expects (text, query[, analyzer])".into(),
            ));
        }
        let n = args.number_rows;
        let text_arr = args.args[0].to_array(n)?;
        let query_arr = args.args[1].to_array(n)?;
        let analyzer_arr = if args.args.len() == 3 {
            Some(args.args[2].to_array(n)?)
        } else {
            None
        };

        // Standalone TF-overlap fallback when not pushed down to Tantivy V7 index.
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let (Some(doc), Some(q)) =
                (get_string_at(&text_arr, row)?, get_string_at(&query_arr, row)?)
            else {
                out.push(Some(0.0f32));
                continue;
            };
            let spec = analyzer_arr
                .as_ref()
                .and_then(|a| get_string_at(a, row).ok().flatten())
                .filter(|s| !s.trim().is_empty())
                .or_else(get_default_analyzer)
                .unwrap_or_else(|| "standard".into());
            let doc_tokens: Vec<String> = analyze_text(&doc, &spec)
                .map_err(|e| DataFusionError::Execution(e.to_string()))?
                .into_iter()
                .map(|t| t.text)
                .collect();
            let q_tokens: Vec<String> = analyze_text(&q, &spec)
                .map_err(|e| DataFusionError::Execution(e.to_string()))?
                .into_iter()
                .map(|t| t.text)
                .collect();
            let mut score = 0.0f32;
            for qt in &q_tokens {
                let tf = doc_tokens.iter().filter(|dt| *dt == qt).count() as f32;
                if tf > 0.0 {
                    score += (tf * 2.2) / (tf + 1.2);
                }
            }
            out.push(Some(score));
        }
        Ok(ColumnarValue::Array(Arc::new(Float32Array::from(out))))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct RrfScoreUdf {
    sig: Signature,
}

impl RrfScoreUdf {
    fn new() -> Self {
        Self {
            sig: Signature::variadic_any(Volatility::Volatile),
        }
    }
}

impl ScalarUDFImpl for RrfScoreUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        "rrf_score"
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Float32)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let n = args.number_rows;
        let a = args.args[0].to_array(n)?;
        let b = args.args[1].to_array(n)?;
        let k = if args.args.len() >= 3 {
            extract_f32_scalar(&args.args[2])?.unwrap_or(60.0)
        } else {
            60.0
        };
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let va = get_f32_at(&a, row).unwrap_or(0.0);
            let vb = get_f32_at(&b, row).unwrap_or(0.0);
            out.push(Some(1.0 / (k + va.abs() + 1.0) + if vb > 0.0 { vb / (k + vb) } else { 0.0 }));
        }
        Ok(ColumnarValue::Array(Arc::new(Float32Array::from(out))))
    }
}

// ===========================================================================
// 4. Milvus specialized vector scalar UDFs (sparse IP, hamming, f16/bf16 cosine)
// ===========================================================================

#[derive(Debug, PartialEq, Eq, Hash)]
struct SparseIpUdf {
    sig: Signature,
}

impl SparseIpUdf {
    fn new() -> Self {
        Self {
            sig: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparseIpUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        "milvus_sparse_ip"
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Float32)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let n = args.number_rows;
        let a = args.args[0].to_array(n)?;
        let b = args.args[1].to_array(n)?;
        let sa = a.as_struct_opt().ok_or_else(|| {
            DataFusionError::Execution("milvus_sparse_ip expects STRUCT(indices, values)".into())
        })?;
        let sb = b.as_struct_opt().ok_or_else(|| {
            DataFusionError::Execution("milvus_sparse_ip expects STRUCT(indices, values)".into())
        })?;
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            if sa.is_null(row) || sb.is_null(row) {
                out.push(None);
                continue;
            }
            let a_idx = sa.column(0).as_list::<i32>().value(row);
            let a_val = sa.column(1).as_list::<i32>().value(row);
            let b_idx = sb.column(0).as_list::<i32>().value(row);
            let b_val = sb.column(1).as_list::<i32>().value(row);
            let ai = a_idx.as_primitive::<UInt32Type>().values();
            let av = a_val.as_primitive::<Float32Type>().values();
            let bi = b_idx.as_primitive::<UInt32Type>().values();
            let bv = b_val.as_primitive::<Float32Type>().values();
            let mut dot = 0.0f32;
            for (k, v) in ai.iter().zip(av.iter()) {
                if let Some(pos) = bi.iter().position(|bk| bk == k) {
                    dot += v * bv[pos];
                }
            }
            out.push(Some(dot));
        }
        Ok(ColumnarValue::Array(Arc::new(Float32Array::from(out))))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct HammingDistanceUdf {
    sig: Signature,
}

impl HammingDistanceUdf {
    fn new() -> Self {
        Self {
            sig: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for HammingDistanceUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        "milvus_hamming_distance"
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Int32)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let n = args.number_rows;
        let a = args.args[0].to_array(n)?;
        let b = args.args[1].to_array(n)?;
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let (Some(ba), Some(bb)) = (get_bytes_at(&a, row)?, get_bytes_at(&b, row)?) else {
                out.push(None);
                continue;
            };
            let dist: u32 = ba.iter().zip(bb.iter()).map(|(x, y)| (x ^ y).count_ones()).sum();
            out.push(Some(dist as i32));
        }
        Ok(ColumnarValue::Array(Arc::new(Int32Array::from(out))))
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct HalfCosineUdf {
    name: &'static str,
    is_bf16: bool,
    sig: Signature,
}

impl HalfCosineUdf {
    fn new(name: &'static str, is_bf16: bool) -> Self {
        Self {
            name,
            is_bf16,
            sig: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for HalfCosineUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Float32)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let n = args.number_rows;
        let a = args.args[0].to_array(n)?;
        let b = args.args[1].to_array(n)?;
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            let (Some(ba), Some(bb)) = (get_bytes_at(&a, row)?, get_bytes_at(&b, row)?) else {
                out.push(None);
                continue;
            };
            let decode = |bytes: &[u8]| -> Vec<f32> {
                bytes
                    .chunks_exact(2)
                    .map(|c| {
                        let bits = u16::from_le_bytes([c[0], c[1]]);
                        if self.is_bf16 {
                            bf16::from_bits(bits).to_f32()
                        } else {
                            f16::from_bits(bits).to_f32()
                        }
                    })
                    .collect()
            };
            let va = decode(ba);
            let vb = decode(bb);
            let mut dot = 0.0f32;
            let mut na = 0.0f32;
            let mut nb = 0.0f32;
            for (x, y) in va.iter().zip(vb.iter()) {
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            let denom = na.sqrt() * nb.sqrt();
            out.push(Some(if denom == 0.0 { 0.0 } else { dot / denom }));
        }
        Ok(ColumnarValue::Array(Arc::new(Float32Array::from(out))))
    }
}

// ===========================================================================
// 5. Observability scalar UDFs (JSON stats)
// ===========================================================================

#[derive(Debug, PartialEq, Eq, Hash)]
struct StatsJsonUdf {
    name: &'static str,
    sig: Signature,
}

impl StatsJsonUdf {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            sig: Signature::exact(vec![], Volatility::Volatile),
        }
    }
}

impl ScalarUDFImpl for StatsJsonUdf {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn name(&self) -> &str {
        self.name
    }
    fn signature(&self) -> &Signature {
        &self.sig
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Utf8)
    }
    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let json = match self.name {
            "milvus_cache_stats" => {
                let t4 = t4_cache_stats();
                let vec = local_index_search_stats();
                let txt = tantivy_search_stats();
                serde_json::json!({
                    "t4_enabled": t4.enabled,
                    "t4_instances": t4.instances,
                    "t4_mem_hits": t4.memory_hits,
                    "t4_disk_hits": t4.disk_hits,
                    "t4_remote_reads": t4.remote_reads,
                    "t4_fallbacks": t4.fallback_errors,
                    "l1_vec_bytes": vec.cached_bytes,
                    "l1_tantivy_bytes": txt.cached_bytes,
                    "tantivy_zero_unpack_opens": txt.zero_unpack_opens,
                })
                .to_string()
            }
            "milvus_index_stats" => {
                let s = local_index_search_stats();
                serde_json::json!({
                    "cache_hits": s.cache_hits,
                    "cache_misses": s.cache_misses,
                    "indexed_searches": s.indexed_searches,
                    "bruteforce_fallbacks": s.bruteforce_fallbacks,
                    "cold_ivf_searches": s.cold_ivf_searches,
                    "cold_ivf_bytes_read": s.cold_ivf_bytes_read,
                    "cold_ivf_bytes_saved": s.cold_ivf_bytes_saved,
                })
                .to_string()
            }
            "milvus_text_index_stats" => {
                let s = tantivy_search_stats();
                serde_json::json!({
                    "cache_hits": s.cache_hits,
                    "cache_misses": s.cache_misses,
                    "text_searches": s.text_searches,
                    "inverted_prunes": s.inverted_prunes,
                    "hybrid_searches": s.hybrid_searches,
                    "zero_unpack_opens": s.zero_unpack_opens,
                })
                .to_string()
            }
            "milvus_pruning_stats" => {
                let (evals, pruned) = row_group_zone_map_pruning_stats();
                serde_json::json!({
                    "evals": evals,
                    "pruned_row_groups": pruned,
                })
                .to_string()
            }
            _ => "{}".to_string(),
        };
        Ok(ColumnarValue::Scalar(ScalarValue::Utf8(Some(json))))
    }
}

// ===========================================================================
// 6. Table Functions: milvus_analyzers() & milvus_analyze(text[, analyzer])
// ===========================================================================

#[derive(Debug)]
struct MilvusAnalyzersUdtf;

impl TableFunctionImpl for MilvusAnalyzersUdtf {
    fn call(&self, _args: &[Expr]) -> DfResult<Arc<dyn TableProvider>> {
        let rows = list_analyzers();
        let schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8, false),
            Field::new("kind", DataType::Utf8, false),
            Field::new("is_default", DataType::Boolean, false),
            Field::new("config_json", DataType::Utf8, false),
        ]));
        let names: Vec<&str> = rows.iter().map(|r| r.name.as_str()).collect();
        let kinds: Vec<&str> = rows.iter().map(|r| r.kind).collect();
        let defs: Vec<bool> = rows.iter().map(|r| r.is_default).collect();
        let cfgs: Vec<&str> = rows.iter().map(|r| r.config_json.as_str()).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(names)),
                Arc::new(StringArray::from(kinds)),
                Arc::new(BooleanArray::from(defs)),
                Arc::new(StringArray::from(cfgs)),
            ],
        )?;
        Ok(Arc::new(MemTable::try_new(schema, vec![vec![batch]])?))
    }
}

#[derive(Debug)]
struct MilvusAnalyzeUdtf;

impl TableFunctionImpl for MilvusAnalyzeUdtf {
    fn call(&self, args: &[Expr]) -> DfResult<Arc<dyn TableProvider>> {
        if args.is_empty() || args.len() > 2 {
            return Err(DataFusionError::Plan(
                "milvus_analyze expects 1 or 2 arguments: milvus_analyze(text[, analyzer])".into(),
            ));
        }
        let text = match &args[0] {
            Expr::Literal(ScalarValue::Utf8(Some(s)), _) => s.clone(),
            _ => {
                return Err(DataFusionError::Plan(
                    "milvus_analyze first argument must be a string literal".into(),
                ));
            }
        };
        let spec = if args.len() == 2 {
            match &args[1] {
                Expr::Literal(ScalarValue::Utf8(Some(s)), _) if !s.trim().is_empty() => s.clone(),
                _ => get_default_analyzer().unwrap_or_else(|| "standard".into()),
            }
        } else {
            get_default_analyzer().unwrap_or_else(|| "standard".into())
        };
        let tokens =
            analyze_text(&text, &spec).map_err(|e| DataFusionError::Plan(e.to_string()))?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("position", DataType::Int64, false),
            Field::new("token", DataType::Utf8, false),
            Field::new("offset_from", DataType::Int64, false),
            Field::new("offset_to", DataType::Int64, false),
        ]));
        let pos: Vec<i64> = tokens.iter().map(|t| t.position as i64).collect();
        let txt: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        let from: Vec<i64> = tokens.iter().map(|t| t.offset_from as i64).collect();
        let to: Vec<i64> = tokens.iter().map(|t| t.offset_to as i64).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(pos)),
                Arc::new(StringArray::from(txt)),
                Arc::new(Int64Array::from(from)),
                Arc::new(Int64Array::from(to)),
            ],
        )?;
        Ok(Arc::new(MemTable::try_new(schema, vec![vec![batch]])?))
    }
}

// ===========================================================================
// Array extraction helpers
// ===========================================================================

fn get_string_at(arr: &ArrayRef, row: usize) -> DfResult<Option<String>> {
    if arr.is_null(row) {
        return Ok(None);
    }
    match arr.data_type() {
        DataType::Utf8 => Ok(Some(arr.as_string::<i32>().value(row).to_string())),
        DataType::LargeUtf8 => Ok(Some(arr.as_string::<i64>().value(row).to_string())),
        DataType::Utf8View => Ok(Some(arr.as_string_view().value(row).to_string())),
        other => Err(DataFusionError::Execution(format!(
            "expected string array, got {other:?}"
        ))),
    }
}

fn get_bytes_at(arr: &ArrayRef, row: usize) -> DfResult<Option<&[u8]>> {
    if arr.is_null(row) {
        return Ok(None);
    }
    match arr.data_type() {
        DataType::Binary => Ok(Some(arr.as_binary::<i32>().value(row))),
        DataType::LargeBinary => Ok(Some(arr.as_binary::<i64>().value(row))),
        DataType::FixedSizeBinary(_) => Ok(Some(
            arr.as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap()
                .value(row),
        )),
        other => Err(DataFusionError::Execution(format!(
            "expected binary array, got {other:?}"
        ))),
    }
}

fn extract_f32_vec(arr: &ArrayRef, row: usize) -> DfResult<Option<Vec<f32>>> {
    if arr.is_null(row) {
        return Ok(None);
    }
    let values = match arr.data_type() {
        DataType::FixedSizeList(_, _) => arr.as_fixed_size_list().value(row),
        DataType::List(_) => arr.as_list::<i32>().value(row),
        DataType::LargeList(_) => arr.as_list::<i64>().value(row),
        other => {
            return Err(DataFusionError::Execution(format!(
                "expected vector list column, got {other:?}"
            )));
        }
    };
    let out = match values.data_type() {
        DataType::Float32 => values.as_primitive::<Float32Type>().values().to_vec(),
        DataType::Float64 => values
            .as_primitive::<Float64Type>()
            .values()
            .iter()
            .map(|&v| v as f32)
            .collect(),
        other => {
            return Err(DataFusionError::Execution(format!(
                "expected float vector elements, got {other:?}"
            )));
        }
    };
    Ok(Some(out))
}

fn extract_f32_scalar(cv: &ColumnarValue) -> DfResult<Option<f32>> {
    match cv {
        ColumnarValue::Scalar(ScalarValue::Float32(v)) => Ok(*v),
        ColumnarValue::Scalar(ScalarValue::Float64(v)) => Ok(v.map(|x| x as f32)),
        ColumnarValue::Scalar(ScalarValue::Int64(v)) => Ok(v.map(|x| x as f32)),
        _ => Ok(None),
    }
}

fn get_f32_at(arr: &ArrayRef, row: usize) -> Option<f32> {
    if arr.is_null(row) {
        return None;
    }
    match arr.data_type() {
        DataType::Float32 => Some(arr.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => Some(arr.as_primitive::<Float64Type>().value(row) as f32),
        _ => None,
    }
}
