//! Native SQL AST Index Pushdown for Milvus 3.0 tables:
//!
//! Automatically detects and accelerates three native SQL patterns against
//! tables registered via `CREATE EXTERNAL TABLE ... STORED AS MILVUS`:
//!
//! 1. **Knowhere Vector ANN Pushdown**:
//!    ```sql
//!    SELECT id, category, vector_distance(embedding, [0.1, 0.2, ...]) AS dist
//!    FROM docs
//!    WHERE category = 'infra'
//!    ORDER BY vector_distance(embedding, [0.1, 0.2, ...]) ASC
//!    LIMIT 10;
//!    ```
//! 2. **Tantivy V7 Full-Text BM25 / Phrase / Fuzzy Pushdown** (with local/custom/schema analyzer):
//!    ```sql
//!    SELECT id, body, bm25_score(body, '向量数据库', 'cn_domain') AS score
//!    FROM docs
//!    WHERE text_match(body, '向量数据库', 'cn_domain') AND category = 'infra'
//!    ORDER BY score DESC
//!    LIMIT 10;
//!    ```
//! 3. **Hybrid Knowhere ANN + Tantivy BM25 RRF Pushdown**:
//!    ```sql
//!    SELECT id, body,
//!           rrf_score(
//!               vector_distance(embedding, [0.1, 0.2, ...]),
//!               bm25_score(body, '向量数据库', 'cn_domain'),
//!               60.0
//!           ) AS score
//!    FROM docs
//!    WHERE category = 'infra'
//!    ORDER BY score DESC
//!    LIMIT 10;
//!    ```
//!
//! Any non-pushable `WHERE` predicates, projections, aliases, expressions,
//! `ORDER BY`, `GROUP BY`, `LIMIT`, and `OFFSET` are preserved and executed by
//! DataFusion 53 over the index-accelerated result batch.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::{
    self, BinaryOperator, Expr as SqlExpr, Function, FunctionArg, FunctionArgExpr,
    FunctionArguments, Ident, LimitClause, ObjectName, Query, Select, SelectItem, SetExpr,
    Statement, TableFactor, UnaryOperator, Value,
};
use datafusion::sql::sqlparser::dialect::PostgreSqlDialect;
use datafusion::sql::sqlparser::parser::Parser;
use milvus_reader_core::{
    CmpOp, FilterExpr, LiteralValue, LocalHybridSearchRequest, LocalTextSearchRequest,
    LocalVectorSearchRequest, filter_expr_to_milvus_expr, float_query_to_vector_buffer,
    search_segments_hybrid, search_segments_local, search_segments_text,
};
use milvus_tantivy::TextSearchMode;
use uuid::Uuid;

use crate::live_provider::MilvusLiveTableProvider;
use crate::provider::MilvusTableProvider;

#[derive(Debug, Clone)]
struct VectorCallSpec {
    vector_column: String,
    query_vec: Vec<f32>,
    metric_type: Option<String>,
}

#[derive(Debug, Clone)]
struct TextCallSpec {
    text_column: String,
    query_text: String,
    mode: TextSearchMode,
    analyzer: Option<String>,
}

#[derive(Debug, Clone)]
struct HybridCallSpec {
    vector: VectorCallSpec,
    text: TextCallSpec,
    rrf_k: f32,
}

#[derive(Debug)]
enum DetectedPushdown {
    Hybrid(HybridCallSpec),
    Vector(VectorCallSpec),
    Text(TextCallSpec),
}

/// Attempt to accelerate a SQL query via in-process Knowhere / Tantivy / Hybrid pushdown
/// (for Snapshot/StorageV3 tables) OR live Milvus 3.0 RPC ANN pushdown (for Live/Attached tables).
/// Returns `Ok(Some(batches))` if accelerated, or `Ok(None)` to fall back to standard DataFusion.
pub async fn try_execute_index_pushdown(
    ctx: &SessionContext,
    tables: &HashMap<String, Arc<MilvusTableProvider>>,
    live_tables: &HashMap<String, Arc<MilvusLiveTableProvider>>,
    sql: &str,
) -> DfResult<Option<Vec<RecordBatch>>> {
    if tables.is_empty() && live_tables.is_empty() {
        return Ok(None);
    }

    let Ok(mut stmts) = Parser::parse_sql(&PostgreSqlDialect {}, sql) else {
        return Ok(None);
    };
    if stmts.len() != 1 {
        return Ok(None);
    }
    let Statement::Query(ref mut query) = stmts[0] else {
        return Ok(None);
    };

    // Only rewrite single-table SELECT against a registered Milvus table (snapshot or live).
    let (full_name, short_name) = match extract_single_table_names(query) {
        Some(n) => n,
        None => return Ok(None),
    };

    let snapshot_provider = tables
        .get(&full_name)
        .or_else(|| tables.get(&full_name.to_ascii_lowercase()))
        .or_else(|| tables.get(&short_name))
        .or_else(|| tables.get(&short_name.to_ascii_lowercase()));

    let live_provider = live_tables
        .get(&full_name)
        .or_else(|| live_tables.get(&full_name.to_ascii_lowercase()))
        .or_else(|| live_tables.get(&short_name))
        .or_else(|| live_tables.get(&short_name.to_ascii_lowercase()));

    if snapshot_provider.is_none() && live_provider.is_none() {
        return Ok(None);
    }

    let Some(pushdown) = detect_pushdown(query) else {
        return Ok(None);
    };

    // Extract limit (default 100 for text queries without LIMIT; vector queries require LIMIT).
    let sql_limit = extract_limit(query);
    if matches!(pushdown, DetectedPushdown::Vector(_)) && sql_limit.is_none() {
        // Without a LIMIT, full scan + scalar UDF is safer and expected.
        return Ok(None);
    }

    // Split WHERE conjuncts into pushable FilterExpr + residual check.
    let (push_filter, has_residual) = extract_where_filter(query);
    let requested_k = sql_limit.unwrap_or(100).max(1);
    let fetch_k = if has_residual {
        (requested_k.saturating_mul(4)).max(100)
    } else {
        requested_k
    };

    // Live Milvus REST v2 vector ANN pushdown (no Snapshot needed; sees Growing + Sealed!)
    if let (None, Some(live_tbl)) = (snapshot_provider, live_provider) {
        let DetectedPushdown::Vector(spec) = &pushdown else {
            return Ok(None);
        };
        let milvus_filter = push_filter.as_ref().map(filter_expr_to_milvus_expr);
        let batch = live_tbl
            .rest
            .search_live(
                &live_tbl.collection_name,
                &spec.vector_column,
                &spec.query_vec,
                fetch_k,
                milvus_filter.as_deref(),
                spec.metric_type.as_deref(),
                live_tbl.consistency_level.as_deref(),
                &live_tbl.description.arrow_schema,
            )
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;

        let tmp_name = format!("__milvus_live_idx_{}", Uuid::new_v4().simple());
        rewrite_query_for_tmp(query, &tmp_name, &pushdown);
        let rewritten_sql = query.to_string();
        let schema = batch.schema();
        let partitions = if batch.num_rows() == 0 {
            vec![vec![]]
        } else {
            vec![vec![batch]]
        };
        let mem = MemTable::try_new(schema, partitions)?;
        ctx.register_table(&tmp_name, Arc::new(mem))?;
        let exec_result = async {
            let df = ctx.sql(&rewritten_sql).await?;
            df.collect().await
        }
        .await;
        let _ = ctx.deregister_table(&tmp_name);
        return Ok(Some(exec_result?));
    }

    let provider = snapshot_provider.unwrap();

    // Execute the in-process index search via milvus-reader-core.
    let batch = match &pushdown {
        DetectedPushdown::Hybrid(spec) => {
            let query_vector = float_query_to_vector_buffer(
                &provider.segments[0],
                &spec.vector.vector_column,
                spec.vector.query_vec.clone(),
            )
            .map_err(|e| DataFusionError::Plan(e.to_string()))?;
            let req = LocalHybridSearchRequest {
                vector_column: spec.vector.vector_column.clone(),
                query_vector,
                text_column: spec.text.text_column.clone(),
                query_text: spec.text.query_text.clone(),
                top_k: fetch_k,
                rrf_k: spec.rrf_k,
                vector_weight: 1.0,
                text_weight: 1.0,
                metric_type: spec.vector.metric_type.clone(),
                search_params_json: None,
                text_mode: spec.text.mode,
                analyzer: spec.text.analyzer.clone(),
                filter: push_filter,
                apply_deletes: provider.apply_deletes,
                pk_column: provider.pk_column.clone(),
                ts_column: provider.ts_column.clone(),
                projection: None,
                use_index: true,
            };
            search_segments_hybrid(&provider.segments, &req)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?
        }
        DetectedPushdown::Vector(spec) => {
            let query_vector = float_query_to_vector_buffer(
                &provider.segments[0],
                &spec.vector_column,
                spec.query_vec.clone(),
            )
            .map_err(|e| DataFusionError::Plan(e.to_string()))?;
            let req = LocalVectorSearchRequest {
                vector_column: spec.vector_column.clone(),
                query: query_vector,
                top_k: fetch_k,
                metric_type: spec.metric_type.clone(),
                search_params_json: None,
                filter: push_filter,
                apply_deletes: provider.apply_deletes,
                pk_column: provider.pk_column.clone(),
                ts_column: provider.ts_column.clone(),
                projection: None,
                use_index: true,
            };
            search_segments_local(&provider.segments, &req)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?
        }
        DetectedPushdown::Text(spec) => {
            let req = LocalTextSearchRequest {
                text_column: spec.text_column.clone(),
                query_text: spec.query_text.clone(),
                top_k: fetch_k,
                mode: spec.mode,
                analyzer: spec.analyzer.clone(),
                filter: push_filter,
                apply_deletes: provider.apply_deletes,
                pk_column: provider.pk_column.clone(),
                ts_column: provider.ts_column.clone(),
                projection: None,
            };
            search_segments_text(&provider.segments, &req)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?
        }
    };

    // Rewrite the AST to point at an ephemeral MemTable holding the index search hits.
    let tmp_name = format!("__milvus_idx_{}", Uuid::new_v4().simple());
    rewrite_query_for_tmp(query, &tmp_name, &pushdown);
    let rewritten_sql = query.to_string();

    let schema = batch.schema();
    let partitions = if batch.num_rows() == 0 {
        vec![vec![]]
    } else {
        vec![vec![batch]]
    };
    let mem = MemTable::try_new(schema, partitions)?;
    ctx.register_table(&tmp_name, Arc::new(mem))?;

    let exec_result = async {
        let df = ctx.sql(&rewritten_sql).await?;
        df.collect().await
    }
    .await;

    let _ = ctx.deregister_table(&tmp_name);
    Ok(Some(exec_result?))
}

// ===========================================================================
// AST Inspection Helpers
// ===========================================================================

fn extract_single_table_names(query: &Query) -> Option<(String, String)> {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return None;
    };
    if select.from.len() != 1 || !select.from[0].joins.is_empty() {
        return None;
    }
    match &select.from[0].relation {
        TableFactor::Table { name, .. } => {
            let parts: Vec<String> = name
                .0
                .iter()
                .map(|p| p.to_string().trim_matches('"').to_string())
                .collect();
            let short = parts.last()?.clone();
            let full = parts.join(".");
            Some((full, short))
        }
        _ => None,
    }
}

/// Parse a SQL `WHERE` predicate string (e.g. `id = 10 AND category = 'infra'`)
/// into a Milvus 3.0 boolean filter expression (`(id == 10) && (category == "infra")`).
pub fn parse_sql_where_to_milvus_filter(where_sql: &str) -> DfResult<String> {
    let probe = format!("SELECT 1 FROM __t WHERE {where_sql}");
    let stmts = Parser::parse_sql(&PostgreSqlDialect {}, &probe)
        .map_err(|e| DataFusionError::Plan(format!("invalid WHERE predicate {where_sql:?}: {e}")))?;
    let Some(Statement::Query(query)) = stmts.into_iter().next() else {
        return Err(DataFusionError::Plan("failed to parse WHERE predicate".into()));
    };
    let SetExpr::Select(select) = query.body.as_ref() else {
        return Err(DataFusionError::Plan("failed to parse WHERE predicate".into()));
    };
    let Some(sel) = &select.selection else {
        return Err(DataFusionError::Plan("empty WHERE predicate".into()));
    };
    let filter = sql_expr_to_filter(sel).ok_or_else(|| {
        DataFusionError::Plan(format!(
            "WHERE predicate {where_sql:?} cannot be translated to a Milvus filter expression"
        ))
    })?;
    Ok(filter_expr_to_milvus_expr(&filter))
}

fn extract_limit(query: &Query) -> Option<usize> {
    let lc = query.limit_clause.as_ref()?;
    match lc {
        LimitClause::LimitOffset { limit: Some(expr), .. } => eval_usize_expr(expr),
        LimitClause::OffsetCommaLimit { limit, .. } => eval_usize_expr(limit),
        _ => None,
    }
}

fn eval_usize_expr(expr: &SqlExpr) -> Option<usize> {
    match expr {
        SqlExpr::Value(v) => match &v.value {
            Value::Number(s, _) => s.parse::<usize>().ok(),
            _ => None,
        },
        _ => None,
    }
}

fn detect_pushdown(query: &Query) -> Option<DetectedPushdown> {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return None;
    };

    // 1. Check for Hybrid RRF in SELECT or ORDER BY
    if let Some(hybrid) = find_hybrid_in_query(query, select) {
        return Some(DetectedPushdown::Hybrid(hybrid));
    }

    // 2. Check for Full-Text Search in WHERE, SELECT, or ORDER BY
    if let Some(text) = find_text_in_query(query, select) {
        return Some(DetectedPushdown::Text(text));
    }

    // 3. Check for Vector ANN in ORDER BY (or alias in SELECT referenced by ORDER BY)
    if let Some(vec_spec) = find_vector_in_query(query, select) {
        return Some(DetectedPushdown::Vector(vec_spec));
    }

    None
}

fn find_hybrid_in_query(query: &Query, select: &Select) -> Option<HybridCallSpec> {
    for item in &select.projection {
        let expr = match item {
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
            _ => continue,
        };
        if let Some(h) = find_hybrid_in_expr(expr) {
            return Some(h);
        }
    }
    if let Some(ob) = &query.order_by {
        if let ast::OrderByKind::Expressions(exprs) = &ob.kind {
            for obe in exprs {
                if let Some(h) = find_hybrid_in_expr(&obe.expr) {
                    return Some(h);
                }
            }
        }
    }
    None
}

fn find_hybrid_in_expr(expr: &SqlExpr) -> Option<HybridCallSpec> {
    match expr {
        SqlExpr::Function(f) => {
            if func_name_lower(f) == "rrf_score" {
                let args = func_expr_args(f)?;
                if args.len() >= 2 {
                    let vec_spec = parse_vector_call(args[0])?;
                    let text_spec = parse_text_call(args[1])?;
                    let rrf_k = args.get(2).and_then(|e| eval_f32_expr(e)).unwrap_or(60.0);
                    return Some(HybridCallSpec {
                        vector: vec_spec,
                        text: text_spec,
                        rrf_k,
                    });
                }
            }
            for a in func_expr_args(f).unwrap_or_default() {
                if let Some(h) = find_hybrid_in_expr(a) {
                    return Some(h);
                }
            }
            None
        }
        SqlExpr::Nested(inner) => find_hybrid_in_expr(inner),
        SqlExpr::BinaryOp { left, right, .. } => {
            find_hybrid_in_expr(left).or_else(|| find_hybrid_in_expr(right))
        }
        _ => None,
    }
}

fn find_text_in_query(query: &Query, select: &Select) -> Option<TextCallSpec> {
    if let Some(sel) = &select.selection {
        if let Some(t) = find_text_in_expr(sel) {
            return Some(t);
        }
    }
    for item in &select.projection {
        let expr = match item {
            SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => e,
            _ => continue,
        };
        if let Some(t) = find_text_in_expr(expr) {
            return Some(t);
        }
    }
    if let Some(ob) = &query.order_by {
        if let ast::OrderByKind::Expressions(exprs) = &ob.kind {
            for obe in exprs {
                if let Some(t) = find_text_in_expr(&obe.expr) {
                    return Some(t);
                }
            }
        }
    }
    None
}

fn find_text_in_expr(expr: &SqlExpr) -> Option<TextCallSpec> {
    if let Some(t) = parse_text_call(expr) {
        return Some(t);
    }
    match expr {
        SqlExpr::BinaryOp { left, right, .. } => {
            find_text_in_expr(left).or_else(|| find_text_in_expr(right))
        }
        SqlExpr::Nested(inner) => find_text_in_expr(inner),
        SqlExpr::Function(f) => {
            for a in func_expr_args(f).unwrap_or_default() {
                if let Some(t) = find_text_in_expr(a) {
                    return Some(t);
                }
            }
            None
        }
        _ => None,
    }
}

fn find_vector_in_query(query: &Query, select: &Select) -> Option<VectorCallSpec> {
    // Prefer ORDER BY vector_distance(...) directly
    if let Some(ob) = &query.order_by {
        if let ast::OrderByKind::Expressions(exprs) = &ob.kind {
            for obe in exprs {
                if let Some(v) = find_vector_in_expr(&obe.expr) {
                    return Some(v);
                }
                // Or ORDER BY <alias> where SELECT has vector_distance(...) AS <alias>
                if let SqlExpr::Identifier(ident) = &obe.expr {
                    for item in &select.projection {
                        if let SelectItem::ExprWithAlias { expr, alias } = item {
                            if alias.value.eq_ignore_ascii_case(&ident.value) {
                                if let Some(v) = find_vector_in_expr(expr) {
                                    return Some(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn find_vector_in_expr(expr: &SqlExpr) -> Option<VectorCallSpec> {
    if let Some(v) = parse_vector_call(expr) {
        return Some(v);
    }
    match expr {
        SqlExpr::Nested(inner) => find_vector_in_expr(inner),
        SqlExpr::UnaryOp { expr: inner, .. } => find_vector_in_expr(inner),
        _ => None,
    }
}

fn parse_vector_call(expr: &SqlExpr) -> Option<VectorCallSpec> {
    let SqlExpr::Function(f) = expr else {
        return None;
    };
    let name = func_name_lower(f);
    let fixed_metric = match name.as_str() {
        "vector_distance" => None,
        "l2_distance" => Some("L2".to_string()),
        "cosine_distance" => Some("COSINE".to_string()),
        "inner_product" => Some("IP".to_string()),
        _ => return None,
    };
    let args = func_expr_args(f)?;
    if args.len() < 2 {
        return None;
    }
    let vector_column = extract_ident_name(args[0])?;
    let query_vec = eval_f32_array(args[1])?;
    let metric_type = fixed_metric.or_else(|| args.get(2).and_then(|e| eval_string_expr(e)));
    Some(VectorCallSpec {
        vector_column,
        query_vec,
        metric_type,
    })
}

fn parse_text_call(expr: &SqlExpr) -> Option<TextCallSpec> {
    let SqlExpr::Function(f) = expr else {
        return None;
    };
    let name = func_name_lower(f);
    let args = func_expr_args(f)?;
    if args.len() < 2 {
        return None;
    }
    let text_column = extract_ident_name(args[0])?;
    let query_text = eval_string_expr(args[1])?;
    match name.as_str() {
        "bm25_score" | "text_match" => {
            let analyzer = args.get(2).and_then(|e| eval_string_expr(e));
            Some(TextCallSpec {
                text_column,
                query_text,
                mode: TextSearchMode::Bm25,
                analyzer,
            })
        }
        "phrase_match" => {
            let (slop, analyzer) = match args.len() {
                2 => (0u32, None),
                3 => {
                    if let Some(s) = eval_usize_expr(args[2]) {
                        (s as u32, None)
                    } else {
                        (0u32, eval_string_expr(args[2]))
                    }
                }
                _ => (
                    eval_usize_expr(args[2]).unwrap_or(0) as u32,
                    eval_string_expr(args[3]),
                ),
            };
            Some(TextCallSpec {
                text_column,
                query_text,
                mode: TextSearchMode::Phrase { slop },
                analyzer,
            })
        }
        "fuzzy_match" => {
            let (dist, analyzer) = match args.len() {
                2 => (1u8, None),
                3 => {
                    if let Some(d) = eval_usize_expr(args[2]) {
                        (d.min(2) as u8, None)
                    } else {
                        (1u8, eval_string_expr(args[2]))
                    }
                }
                _ => (
                    eval_usize_expr(args[2]).unwrap_or(1).min(2) as u8,
                    eval_string_expr(args[3]),
                ),
            };
            Some(TextCallSpec {
                text_column,
                query_text,
                mode: TextSearchMode::Fuzzy {
                    max_edit_distance: dist,
                },
                analyzer,
            })
        }
        _ => None,
    }
}

fn func_name_lower(f: &Function) -> String {
    f.name
        .0
        .last()
        .map(|p| p.to_string().trim_matches('"').to_ascii_lowercase())
        .unwrap_or_default()
}

fn func_expr_args(f: &Function) -> Option<Vec<&SqlExpr>> {
    let FunctionArguments::List(list) = &f.args else {
        return None;
    };
    let mut out = Vec::with_capacity(list.args.len());
    for a in &list.args {
        match a {
            FunctionArg::Unnamed(FunctionArgExpr::Expr(e)) => out.push(e),
            FunctionArg::Named {
                arg: FunctionArgExpr::Expr(e),
                ..
            } => out.push(e),
            _ => return None,
        }
    }
    Some(out)
}

fn extract_ident_name(expr: &SqlExpr) -> Option<String> {
    match expr {
        SqlExpr::Identifier(id) => Some(id.value.clone()),
        SqlExpr::CompoundIdentifier(parts) => parts.last().map(|id| id.value.clone()),
        _ => None,
    }
}

fn eval_string_expr(expr: &SqlExpr) -> Option<String> {
    match expr {
        SqlExpr::Value(v) => match &v.value {
            Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => Some(s.clone()),
            _ => None,
        },
        _ => None,
    }
}

fn eval_f32_expr(expr: &SqlExpr) -> Option<f32> {
    match expr {
        SqlExpr::Value(v) => match &v.value {
            Value::Number(s, _) => s.parse::<f32>().ok(),
            _ => None,
        },
        SqlExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => eval_f32_expr(expr).map(|v| -v),
        SqlExpr::UnaryOp {
            op: UnaryOperator::Plus,
            expr,
        } => eval_f32_expr(expr),
        _ => None,
    }
}

fn eval_f32_array(expr: &SqlExpr) -> Option<Vec<f32>> {
    match expr {
        SqlExpr::Array(arr) => {
            let mut out = Vec::with_capacity(arr.elem.len());
            for e in &arr.elem {
                out.push(eval_f32_expr(e)?);
            }
            Some(out)
        }
        SqlExpr::Cast { expr: inner, .. } => eval_f32_array(inner),
        _ => None,
    }
}

// ===========================================================================
// WHERE Filter Extraction (SQL AST -> FilterExpr)
// ===========================================================================

fn extract_where_filter(query: &Query) -> (Option<FilterExpr>, bool) {
    let SetExpr::Select(select) = query.body.as_ref() else {
        return (None, false);
    };
    let Some(sel) = &select.selection else {
        return (None, false);
    };
    let mut conjuncts = Vec::new();
    collect_and_conjuncts(sel, &mut conjuncts);

    let mut pushed = Vec::new();
    let mut has_residual = false;
    for c in conjuncts {
        if parse_text_call(c).is_some() {
            // Handled directly by Tantivy index search
            continue;
        }
        if let Some(f) = sql_expr_to_filter(c) {
            pushed.push(f);
        } else {
            has_residual = true;
        }
    }
    let filter = pushed.into_iter().reduce(FilterExpr::and);
    (filter, has_residual)
}

fn collect_and_conjuncts<'a>(expr: &'a SqlExpr, out: &mut Vec<&'a SqlExpr>) {
    match expr {
        SqlExpr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            collect_and_conjuncts(left, out);
            collect_and_conjuncts(right, out);
        }
        SqlExpr::Nested(inner) => collect_and_conjuncts(inner, out),
        other => out.push(other),
    }
}

fn sql_expr_to_filter(expr: &SqlExpr) -> Option<FilterExpr> {
    match expr {
        SqlExpr::Nested(inner) => sql_expr_to_filter(inner),
        SqlExpr::BinaryOp { left, op, right } => match op {
            BinaryOperator::And => {
                let l = sql_expr_to_filter(left)?;
                let r = sql_expr_to_filter(right)?;
                Some(FilterExpr::and(l, r))
            }
            BinaryOperator::Or => {
                let l = sql_expr_to_filter(left)?;
                let r = sql_expr_to_filter(right)?;
                Some(FilterExpr::or(l, r))
            }
            _ => {
                let cmp = match op {
                    BinaryOperator::Eq => CmpOp::Eq,
                    BinaryOperator::NotEq => CmpOp::Ne,
                    BinaryOperator::Lt => CmpOp::Lt,
                    BinaryOperator::LtEq => CmpOp::Lte,
                    BinaryOperator::Gt => CmpOp::Gt,
                    BinaryOperator::GtEq => CmpOp::Gte,
                    _ => return None,
                };
                if let (Some(col), Some(lit)) =
                    (extract_ident_name(left), eval_literal_value(right))
                {
                    return Some(FilterExpr::cmp(col, cmp, lit));
                }
                if let (Some(lit), Some(col)) =
                    (eval_literal_value(left), extract_ident_name(right))
                {
                    let flipped = match cmp {
                        CmpOp::Eq => CmpOp::Eq,
                        CmpOp::Ne => CmpOp::Ne,
                        CmpOp::Lt => CmpOp::Gt,
                        CmpOp::Lte => CmpOp::Gte,
                        CmpOp::Gt => CmpOp::Lt,
                        CmpOp::Gte => CmpOp::Lte,
                    };
                    return Some(FilterExpr::cmp(col, flipped, lit));
                }
                None
            }
        },
        SqlExpr::IsNull(inner) => Some(FilterExpr::IsNull(extract_ident_name(inner)?)),
        SqlExpr::IsNotNull(inner) => Some(FilterExpr::IsNotNull(extract_ident_name(inner)?)),
        SqlExpr::InList {
            expr,
            list,
            negated,
        } => {
            if list.is_empty() {
                return None;
            }
            let col = extract_ident_name(expr)?;
            let mut vals = Vec::with_capacity(list.len());
            for item in list {
                vals.push(eval_literal_value(item)?);
            }
            if *negated {
                vals.into_iter()
                    .map(|v| FilterExpr::cmp(col.clone(), CmpOp::Ne, v))
                    .reduce(FilterExpr::and)
            } else {
                vals.into_iter()
                    .map(|v| FilterExpr::cmp(col.clone(), CmpOp::Eq, v))
                    .reduce(FilterExpr::or)
            }
        }
        SqlExpr::Between {
            expr,
            negated,
            low,
            high,
        } => {
            if *negated {
                return None;
            }
            let col = extract_ident_name(expr)?;
            let lo = eval_literal_value(low)?;
            let hi = eval_literal_value(high)?;
            Some(FilterExpr::and(
                FilterExpr::cmp(col.clone(), CmpOp::Gte, lo),
                FilterExpr::cmp(col, CmpOp::Lte, hi),
            ))
        }
        _ => None,
    }
}

fn eval_literal_value(expr: &SqlExpr) -> Option<LiteralValue> {
    match expr {
        SqlExpr::Value(v) => match &v.value {
            Value::Boolean(b) => Some(LiteralValue::Bool(*b)),
            Value::SingleQuotedString(s) | Value::DoubleQuotedString(s) => {
                Some(LiteralValue::Utf8(s.clone()))
            }
            Value::Number(s, _) => {
                if let Ok(i) = s.parse::<i64>() {
                    Some(LiteralValue::Int64(i))
                } else {
                    s.parse::<f64>().ok().map(LiteralValue::Float64)
                }
            }
            _ => None,
        },
        SqlExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => match eval_literal_value(expr)? {
            LiteralValue::Int64(i) => Some(LiteralValue::Int64(-i)),
            LiteralValue::Float64(f) => Some(LiteralValue::Float64(-f)),
            _ => None,
        },
        _ => None,
    }
}

// ===========================================================================
// AST Rewriting to Ephemeral MemTable
// ===========================================================================

fn rewrite_query_for_tmp(query: &mut Query, tmp_name: &str, pushdown: &DetectedPushdown) {
    if let SetExpr::Select(select) = query.body.as_mut() {
        if let Some(tbl) = select.from.first_mut() {
            if let TableFactor::Table { name, .. } = &mut tbl.relation {
                *name = ObjectName::from(vec![Ident::new(tmp_name)]);
            }
        }
        for item in &mut select.projection {
            match item {
                SelectItem::UnnamedExpr(e) | SelectItem::ExprWithAlias { expr: e, .. } => {
                    rewrite_expr(e, pushdown);
                }
                _ => {}
            }
        }
        if let Some(sel) = &mut select.selection {
            rewrite_expr(sel, pushdown);
        }
        if let Some(having) = &mut select.having {
            rewrite_expr(having, pushdown);
        }
    }
    if let Some(ob) = &mut query.order_by {
        if let ast::OrderByKind::Expressions(exprs) = &mut ob.kind {
            for obe in exprs {
                rewrite_expr(&mut obe.expr, pushdown);
            }
        }
    }
}

fn rewrite_expr(expr: &mut SqlExpr, pushdown: &DetectedPushdown) {
    match pushdown {
        DetectedPushdown::Hybrid(_) => {
            if find_hybrid_in_expr(expr).is_some()
                && matches!(expr, SqlExpr::Function(f) if func_name_lower(f) == "rrf_score")
            {
                *expr = SqlExpr::Identifier(Ident::new("_rrf_score"));
                return;
            }
            if parse_vector_call(expr).is_some() {
                *expr = SqlExpr::Identifier(Ident::new("_vector_distance"));
                return;
            }
            if let Some(tc) = parse_text_call(expr) {
                let _ = tc;
                if matches!(expr, SqlExpr::Function(f) if func_name_lower(f) == "bm25_score") {
                    *expr = SqlExpr::Identifier(Ident::new("_bm25_score"));
                } else {
                    *expr = SqlExpr::Value(Value::Boolean(true).into());
                }
                return;
            }
        }
        DetectedPushdown::Vector(_) => {
            if parse_vector_call(expr).is_some() {
                *expr = SqlExpr::Identifier(Ident::new("_distance"));
                return;
            }
        }
        DetectedPushdown::Text(_) => {
            if parse_text_call(expr).is_some() {
                if matches!(expr, SqlExpr::Function(f) if func_name_lower(f) == "bm25_score") {
                    *expr = SqlExpr::Identifier(Ident::new("_score"));
                } else {
                    *expr = SqlExpr::Value(Value::Boolean(true).into());
                }
                return;
            }
        }
    }

    match expr {
        SqlExpr::BinaryOp { left, right, .. } => {
            rewrite_expr(left, pushdown);
            rewrite_expr(right, pushdown);
        }
        SqlExpr::UnaryOp { expr: inner, .. } | SqlExpr::Nested(inner) | SqlExpr::Cast { expr: inner, .. } => {
            rewrite_expr(inner, pushdown);
        }
        SqlExpr::Function(f) => {
            if let FunctionArguments::List(list) = &mut f.args {
                for arg in &mut list.args {
                    match arg {
                        FunctionArg::Unnamed(FunctionArgExpr::Expr(e))
                        | FunctionArg::Named {
                            arg: FunctionArgExpr::Expr(e),
                            ..
                        } => rewrite_expr(e, pushdown),
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
}
