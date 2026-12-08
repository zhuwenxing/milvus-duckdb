//! Conservative DuckDB 2.0 `Expression` -> [`milvus_reader_core::FilterExpr`]
//! translator for `TableFilterPushdownCallbacks`.
//!
//! Policy (L1 Conservative Pushdown):
//! - We translate DuckDB filter predicates into `FilterExpr` so StorageV3
//!   readers can run Vortex `milvus.v2_zoned_row_group` ZoneMap pruning,
//!   Parquet RowGroup pruning, and Two-Phase Late Materialization.
//! - We intentionally DO NOT call `accept_pushdown` in L1 so DuckDB always
//!   enforces exact SQL three-valued NULL / collation / NaN semantics on
//!   surviving rows.

use duckdb_neo::Result;
use duckdb_neo::expression::{Expression, ExpressionType};
use duckdb_neo::table_function::PushdownData;
use duckdb_neo::value::Value;
use milvus_reader_core::{CmpOp, FilterExpr, LiteralValue};

/// Maximum `IN (...)` list length expanded into an `OR` chain for ZoneMap pruning.
const MAX_IN_LIST_LEN: usize = 64;

/// Translate all offered pushdown filters (implicitly `AND`-ed by DuckDB) into
/// a single [`FilterExpr`]. Unsupported individual filters are skipped safely
/// because DuckDB retains every unaccepted filter.
pub(crate) fn extract_pushdown_filter(
    column_names: &[String],
    pushdown: &PushdownData<'_>,
) -> Result<Option<FilterExpr>> {
    let count = pushdown.filter_count()?;
    let mut combined: Option<FilterExpr> = None;

    for i in 0..count {
        let expr = pushdown.filter(i)?;
        if let Some(translated) = translate_expr(&expr, column_names, pushdown)? {
            combined = Some(match combined {
                None => translated,
                Some(prev) => FilterExpr::and(prev, translated),
            });
        }
    }

    Ok(combined)
}

fn translate_expr(
    expr: &Expression<'_>,
    column_names: &[String],
    pushdown: &PushdownData<'_>,
) -> Result<Option<FilterExpr>> {
    let kind = expr.expression_type()?;
    match kind {
        ExpressionType::ConjunctionAnd => {
            let mut acc: Option<FilterExpr> = None;
            for child in expr.children()? {
                if let Some(part) = translate_expr(&child, column_names, pushdown)? {
                    acc = Some(match acc {
                        None => part,
                        Some(prev) => FilterExpr::and(prev, part),
                    });
                }
            }
            Ok(acc)
        }
        ExpressionType::ConjunctionOr => {
            // For OR, every branch must translate; dropping one branch would over-prune!
            let children = expr.children()?;
            if children.is_empty() {
                return Ok(None);
            }
            let mut acc: Option<FilterExpr> = None;
            for child in children {
                let Some(part) = translate_expr(&child, column_names, pushdown)? else {
                    return Ok(None);
                };
                acc = Some(match acc {
                    None => part,
                    Some(prev) => FilterExpr::or(prev, part),
                });
            }
            Ok(acc)
        }
        ExpressionType::OperatorIsNull => {
            if expr.child_count()? != 1 {
                return Ok(None);
            }
            Ok(extract_column_name(&expr.child(0)?, column_names, pushdown)?
                .map(FilterExpr::IsNull))
        }
        ExpressionType::OperatorIsNotNull => {
            if expr.child_count()? != 1 {
                return Ok(None);
            }
            Ok(extract_column_name(&expr.child(0)?, column_names, pushdown)?
                .map(FilterExpr::IsNotNull))
        }
        ExpressionType::CompareEqual
        | ExpressionType::CompareNotEqual
        | ExpressionType::CompareLessThan
        | ExpressionType::CompareLessThanOrEqualTo
        | ExpressionType::CompareGreaterThan
        | ExpressionType::CompareGreaterThanOrEqualTo => {
            if expr.child_count()? != 2 {
                return Ok(None);
            }
            let lhs = expr.child(0)?;
            let rhs = expr.child(1)?;
            let op = match kind {
                ExpressionType::CompareEqual => CmpOp::Eq,
                ExpressionType::CompareNotEqual => CmpOp::Ne,
                ExpressionType::CompareLessThan => CmpOp::Lt,
                ExpressionType::CompareLessThanOrEqualTo => CmpOp::Lte,
                ExpressionType::CompareGreaterThan => CmpOp::Gt,
                ExpressionType::CompareGreaterThanOrEqualTo => CmpOp::Gte,
                _ => unreachable!(),
            };
            if let (Some(col), Some(lit)) = (
                extract_column_name(&lhs, column_names, pushdown)?,
                extract_literal(&rhs)?,
            ) {
                return Ok(Some(FilterExpr::cmp(col, op, lit)));
            }
            if let (Some(lit), Some(col)) = (
                extract_literal(&lhs)?,
                extract_column_name(&rhs, column_names, pushdown)?,
            ) {
                return Ok(Some(FilterExpr::cmp(col, flip_op(op), lit)));
            }
            Ok(None)
        }
        ExpressionType::CompareBetween => {
            if expr.child_count()? != 3 {
                return Ok(None);
            }
            let Some(col) = extract_column_name(&expr.child(0)?, column_names, pushdown)? else {
                return Ok(None);
            };
            let Some(low) = extract_literal(&expr.child(1)?)? else {
                return Ok(None);
            };
            let Some(high) = extract_literal(&expr.child(2)?)? else {
                return Ok(None);
            };
            Ok(Some(FilterExpr::and(
                FilterExpr::cmp(col.clone(), CmpOp::Gte, low),
                FilterExpr::cmp(col, CmpOp::Lte, high),
            )))
        }
        ExpressionType::CompareIn => {
            let children = expr.children()?;
            if children.len() < 2 || children.len() - 1 > MAX_IN_LIST_LEN {
                return Ok(None);
            }
            let Some(col) = extract_column_name(&children[0], column_names, pushdown)? else {
                return Ok(None);
            };
            let mut acc: Option<FilterExpr> = None;
            for item in &children[1..] {
                let Some(lit) = extract_literal(item)? else {
                    return Ok(None);
                };
                let eq_expr = FilterExpr::cmp(col.clone(), CmpOp::Eq, lit);
                acc = Some(match acc {
                    None => eq_expr,
                    Some(prev) => FilterExpr::or(prev, eq_expr),
                });
            }
            Ok(acc)
        }
        _ => Ok(None),
    }
}

fn flip_op(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Eq,
        CmpOp::Ne => CmpOp::Ne,
        CmpOp::Lt => CmpOp::Gt,
        CmpOp::Lte => CmpOp::Gte,
        CmpOp::Gt => CmpOp::Lt,
        CmpOp::Gte => CmpOp::Lte,
    }
}

fn extract_column_name(
    expr: &Expression<'_>,
    column_names: &[String],
    pushdown: &PushdownData<'_>,
) -> Result<Option<String>> {
    match expr.expression_type()? {
        ExpressionType::BoundColumnRef => {
            let local_idx = expr.reference_index()?;
            let bind_idx = pushdown.get_column_index(local_idx)?;
            Ok(column_names.get(bind_idx).cloned())
        }
        _ => Ok(None),
    }
}

fn extract_literal(expr: &Expression<'_>) -> Result<Option<LiteralValue>> {
    match expr.expression_type()? {
        ExpressionType::ValueConstant => {
            let val = expr.get_constant_value()?;
            value_to_literal(&val)
        }
        ExpressionType::OperatorCast => {
            if expr.child_count()? == 1 {
                extract_literal(&expr.child(0)?)
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

fn value_to_literal(val: &Value) -> Result<Option<LiteralValue>> {
    if val.is_null()? {
        return Ok(None);
    }
    let ty = val.logical_type()?;
    let type_name = ty.name()?.to_ascii_uppercase();
    match type_name.as_str() {
        "BOOLEAN" => Ok(val.get::<bool>()?.map(LiteralValue::Bool)),
        "TINYINT" => Ok(val.get::<i8>()?.map(|v| LiteralValue::Int64(i64::from(v)))),
        "SMALLINT" => Ok(val.get::<i16>()?.map(|v| LiteralValue::Int64(i64::from(v)))),
        "INTEGER" => Ok(val.get::<i32>()?.map(|v| LiteralValue::Int64(i64::from(v)))),
        "BIGINT" => Ok(val.get::<i64>()?.map(LiteralValue::Int64)),
        "UTINYINT" => Ok(val.get::<u8>()?.map(|v| LiteralValue::Int64(i64::from(v)))),
        "USMALLINT" => Ok(val.get::<u16>()?.map(|v| LiteralValue::Int64(i64::from(v)))),
        "UINTEGER" => Ok(val.get::<u32>()?.map(|v| LiteralValue::Int64(i64::from(v)))),
        "FLOAT" => Ok(val.get::<f32>()?.map(|v| LiteralValue::Float64(f64::from(v)))),
        "DOUBLE" => Ok(val.get::<f64>()?.map(LiteralValue::Float64)),
        "VARCHAR" => Ok(val.get::<String>()?.map(LiteralValue::Utf8)),
        _ => Ok(None),
    }
}
