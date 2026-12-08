//! Lightweight, engine-neutral filter expression IR (`FilterExpr`).
//!
//! Translates downwards to:
//! - Vortex [`vortex::expr::Expression`] (enabling `milvus.v2_zoned_row_group`
//!   ZoneMap pruning + compressed pushdown).
//! - Arrow 58 vectorized evaluation on [`RecordBatch`] during Phase 1 narrow-column
//!   filtering.

use std::collections::BTreeSet;

use arrow::compute::kernels::cmp;
use arrow::compute::{and_kleene, or_kleene};
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    RecordBatch, Scalar, StringArray, StringViewArray,
};
use arrow_schema::DataType;
use vortex::dtype::FieldName;
use vortex::expr::{Expression, and, eq, get_item, gt, gt_eq, lit, lt, lt_eq, not_eq, or, root};

use crate::error::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum LiteralValue {
    Bool(bool),
    Int64(i64),
    Float64(f64),
    Utf8(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Lte,
    Gt,
    Gte,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FilterExpr {
    Cmp {
        column: String,
        op: CmpOp,
        value: LiteralValue,
    },
    IsNull(String),
    IsNotNull(String),
    And(Box<FilterExpr>, Box<FilterExpr>),
    Or(Box<FilterExpr>, Box<FilterExpr>),
}

impl FilterExpr {
    pub fn cmp(column: impl Into<String>, op: CmpOp, value: LiteralValue) -> Self {
        Self::Cmp {
            column: column.into(),
            op,
            value,
        }
    }

    pub fn and(lhs: FilterExpr, rhs: FilterExpr) -> Self {
        Self::And(Box::new(lhs), Box::new(rhs))
    }

    pub fn or(lhs: FilterExpr, rhs: FilterExpr) -> Self {
        Self::Or(Box::new(lhs), Box::new(rhs))
    }

    /// Collect all column names referenced by this filter expression.
    pub fn referenced_columns(&self) -> BTreeSet<String> {
        let mut cols = BTreeSet::new();
        self.collect_columns(&mut cols);
        cols
    }

    /// Return a copy of this expression with every column name mapped through `f`
    /// (used to rewrite logical Milvus field names to physical StorageV3 `field_id` names).
    pub fn map_columns(&self, f: &impl Fn(&str) -> String) -> Self {
        match self {
            Self::Cmp { column, op, value } => Self::Cmp {
                column: f(column),
                op: *op,
                value: value.clone(),
            },
            Self::IsNull(c) => Self::IsNull(f(c)),
            Self::IsNotNull(c) => Self::IsNotNull(f(c)),
            Self::And(a, b) => Self::and(a.map_columns(f), b.map_columns(f)),
            Self::Or(a, b) => Self::or(a.map_columns(f), b.map_columns(f)),
        }
    }

    fn collect_columns(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Cmp { column, .. } | Self::IsNull(column) | Self::IsNotNull(column) => {
                out.insert(column.clone());
            }
            Self::And(a, b) | Self::Or(a, b) => {
                a.collect_columns(out);
                b.collect_columns(out);
            }
        }
    }

    /// Translate into a Vortex [`Expression`] when all referenced columns are
    /// present in `available_columns`. Returns `None` if this expression cannot
    /// be pushed down cleanly to the target column group.
    pub fn to_vortex_expr(&self, available_columns: &[String]) -> Option<Expression> {
        let refs = self.referenced_columns();
        if !refs
            .iter()
            .all(|col| available_columns.iter().any(|avail| avail == col))
        {
            return None;
        }
        self.to_vortex_expr_unchecked()
    }

    fn to_vortex_expr_unchecked(&self) -> Option<Expression> {
        match self {
            Self::Cmp { column, op, value } => {
                let col_expr = get_item(FieldName::from(column.as_str()), root());
                let lit_expr = match value {
                    LiteralValue::Bool(v) => lit(*v),
                    LiteralValue::Int64(v) => lit(*v),
                    LiteralValue::Float64(v) => lit(*v),
                    LiteralValue::Utf8(v) => lit(v.as_str()),
                };
                Some(match op {
                    CmpOp::Eq => eq(col_expr, lit_expr),
                    CmpOp::Ne => not_eq(col_expr, lit_expr),
                    CmpOp::Lt => lt(col_expr, lit_expr),
                    CmpOp::Lte => lt_eq(col_expr, lit_expr),
                    CmpOp::Gt => gt(col_expr, lit_expr),
                    CmpOp::Gte => gt_eq(col_expr, lit_expr),
                })
            }
            Self::IsNull(_) | Self::IsNotNull(_) => None,
            Self::And(a, b) => Some(and(
                a.to_vortex_expr_unchecked()?,
                b.to_vortex_expr_unchecked()?,
            )),
            Self::Or(a, b) => Some(or(
                a.to_vortex_expr_unchecked()?,
                b.to_vortex_expr_unchecked()?,
            )),
        }
    }

    /// Evaluate this filter against an Arrow 58 [`RecordBatch`], returning a
    /// boolean mask (SQL three-valued NULL evaluates to `false` at top level).
    pub fn eval_batch(&self, batch: &RecordBatch) -> Result<BooleanArray> {
        match self {
            Self::IsNull(col) => {
                let arr = batch
                    .column_by_name(col)
                    .ok_or_else(|| Error::InvalidArgument(format!("filter column {col:?} missing")))?;
                Ok(BooleanArray::from_iter((0..arr.len()).map(|i| Some(arr.is_null(i)))))
            }
            Self::IsNotNull(col) => {
                let arr = batch
                    .column_by_name(col)
                    .ok_or_else(|| Error::InvalidArgument(format!("filter column {col:?} missing")))?;
                Ok(BooleanArray::from_iter((0..arr.len()).map(|i| Some(!arr.is_null(i)))))
            }
            Self::And(a, b) => Ok(and_kleene(&a.eval_batch(batch)?, &b.eval_batch(batch)?)?),
            Self::Or(a, b) => Ok(or_kleene(&a.eval_batch(batch)?, &b.eval_batch(batch)?)?),
            Self::Cmp { column, op, value } => {
                let arr = batch
                    .column_by_name(column)
                    .ok_or_else(|| {
                        Error::InvalidArgument(format!("filter column {column:?} missing"))
                    })?;
                eval_cmp(arr.as_ref(), *op, value)
            }
        }
    }
}

fn eval_cmp(col: &dyn Array, op: CmpOp, value: &LiteralValue) -> Result<BooleanArray> {
    macro_rules! run_cmp {
        ($rhs:expr) => {{
            let rhs = $rhs;
            let res = match op {
                CmpOp::Eq => cmp::eq(&col, &rhs)?,
                CmpOp::Ne => cmp::neq(&col, &rhs)?,
                CmpOp::Lt => cmp::lt(&col, &rhs)?,
                CmpOp::Lte => cmp::lt_eq(&col, &rhs)?,
                CmpOp::Gt => cmp::gt(&col, &rhs)?,
                CmpOp::Gte => cmp::gt_eq(&col, &rhs)?,
            };
            Ok(res)
        }};
    }

    match (col.data_type(), value) {
        (DataType::Boolean, LiteralValue::Bool(v)) => run_cmp!(BooleanArray::new_scalar(*v)),
        (DataType::Int8, LiteralValue::Int64(v)) => {
            let v = i8::try_from(*v).map_err(|_| Error::InvalidArgument("int8 literal overflow".into()))?;
            run_cmp!(Int8Array::new_scalar(v))
        }
        (DataType::Int16, LiteralValue::Int64(v)) => {
            let v = i16::try_from(*v).map_err(|_| Error::InvalidArgument("int16 literal overflow".into()))?;
            run_cmp!(Int16Array::new_scalar(v))
        }
        (DataType::Int32, LiteralValue::Int64(v)) => {
            let v = i32::try_from(*v).map_err(|_| Error::InvalidArgument("int32 literal overflow".into()))?;
            run_cmp!(Int32Array::new_scalar(v))
        }
        (DataType::Int64, LiteralValue::Int64(v)) => run_cmp!(Int64Array::new_scalar(*v)),
        (DataType::Float32, LiteralValue::Float64(v)) => run_cmp!(Float32Array::new_scalar(*v as f32)),
        (DataType::Float32, LiteralValue::Int64(v)) => run_cmp!(Float32Array::new_scalar(*v as f32)),
        (DataType::Float64, LiteralValue::Float64(v)) => run_cmp!(Float64Array::new_scalar(*v)),
        (DataType::Float64, LiteralValue::Int64(v)) => run_cmp!(Float64Array::new_scalar(*v as f64)),
        (DataType::Utf8, LiteralValue::Utf8(v)) => run_cmp!(StringArray::new_scalar(v.as_str())),
        (DataType::Utf8View, LiteralValue::Utf8(v)) => {
            run_cmp!(Scalar::new(StringViewArray::from(vec![v.as_str()])))
        }
        (dt, val) => Err(Error::InvalidArgument(format!(
            "incompatible filter comparison between column type {dt:?} and literal {val:?}"
        ))),
    }
}

impl FilterExpr {
    /// Parse a Milvus / SQL boolean scalar pre-filter expression such as:
    /// `"category == 'even' AND id >= 10"`, `"(a = 1 OR b != 2) AND c IS NOT NULL"`.
    pub fn parse_simple(input: &str) -> Result<Self> {
        let tokens = tokenize_filter(input)?;
        if tokens.is_empty() {
            return Err(Error::InvalidArgument("empty filter expression".into()));
        }
        let mut pos = 0;
        let expr = parse_or(&tokens, &mut pos)?;
        if pos != tokens.len() {
            return Err(Error::InvalidArgument(format!(
                "unexpected trailing token {:?} in filter expression",
                tokens[pos]
            )));
        }
        Ok(expr)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum FilterTok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Eq,
    Ne,
    Lt,
    Lte,
    Gt,
    Gte,
    And,
    Or,
    Is,
    Not,
    Null,
    LParen,
    RParen,
}

fn tokenize_filter(input: &str) -> Result<Vec<FilterTok>> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'(' => {
                out.push(FilterTok::LParen);
                i += 1;
            }
            b')' => {
                out.push(FilterTok::RParen);
                i += 1;
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    i += 2;
                } else {
                    i += 1;
                }
                out.push(FilterTok::Eq);
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(FilterTok::Ne);
                i += 2;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(FilterTok::Lte);
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    out.push(FilterTok::Ne);
                    i += 2;
                } else {
                    out.push(FilterTok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(FilterTok::Gte);
                    i += 2;
                } else {
                    out.push(FilterTok::Gt);
                    i += 1;
                }
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                out.push(FilterTok::And);
                i += 2;
            }
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'|' => {
                out.push(FilterTok::Or);
                i += 2;
            }
            b'\'' | b'"' => {
                let quote = b;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        s.push(bytes[i + 1] as char);
                        i += 2;
                    } else if bytes[i] == quote {
                        i += 1;
                        closed = true;
                        break;
                    } else {
                        let ch = input[i..].chars().next().unwrap();
                        s.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err(Error::InvalidArgument("unterminated string literal in filter".into()));
                }
                out.push(FilterTok::Str(s));
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                if bytes[i] == b'-' {
                    i += 1;
                }
                let mut is_float = false;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    if bytes[i] == b'.' {
                        is_float = true;
                    }
                    i += 1;
                }
                let raw = &input[start..i];
                if is_float {
                    let v: f64 = raw.parse().map_err(|_| {
                        Error::InvalidArgument(format!("invalid float literal {raw:?} in filter"))
                    })?;
                    out.push(FilterTok::Float(v));
                } else {
                    let v: i64 = raw.parse().map_err(|_| {
                        Error::InvalidArgument(format!("invalid int literal {raw:?} in filter"))
                    })?;
                    out.push(FilterTok::Int(v));
                }
            }
            _ if b.is_ascii_alphabetic() || b == b'_' || b == b'$' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
                {
                    i += 1;
                }
                let word = &input[start..i];
                match word.to_ascii_uppercase().as_str() {
                    "AND" => out.push(FilterTok::And),
                    "OR" => out.push(FilterTok::Or),
                    "IS" => out.push(FilterTok::Is),
                    "NOT" => out.push(FilterTok::Not),
                    "NULL" => out.push(FilterTok::Null),
                    "TRUE" => out.push(FilterTok::Bool(true)),
                    "FALSE" => out.push(FilterTok::Bool(false)),
                    _ => out.push(FilterTok::Ident(word.to_string())),
                }
            }
            other => {
                return Err(Error::InvalidArgument(format!(
                    "unexpected character {:?} in filter expression",
                    other as char
                )));
            }
        }
    }
    Ok(out)
}

fn parse_or(tokens: &[FilterTok], pos: &mut usize) -> Result<FilterExpr> {
    let mut left = parse_and(tokens, pos)?;
    while matches!(tokens.get(*pos), Some(FilterTok::Or)) {
        *pos += 1;
        let right = parse_and(tokens, pos)?;
        left = FilterExpr::Or(Box::new(left), Box::new(right));
    }
    Ok(left)
}

fn parse_and(tokens: &[FilterTok], pos: &mut usize) -> Result<FilterExpr> {
    let mut left = parse_atom(tokens, pos)?;
    while matches!(tokens.get(*pos), Some(FilterTok::And)) {
        *pos += 1;
        let right = parse_atom(tokens, pos)?;
        left = FilterExpr::And(Box::new(left), Box::new(right));
    }
    Ok(left)
}

fn parse_atom(tokens: &[FilterTok], pos: &mut usize) -> Result<FilterExpr> {
    match tokens.get(*pos) {
        Some(FilterTok::LParen) => {
            *pos += 1;
            let inner = parse_or(tokens, pos)?;
            if !matches!(tokens.get(*pos), Some(FilterTok::RParen)) {
                return Err(Error::InvalidArgument("missing closing ')' in filter".into()));
            }
            *pos += 1;
            Ok(inner)
        }
        Some(FilterTok::Ident(col)) => {
            let column = col.clone();
            *pos += 1;
            if matches!(tokens.get(*pos), Some(FilterTok::Is)) {
                *pos += 1;
                let negated = if matches!(tokens.get(*pos), Some(FilterTok::Not)) {
                    *pos += 1;
                    true
                } else {
                    false
                };
                if !matches!(tokens.get(*pos), Some(FilterTok::Null)) {
                    return Err(Error::InvalidArgument("expected NULL after IS".into()));
                }
                *pos += 1;
                return Ok(if negated {
                    FilterExpr::IsNotNull(column)
                } else {
                    FilterExpr::IsNull(column)
                });
            }
            let op = match tokens.get(*pos) {
                Some(FilterTok::Eq) => CmpOp::Eq,
                Some(FilterTok::Ne) => CmpOp::Ne,
                Some(FilterTok::Lt) => CmpOp::Lt,
                Some(FilterTok::Lte) => CmpOp::Lte,
                Some(FilterTok::Gt) => CmpOp::Gt,
                Some(FilterTok::Gte) => CmpOp::Gte,
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "expected comparison operator after {column:?}, found {other:?}"
                    )));
                }
            };
            *pos += 1;
            let value = match tokens.get(*pos) {
                Some(FilterTok::Str(s)) => LiteralValue::Utf8(s.clone()),
                Some(FilterTok::Int(n)) => LiteralValue::Int64(*n),
                Some(FilterTok::Float(f)) => LiteralValue::Float64(*f),
                Some(FilterTok::Bool(b)) => LiteralValue::Bool(*b),
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "expected literal value after operator, found {other:?}"
                    )));
                }
            };
            *pos += 1;
            Ok(FilterExpr::Cmp { column, op, value })
        }
        other => Err(Error::InvalidArgument(format!(
            "unexpected token {other:?} in filter expression"
        ))),
    }
}
