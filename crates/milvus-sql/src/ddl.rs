//! Native Milvus SQL DDL & utility statement parser:
//!
//! - `CREATE [OR REPLACE] ANALYZER <name> (TOKENIZER = 'jieba', DICT = [...], FILTERS = [...], ...)`
//! - `DROP ANALYZER [IF EXISTS] <name>`
//! - `SHOW ANALYZERS`
//! - `SET DEFAULT ANALYZER [=] '<name>'`
//! - `ANALYZE TEXT '<text>' [USING <analyzer>]`
//! - `CREATE [OR REPLACE] EXTERNAL TABLE <name> STORED AS MILVUS LOCATION '<uri>' [OPTIONS (...)]`
//! - `DROP TABLE [IF EXISTS] <name>`

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{BooleanArray, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::common::{DataFusionError, Result as DfResult};
use milvus_reader_core::{
    analyze_text, drop_custom_analyzer, get_default_analyzer, list_analyzers,
    register_custom_analyzer, set_default_analyzer,
};

/// Parsed native Milvus SQL DDL / utility command.
#[derive(Debug, Clone)]
pub enum MilvusDdl {
    CreateAnalyzer {
        name: String,
        config_json: String,
    },
    DropAnalyzer {
        name: String,
        if_exists: bool,
    },
    ShowAnalyzers,
    SetDefaultAnalyzer {
        name: String,
    },
    AnalyzeText {
        text: String,
        analyzer: Option<String>,
    },
    CreateMilvusTable {
        name: String,
        replace: bool,
        location: String,
        options: HashMap<String, String>,
    },
    DropTable {
        name: String,
        if_exists: bool,
    },
}

/// Split a multi-statement SQL script on `;`, respecting single/double quotes and `--` comments.
pub fn split_sql_statements(script: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = script.chars().collect();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;

    while i < chars.len() {
        let c = chars[i];
        if !in_single && !in_double && c == '-' && i + 1 < chars.len() && chars[i + 1] == '-' {
            // Skip line comment
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '\'' && !in_double {
            current.push(c);
            if in_single && i + 1 < chars.len() && chars[i + 1] == '\'' {
                current.push(chars[i + 1]);
                i += 2;
                continue;
            }
            in_single = !in_single;
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            current.push(c);
            i += 1;
            continue;
        }
        if c == ';' && !in_single && !in_double {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            current.clear();
            i += 1;
            continue;
        }
        current.push(c);
        i += 1;
    }
    let trimmed = current.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

/// Try to parse a single SQL statement as a native Milvus DDL / utility command.
/// Returns `Ok(None)` if the statement should be handled by DataFusion SQL.
pub fn try_parse_milvus_ddl(sql: &str) -> DfResult<Option<MilvusDdl>> {
    let trimmed = strip_leading_comments(sql).trim().trim_end_matches(';').trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let upper = trimmed.to_ascii_uppercase();

    // 1. SHOW ANALYZERS
    if upper == "SHOW ANALYZERS" {
        return Ok(Some(MilvusDdl::ShowAnalyzers));
    }

    // 2. CREATE [OR REPLACE] ANALYZER <name> (...)
    if upper.starts_with("CREATE ANALYZER ") || upper.starts_with("CREATE OR REPLACE ANALYZER ") {
        let rest = if upper.starts_with("CREATE OR REPLACE ANALYZER ") {
            &trimmed["CREATE OR REPLACE ANALYZER ".len()..]
        } else {
            &trimmed["CREATE ANALYZER ".len()..]
        };
        return Ok(Some(parse_create_analyzer(rest)?));
    }

    // 3. DROP ANALYZER [IF EXISTS] <name>
    if upper.starts_with("DROP ANALYZER ") {
        let rest = trimmed["DROP ANALYZER ".len()..].trim();
        let (if_exists, name_raw) = if rest.to_ascii_uppercase().starts_with("IF EXISTS ") {
            (true, rest["IF EXISTS ".len()..].trim())
        } else {
            (false, rest)
        };
        let name = unquote_ident_or_string(name_raw);
        if name.is_empty() {
            return Err(DataFusionError::Plan("DROP ANALYZER requires an analyzer name".into()));
        }
        return Ok(Some(MilvusDdl::DropAnalyzer { name, if_exists }));
    }

    // 4. SET DEFAULT ANALYZER [=] <name>
    if upper.starts_with("SET DEFAULT ANALYZER") {
        let rest = trimmed["SET DEFAULT ANALYZER".len()..].trim();
        let rest = rest.strip_prefix('=').unwrap_or(rest).trim();
        let name = unquote_ident_or_string(rest);
        return Ok(Some(MilvusDdl::SetDefaultAnalyzer { name }));
    }

    // 5. ANALYZE TEXT '<text>' [USING <analyzer>]
    if upper.starts_with("ANALYZE TEXT ") {
        let rest = trimmed["ANALYZE TEXT ".len()..].trim();
        let (text, after) = parse_leading_string_literal(rest)?;
        let after = after.trim();
        let analyzer = if after.is_empty() {
            None
        } else if after.to_ascii_uppercase().starts_with("USING ") {
            let a = unquote_ident_or_string(after["USING ".len()..].trim());
            if a.is_empty() { None } else { Some(a) }
        } else {
            return Err(DataFusionError::Plan(format!(
                "unexpected clause in ANALYZE TEXT: {after:?} (expected USING <analyzer>)"
            )));
        };
        return Ok(Some(MilvusDdl::AnalyzeText { text, analyzer }));
    }

    // 6. CREATE [OR REPLACE] EXTERNAL TABLE <name> STORED AS MILVUS LOCATION '...' [OPTIONS (...)]
    if (upper.starts_with("CREATE EXTERNAL TABLE ") || upper.starts_with("CREATE OR REPLACE EXTERNAL TABLE "))
        && upper.contains("STORED AS MILVUS")
    {
        return Ok(Some(parse_create_milvus_table(trimmed)?));
    }

    // 7. DROP TABLE [IF EXISTS] <name>
    if upper.starts_with("DROP TABLE ") {
        let rest = trimmed["DROP TABLE ".len()..].trim();
        let (if_exists, name_raw) = if rest.to_ascii_uppercase().starts_with("IF EXISTS ") {
            (true, rest["IF EXISTS ".len()..].trim())
        } else {
            (false, rest)
        };
        let name = unquote_ident_or_string(name_raw);
        return Ok(Some(MilvusDdl::DropTable { name, if_exists }));
    }

    Ok(None)
}

/// Execute an analyzer DDL/utility command and return its structured Arrow result batch.
pub fn execute_analyzer_ddl(ddl: &MilvusDdl) -> DfResult<Option<Vec<RecordBatch>>> {
    match ddl {
        MilvusDdl::CreateAnalyzer { name, config_json } => {
            register_custom_analyzer(name, config_json)
                .map_err(|e| DataFusionError::Plan(e.to_string()))?;
            let schema = Arc::new(Schema::new(vec![
                Field::new("name", DataType::Utf8, false),
                Field::new("status", DataType::Utf8, false),
                Field::new("config_json", DataType::Utf8, false),
            ]));
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from(vec![name.as_str()])),
                    Arc::new(StringArray::from(vec!["registered"])),
                    Arc::new(StringArray::from(vec![config_json.as_str()])),
                ],
            )?;
            Ok(Some(vec![batch]))
        }
        MilvusDdl::DropAnalyzer { name, if_exists } => {
            let dropped = drop_custom_analyzer(name);
            if !dropped && !if_exists {
                return Err(DataFusionError::Plan(format!(
                    "custom analyzer {name:?} does not exist"
                )));
            }
            let schema = Arc::new(Schema::new(vec![
                Field::new("name", DataType::Utf8, false),
                Field::new("dropped", DataType::Boolean, false),
            ]));
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from(vec![name.as_str()])),
                    Arc::new(BooleanArray::from(vec![dropped])),
                ],
            )?;
            Ok(Some(vec![batch]))
        }
        MilvusDdl::ShowAnalyzers => {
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
                schema,
                vec![
                    Arc::new(StringArray::from(names)),
                    Arc::new(StringArray::from(kinds)),
                    Arc::new(BooleanArray::from(defs)),
                    Arc::new(StringArray::from(cfgs)),
                ],
            )?;
            Ok(Some(vec![batch]))
        }
        MilvusDdl::SetDefaultAnalyzer { name } => {
            let active = set_default_analyzer(name)
                .map_err(|e| DataFusionError::Plan(e.to_string()))?;
            let (def, status) = match active {
                Some(a) => (a, "updated"),
                None => ("standard".to_string(), "reset"),
            };
            let schema = Arc::new(Schema::new(vec![
                Field::new("default_analyzer", DataType::Utf8, false),
                Field::new("status", DataType::Utf8, false),
            ]));
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(StringArray::from(vec![def.as_str()])),
                    Arc::new(StringArray::from(vec![status])),
                ],
            )?;
            Ok(Some(vec![batch]))
        }
        MilvusDdl::AnalyzeText { text, analyzer } => {
            let spec = analyzer
                .clone()
                .or_else(get_default_analyzer)
                .unwrap_or_else(|| "standard".to_string());
            let tokens = analyze_text(text, &spec)
                .map_err(|e| DataFusionError::Plan(e.to_string()))?;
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
                schema,
                vec![
                    Arc::new(Int64Array::from(pos)),
                    Arc::new(StringArray::from(txt)),
                    Arc::new(Int64Array::from(from)),
                    Arc::new(Int64Array::from(to)),
                ],
            )?;
            Ok(Some(vec![batch]))
        }
        _ => Ok(None),
    }
}

// ===========================================================================
// Parsing helpers
// ===========================================================================

fn strip_leading_comments(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if s.starts_with("--") {
            match s.find('\n') {
                Some(idx) => s = &s[idx + 1..],
                None => return "",
            }
        } else {
            return s;
        }
    }
}

fn unquote_ident_or_string(s: &str) -> String {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('\'') && s.ends_with('\''))
            || (s.starts_with('"') && s.ends_with('"'))
            || (s.starts_with('`') && s.ends_with('`')))
    {
        let inner = &s[1..s.len() - 1];
        if s.starts_with('\'') {
            return inner.replace("''", "'");
        }
        return inner.to_string();
    }
    s.to_string()
}

fn parse_leading_string_literal(s: &str) -> DfResult<(String, &str)> {
    let s = s.trim_start();
    if !s.starts_with('\'') {
        return Err(DataFusionError::Plan(format!(
            "expected single-quoted string literal near {s:?}"
        )));
    }
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                out.push('\'');
                i += 2;
                continue;
            }
            return Ok((out, &s[i + 1..]));
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(DataFusionError::Plan("unterminated string literal".into()))
}

#[derive(Debug, Clone)]
enum DdlValue {
    Str(String),
    Bool(bool),
    Int(i64),
    List(Vec<String>),
}

impl DdlValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            DdlValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            DdlValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_i64(&self) -> Option<i64> {
        match self {
            DdlValue::Int(i) => Some(*i),
            _ => None,
        }
    }
    fn as_list(&self) -> Option<&[String]> {
        match self {
            DdlValue::List(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

fn parse_create_analyzer(rest: &str) -> DfResult<MilvusDdl> {
    let rest = rest.trim();
    let paren_idx = rest.find('(').ok_or_else(|| {
        DataFusionError::Plan(
            "CREATE ANALYZER syntax: CREATE [OR REPLACE] ANALYZER <name> (TOKENIZER = '...', ...)"
                .into(),
        )
    })?;
    let name = unquote_ident_or_string(rest[..paren_idx].trim());
    if name.is_empty() {
        return Err(DataFusionError::Plan("CREATE ANALYZER requires a name".into()));
    }
    let body_part = rest[paren_idx + 1..].trim();
    let body = body_part.strip_suffix(')').ok_or_else(|| {
        DataFusionError::Plan("CREATE ANALYZER options must end with ')'".into())
    })?;

    let kvs = parse_key_value_pairs(body)?;
    let config_json = build_analyzer_json_from_kv(&kvs)?;
    Ok(MilvusDdl::CreateAnalyzer { name, config_json })
}

fn parse_key_value_pairs(body: &str) -> DfResult<HashMap<String, DdlValue>> {
    let mut map = HashMap::new();
    for entry in split_top_level_commas(body) {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let eq = entry.find('=').ok_or_else(|| {
            DataFusionError::Plan(format!(
                "expected KEY = VALUE in analyzer definition near {entry:?}"
            ))
        })?;
        let key = unquote_ident_or_string(entry[..eq].trim()).to_ascii_lowercase();
        let val_str = entry[eq + 1..].trim();
        let val = parse_ddl_value(val_str)?;
        map.insert(key, val);
    }
    Ok(map)
}

fn parse_ddl_value(s: &str) -> DfResult<DdlValue> {
    let s = s.trim();
    if s.starts_with('[') && s.ends_with(']') {
        let inner = &s[1..s.len() - 1];
        let items = split_top_level_commas(inner)
            .into_iter()
            .filter(|t| !t.trim().is_empty())
            .map(|t| unquote_ident_or_string(t.trim()))
            .collect();
        return Ok(DdlValue::List(items));
    }
    if s.starts_with('\'') && s.ends_with('\'') {
        let (v, rem) = parse_leading_string_literal(s)?;
        if !rem.trim().is_empty() {
            return Err(DataFusionError::Plan(format!(
                "unexpected trailing tokens after string literal: {rem:?}"
            )));
        }
        return Ok(DdlValue::Str(v));
    }
    if s.eq_ignore_ascii_case("true") {
        return Ok(DdlValue::Bool(true));
    }
    if s.eq_ignore_ascii_case("false") {
        return Ok(DdlValue::Bool(false));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(DdlValue::Int(i));
    }
    Ok(DdlValue::Str(unquote_ident_or_string(s)))
}

fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0i32;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' && !in_double {
            cur.push(c);
            if in_single && i + 1 < chars.len() && chars[i + 1] == '\'' {
                cur.push(chars[i + 1]);
                i += 2;
                continue;
            }
            in_single = !in_single;
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            cur.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            match c {
                '[' | '(' | '{' => depth += 1,
                ']' | ')' | '}' => depth -= 1,
                ',' if depth == 0 => {
                    out.push(cur.clone());
                    cur.clear();
                    i += 1;
                    continue;
                }
                _ => {}
            }
        }
        cur.push(c);
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn build_analyzer_json_from_kv(kvs: &HashMap<String, DdlValue>) -> DfResult<String> {
    if let Some(raw) = kvs
        .get("config")
        .or_else(|| kvs.get("config_json"))
        .and_then(|v| v.as_str())
    {
        return Ok(raw.to_string());
    }

    if let Some(preset) = kvs.get("preset").or_else(|| kvs.get("type")).and_then(|v| v.as_str()) {
        let mut obj = serde_json::Map::new();
        obj.insert("type".into(), serde_json::Value::String(preset.to_string()));
        if let Some(stops) = kvs.get("stop_words").and_then(|v| v.as_list()) {
            obj.insert(
                "stop_words".into(),
                serde_json::Value::Array(
                    stops.iter().cloned().map(serde_json::Value::String).collect(),
                ),
            );
        }
        return Ok(serde_json::Value::Object(obj).to_string());
    }

    let tok = kvs
        .get("tokenizer")
        .and_then(|v| v.as_str())
        .unwrap_or("standard");
    let tok_json = match tok.to_ascii_lowercase().as_str() {
        "jieba" => {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), serde_json::Value::String("jieba".into()));
            if let Some(mode) = kvs.get("mode").and_then(|v| v.as_str()) {
                m.insert("mode".into(), serde_json::Value::String(mode.to_string()));
            }
            if let Some(hmm) = kvs.get("hmm").and_then(|v| v.as_bool()) {
                m.insert("hmm".into(), serde_json::Value::Bool(hmm));
            }
            if let Some(dict) = kvs.get("dict").and_then(|v| v.as_list()) {
                m.insert(
                    "dict".into(),
                    serde_json::Value::Array(
                        dict.iter().cloned().map(serde_json::Value::String).collect(),
                    ),
                );
            }
            if let Some(dp) = kvs.get("dict_path").and_then(|v| v.as_str()) {
                m.insert("dict_path".into(), serde_json::Value::String(dp.to_string()));
            }
            serde_json::Value::Object(m)
        }
        "ngram" => serde_json::json!({
            "type": "ngram",
            "min_gram": kvs.get("min_gram").and_then(|v| v.as_i64()).unwrap_or(2),
            "max_gram": kvs.get("max_gram").and_then(|v| v.as_i64()).unwrap_or(3),
            "prefix_only": kvs.get("prefix_only").and_then(|v| v.as_bool()).unwrap_or(false),
        }),
        "regex" => {
            let mut m = serde_json::Map::new();
            m.insert("type".into(), serde_json::Value::String("regex".into()));
            if let Some(p) = kvs.get("pattern").and_then(|v| v.as_str()) {
                m.insert("pattern".into(), serde_json::Value::String(p.to_string()));
            }
            if let Some(sp) = kvs.get("split_pattern").and_then(|v| v.as_str()) {
                m.insert("split_pattern".into(), serde_json::Value::String(sp.to_string()));
            }
            serde_json::Value::Object(m)
        }
        "char_group" => {
            let chars = kvs
                .get("tokenize_on_chars")
                .and_then(|v| v.as_list())
                .map(|s| s.to_vec())
                .unwrap_or_else(|| vec!["whitespace".into()]);
            serde_json::json!({
                "type": "char_group",
                "tokenize_on_chars": chars
            })
        }
        other => serde_json::Value::String(other.to_string()),
    };

    let mut filter_arr: Vec<serde_json::Value> = kvs
        .get("filters")
        .or_else(|| kvs.get("filter"))
        .and_then(|v| v.as_list())
        .map(|s| s.iter().cloned().map(serde_json::Value::String).collect())
        .unwrap_or_default();

    if let Some(rp) = kvs.get("regex_pattern").and_then(|v| v.as_str()) {
        filter_arr.push(serde_json::json!({
            "type": "regex",
            "pattern": rp,
            "replacement": kvs.get("regex_replacement").and_then(|v| v.as_str()).unwrap_or("")
        }));
    }
    if let Some(syns) = kvs.get("synonyms").and_then(|v| v.as_list())
        && !syns.is_empty()
    {
        filter_arr.push(serde_json::json!({
            "type": "synonym",
            "synonyms": syns
        }));
    }
    if let Some(stops) = kvs.get("stop_words").and_then(|v| v.as_list())
        && !stops.is_empty()
    {
        filter_arr.push(serde_json::json!({
            "type": "stop",
            "stop_words": stops
        }));
    }
    if let Some(lang) = kvs.get("stemmer").and_then(|v| v.as_str()) {
        filter_arr.push(serde_json::json!({
            "type": "stemmer",
            "language": lang
        }));
    }
    let min_len = kvs.get("min_length").and_then(|v| v.as_i64()).unwrap_or(0);
    let max_len = kvs.get("max_length").and_then(|v| v.as_i64()).unwrap_or(0);
    if min_len > 0 || max_len > 0 {
        let mut m = serde_json::Map::new();
        m.insert("type".into(), serde_json::Value::String("length".into()));
        if min_len > 0 {
            m.insert("min".into(), serde_json::Value::from(min_len));
        }
        if max_len > 0 {
            m.insert("max".into(), serde_json::Value::from(max_len));
        }
        filter_arr.push(serde_json::Value::Object(m));
    }

    let mut root = serde_json::Map::new();
    root.insert("tokenizer".into(), tok_json);
    if !filter_arr.is_empty() {
        root.insert("filter".into(), serde_json::Value::Array(filter_arr));
    }
    Ok(serde_json::Value::Object(root).to_string())
}

fn parse_create_milvus_table(sql: &str) -> DfResult<MilvusDdl> {
    let upper = sql.to_ascii_uppercase();
    let (replace, after_prefix) = if upper.starts_with("CREATE OR REPLACE EXTERNAL TABLE ") {
        (true, &sql["CREATE OR REPLACE EXTERNAL TABLE ".len()..])
    } else {
        (false, &sql["CREATE EXTERNAL TABLE ".len()..])
    };
    let after_prefix = after_prefix.trim();
    let after_if_not = if after_prefix.to_ascii_uppercase().starts_with("IF NOT EXISTS ") {
        after_prefix["IF NOT EXISTS ".len()..].trim()
    } else {
        after_prefix
    };

    let upper_rest = after_if_not.to_ascii_uppercase();
    let stored_idx = upper_rest.find("STORED AS MILVUS").ok_or_else(|| {
        DataFusionError::Plan("expected STORED AS MILVUS in CREATE EXTERNAL TABLE".into())
    })?;
    let name = unquote_ident_or_string(after_if_not[..stored_idx].trim());
    if name.is_empty() {
        return Err(DataFusionError::Plan("CREATE EXTERNAL TABLE requires a table name".into()));
    }

    let after_stored = after_if_not[stored_idx + "STORED AS MILVUS".len()..].trim();
    let upper_after_stored = after_stored.to_ascii_uppercase();
    if !upper_after_stored.starts_with("LOCATION ") {
        return Err(DataFusionError::Plan(
            "CREATE EXTERNAL TABLE ... STORED AS MILVUS requires LOCATION '<uri>'".into(),
        ));
    }
    let after_loc_kw = after_stored["LOCATION ".len()..].trim();
    let (location, tail) = parse_leading_string_literal(after_loc_kw)?;
    let tail = tail.trim();

    let mut options = HashMap::new();
    if !tail.is_empty() {
        let upper_tail = tail.to_ascii_uppercase();
        if !upper_tail.starts_with("OPTIONS") {
            return Err(DataFusionError::Plan(format!(
                "unexpected clause after LOCATION: {tail:?} (expected OPTIONS (...))"
            )));
        }
        let after_opts = tail["OPTIONS".len()..].trim();
        let inner = after_opts
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .ok_or_else(|| DataFusionError::Plan("OPTIONS must be enclosed in (...)".into()))?;

        for pair in split_top_level_commas(inner) {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }
            if let Some(eq) = pair.find('=') {
                let k = unquote_ident_or_string(pair[..eq].trim()).to_ascii_lowercase();
                let v = unquote_ident_or_string(pair[eq + 1..].trim());
                options.insert(k, v);
            } else {
                // DataFusion standard syntax: OPTIONS ('key' 'value', ...)
                let (k, rest_pair) = parse_leading_string_literal(pair)?;
                let (v, _) = parse_leading_string_literal(rest_pair.trim())?;
                options.insert(k.to_ascii_lowercase(), v);
            }
        }
    }

    Ok(MilvusDdl::CreateMilvusTable {
        name,
        replace,
        location,
        options,
    })
}
