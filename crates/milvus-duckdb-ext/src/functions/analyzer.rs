//! SQL-native Milvus 3.0 Analyzer & Custom Analyzer DDL/Query functions for DuckDB 2.0.1:
//!
//! - `CALL milvus_create_analyzer(name, tokenizer := 'jieba', dict := [...], filters := [...], ...)`
//! - `CALL milvus_drop_analyzer(name)`
//! - `CALL milvus_set_default_analyzer(name)`
//! - `SELECT * FROM milvus_analyzers()`
//! - `SELECT * FROM milvus_analyze(text, analyzer := 'cn_domain')`
//! - `SELECT milvus_tokenize(text, 'cn_domain')` -> `VARCHAR[]`

use std::sync::atomic::{AtomicBool, Ordering};

use duckdb_neo::bind_arguments::BindArguments;
use duckdb_neo::connection::Context;
use duckdb_neo::data_chunk::DataChunk;
use duckdb_neo::extension::Extension;
use duckdb_neo::scalar::MicroScalar;
use duckdb_neo::signature::{
    FunctionDocumentationBuilder, FunctionParameter, FunctionParameterKind, SignatureBuilder,
};
use duckdb_neo::table_function::{
    BindFunctionHandle, ExecColumnInfo, InitColumnData, OrderPreservation, TableFunctionBuilder,
    TableFunctionCallbacks,
};
use duckdb_neo::types::List;
use duckdb_neo::vector::Vector;
use duckdb_neo::{DuckDBType, Error, Result};
use milvus_reader_core::{
    AnalyzedToken, AnalyzerInfo, analyze_text, drop_custom_analyzer, get_default_analyzer,
    list_analyzers, register_custom_analyzer, set_default_analyzer,
};

use crate::arrow_bridge::set_column_size;
use crate::functions::manifest_info::{
    optional_bool, optional_i64, optional_string, required_string,
};

fn optional_string_list(
    arguments: &BindArguments<'_>,
    index: usize,
    name: &str,
) -> Result<Option<Vec<String>>> {
    if index >= arguments.len()? {
        return Ok(None);
    }
    let arg = arguments.arg(index)?;
    let Some(val) = arg.value()? else {
        return Ok(None);
    };
    if val.is_null()? {
        return Ok(None);
    }
    let children = val.children()?;
    let mut out = Vec::with_capacity(children.len());
    for child in children {
        if let Some(s) = child.get::<String>()? {
            out.push(s);
        } else {
            return Err(Error::invalid_input(format!(
                "{name} elements must be non-NULL VARCHAR strings"
            )));
        }
    }
    Ok(Some(out))
}

struct SingleEmitState {
    emitted: AtomicBool,
}

// ===========================================================================
// 1. CALL milvus_create_analyzer(name, ...)
// ===========================================================================

struct CreateAnalyzerFunction;

struct CreateAnalyzerBindData {
    name: String,
    status: String,
    config_json: String,
}

impl TableFunctionCallbacks for CreateAnalyzerFunction {
    type BindData = CreateAnalyzerBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let name = required_string(&arguments, 0, "name")?;
        let preset = optional_string(&arguments, 1, "preset")?;
        let tokenizer = optional_string(&arguments, 2, "tokenizer")?;
        let mode = optional_string(&arguments, 3, "mode")?;
        let hmm = optional_bool(&arguments, 4, "hmm", true)?;
        let dict = optional_string_list(&arguments, 5, "dict")?;
        let dict_path = optional_string(&arguments, 6, "dict_path")?;
        let min_gram = optional_i64(&arguments, 7, "min_gram", 2)?;
        let max_gram = optional_i64(&arguments, 8, "max_gram", 3)?;
        let prefix_only = optional_bool(&arguments, 9, "prefix_only", false)?;
        let pattern = optional_string(&arguments, 10, "pattern")?;
        let split_pattern = optional_string(&arguments, 11, "split_pattern")?;
        let tokenize_on_chars = optional_string_list(&arguments, 12, "tokenize_on_chars")?;
        let filters = optional_string_list(&arguments, 13, "filters")?;
        let stop_words = optional_string_list(&arguments, 14, "stop_words")?;
        let stemmer = optional_string(&arguments, 15, "stemmer")?;
        let synonyms = optional_string_list(&arguments, 16, "synonyms")?;
        let regex_pattern = optional_string(&arguments, 17, "regex_pattern")?;
        let regex_replacement = optional_string(&arguments, 18, "regex_replacement")?;
        let min_length = optional_i64(&arguments, 19, "min_length", 0)?;
        let max_length = optional_i64(&arguments, 20, "max_length", 0)?;
        let config_json_arg = optional_string(&arguments, 21, "config_json")?;

        let config_json = if let Some(raw) = config_json_arg {
            raw
        } else if let Some(preset_ty) = preset {
            let mut obj = serde_json::Map::new();
            obj.insert("type".into(), serde_json::Value::String(preset_ty));
            if let Some(stops) = stop_words
                && !stops.is_empty()
            {
                obj.insert(
                    "stop_words".into(),
                    serde_json::Value::Array(
                        stops.into_iter().map(serde_json::Value::String).collect(),
                    ),
                );
            }
            serde_json::Value::Object(obj).to_string()
        } else {
            let tok_type = tokenizer.unwrap_or_else(|| "standard".to_string());
            let tok_json = match tok_type.to_ascii_lowercase().as_str() {
                "jieba" => {
                    let mut m = serde_json::Map::new();
                    m.insert("type".into(), serde_json::Value::String("jieba".into()));
                    if let Some(md) = mode {
                        m.insert("mode".into(), serde_json::Value::String(md));
                    }
                    m.insert("hmm".into(), serde_json::Value::Bool(hmm));
                    if let Some(d) = dict
                        && !d.is_empty()
                    {
                        m.insert(
                            "dict".into(),
                            serde_json::Value::Array(
                                d.into_iter().map(serde_json::Value::String).collect(),
                            ),
                        );
                    }
                    if let Some(dp) = dict_path {
                        m.insert("dict_path".into(), serde_json::Value::String(dp));
                    }
                    serde_json::Value::Object(m)
                }
                "ngram" => serde_json::json!({
                    "type": "ngram",
                    "min_gram": min_gram,
                    "max_gram": max_gram,
                    "prefix_only": prefix_only
                }),
                "regex" => {
                    let mut m = serde_json::Map::new();
                    m.insert("type".into(), serde_json::Value::String("regex".into()));
                    if let Some(p) = pattern {
                        m.insert("pattern".into(), serde_json::Value::String(p));
                    }
                    if let Some(sp) = split_pattern {
                        m.insert("split_pattern".into(), serde_json::Value::String(sp));
                    }
                    serde_json::Value::Object(m)
                }
                "char_group" => {
                    let chars = tokenize_on_chars.unwrap_or_else(|| vec!["whitespace".into()]);
                    serde_json::json!({
                        "type": "char_group",
                        "tokenize_on_chars": chars
                    })
                }
                other => serde_json::Value::String(other.to_string()),
            };

            let mut filter_arr: Vec<serde_json::Value> = filters
                .unwrap_or_default()
                .into_iter()
                .map(serde_json::Value::String)
                .collect();

            if let Some(rp) = regex_pattern {
                filter_arr.push(serde_json::json!({
                    "type": "regex",
                    "pattern": rp,
                    "replacement": regex_replacement.unwrap_or_default()
                }));
            }
            if let Some(syns) = synonyms
                && !syns.is_empty()
            {
                filter_arr.push(serde_json::json!({
                    "type": "synonym",
                    "synonyms": syns
                }));
            }
            if let Some(stops) = stop_words
                && !stops.is_empty()
            {
                filter_arr.push(serde_json::json!({
                    "type": "stop",
                    "stop_words": stops
                }));
            }
            if let Some(lang) = stemmer {
                filter_arr.push(serde_json::json!({
                    "type": "stemmer",
                    "language": lang
                }));
            }
            if min_length > 0 || max_length > 0 {
                let mut m = serde_json::Map::new();
                m.insert("type".into(), serde_json::Value::String("length".into()));
                if min_length > 0 {
                    m.insert("min".into(), serde_json::Value::from(min_length));
                }
                if max_length > 0 {
                    m.insert("max".into(), serde_json::Value::from(max_length));
                }
                filter_arr.push(serde_json::Value::Object(m));
            }

            let mut root = serde_json::Map::new();
            root.insert("tokenizer".into(), tok_json);
            if !filter_arr.is_empty() {
                root.insert("filter".into(), serde_json::Value::Array(filter_arr));
            }
            serde_json::Value::Object(root).to_string()
        };

        register_custom_analyzer(&name, &config_json)
            .map_err(|e| Error::invalid_input(e.to_string()))?;

        bind_handle.set_cardinality(1, true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("status", &String::logical_type(context)?)?;
        bind_handle.add_result_column("config_json", &String::logical_type(context)?)?;

        Ok(CreateAnalyzerBindData {
            name,
            status: "registered".into(),
            config_json,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global = global_state
            .ok_or_else(|| Error::api_error("milvus_create_analyzer global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        for (idx, val) in [
            bind_data.name.as_str(),
            bind_data.status.as_str(),
            bind_data.config_json.as_str(),
        ]
        .into_iter()
        .enumerate()
        {
            let mut v = output.get_vector_at_mut::<String>(idx)?;
            v.set_size(1)?;
            v.writer()?.set(0, val)?;
        }
        Ok(())
    }
}

// ===========================================================================
// 2. CALL milvus_drop_analyzer(name)
// ===========================================================================

struct DropAnalyzerFunction;

struct DropAnalyzerBindData {
    name: String,
    dropped: bool,
}

impl TableFunctionCallbacks for DropAnalyzerFunction {
    type BindData = DropAnalyzerBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let name = required_string(&arguments, 0, "name")?;
        let dropped = drop_custom_analyzer(&name);
        bind_handle.set_cardinality(1, true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("dropped", &bool::logical_type(context)?)?;
        Ok(DropAnalyzerBindData { name, dropped })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global = global_state
            .ok_or_else(|| Error::api_error("milvus_drop_analyzer global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.name.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<bool>(1)?;
            v.set_size(1)?;
            v.writer()?.set(0, &bind_data.dropped)?;
        }
        Ok(())
    }
}

// ===========================================================================
// 3. CALL milvus_set_default_analyzer(name)
// ===========================================================================

struct SetDefaultAnalyzerFunction;

struct SetDefaultBindData {
    default_analyzer: String,
    status: String,
}

impl TableFunctionCallbacks for SetDefaultAnalyzerFunction {
    type BindData = SetDefaultBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let name = optional_string(&arguments, 0, "name")?.unwrap_or_default();
        let active = set_default_analyzer(&name)
            .map_err(|e| Error::invalid_input(e.to_string()))?;
        let (default_analyzer, status) = match active {
            Some(a) => (a, "updated".to_string()),
            None => ("standard".to_string(), "reset".to_string()),
        };
        bind_handle.set_cardinality(1, true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("default_analyzer", &String::logical_type(context)?)?;
        bind_handle.add_result_column("status", &String::logical_type(context)?)?;
        Ok(SetDefaultBindData {
            default_analyzer,
            status,
        })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global = global_state
            .ok_or_else(|| Error::api_error("milvus_set_default_analyzer global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.default_analyzer.as_str())?;
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(1)?;
            v.writer()?.set(0, bind_data.status.as_str())?;
        }
        Ok(())
    }
}

// ===========================================================================
// 4. SELECT * FROM milvus_analyzers()
// ===========================================================================

struct ListAnalyzersFunction;

struct ListAnalyzersBindData {
    rows: Vec<AnalyzerInfo>,
}

impl TableFunctionCallbacks for ListAnalyzersFunction {
    type BindData = ListAnalyzersBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        _arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let rows = list_analyzers();
        bind_handle.set_cardinality(rows.len(), true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("name", &String::logical_type(context)?)?;
        bind_handle.add_result_column("kind", &String::logical_type(context)?)?;
        bind_handle.add_result_column("is_default", &bool::logical_type(context)?)?;
        bind_handle.add_result_column("config_json", &String::logical_type(context)?)?;
        Ok(ListAnalyzersBindData { rows })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global = global_state
            .ok_or_else(|| Error::api_error("milvus_analyzers global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.rows.is_empty() {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        let n = bind_data.rows.len();
        {
            let mut v = output.get_vector_at_mut::<String>(0)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, r.name.as_str())?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, r.kind)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<bool>(2)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, &r.is_default)?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(3)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, r) in bind_data.rows.iter().enumerate() {
                w.set(i, r.config_json.as_str())?;
            }
        }
        Ok(())
    }
}

// ===========================================================================
// 5. SELECT * FROM milvus_analyze(text, analyzer := '')
// ===========================================================================

struct AnalyzeTextFunction;

struct AnalyzeBindData {
    tokens: Vec<AnalyzedToken>,
}

impl TableFunctionCallbacks for AnalyzeTextFunction {
    type BindData = AnalyzeBindData;
    type GlobalState = SingleEmitState;
    type LocalState = ();

    fn bind(
        &self,
        context: &Context,
        arguments: BindArguments<'_>,
        bind_handle: BindFunctionHandle<'_>,
    ) -> Result<Self::BindData> {
        let text = required_string(&arguments, 0, "text")?;
        let analyzer = optional_string(&arguments, 1, "analyzer")?
            .or_else(get_default_analyzer)
            .unwrap_or_else(|| "standard".to_string());
        let tokens = analyze_text(&text, &analyzer)
            .map_err(|e| Error::invalid_input(e.to_string()))?;

        bind_handle.set_cardinality(tokens.len(), true)?;
        bind_handle.set_order(OrderPreservation::Insertion)?;
        bind_handle.add_result_column("position", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("token", &String::logical_type(context)?)?;
        bind_handle.add_result_column("offset_from", &i64::logical_type(context)?)?;
        bind_handle.add_result_column("offset_to", &i64::logical_type(context)?)?;
        Ok(AnalyzeBindData { tokens })
    }

    fn init_global_state(
        &self,
        _context: &Context,
        _bind_data: &Self::BindData,
        _column_data: InitColumnData<'_>,
    ) -> Result<Option<Self::GlobalState>> {
        Ok(Some(SingleEmitState {
            emitted: AtomicBool::new(false),
        }))
    }

    fn exec(
        &self,
        _context: &Context,
        bind_data: &Self::BindData,
        _local_state: Option<&mut Self::LocalState>,
        global_state: Option<&Self::GlobalState>,
        output: &mut DataChunk<'_>,
        column_info: ExecColumnInfo<'_>,
    ) -> Result<()> {
        let global = global_state
            .ok_or_else(|| Error::api_error("milvus_analyze global state missing"))?;
        if global.emitted.swap(true, Ordering::SeqCst) || bind_data.tokens.is_empty() {
            for col in 0..column_info.count()? {
                set_column_size(output, col, 0)?;
            }
            return Ok(());
        }
        let n = bind_data.tokens.len();
        {
            let mut v = output.get_vector_at_mut::<i64>(0)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, t) in bind_data.tokens.iter().enumerate() {
                w.set(i, &(t.position as i64))?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<String>(1)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, t) in bind_data.tokens.iter().enumerate() {
                w.set(i, t.text.as_str())?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(2)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, t) in bind_data.tokens.iter().enumerate() {
                w.set(i, &(t.offset_from as i64))?;
            }
        }
        {
            let mut v = output.get_vector_at_mut::<i64>(3)?;
            v.set_size(n)?;
            let mut w = v.writer()?;
            for (i, t) in bind_data.tokens.iter().enumerate() {
                w.set(i, &(t.offset_to as i64))?;
            }
        }
        Ok(())
    }
}

// ===========================================================================
// 6. Registration (CALL table functions + milvus_tokenize scalar)
// ===========================================================================

pub(crate) fn register(extension: &Extension) -> Result<()> {
    let str_list_ty = List::<String>::logical_type(extension)?;

    TableFunctionBuilder::new(
        "milvus_create_analyzer",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("name"))
            .param(
                FunctionParameter::with_default::<String>("preset", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("tokenizer", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("mode", "exact".to_string())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("hmm", true)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_type("dict", str_list_ty.clone())
                    .default_value(None::<List<String>>)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("dict_path", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("min_gram", 2)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("max_gram", 3)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<bool>("prefix_only", false)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("pattern", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("split_pattern", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_type("tokenize_on_chars", str_list_ty.clone())
                    .default_value(None::<List<String>>)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_type("filters", str_list_ty.clone())
                    .default_value(None::<List<String>>)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_type("stop_words", str_list_ty.clone())
                    .default_value(None::<List<String>>)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("stemmer", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_type("synonyms", str_list_ty.clone())
                    .default_value(None::<List<String>>)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("regex_pattern", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("regex_replacement", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("min_length", 0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<i64>("max_length", 0)
                    .kind(FunctionParameterKind::Named),
            )
            .param(
                FunctionParameter::with_default::<String>("config_json", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Register a named custom Milvus 3.0 analyzer using native SQL parameters \
                         (jieba/ngram/regex/char_group/standard tokenizers, custom dictionaries, \
                         stop words, synonyms, stemmers, and token filters). Invoke with CALL.",
                    )
                    .add_example(
                        "custom Chinese domain analyzer",
                        "CALL milvus_create_analyzer('cn_domain', tokenizer := 'jieba', dict := ['_default_', '向量数据库'], filters := ['cnalphanumonly', 'lowercase'])",
                    ),
            ),
        CreateAnalyzerFunction,
    )
    .register(extension)?;

    TableFunctionBuilder::new(
        "milvus_drop_analyzer",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("name"))
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description("Drop a registered custom analyzer by name. Invoke with CALL.")
                    .add_example("drop custom analyzer", "CALL milvus_drop_analyzer('cn_domain')"),
            ),
        DropAnalyzerFunction,
    )
    .register(extension)?;

    TableFunctionBuilder::new(
        "milvus_set_default_analyzer",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("name"))
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Set the default analyzer for BM25/text queries when no schema \
                         analyzer_params or explicit analyzer parameter is provided. Pass '' to reset.",
                    )
                    .add_example(
                        "set default Chinese analyzer",
                        "CALL milvus_set_default_analyzer('chinese')",
                    ),
            ),
        SetDefaultAnalyzerFunction,
    )
    .register(extension)?;

    TableFunctionBuilder::new(
        "milvus_analyzers",
        SignatureBuilder::new().documentation(
            FunctionDocumentationBuilder::new()
                .add_category("milvus")
                .description("List all built-in and custom registered Milvus analyzers.")
                .add_example("list analyzers", "SELECT * FROM milvus_analyzers()"),
        ),
        ListAnalyzersFunction,
    )
    .register(extension)?;

    TableFunctionBuilder::new(
        "milvus_analyze",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("text"))
            .param(
                FunctionParameter::with_default::<String>("analyzer", String::new())
                    .kind(FunctionParameterKind::Named),
            )
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Tokenize text with a built-in, registered custom, or inline JSON analyzer \
                         and return (position, token, offset_from, offset_to).",
                    )
                    .add_example(
                        "debug Chinese tokenization",
                        "SELECT * FROM milvus_analyze('向量数据库全文检索', analyzer := 'chinese')",
                    ),
            ),
        AnalyzeTextFunction,
    )
    .register(extension)?;

    // Scalar `milvus_tokenize(text, analyzer)` -> VARCHAR[] for native SQL expressions
    MicroScalar::with_signature(
        "milvus_tokenize",
        SignatureBuilder::new()
            .param(FunctionParameter::new::<String>("text"))
            .param(FunctionParameter::new::<String>("analyzer"))
            .return_type(str_list_ty)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .description(
                        "Tokenize a VARCHAR column or literal using a built-in, registered custom, \
                         or Milvus JSON analyzer, returning VARCHAR[].",
                    )
                    .add_example(
                        "tokenize in SQL SELECT/WHERE",
                        "SELECT milvus_tokenize('Milvus支持微秒级检索！', 'chinese')",
                    ),
            ),
        |_ctx, input, mut output: Vector<'_, List<String>>| {
            let text_vec = input.get_vector_at::<String>(0)?;
            let analyzer_vec = input.get_vector_at::<String>(1)?;
            let text_reader = text_vec.row_reader()?;
            let analyzer_reader = analyzer_vec.row_reader()?;
            let n = text_reader.len();

            let mut results: Vec<Option<Vec<String>>> = Vec::with_capacity(n);
            let mut total_tokens = 0usize;
            for row in 0..n {
                let Some(text) = text_reader.get(row)? else {
                    results.push(None);
                    continue;
                };
                let spec = analyzer_reader
                    .get(row)?
                    .map(|s| s.to_string())
                    .filter(|s| !s.trim().is_empty())
                    .or_else(get_default_analyzer)
                    .unwrap_or_else(|| "standard".to_string());
                let tokens = analyze_text(text.as_ref(), &spec)
                    .map_err(|e| Error::invalid_input(e.to_string()))?;
                let terms: Vec<String> = tokens.into_iter().map(|t| t.text).collect();
                total_tokens += terms.len();
                results.push(Some(terms));
            }

            output.set_size(n)?;
            output.set_child_size(total_tokens)?;
            let mut lw = output.list_writer()?;
            for (row, maybe_terms) in results.iter().enumerate() {
                match maybe_terms {
                    Some(terms) => lw.set_elements(row, terms.iter().map(|s| Some(s.as_str())))?,
                    None => lw.set_null(row)?,
                }
            }
            Ok(())
        },
    )
    .register(extension)?;

    Ok(())
}
