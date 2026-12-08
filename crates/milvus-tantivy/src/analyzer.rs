//! Milvus 3.0-compatible Text Analyzer engine and custom analyzer registry.
//!
//! Aligns with Milvus `tantivy-binding` (`analyzer.rs` / `build_in_analyzer.rs`):
//! - **Built-in templates**: `standard`, `chinese` (Jieba + `CnAlphaNumOnlyFilter`),
//!   `english` (`LowerCaser` + `Stemmer(English)` + `StopWordFilter(English)`),
//!   `whitespace`, `raw`
//! - **Custom tokenizers**: `standard`, `whitespace`, `raw`, `jieba` (custom inline `dict`
//!   + local `dict_path` + `mode: "exact"|"search"` + `hmm`), `ngram` (`min_gram`, `max_gram`,
//!   `prefix_only`), `regex` (`pattern` match or `split_pattern`), `char_group`
//!   (`tokenize_on_chars`)
//! - **Custom filters**: `lowercase`, `asciifolding`, `alphanumonly`, `cnalphanumonly`,
//!   `cncharonly`, `removepunct`, `length` (`min`/`max`), `stop` (`stop_words` + `"_english_"`),
//!   `stemmer` (all 17 Tantivy languages), `synonym` (`"a => b"` or `"a,b,c"`),
//!   `regex` (`pattern` + `replacement`)
//! - **Named custom analyzer registry**: register reusable analyzers by name in DuckDB SQL
//!   (`milvus_register_analyzer`) and reference them in `milvus_text_search`,
//!   `milvus_hybrid_search`, and `milvus_analyze`.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::BufReader;
use std::sync::{Arc, OnceLock, RwLock};

use jieba_rs::{Jieba, TokenizeMode};
use regex::Regex;
use tantivy::tokenizer::{
    AlphaNumOnlyFilter, AsciiFoldingFilter, Language, LowerCaser, NgramTokenizer, RawTokenizer,
    RemoveLongFilter, SimpleTokenizer, Stemmer, StopWordFilter, TextAnalyzer, TextAnalyzerBuilder,
    Token, TokenFilter, TokenStream, Tokenizer, WhitespaceTokenizer,
};

use crate::{Result, TantivyIndexError};

/// Single token produced by [`analyze_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedToken {
    pub position: usize,
    pub text: String,
    pub offset_from: usize,
    pub offset_to: usize,
}

/// Summary row for [`list_analyzers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzerInfo {
    pub name: String,
    pub kind: &'static str,
    pub is_default: bool,
    pub config_json: String,
}

/// Process-wide named custom analyzer registry (`name -> Milvus analyzer_params JSON`).
fn custom_analyzer_registry() -> &'static RwLock<BTreeMap<String, String>> {
    static REGISTRY: OnceLock<RwLock<BTreeMap<String, String>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Process-wide optional default analyzer name/spec set via `CALL milvus_set_default_analyzer(...)`.
fn default_analyzer_slot() -> &'static RwLock<Option<String>> {
    static DEFAULT: OnceLock<RwLock<Option<String>>> = OnceLock::new();
    DEFAULT.get_or_init(|| RwLock::new(None))
}

/// Set (or clear when empty) the session/process default analyzer for BM25/text queries.
pub fn set_default_analyzer(spec_or_name: &str) -> Result<Option<String>> {
    let trimmed = spec_or_name.trim();
    if trimmed.is_empty() {
        if let Ok(mut g) = default_analyzer_slot().write() {
            *g = None;
        }
        return Ok(None);
    }
    // Validate that the analyzer resolves cleanly before activating it.
    let _ = build_analyzer_from_spec(trimmed)?;
    if let Ok(mut g) = default_analyzer_slot().write() {
        *g = Some(trimmed.to_string());
    }
    Ok(Some(trimmed.to_string()))
}

/// Return the currently configured default analyzer name/spec, if any.
pub fn get_default_analyzer() -> Option<String> {
    default_analyzer_slot()
        .read()
        .ok()
        .and_then(|g| g.clone())
}

/// Shared default Jieba dictionary instance (avoids re-parsing the built-in dict per query).
fn default_jieba() -> &'static Arc<Jieba> {
    static JIEBA: OnceLock<Arc<Jieba>> = OnceLock::new();
    JIEBA.get_or_init(|| Arc::new(Jieba::new()))
}

const BUILTIN_ANALYZERS: &[(&str, &str)] = &[
    ("standard", r#"{"type":"standard"}"#),
    ("chinese", r#"{"type":"chinese"}"#),
    ("english", r#"{"type":"english"}"#),
    ("whitespace", r#"{"type":"whitespace"}"#),
    ("raw", r#"{"type":"raw"}"#),
];

/// Validate and register a named custom analyzer in the process-wide registry.
pub fn register_custom_analyzer(name: &str, config_json: &str) -> Result<()> {
    let trimmed_name = name.trim();
    if trimmed_name.is_empty() {
        return Err(TantivyIndexError::InvalidArgument(
            "analyzer name cannot be empty".into(),
        ));
    }
    if BUILTIN_ANALYZERS
        .iter()
        .any(|(builtin, _)| builtin.eq_ignore_ascii_case(trimmed_name))
    {
        return Err(TantivyIndexError::InvalidArgument(format!(
            "cannot override built-in analyzer {trimmed_name:?}; choose a custom name"
        )));
    }
    // Validate JSON syntax and constructability before registering.
    let _ = build_analyzer_from_spec(config_json)?;
    if let Ok(mut guard) = custom_analyzer_registry().write() {
        guard.insert(trimmed_name.to_string(), config_json.trim().to_string());
    }
    Ok(())
}

/// Remove a previously registered custom analyzer. Returns `true` if it existed.
pub fn drop_custom_analyzer(name: &str) -> bool {
    let trimmed = name.trim();
    if let Ok(mut def) = default_analyzer_slot().write()
        && def.as_deref() == Some(trimmed)
    {
        *def = None;
    }
    custom_analyzer_registry()
        .write()
        .map(|mut g| g.remove(trimmed).is_some())
        .unwrap_or(false)
}

/// List all built-in and user-registered custom analyzers.
pub fn list_analyzers() -> Vec<AnalyzerInfo> {
    let current_default = get_default_analyzer().unwrap_or_else(|| "standard".to_string());
    let mut out: Vec<AnalyzerInfo> = BUILTIN_ANALYZERS
        .iter()
        .map(|(name, cfg)| AnalyzerInfo {
            name: (*name).to_string(),
            kind: "builtin",
            is_default: current_default.eq_ignore_ascii_case(name),
            config_json: (*cfg).to_string(),
        })
        .collect();
    if let Ok(guard) = custom_analyzer_registry().read() {
        for (name, cfg) in guard.iter() {
            out.push(AnalyzerInfo {
                name: name.clone(),
                kind: "custom",
                is_default: current_default == *name,
                config_json: cfg.clone(),
            });
        }
    }
    out
}

/// Resolve an analyzer spec string — either inline Milvus `analyzer_params` JSON
/// (`{...}`), a registered custom analyzer name, or a built-in shorthand name
/// (`standard`, `chinese`, `english`, `whitespace`, `raw`, `jieba`) — into a ready
/// Tantivy [`TextAnalyzer`].
pub fn build_analyzer_from_spec(spec: &str) -> Result<TextAnalyzer> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(build_standard_analyzer(&[]));
    }

    // 1. Registered custom analyzer name?
    if !trimmed.starts_with('{')
        && let Ok(guard) = custom_analyzer_registry().read()
        && let Some(registered_json) = guard.get(trimmed).cloned()
    {
        drop(guard);
        return build_analyzer_from_json(&registered_json);
    }

    // 2. Inline JSON object?
    if trimmed.starts_with('{') {
        return build_analyzer_from_json(trimmed);
    }

    // 3. Built-in shorthand name (`chinese`, `english`, `standard`, `whitespace`, `raw`, `jieba`).
    match trimmed.to_ascii_lowercase().as_str() {
        "standard" | "default" => Ok(build_standard_analyzer(&[])),
        "chinese" => Ok(build_chinese_analyzer(&[])),
        "english" => Ok(build_english_analyzer(&[])),
        "whitespace" => Ok(TextAnalyzer::builder(WhitespaceTokenizer::default()).build()),
        "raw" | "keyword" => Ok(TextAnalyzer::builder(RawTokenizer::default()).build()),
        "jieba" => Ok(TextAnalyzer::builder(JiebaTokenizer::default()).build()),
        other => Err(TantivyIndexError::InvalidArgument(format!(
            "unknown analyzer {other:?} (pass built-in name, registered custom analyzer name, or Milvus analyzer_params JSON)"
        ))),
    }
}

/// Run an analyzer spec on `text` and return every emitted token with positions & byte offsets.
pub fn analyze_text(text: &str, analyzer_spec: &str) -> Result<Vec<AnalyzedToken>> {
    let mut analyzer = build_analyzer_from_spec(analyzer_spec)?;
    let mut stream = analyzer.token_stream(text);
    let mut out = Vec::new();
    while stream.advance() {
        let tok = stream.token();
        out.push(AnalyzedToken {
            position: tok.position,
            text: tok.text.clone(),
            offset_from: tok.offset_from,
            offset_to: tok.offset_to,
        });
    }
    Ok(out)
}

// ===========================================================================
// Milvus `analyzer_params` JSON parser & pipeline builder
// ===========================================================================

fn build_analyzer_from_json(raw_json: &str) -> Result<TextAnalyzer> {
    let root: serde_json::Value = serde_json::from_str(raw_json).map_err(|e| {
        TantivyIndexError::InvalidArgument(format!("invalid analyzer_params JSON: {e}"))
    })?;
    let map = root.as_object().ok_or_else(|| {
        TantivyIndexError::InvalidArgument("analyzer_params must be a JSON object".into())
    })?;

    // Milvus built-in template syntax: `{"type": "chinese", "stop_words": [...]}`
    if let Some(ty_val) = map.get("type") {
        let ty = ty_val.as_str().ok_or_else(|| {
            TantivyIndexError::InvalidArgument("analyzer `type` must be a string".into())
        })?;
        let stop_words = parse_stop_words_opt(map.get("stop_words"))?;
        return match ty.to_ascii_lowercase().as_str() {
            "standard" | "default" => Ok(build_standard_analyzer(&stop_words)),
            "chinese" => Ok(build_chinese_analyzer(&stop_words)),
            "english" => Ok(build_english_analyzer(&stop_words)),
            "whitespace" => {
                let b = TextAnalyzer::builder(WhitespaceTokenizer::default()).dynamic();
                Ok(apply_stop_words_if_any(b, &stop_words).build())
            }
            "raw" | "keyword" => Ok(TextAnalyzer::builder(RawTokenizer::default()).build()),
            other => Err(TantivyIndexError::InvalidArgument(format!(
                "unknown built-in analyzer type {other:?}"
            ))),
        };
    }

    // Custom pipeline syntax: `{"tokenizer": ..., "filter": [...]}`
    let tok_val = map.get("tokenizer").ok_or_else(|| {
        TantivyIndexError::InvalidArgument(
            "custom analyzer JSON must contain either `type` or `tokenizer`".into(),
        )
    })?;
    let mut builder = build_tokenizer_builder(tok_val)?;

    if let Some(filters_val) = map.get("filter") {
        let arr = filters_val.as_array().ok_or_else(|| {
            TantivyIndexError::InvalidArgument("analyzer `filter` must be a JSON array".into())
        })?;
        for f in arr {
            builder = apply_filter(builder, f)?;
        }
    }

    Ok(builder.build())
}

fn build_standard_analyzer(stop_words: &[String]) -> TextAnalyzer {
    let b = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .dynamic();
    apply_stop_words_if_any(b, stop_words).build()
}

fn build_chinese_analyzer(stop_words: &[String]) -> TextAnalyzer {
    let b = TextAnalyzer::builder(JiebaTokenizer::default())
        .filter(CnAlphaNumOnlyFilter)
        .dynamic();
    apply_stop_words_if_any(b, stop_words).build()
}

fn build_english_analyzer(stop_words: &[String]) -> TextAnalyzer {
    let mut b = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .filter(Stemmer::new(Language::English))
        .dynamic();
    if let Some(en_stops) = StopWordFilter::new(Language::English) {
        b = b.filter_dynamic(en_stops);
    }
    apply_stop_words_if_any(b, stop_words).build()
}

fn apply_stop_words_if_any(
    builder: TextAnalyzerBuilder,
    stop_words: &[String],
) -> TextAnalyzerBuilder {
    if stop_words.is_empty() {
        builder
    } else {
        builder.filter_dynamic(StopWordFilter::remove(stop_words.iter().cloned()))
    }
}

fn build_tokenizer_builder(val: &serde_json::Value) -> Result<TextAnalyzerBuilder> {
    if let Some(name) = val.as_str() {
        return match name.to_ascii_lowercase().as_str() {
            "standard" | "default" => Ok(TextAnalyzer::builder(SimpleTokenizer::default()).dynamic()),
            "whitespace" => Ok(TextAnalyzer::builder(WhitespaceTokenizer::default()).dynamic()),
            "raw" | "keyword" => Ok(TextAnalyzer::builder(RawTokenizer::default()).dynamic()),
            "jieba" => Ok(TextAnalyzer::builder(JiebaTokenizer::default()).dynamic()),
            other => Err(TantivyIndexError::InvalidArgument(format!(
                "unknown tokenizer {other:?}"
            ))),
        };
    }

    let obj = val.as_object().ok_or_else(|| {
        TantivyIndexError::InvalidArgument("`tokenizer` must be a string or JSON object".into())
    })?;
    let ty = obj
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            TantivyIndexError::InvalidArgument("tokenizer object missing string `type`".into())
        })?;

    match ty.to_ascii_lowercase().as_str() {
        "standard" | "default" => Ok(TextAnalyzer::builder(SimpleTokenizer::default()).dynamic()),
        "whitespace" => Ok(TextAnalyzer::builder(WhitespaceTokenizer::default()).dynamic()),
        "raw" | "keyword" => Ok(TextAnalyzer::builder(RawTokenizer::default()).dynamic()),
        "jieba" => Ok(TextAnalyzer::builder(JiebaTokenizer::from_json(obj)?).dynamic()),
        "ngram" => {
            let min_gram = obj
                .get("min_gram")
                .and_then(|v| v.as_u64())
                .unwrap_or(2) as usize;
            let max_gram = obj
                .get("max_gram")
                .and_then(|v| v.as_u64())
                .unwrap_or(min_gram.max(3) as u64) as usize;
            let prefix_only = obj
                .get("prefix_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tok = NgramTokenizer::new(min_gram, max_gram, prefix_only).map_err(|e| {
                TantivyIndexError::InvalidArgument(format!("invalid ngram tokenizer params: {e}"))
            })?;
            Ok(TextAnalyzer::builder(tok).dynamic())
        }
        "regex" => Ok(TextAnalyzer::builder(RegexTokenizer::from_json(obj)?).dynamic()),
        "char_group" => Ok(TextAnalyzer::builder(CharGroupTokenizer::from_json(obj)?).dynamic()),
        other => Err(TantivyIndexError::InvalidArgument(format!(
            "unsupported custom tokenizer type {other:?}"
        ))),
    }
}

fn apply_filter(
    builder: TextAnalyzerBuilder,
    val: &serde_json::Value,
) -> Result<TextAnalyzerBuilder> {
    if let Some(name) = val.as_str() {
        return match name.to_ascii_lowercase().as_str() {
            "lowercase" => Ok(builder.filter_dynamic(LowerCaser)),
            "asciifolding" => Ok(builder.filter_dynamic(AsciiFoldingFilter)),
            "alphanumonly" | "alphanum_only" => Ok(builder.filter_dynamic(AlphaNumOnlyFilter)),
            "cnalphanumonly" => Ok(builder.filter_dynamic(CnAlphaNumOnlyFilter)),
            "cncharonly" => Ok(builder.filter_dynamic(CnCharOnlyFilter)),
            "removepunct" => Ok(builder.filter_dynamic(RemovePunctFilter)),
            other => Err(TantivyIndexError::InvalidArgument(format!(
                "unknown filter name {other:?}"
            ))),
        };
    }

    let obj = val.as_object().ok_or_else(|| {
        TantivyIndexError::InvalidArgument("filter entry must be a string or JSON object".into())
    })?;
    let ty = obj
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            TantivyIndexError::InvalidArgument("filter object missing string `type`".into())
        })?;

    match ty.to_ascii_lowercase().as_str() {
        "lowercase" => Ok(builder.filter_dynamic(LowerCaser)),
        "asciifolding" => Ok(builder.filter_dynamic(AsciiFoldingFilter)),
        "alphanumonly" | "alphanum_only" => Ok(builder.filter_dynamic(AlphaNumOnlyFilter)),
        "cnalphanumonly" => Ok(builder.filter_dynamic(CnAlphaNumOnlyFilter)),
        "cncharonly" => Ok(builder.filter_dynamic(CnCharOnlyFilter)),
        "removepunct" => Ok(builder.filter_dynamic(RemovePunctFilter)),
        "length" => {
            let mut b = builder;
            if let Some(max) = obj.get("max").and_then(|v| v.as_u64()) {
                // Tantivy's RemoveLongFilter::limit(n) drops tokens with len >= n.
                b = b.filter_dynamic(RemoveLongFilter::limit((max as usize).saturating_add(1)));
            }
            if let Some(min) = obj.get("min").and_then(|v| v.as_u64())
                && min > 0
            {
                b = b.filter_dynamic(MinLengthFilter { min: min as usize });
            }
            Ok(b)
        }
        "stop" => {
            let words = parse_stop_words_opt(obj.get("stop_words"))?;
            let mut b = builder;
            if words.iter().any(|w| w == "_english_") {
                if let Some(en) = StopWordFilter::new(Language::English) {
                    b = b.filter_dynamic(en);
                }
            }
            let custom: Vec<String> = words
                .into_iter()
                .filter(|w| w != "_english_")
                .collect();
            Ok(apply_stop_words_if_any(b, &custom))
        }
        "stemmer" => {
            let lang_str = obj
                .get("language")
                .and_then(|v| v.as_str())
                .unwrap_or("english");
            let lang = parse_language(lang_str)?;
            Ok(builder.filter_dynamic(Stemmer::new(lang)))
        }
        "synonym" => Ok(builder.filter_dynamic(SynonymFilter::from_json(obj)?)),
        "regex" => Ok(builder.filter_dynamic(RegexReplaceFilter::from_json(obj)?)),
        other => Err(TantivyIndexError::InvalidArgument(format!(
            "unsupported filter type {other:?}"
        ))),
    }
}

fn parse_stop_words_opt(val: Option<&serde_json::Value>) -> Result<Vec<String>> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    let arr = v.as_array().ok_or_else(|| {
        TantivyIndexError::InvalidArgument("`stop_words` must be an array of strings".into())
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            TantivyIndexError::InvalidArgument("every `stop_words` item must be a string".into())
        })?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_language(raw: &str) -> Result<Language> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "arabic" => Ok(Language::Arabic),
        "danish" => Ok(Language::Danish),
        "dutch" => Ok(Language::Dutch),
        "english" => Ok(Language::English),
        "finnish" => Ok(Language::Finnish),
        "french" => Ok(Language::French),
        "german" => Ok(Language::German),
        "greek" => Ok(Language::Greek),
        "hungarian" => Ok(Language::Hungarian),
        "italian" => Ok(Language::Italian),
        "norwegian" => Ok(Language::Norwegian),
        "portuguese" => Ok(Language::Portuguese),
        "romanian" => Ok(Language::Romanian),
        "russian" => Ok(Language::Russian),
        "spanish" => Ok(Language::Spanish),
        "swedish" => Ok(Language::Swedish),
        "tamil" => Ok(Language::Tamil),
        "turkish" => Ok(Language::Turkish),
        other => Err(TantivyIndexError::InvalidArgument(format!(
            "unsupported stemmer language {other:?}"
        ))),
    }
}

// ===========================================================================
// Custom Tokenizers: Jieba, Regex, CharGroup
// ===========================================================================

#[derive(Clone, Copy)]
enum JiebaMode {
    Exact,
    Search,
}

/// Milvus-aligned Jieba Chinese tokenizer supporting inline custom `dict`,
/// local `dict_path` user dictionary files, `mode` (`exact` | `search`), and `hmm`.
#[derive(Clone)]
pub struct JiebaTokenizer {
    mode: JiebaMode,
    hmm: bool,
    jieba: Arc<Jieba>,
}

impl Default for JiebaTokenizer {
    fn default() -> Self {
        Self {
            mode: JiebaMode::Exact,
            hmm: true,
            jieba: Arc::clone(default_jieba()),
        }
    }
}

impl JiebaTokenizer {
    fn from_json(obj: &serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        let mode = match obj.get("mode").and_then(|v| v.as_str()).unwrap_or("exact") {
            "exact" => JiebaMode::Exact,
            "search" => JiebaMode::Search,
            other => {
                return Err(TantivyIndexError::InvalidArgument(format!(
                    "jieba mode must be \"exact\" or \"search\", got {other:?}"
                )));
            }
        };
        let hmm = obj.get("hmm").and_then(|v| v.as_bool()).unwrap_or(true);
        let has_inline_dict = obj.get("dict").is_some();
        let dict_path = obj.get("dict_path").and_then(|v| v.as_str());

        if !has_inline_dict && dict_path.is_none() {
            return Ok(Self {
                mode,
                hmm,
                jieba: Arc::clone(default_jieba()),
            });
        }

        let mut use_default = true;
        let mut custom_words: Vec<String> = Vec::new();
        if let Some(dict_val) = obj.get("dict") {
            let arr = dict_val.as_array().ok_or_else(|| {
                TantivyIndexError::InvalidArgument("jieba `dict` must be an array of strings".into())
            })?;
            // Match Milvus semantics: when `dict` is provided explicitly, only include
            // the built-in system dict if `"_default_"` is listed (or if empty).
            use_default = arr.is_empty();
            for w in arr {
                let s = w.as_str().ok_or_else(|| {
                    TantivyIndexError::InvalidArgument("jieba `dict` items must be strings".into())
                })?;
                if s.is_empty() {
                    continue;
                }
                if s == "_default_" || s == "_extend_default_" {
                    use_default = true;
                } else {
                    custom_words.push(s.to_string());
                }
            }
        }

        let mut jieba = if use_default {
            Jieba::new()
        } else {
            Jieba::empty()
        };
        for word in &custom_words {
            jieba.add_word(word.as_str(), None, None);
        }
        if let Some(path) = dict_path {
            let file = File::open(path).map_err(|e| {
                TantivyIndexError::InvalidArgument(format!(
                    "failed to open jieba dict_path {path:?}: {e}"
                ))
            })?;
            let mut reader = BufReader::new(file);
            jieba.load_dict(&mut reader).map_err(|e| {
                TantivyIndexError::InvalidArgument(format!(
                    "failed to load jieba dict_path {path:?}: {e}"
                ))
            })?;
        }

        Ok(Self {
            mode,
            hmm,
            jieba: Arc::new(jieba),
        })
    }
}

pub struct VecTokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl TokenStream for VecTokenStream {
    fn advance(&mut self) -> bool {
        if self.index < self.tokens.len() {
            self.index += 1;
            true
        } else {
            false
        }
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

impl Tokenizer for JiebaTokenizer {
    type TokenStream<'a> = VecTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let mut char_offsets: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
        char_offsets.push(text.len());
        let jmode = match self.mode {
            JiebaMode::Exact => TokenizeMode::Default,
            JiebaMode::Search => TokenizeMode::Search,
        };
        let raw = self.jieba.tokenize(text, jmode, self.hmm);
        let tokens = raw
            .into_iter()
            .map(|t| {
                let offset_from = char_offsets[t.start];
                let offset_to = char_offsets[t.end];
                Token {
                    offset_from,
                    offset_to,
                    position: t.start,
                    text: text[offset_from..offset_to].to_string(),
                    position_length: t.end - t.start,
                }
            })
            .collect();
        VecTokenStream { tokens, index: 0 }
    }
}

/// Custom regex tokenizer: emits every match of `pattern` (or splits on `split_pattern`).
#[derive(Clone)]
pub struct RegexTokenizer {
    regex: Arc<Regex>,
    split: bool,
}

impl RegexTokenizer {
    fn from_json(obj: &serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        let (pattern, split) = if let Some(p) = obj.get("split_pattern").and_then(|v| v.as_str()) {
            (p, true)
        } else if let Some(p) = obj.get("pattern").and_then(|v| v.as_str()) {
            (p, false)
        } else {
            return Err(TantivyIndexError::InvalidArgument(
                "regex tokenizer requires `pattern` or `split_pattern`".into(),
            ));
        };
        let regex = Regex::new(pattern).map_err(|e| {
            TantivyIndexError::InvalidArgument(format!("invalid regex pattern {pattern:?}: {e}"))
        })?;
        Ok(Self {
            regex: Arc::new(regex),
            split,
        })
    }
}

impl Tokenizer for RegexTokenizer {
    type TokenStream<'a> = VecTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let mut tokens = Vec::new();
        if self.split {
            let mut last = 0usize;
            for m in self.regex.find_iter(text) {
                if m.start() > last {
                    let pos = tokens.len();
                    tokens.push(Token {
                        offset_from: last,
                        offset_to: m.start(),
                        position: pos,
                        text: text[last..m.start()].to_string(),
                        position_length: 1,
                    });
                }
                last = m.end();
            }
            if last < text.len() {
                let pos = tokens.len();
                tokens.push(Token {
                    offset_from: last,
                    offset_to: text.len(),
                    position: pos,
                    text: text[last..].to_string(),
                    position_length: 1,
                });
            }
        } else {
            for (pos, m) in self.regex.find_iter(text).enumerate() {
                tokens.push(Token {
                    offset_from: m.start(),
                    offset_to: m.end(),
                    position: pos,
                    text: m.as_str().to_string(),
                    position_length: 1,
                });
            }
        }
        VecTokenStream { tokens, index: 0 }
    }
}

/// Custom delimiter-group tokenizer matching Milvus `char_group` (`tokenize_on_chars`).
#[derive(Clone)]
pub struct CharGroupTokenizer {
    on_whitespace: bool,
    on_punctuation: bool,
    on_digit: bool,
    extra_chars: Arc<Vec<char>>,
}

impl CharGroupTokenizer {
    fn from_json(obj: &serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        let arr = obj
            .get("tokenize_on_chars")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                TantivyIndexError::InvalidArgument(
                    "char_group tokenizer requires `tokenize_on_chars` array".into(),
                )
            })?;
        let mut on_whitespace = false;
        let mut on_punctuation = false;
        let mut on_digit = false;
        let mut extra_chars = Vec::new();
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                TantivyIndexError::InvalidArgument("`tokenize_on_chars` entries must be strings".into())
            })?;
            match s {
                "whitespace" => on_whitespace = true,
                "punctuation" => on_punctuation = true,
                "digit" => on_digit = true,
                literal => extra_chars.extend(literal.chars()),
            }
        }
        Ok(Self {
            on_whitespace,
            on_punctuation,
            on_digit,
            extra_chars: Arc::new(extra_chars),
        })
    }

    fn is_split_char(&self, c: char) -> bool {
        (self.on_whitespace && c.is_whitespace())
            || (self.on_punctuation && c.is_ascii_punctuation())
            || (self.on_digit && c.is_ascii_digit())
            || self.extra_chars.contains(&c)
    }
}

impl Tokenizer for CharGroupTokenizer {
    type TokenStream<'a> = VecTokenStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let mut tokens = Vec::new();
        let mut start: Option<usize> = None;
        for (idx, c) in text.char_indices() {
            if self.is_split_char(c) {
                if let Some(s) = start.take() {
                    let pos = tokens.len();
                    tokens.push(Token {
                        offset_from: s,
                        offset_to: idx,
                        position: pos,
                        text: text[s..idx].to_string(),
                        position_length: 1,
                    });
                }
            } else if start.is_none() {
                start = Some(idx);
            }
        }
        if let Some(s) = start {
            let pos = tokens.len();
            tokens.push(Token {
                offset_from: s,
                offset_to: text.len(),
                position: pos,
                text: text[s..].to_string(),
                position_length: 1,
            });
        }
        VecTokenStream { tokens, index: 0 }
    }
}

// ===========================================================================
// Custom Token Filters: CnAlphaNumOnly, CnCharOnly, RemovePunct, MinLength,
// Synonym, RegexReplace
// ===========================================================================

fn is_han(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0xF900..=0xFAFF
    )
}

#[derive(Clone)]
pub struct CnAlphaNumOnlyFilter;

impl TokenFilter for CnAlphaNumOnlyFilter {
    type Tokenizer<T: Tokenizer> = PredicateFilterWrapper<T, fn(&str) -> bool>;
    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        PredicateFilterWrapper {
            inner: tokenizer,
            pred: |s| s.chars().any(|c| is_han(c) || c.is_ascii_alphanumeric()),
        }
    }
}

#[derive(Clone)]
pub struct CnCharOnlyFilter;

impl TokenFilter for CnCharOnlyFilter {
    type Tokenizer<T: Tokenizer> = PredicateFilterWrapper<T, fn(&str) -> bool>;
    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        PredicateFilterWrapper {
            inner: tokenizer,
            pred: |s| s.chars().any(is_han),
        }
    }
}

#[derive(Clone)]
pub struct RemovePunctFilter;

impl TokenFilter for RemovePunctFilter {
    type Tokenizer<T: Tokenizer> = PredicateFilterWrapper<T, fn(&str) -> bool>;
    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        PredicateFilterWrapper {
            inner: tokenizer,
            pred: |s| !s.chars().all(|c| c.is_ascii_punctuation() || c.is_whitespace()),
        }
    }
}

#[derive(Clone)]
pub struct PredicateFilterWrapper<T, F> {
    inner: T,
    pred: F,
}

pub struct PredicateTokenStream<S, F> {
    tail: S,
    pred: F,
}

impl<T: Tokenizer, F: Fn(&str) -> bool + Clone + Send + Sync + 'static> Tokenizer
    for PredicateFilterWrapper<T, F>
{
    type TokenStream<'a> = PredicateTokenStream<T::TokenStream<'a>, F>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        PredicateTokenStream {
            tail: self.inner.token_stream(text),
            pred: self.pred.clone(),
        }
    }
}

impl<S: TokenStream, F: Fn(&str) -> bool> TokenStream for PredicateTokenStream<S, F> {
    fn advance(&mut self) -> bool {
        while self.tail.advance() {
            if (self.pred)(&self.tail.token().text) {
                return true;
            }
        }
        false
    }

    fn token(&self) -> &Token {
        self.tail.token()
    }

    fn token_mut(&mut self) -> &mut Token {
        self.tail.token_mut()
    }
}

#[derive(Clone)]
struct MinLengthFilter {
    min: usize,
}

#[derive(Clone)]
struct MinLengthWrapper<T> {
    inner: T,
    min: usize,
}

struct MinLengthStream<S> {
    tail: S,
    min: usize,
}

impl TokenFilter for MinLengthFilter {
    type Tokenizer<T: Tokenizer> = MinLengthWrapper<T>;
    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        MinLengthWrapper {
            inner: tokenizer,
            min: self.min,
        }
    }
}

impl<T: Tokenizer> Tokenizer for MinLengthWrapper<T> {
    type TokenStream<'a> = MinLengthStream<T::TokenStream<'a>>;
    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        MinLengthStream {
            tail: self.inner.token_stream(text),
            min: self.min,
        }
    }
}

impl<S: TokenStream> TokenStream for MinLengthStream<S> {
    fn advance(&mut self) -> bool {
        while self.tail.advance() {
            if self.tail.token().text.chars().count() >= self.min {
                return true;
            }
        }
        false
    }
    fn token(&self) -> &Token {
        self.tail.token()
    }
    fn token_mut(&mut self) -> &mut Token {
        self.tail.token_mut()
    }
}

/// Synonym token filter supporting Solr/Milvus syntax:
/// - Replacement: `"milvus => vectordb"` (replaces `milvus` with `vectordb`)
/// - Expansion:   `"db,database,datastore"` (expands any term to all equivalents at same position)
#[derive(Clone)]
struct SynonymFilter {
    rules: Arc<HashMap<String, Vec<String>>>,
}

impl SynonymFilter {
    fn from_json(obj: &serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        let arr = obj
            .get("synonyms")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                TantivyIndexError::InvalidArgument("synonym filter requires `synonyms` array".into())
            })?;
        let mut rules: HashMap<String, Vec<String>> = HashMap::new();
        for item in arr {
            let line = item.as_str().ok_or_else(|| {
                TantivyIndexError::InvalidArgument("synonym entries must be strings".into())
            })?;
            if let Some((lhs, rhs)) = line.split_once("=>") {
                let targets: Vec<String> = rhs
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                for src in lhs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    rules.insert(src.to_string(), targets.clone());
                }
            } else {
                let group: Vec<String> = line
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                for term in &group {
                    rules.insert(term.clone(), group.clone());
                }
            }
        }
        Ok(Self {
            rules: Arc::new(rules),
        })
    }
}

#[derive(Clone)]
struct SynonymWrapper<T> {
    inner: T,
    rules: Arc<HashMap<String, Vec<String>>>,
}

impl TokenFilter for SynonymFilter {
    type Tokenizer<T: Tokenizer> = SynonymWrapper<T>;
    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        SynonymWrapper {
            inner: tokenizer,
            rules: self.rules,
        }
    }
}

impl<T: Tokenizer> Tokenizer for SynonymWrapper<T> {
    type TokenStream<'a> = VecTokenStream;
    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        let mut tail = self.inner.token_stream(text);
        let mut out = Vec::new();
        while tail.advance() {
            let tok = tail.token();
            if let Some(replacements) = self.rules.get(&tok.text) {
                for rep in replacements {
                    let mut cloned = tok.clone();
                    cloned.text = rep.clone();
                    out.push(cloned);
                }
            } else {
                out.push(tok.clone());
            }
        }
        VecTokenStream {
            tokens: out,
            index: 0,
        }
    }
}

/// Regex replacement token filter (`{"type": "regex", "pattern": "...", "replacement": "..."}`).
#[derive(Clone)]
struct RegexReplaceFilter {
    regex: Arc<Regex>,
    replacement: Arc<String>,
}

impl RegexReplaceFilter {
    fn from_json(obj: &serde_json::Map<String, serde_json::Value>) -> Result<Self> {
        let pattern = obj
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                TantivyIndexError::InvalidArgument("regex filter requires `pattern`".into())
            })?;
        let replacement = obj
            .get("replacement")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let regex = Regex::new(pattern).map_err(|e| {
            TantivyIndexError::InvalidArgument(format!("invalid regex filter pattern {pattern:?}: {e}"))
        })?;
        Ok(Self {
            regex: Arc::new(regex),
            replacement: Arc::new(replacement.to_string()),
        })
    }
}

#[derive(Clone)]
struct RegexReplaceWrapper<T> {
    inner: T,
    regex: Arc<Regex>,
    replacement: Arc<String>,
}

struct RegexReplaceStream<S> {
    tail: S,
    regex: Arc<Regex>,
    replacement: Arc<String>,
}

impl TokenFilter for RegexReplaceFilter {
    type Tokenizer<T: Tokenizer> = RegexReplaceWrapper<T>;
    fn transform<T: Tokenizer>(self, tokenizer: T) -> Self::Tokenizer<T> {
        RegexReplaceWrapper {
            inner: tokenizer,
            regex: self.regex,
            replacement: self.replacement,
        }
    }
}

impl<T: Tokenizer> Tokenizer for RegexReplaceWrapper<T> {
    type TokenStream<'a> = RegexReplaceStream<T::TokenStream<'a>>;
    fn token_stream<'a>(&'a mut self, text: &'a str) -> Self::TokenStream<'a> {
        RegexReplaceStream {
            tail: self.inner.token_stream(text),
            regex: Arc::clone(&self.regex),
            replacement: Arc::clone(&self.replacement),
        }
    }
}

impl<S: TokenStream> TokenStream for RegexReplaceStream<S> {
    fn advance(&mut self) -> bool {
        while self.tail.advance() {
            let replaced = self
                .regex
                .replace_all(&self.tail.token().text, self.replacement.as_str());
            if !replaced.is_empty() {
                self.tail.token_mut().text = replaced.into_owned();
                return true;
            }
        }
        false
    }
    fn token(&self) -> &Token {
        self.tail.token()
    }
    fn token_mut(&mut self) -> &mut Token {
        self.tail.token_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chinese_jieba_and_custom_dict_analyzers_work() {
        let tokens = analyze_text("向量数据库全文检索！", "chinese").unwrap();
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        assert!(texts.contains(&"向量") || texts.contains(&"数据库"), "{texts:?}");
        assert!(!texts.contains(&"！"), "CnAlphaNumOnlyFilter should drop punctuation");

        // Custom Jieba dictionary keeping domain term "微秒级检索" intact
        let custom_cfg = r#"{
            "tokenizer": {"type": "jieba", "dict": ["_default_", "微秒级检索"], "mode": "exact"},
            "filter": ["cnalphanumonly", "lowercase"]
        }"#;
        register_custom_analyzer("my_cn_domain", custom_cfg).unwrap();
        let custom_tokens = analyze_text("Milvus支持微秒级检索！", "my_cn_domain").unwrap();
        let ctexts: Vec<&str> = custom_tokens.iter().map(|t| t.text.as_str()).collect();
        assert!(ctexts.contains(&"微秒级检索"), "{ctexts:?}");
        assert!(ctexts.contains(&"milvus"), "{ctexts:?}");
        assert!(drop_custom_analyzer("my_cn_domain"));
    }

    #[test]
    fn custom_char_group_synonym_and_stemmer_pipeline_works() {
        let cfg = r#"{
            "tokenizer": {"type": "char_group", "tokenize_on_chars": ["whitespace", "-", "/"]},
            "filter": [
                "lowercase",
                {"type": "synonym", "synonyms": ["vdb => vectordb"]},
                {"type": "stop", "stop_words": ["the"]},
                {"type": "stemmer", "language": "english"}
            ]
        }"#;
        let tokens = analyze_text("The VDB/running-engines", cfg).unwrap();
        let texts: Vec<&str> = tokens.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, vec!["vectordb", "run", "engin"]);
    }
}
