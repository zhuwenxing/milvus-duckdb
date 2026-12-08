//! Native Milvus 3.0 V7 Tantivy index reader built on `zilliztech/tantivy` (0.23.0).
//!
//! Supports:
//! - Full-text BM25, Phrase (`slop`), and Fuzzy (`max_edit_distance <= 2`) search
//!   against Milvus `_stats/text_index.<field_id>` or `_index/` Tantivy artifacts
//! - Scalar `INVERTED` (`=`, `<`, `<=`, `>`, `>=`, `IS [NOT] NULL`) and `NGRAM`
//!   substring pushdown directly into sorted Milvus segment `row_offset`s
//! - Exact Milvus V7 `user_specified_doc_id` and legacy `"doc_id"` fast-field
//!   row-offset mapping, plus `index_null_offset` NULL sidecars

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::Bound;
use std::path::Path;
use std::sync::Arc;

use tantivy::collector::{Collector, SegmentCollector};
use tantivy::columnar::Column;
use tantivy::query::{
    BooleanQuery, FuzzyTermQuery, Occur, PhraseQuery, Query, RangeQuery, TermQuery,
};
use tantivy::schema::{
    Field, FieldType, IndexRecordOption, NumericOptions, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::tokenizer::{LowerCaser, NgramTokenizer, SimpleTokenizer, TextAnalyzer, TokenStream};
use tantivy::{DocId, Index, IndexReader, ReloadPolicy, Score, SegmentOrdinal, SegmentReader, TantivyDocument, Term};
use thiserror::Error;

pub mod analyzer;
pub mod packed_dir;
pub use analyzer::{
    AnalyzedToken, AnalyzerInfo, analyze_text, build_analyzer_from_spec, drop_custom_analyzer,
    get_default_analyzer, list_analyzers, register_custom_analyzer, set_default_analyzer,
};
pub use packed_dir::{PackedRangeReader, PackedV3Directory};

pub const INDEX_NULL_OFFSET_FILE: &str = "index_null_offset";

pub type Result<T> = std::result::Result<T, TantivyIndexError>;

#[derive(Debug, Error)]
pub enum TantivyIndexError {
    #[error("tantivy error: {0}")]
    Tantivy(#[from] tantivy::TantivyError),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Full-text search mode supported by Milvus Tantivy indexes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextSearchMode {
    /// Standard BM25 disjunction over analyzed query terms.
    Bm25,
    /// Ordered phrase match with configurable token `slop` (`PHRASE_MATCH`).
    Phrase { slop: u32 },
    /// Fuzzy Levenshtein disjunction (`max_edit_distance` in `0..=2`).
    Fuzzy { max_edit_distance: u8 },
}

/// Scalar value representation for Tantivy `INVERTED` index lookups.
#[derive(Debug, Clone)]
pub enum ScalarTerm {
    Bool(bool),
    I64(i64),
    F64(f64),
    Str(String),
}

/// Opened Milvus 3.0 Tantivy index (thread-safe, shareable in `IndexCache`).
pub struct MilvusTantivyIndex {
    index: Arc<Index>,
    reader: IndexReader,
    field: Field,
    field_name: String,
    user_specified_doc_id: bool,
    has_doc_id_fast_field: bool,
    /// Optional sorted logical row offsets whose field value is NULL (`index_null_offset`).
    null_offsets: Vec<u64>,
}

unsafe impl Send for MilvusTantivyIndex {}
unsafe impl Sync for MilvusTantivyIndex {}

impl MilvusTantivyIndex {
    /// Open a staged Milvus Tantivy directory (with optional `index_null_offset` sidecar).
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let index = Index::open_in_dir(dir)?;
        let null_offsets = read_null_offsets_file(&dir.join(INDEX_NULL_OFFSET_FILE))?;
        Self::from_opened_index(index, null_offsets)
    }

    /// Open a Milvus 3.0 `MVSIDXV3` packed index archive (`milvus_packed_inverted_index.v3`)
    /// directly via on-demand byte-range reads (zero local temp-dir unpacking!).
    pub fn open_packed_v3(reader: Arc<dyn PackedRangeReader>) -> Result<Self> {
        let dir = PackedV3Directory::open(reader)?;
        let null_offsets = dir.read_null_offsets()?;
        let index = Index::open(dir)?;
        Self::from_opened_index(index, null_offsets)
    }

    fn from_opened_index(index: Index, null_offsets: Vec<u64>) -> Result<Self> {
        let schema = index.schema();
        let (field, field_entry) = schema
            .fields()
            .next()
            .ok_or_else(|| TantivyIndexError::InvalidArgument("tantivy schema has no fields".into()))?;
        let field_name = field_entry.name().to_string();

        // Ensure whatever Milvus analyzer/tokenizer name is persisted in meta.json
        // is registered so `tokenizer_for_field` always resolves cleanly.
        if let FieldType::Str(text_opts) = field_entry.field_type()
            && let Some(indexing) = text_opts.get_indexing_options()
        {
            let tok_name = indexing.tokenizer();
            if index.tokenizers().get(tok_name).is_none() {
                let fallback = if tok_name.to_ascii_lowercase().contains("ngram") {
                    TextAnalyzer::builder(NgramTokenizer::new(2, 3, false).unwrap())
                        .filter(LowerCaser)
                        .build()
                } else {
                    TextAnalyzer::builder(SimpleTokenizer::default())
                        .filter(LowerCaser)
                        .build()
                };
                index.tokenizers().register(tok_name, fallback);
            }
        }

        let user_specified_doc_id = schema.user_specified_doc_id();
        let has_doc_id_fast_field = schema.get_field("doc_id").is_ok();

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;

        Ok(Self {
            index: Arc::new(index),
            reader,
            field,
            field_name,
            user_specified_doc_id,
            has_doc_id_fast_field,
            null_offsets,
        })
    }

    pub fn field_name(&self) -> &str {
        &self.field_name
    }

    pub fn null_offsets(&self) -> &[u64] {
        &self.null_offsets
    }

    /// Tokenize a text query using an explicit Milvus analyzer spec (or registered custom
    /// analyzer name), falling back to the process default analyzer or the field's tokenizer.
    fn tokenize(&self, text: &str, analyzer_spec: Option<&str>) -> Result<Vec<(usize, Term)>> {
        let mut tokenizer = match analyzer_spec.map(str::trim).filter(|s| !s.is_empty()) {
            Some(spec) => build_analyzer_from_spec(spec)?,
            None => {
                if let Some(def) = get_default_analyzer() {
                    build_analyzer_from_spec(&def)?
                } else {
                    self.index.tokenizer_for_field(self.field).unwrap_or_else(|_| {
                        TextAnalyzer::builder(SimpleTokenizer::default())
                            .filter(LowerCaser)
                            .build()
                    })
                }
            }
        };
        let mut stream = tokenizer.token_stream(text);
        let mut terms = Vec::new();
        while stream.advance() {
            let tok = stream.token();
            terms.push((tok.position, Term::from_field_text(self.field, &tok.text)));
        }
        Ok(terms)
    }

    /// Execute full-text BM25 / Phrase / Fuzzy search, excluding any logical row whose
    /// bit is set in `excluded_bitset` (LSB-first: `bit r == 1` means excluded).
    ///
    /// Returns `(logical_row_offset, bm25_score)` sorted descending by score.
    pub fn search_text(
        &self,
        query_text: &str,
        mode: TextSearchMode,
        excluded_bitset: Option<&[u8]>,
        top_k: usize,
    ) -> Result<Vec<(u64, f32)>> {
        self.search_text_with_analyzer(query_text, mode, excluded_bitset, top_k, None)
    }

    /// Execute full-text BM25 / Phrase / Fuzzy search using an explicit analyzer spec
    /// (Milvus `analyzer_params` JSON, registered custom analyzer name, or built-in name).
    pub fn search_text_with_analyzer(
        &self,
        query_text: &str,
        mode: TextSearchMode,
        excluded_bitset: Option<&[u8]>,
        top_k: usize,
        analyzer_spec: Option<&str>,
    ) -> Result<Vec<(u64, f32)>> {
        if top_k == 0 {
            return Err(TantivyIndexError::InvalidArgument(
                "top_k must be > 0".into(),
            ));
        }
        let terms_with_pos = self.tokenize(query_text, analyzer_spec)?;
        if terms_with_pos.is_empty() {
            return Ok(Vec::new());
        }

        let query: Box<dyn Query> = match mode {
            TextSearchMode::Bm25 => {
                let subqueries: Vec<(Occur, Box<dyn Query>)> = terms_with_pos
                    .into_iter()
                    .map(|(_, term)| {
                        (
                            Occur::Should,
                            Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                                as Box<dyn Query>,
                        )
                    })
                    .collect();
                Box::new(BooleanQuery::new(subqueries))
            }
            TextSearchMode::Phrase { slop } => {
                if terms_with_pos.len() <= 1 {
                    let (_, term) = terms_with_pos.into_iter().next().unwrap();
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                } else {
                    Box::new(PhraseQuery::new_with_offset_and_slop(terms_with_pos, slop))
                }
            }
            TextSearchMode::Fuzzy { max_edit_distance } => {
                if max_edit_distance > 2 {
                    return Err(TantivyIndexError::InvalidArgument(format!(
                        "max_edit_distance {max_edit_distance} exceeds Tantivy limit of 2"
                    )));
                }
                if max_edit_distance == 0 {
                    let subqueries: Vec<(Occur, Box<dyn Query>)> = terms_with_pos
                        .into_iter()
                        .map(|(_, term)| {
                            (
                                Occur::Should,
                                Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
                                    as Box<dyn Query>,
                            )
                        })
                        .collect();
                    Box::new(BooleanQuery::new(subqueries))
                } else {
                    let subqueries: Vec<(Occur, Box<dyn Query>)> = terms_with_pos
                        .into_iter()
                        .map(|(_, term)| {
                            (
                                Occur::Should,
                                Box::new(FuzzyTermQuery::new(term, max_edit_distance, true))
                                    as Box<dyn Query>,
                            )
                        })
                        .collect();
                    Box::new(BooleanQuery::new(subqueries))
                }
            }
        };

        let collector = FilteredTopDocsCollector {
            top_k,
            excluded_bitset: excluded_bitset.map(Arc::<[u8]>::from),
            use_fast_doc_id: !self.user_specified_doc_id && self.has_doc_id_fast_field,
        };
        let searcher = self.reader.searcher();
        let hits = searcher.search(&*query, &collector)?;
        Ok(hits)
    }

    /// Execute an exact equality lookup on a scalar `INVERTED` index, returning sorted
    /// matching logical segment row offsets.
    pub fn inverted_eq(&self, value: &ScalarTerm) -> Result<Vec<u64>> {
        let term = self.scalar_to_term(value);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        self.collect_all_rows(&query)
    }

    /// Execute a range lookup on a scalar `INVERTED` index, returning sorted matching
    /// logical segment row offsets.
    pub fn inverted_range(
        &self,
        lower: Bound<&ScalarTerm>,
        upper: Bound<&ScalarTerm>,
    ) -> Result<Vec<u64>> {
        let lower_term = match lower {
            Bound::Included(v) => Bound::Included(self.scalar_to_term(v)),
            Bound::Excluded(v) => Bound::Excluded(self.scalar_to_term(v)),
            Bound::Unbounded => Bound::Unbounded,
        };
        let upper_term = match upper {
            Bound::Included(v) => Bound::Included(self.scalar_to_term(v)),
            Bound::Excluded(v) => Bound::Excluded(self.scalar_to_term(v)),
            Bound::Unbounded => Bound::Unbounded,
        };
        let query = RangeQuery::new(lower_term, upper_term);
        self.collect_all_rows(&query)
    }

    /// Execute an `NGRAM` substring candidate query (conjunction of all n-grams extracted
    /// from `needle`).
    pub fn ngram_candidates(&self, needle: &str) -> Result<Vec<u64>> {
        let terms_with_pos = self.tokenize(needle, None)?;
        if terms_with_pos.is_empty() {
            return Ok(Vec::new());
        }
        let subqueries: Vec<(Occur, Box<dyn Query>)> = terms_with_pos
            .into_iter()
            .map(|(_, term)| {
                (
                    Occur::Must,
                    Box::new(TermQuery::new(term, IndexRecordOption::Basic)) as Box<dyn Query>,
                )
            })
            .collect();
        let query = BooleanQuery::new(subqueries);
        self.collect_all_rows(&query)
    }

    fn collect_all_rows(&self, query: &dyn Query) -> Result<Vec<u64>> {
        let collector = RowOffsetCollector {
            use_fast_doc_id: !self.user_specified_doc_id && self.has_doc_id_fast_field,
        };
        let searcher = self.reader.searcher();
        let mut rows = searcher.search(query, &collector)?;
        rows.sort_unstable();
        rows.dedup();
        Ok(rows)
    }

    fn scalar_to_term(&self, value: &ScalarTerm) -> Term {
        match value {
            ScalarTerm::Bool(v) => Term::from_field_bool(self.field, *v),
            ScalarTerm::I64(v) => Term::from_field_i64(self.field, *v),
            ScalarTerm::F64(v) => Term::from_field_f64(self.field, *v),
            ScalarTerm::Str(v) => Term::from_field_text(self.field, v),
        }
    }
}

fn read_null_offsets_file(path: &Path) -> Result<Vec<u64>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let bytes = std::fs::read(path)?;
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() % 8 != 0 {
        return Err(TantivyIndexError::InvalidArgument(format!(
            "invalid {INDEX_NULL_OFFSET_FILE} size: {} (must be multiple of 8)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.chunks_exact(8) {
        out.push(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

#[inline]
fn is_excluded(bitset: Option<&[u8]>, row: u64) -> bool {
    let Some(bits) = bitset else {
        return false;
    };
    let idx = (row / 8) as usize;
    idx < bits.len() && ((bits[idx] >> (row % 8)) & 1 == 1)
}

#[derive(Debug, Clone, Copy)]
struct ScoredRow {
    row: u64,
    score: f32,
}

impl PartialEq for ScoredRow {
    fn eq(&self, other: &Self) -> bool {
        self.row == other.row && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for ScoredRow {}

// Reverse ordering so BinaryHeap acts as a min-heap (smallest score / largest row at top for eviction).
impl Ord for ScoredRow {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.row.cmp(&other.row))
    }
}
impl PartialOrd for ScoredRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct FilteredTopDocsCollector {
    top_k: usize,
    excluded_bitset: Option<Arc<[u8]>>,
    use_fast_doc_id: bool,
}

struct FilteredTopDocsSegmentCollector {
    top_k: usize,
    excluded_bitset: Option<Arc<[u8]>>,
    doc_id_col: Option<Column<i64>>,
    heap: BinaryHeap<ScoredRow>,
}

impl Collector for FilteredTopDocsCollector {
    type Fruit = Vec<(u64, f32)>;
    type Child = FilteredTopDocsSegmentCollector;

    fn for_segment(
        &self,
        _segment_local_id: SegmentOrdinal,
        segment: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        let doc_id_col = if self.use_fast_doc_id {
            segment.fast_fields().i64("doc_id").ok()
        } else {
            None
        };
        Ok(FilteredTopDocsSegmentCollector {
            top_k: self.top_k,
            excluded_bitset: self.excluded_bitset.clone(),
            doc_id_col,
            heap: BinaryHeap::with_capacity(self.top_k + 1),
        })
    }

    fn requires_scoring(&self) -> bool {
        true
    }

    fn merge_fruits(&self, segment_fruits: Vec<Vec<ScoredRow>>) -> tantivy::Result<Self::Fruit> {
        let mut merged: Vec<ScoredRow> = segment_fruits.into_iter().flatten().collect();
        merged.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.row.cmp(&b.row))
        });
        merged.truncate(self.top_k);
        Ok(merged.into_iter().map(|s| (s.row, s.score)).collect())
    }
}

impl SegmentCollector for FilteredTopDocsSegmentCollector {
    type Fruit = Vec<ScoredRow>;

    fn collect(&mut self, doc: DocId, score: Score) {
        let logical_row = match &self.doc_id_col {
            Some(col) => match col.first(doc) {
                Some(v) if v >= 0 => v as u64,
                _ => return,
            },
            None => doc as u64,
        };
        if is_excluded(self.excluded_bitset.as_deref(), logical_row) {
            return;
        }
        let item = ScoredRow {
            row: logical_row,
            score,
        };
        if self.heap.len() < self.top_k {
            self.heap.push(item);
        } else if let Some(worst) = self.heap.peek()
            && item < *worst
        {
            self.heap.pop();
            self.heap.push(item);
        }
    }

    fn harvest(self) -> Self::Fruit {
        self.heap.into_vec()
    }
}

struct RowOffsetCollector {
    use_fast_doc_id: bool,
}

struct RowOffsetSegmentCollector {
    doc_id_col: Option<Column<i64>>,
    rows: Vec<u64>,
}

impl Collector for RowOffsetCollector {
    type Fruit = Vec<u64>;
    type Child = RowOffsetSegmentCollector;

    fn for_segment(
        &self,
        _segment_local_id: SegmentOrdinal,
        segment: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        let doc_id_col = if self.use_fast_doc_id {
            segment.fast_fields().i64("doc_id").ok()
        } else {
            None
        };
        Ok(RowOffsetSegmentCollector {
            doc_id_col,
            rows: Vec::new(),
        })
    }

    fn requires_scoring(&self) -> bool {
        false
    }

    fn merge_fruits(&self, segment_fruits: Vec<Vec<u64>>) -> tantivy::Result<Self::Fruit> {
        let total: usize = segment_fruits.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for part in segment_fruits {
            out.extend(part);
        }
        Ok(out)
    }
}

impl SegmentCollector for RowOffsetSegmentCollector {
    type Fruit = Vec<u64>;

    fn collect(&mut self, doc: DocId, _score: Score) {
        let logical_row = match &self.doc_id_col {
            Some(col) => match col.first(doc) {
                Some(v) if v >= 0 => v as u64,
                _ => return,
            },
            None => doc as u64,
        };
        self.rows.push(logical_row);
    }

    fn harvest(self) -> Self::Fruit {
        self.rows
    }
}

// ===========================================================================
// Milvus 3.0 V7 Tantivy Index Builders (for authentic fixtures & unit tests)
// ===========================================================================

/// Build an authentic Milvus 3.0 V7 full-text (`TEXT` / BM25) Tantivy directory
/// with `enable_user_specified_doc_id()` and `WithFreqsAndPositions`.
pub fn build_milvus_text_index(
    dir: &Path,
    field_name: &str,
    docs: &[Option<&str>],
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut sb = Schema::builder();
    let indexing = TextFieldIndexing::default()
        .set_tokenizer("standard")
        .set_fieldnorms(false)
        .set_index_option(IndexRecordOption::WithFreqsAndPositions);
    let field = sb.add_text_field(field_name, TextOptions::default().set_indexing_options(indexing));
    sb.enable_user_specified_doc_id();
    let schema = sb.build();

    let index = Index::create_in_dir(dir, schema)?;
    index.tokenizers().register(
        "standard",
        TextAnalyzer::builder(SimpleTokenizer::default())
            .filter(LowerCaser)
            .build(),
    );
    let mut writer = index.writer_with_num_threads(1, 32 * 1024 * 1024)?;
    writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));

    let mut null_offsets = Vec::new();
    for (row, maybe_text) in docs.iter().enumerate() {
        match maybe_text {
            Some(text) => {
                let mut doc = TantivyDocument::default();
                doc.add_text(field, *text);
                writer.add_document_with_doc_id(row as u32, doc)?;
            }
            None => null_offsets.push(row as u64),
        }
    }
    writer.commit()?;
    drop(writer);
    write_null_offsets_file(&dir.join(INDEX_NULL_OFFSET_FILE), &null_offsets)?;
    Ok(())
}

/// Build an authentic Milvus 3.0 V7 scalar `INVERTED` Tantivy directory for string keywords (`"raw"` tokenizer).
pub fn build_milvus_inverted_str_index(
    dir: &Path,
    field_name: &str,
    values: &[Option<&str>],
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut sb = Schema::builder();
    let indexing = TextFieldIndexing::default()
        .set_tokenizer("raw")
        .set_fieldnorms(false)
        .set_index_option(IndexRecordOption::Basic);
    let field = sb.add_text_field(field_name, TextOptions::default().set_indexing_options(indexing));
    sb.enable_user_specified_doc_id();
    let schema = sb.build();

    let index = Index::create_in_dir(dir, schema)?;
    let mut writer = index.writer_with_num_threads(1, 32 * 1024 * 1024)?;
    writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));

    let mut null_offsets = Vec::new();
    for (row, maybe_val) in values.iter().enumerate() {
        match maybe_val {
            Some(v) => {
                let mut doc = TantivyDocument::default();
                doc.add_text(field, *v);
                writer.add_document_with_doc_id(row as u32, doc)?;
            }
            None => null_offsets.push(row as u64),
        }
    }
    writer.commit()?;
    drop(writer);
    write_null_offsets_file(&dir.join(INDEX_NULL_OFFSET_FILE), &null_offsets)?;
    Ok(())
}

/// Build an authentic Milvus 3.0 V7 scalar `INVERTED` Tantivy directory for `Int64`.
pub fn build_milvus_inverted_i64_index(
    dir: &Path,
    field_name: &str,
    values: &[Option<i64>],
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut sb = Schema::builder();
    let field = sb.add_i64_field(field_name, NumericOptions::default().set_indexed());
    sb.enable_user_specified_doc_id();
    let schema = sb.build();

    let index = Index::create_in_dir(dir, schema)?;
    let mut writer = index.writer_with_num_threads(1, 32 * 1024 * 1024)?;
    writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));

    let mut null_offsets = Vec::new();
    for (row, maybe_val) in values.iter().enumerate() {
        match maybe_val {
            Some(v) => {
                let mut doc = TantivyDocument::default();
                doc.add_i64(field, *v);
                writer.add_document_with_doc_id(row as u32, doc)?;
            }
            None => null_offsets.push(row as u64),
        }
    }
    writer.commit()?;
    drop(writer);
    write_null_offsets_file(&dir.join(INDEX_NULL_OFFSET_FILE), &null_offsets)?;
    Ok(())
}

/// Build an authentic Milvus 3.0 V7 `NGRAM` Tantivy directory.
pub fn build_milvus_ngram_index(
    dir: &Path,
    field_name: &str,
    values: &[Option<&str>],
    min_gram: usize,
    max_gram: usize,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let tok_name = format!("ngram_{min_gram}_{max_gram}");
    let mut sb = Schema::builder();
    let indexing = TextFieldIndexing::default()
        .set_tokenizer(&tok_name)
        .set_fieldnorms(false)
        .set_index_option(IndexRecordOption::Basic);
    let field = sb.add_text_field(field_name, TextOptions::default().set_indexing_options(indexing));
    sb.enable_user_specified_doc_id();
    let schema = sb.build();

    let index = Index::create_in_dir(dir, schema)?;
    index.tokenizers().register(
        &tok_name,
        TextAnalyzer::builder(NgramTokenizer::new(min_gram, max_gram, false)?)
            .filter(LowerCaser)
            .build(),
    );
    let mut writer = index.writer_with_num_threads(1, 32 * 1024 * 1024)?;
    writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));

    let mut null_offsets = Vec::new();
    for (row, maybe_val) in values.iter().enumerate() {
        match maybe_val {
            Some(v) => {
                let mut doc = TantivyDocument::default();
                doc.add_text(field, *v);
                writer.add_document_with_doc_id(row as u32, doc)?;
            }
            None => null_offsets.push(row as u64),
        }
    }
    writer.commit()?;
    drop(writer);
    write_null_offsets_file(&dir.join(INDEX_NULL_OFFSET_FILE), &null_offsets)?;
    Ok(())
}

fn write_null_offsets_file(path: &Path, offsets: &[u64]) -> Result<()> {
    if offsets.is_empty() {
        return Ok(());
    }
    let mut buf = Vec::with_capacity(offsets.len() * 8);
    for &o in offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    std::fs::write(path, buf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_bm25_phrase_fuzzy_and_excluded_bitset() {
        let dir = tempfile::tempdir().unwrap();
        build_milvus_text_index(
            dir.path(),
            "body",
            &[
                Some("milvus vector database with vortex storage"),
                Some("duckdb analytics engine for vector search"),
                Some("milvus milvus hybrid search bm25 and vector ann"),
                None,
                Some("vortex columnar compression format"),
            ],
        )
        .unwrap();

        let idx = MilvusTantivyIndex::open_dir(dir.path()).unwrap();
        assert_eq!(idx.null_offsets(), &[3]);

        // BM25: doc 2 mentions "milvus" twice + "vector" -> highest BM25 score!
        let hits = idx
            .search_text("milvus vector", TextSearchMode::Bm25, None, 5)
            .unwrap();
        assert_eq!(hits[0].0, 2);
        assert!(hits[0].1 > hits[1].1);

        // Exclude doc 2 via bitset -> doc 0 must become #1!
        let excluded = [1u8 << 2];
        let filtered = idx
            .search_text("milvus vector", TextSearchMode::Bm25, Some(&excluded), 5)
            .unwrap();
        assert!(filtered.iter().all(|(r, _)| *r != 2));
        assert_eq!(filtered[0].0, 0);

        // Phrase match: "vector database" matches only doc 0
        let phrase = idx
            .search_text("vector database", TextSearchMode::Phrase { slop: 0 }, None, 5)
            .unwrap();
        assert_eq!(phrase.len(), 1);
        assert_eq!(phrase[0].0, 0);

        // Fuzzy match: "milvuz" (edit distance 1) matches docs 0 and 2
        let fuzzy = idx
            .search_text("milvuz", TextSearchMode::Fuzzy { max_edit_distance: 1 }, None, 5)
            .unwrap();
        let fuzzy_rows: Vec<u64> = fuzzy.iter().map(|(r, _)| *r).collect();
        assert!(fuzzy_rows.contains(&0) && fuzzy_rows.contains(&2));
    }

    #[test]
    fn inverted_str_i64_and_ngram_lookups() {
        let d_str = tempfile::tempdir().unwrap();
        build_milvus_inverted_str_index(
            d_str.path(),
            "category",
            &[Some("tech"), Some("news"), Some("tech"), None, Some("ai")],
        )
        .unwrap();
        let idx_str = MilvusTantivyIndex::open_dir(d_str.path()).unwrap();
        assert_eq!(idx_str.inverted_eq(&ScalarTerm::Str("tech".into())).unwrap(), vec![0, 2]);
        assert_eq!(idx_str.null_offsets(), &[3]);

        let d_i64 = tempfile::tempdir().unwrap();
        build_milvus_inverted_i64_index(
            d_i64.path(),
            "score",
            &[Some(10), Some(25), Some(30), Some(50), Some(100)],
        )
        .unwrap();
        let idx_i64 = MilvusTantivyIndex::open_dir(d_i64.path()).unwrap();
        assert_eq!(
            idx_i64
                .inverted_range(
                    Bound::Included(&ScalarTerm::I64(25)),
                    Bound::Excluded(&ScalarTerm::I64(100))
                )
                .unwrap(),
            vec![1, 2, 3]
        );

        let d_ng = tempfile::tempdir().unwrap();
        build_milvus_ngram_index(
            d_ng.path(),
            "title",
            &[Some("milvus-duckdb"), Some("parquet-file"), Some("vortex-db")],
            2,
            3,
        )
        .unwrap();
        let idx_ng = MilvusTantivyIndex::open_dir(d_ng.path()).unwrap();
        assert_eq!(idx_ng.ngram_candidates("duck").unwrap(), vec![0]);
    }
}
