# BM25 Analyzers & Custom Pipelines

`milvus-duckdb` embeds a Milvus 3.0-compatible Tantivy analyzer engine (`crates/milvus-tantivy/src/analyzer.rs`) so local BM25, Phrase, and Fuzzy queries produce the exact same tokens as Milvus 3.0 indexing — including Chinese Jieba segmentation, custom domain dictionaries, stop words, synonyms, and 18 Snowball stemmers.

---

## 1. Analyzer Resolution Precedence

When executing a full-text or hybrid search (`milvus_text_search`, `milvus_hybrid_search`, `text_match`, `bm25_score`, `rrf_score`), the query analyzer is resolved in strict order:

1. **Explicit query parameter** — e.g., `bm25_score(body, 'q', 'cn_domain')` or `analyzer := 'cn_domain'` (accepts a built-in name, a registered custom analyzer name, OR raw Milvus `analyzer_params` JSON).
2. **Snapshot schema `analyzer_params`** — automatically read from `collection.schema.fields[*].type_params["analyzer_params"]` in the Milvus 3.0 Snapshot `metadata.json` (**zero manual configuration required** for Snapshot queries!).
3. **Session default analyzer** — configured via `SET DEFAULT ANALYZER = '...'` (`milvus-sql`) or `CALL milvus_set_default_analyzer('...')` (DuckDB).
4. **Index `meta.json` tokenizer** — fallback to the tokenizer recorded in the Tantivy segment metadata (`standard` / `ngram`).

---

## 2. Built-In Presets

| Preset Name | Equivalent Milvus 3.0 Pipeline | Best For |
| :--- | :--- | :--- |
| `standard` (default) | `SimpleTokenizer` + `LowerCaser` | General Latin / space-delimited text |
| `chinese` | `JiebaTokenizer(mode=exact, hmm=true)` + `CnAlphaNumOnlyFilter` | Chinese & mixed CJK/English text |
| `english` | `SimpleTokenizer` + `LowerCaser` + `Stemmer(English)` + `StopWordFilter(English)` | English prose & documentation |
| `whitespace` | `WhitespaceTokenizer` | Pre-tokenized IDs, SKUs, tags |
| `raw` | `RawTokenizer` | Exact whole-string matching |

---

## 3. Custom Tokenizers

| Tokenizer | Parameters | Behavior |
| :--- | :--- | :--- |
| `standard` | — | Splits on non-alphanumeric boundaries |
| `whitespace` | — | Splits on Unicode whitespace |
| `raw` / `keyword` | — | Emits entire input as a single token |
| `jieba` | `mode` (`exact` \| `search`), `hmm` (`bool`), `dict` (`VARCHAR[]`), `dict_path` (`VARCHAR`) | Chinese segmentation via `jieba-rs`. Include `"_default_"` in `dict` to merge custom terms with Jieba's built-in dictionary; omit `"_default_"` to use ONLY your custom words. `dict_path` loads a standard Jieba dictionary file (`word [freq] [tag]` per line). |
| `ngram` | `min_gram` (default `2`), `max_gram` (default `3`), `prefix_only` (`bool`) | Character n-grams / edge n-grams |
| `regex` | `pattern` (match tokens) or `split_pattern` (split delimiters) | Regular-expression tokenization |
| `char_group` | `tokenize_on_chars` (`VARCHAR[]`) | Splits on named classes (`whitespace`, `letter`, `digit`, `punctuation`, `symbol`) and/or literal characters (e.g., `['whitespace', '-', '/']`) |

---

## 4. Custom Token Filters

Filters run in pipeline order after tokenization:

| Filter | Parameters | Behavior |
| :--- | :--- | :--- |
| `lowercase` | — | Lowercases every token |
| `asciifolding` | — | Folds accented Unicode letters to ASCII (`café` → `cafe`) |
| `alphanumonly` | — | Drops tokens without ASCII alphanumeric characters |
| `cnalphanumonly` | — | Keeps tokens containing CJK ideographs or ASCII alphanumerics (drops standalone punctuation) |
| `cncharonly` | — | Keeps tokens containing CJK characters only |
| `removepunct` | — | Drops punctuation-only tokens |
| `length` | `min` (`int`), `max` (`int`) | Drops tokens shorter than `min` or longer than `max` bytes |
| `stop` | `stop_words` (`VARCHAR[]`) | Removes stop words; `"_english_"` expands to Tantivy's built-in English stop-word list |
| `stemmer` | `language` (`VARCHAR`) | Snowball stemmer across 18 languages: `arabic`, `danish`, `dutch`, `english`, `finnish`, `french`, `german`, `greek`, `hungarian`, `italian`, `norwegian`, `portuguese`, `romanian`, `russian`, `spanish`, `swedish`, `tamil`, `turkish` |
| `synonym` | `synonyms` (`VARCHAR[]`) | Supports unidirectional replacement (`"milvus => milvusdb"`) and bidirectional expansion (`"db,database,datastore"`) |
| `regex` | `pattern`, `replacement` | Regex substitution applied to each token text (drops empty results) |

---

## 5. Worked SQL Examples

### A. Chinese Domain Analyzer with Custom Dictionary & Synonyms

**Native FDAP SQL (`milvus-sql` / Flight SQL):**
```sql
CREATE OR REPLACE ANALYZER cn_domain (
    TOKENIZER = 'jieba',
    MODE = 'exact',
    HMM = true,
    DICT = ['_default_', '向量数据库', '混合检索', 'Milvus'],
    FILTERS = ['cnalphanumonly', 'lowercase'],
    STOP_WORDS = ['的', '了', '和'],
    SYNONYMS = ['milvus => milvusdb']
);

ANALYZE TEXT 'Milvus 向量数据库支持微秒级混合检索！' USING cn_domain;
```

**DuckDB `v2.0.1` Extension:**
```sql
CALL milvus_create_analyzer(
    'cn_domain',
    tokenizer := 'jieba',
    mode := 'exact',
    hmm := true,
    dict := ['_default_', '向量数据库', '混合检索', 'Milvus'],
    filters := ['cnalphanumonly', 'lowercase'],
    stop_words := ['的', '了', '和'],
    synonyms := ['milvus => milvusdb']
);

SELECT * FROM milvus_analyze('Milvus 向量数据库支持微秒级混合检索！', analyzer := 'cn_domain');
SELECT milvus_tokenize('Milvus 向量数据库', 'cn_domain');
```

### B. Technical Code/Path Analyzer (`char_group` + Stemmer + Synonyms)

```sql
CREATE ANALYZER tech_docs (
    TOKENIZER = 'char_group',
    TOKENIZE_ON_CHARS = ['whitespace', '-', '_', '/'],
    FILTERS = ['lowercase', 'asciifolding'],
    STOP_WORDS = ['_english_'],
    STEMMER = 'english',
    SYNONYMS = ['k8s => kubernetes', 'vdb => vectordb'],
    MIN_LENGTH = 2,
    MAX_LENGTH = 40
);
```

### C. Loading a Local Jieba User Dictionary File

```sql
CREATE ANALYZER finance_cn (
    TOKENIZER = 'jieba',
    DICT_PATH = '/etc/milvus-sql/dicts/finance_terms.txt',
    FILTERS = ['cnalphanumonly', 'lowercase']
);
```

### D. Raw Milvus 3.0 `analyzer_params` JSON Compatibility

Any valid Milvus 3.0 JSON configuration works directly via `CONFIG = '...'` (`milvus-sql`), `config_json := '...'` (DuckDB), or inline as the `analyzer` query argument:

```sql
CREATE ANALYZER legacy_json (
    CONFIG = '{"tokenizer":{"type":"jieba","dict":["_default_","向量数据库"]},"filter":["cnalphanumonly","lowercase"]}'
);
```
