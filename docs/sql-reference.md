# SQL Reference

`milvus-duckdb` exposes two complete SQL interfaces over the same StorageV3 + Knowhere + Tantivy + `t4` core:
1. [**Part I — Native FDAP SQL (`milvus-sql` CLI & Arrow Flight SQL 58)**](#part-i--native-fdap-sql-milvus-sql--flight-sql)
2. [**Part II — DuckDB `v2.0.1` Extension (`milvus.duckdb_extension`)**](#part-ii--duckdb-v201-extension)

---

## Part I — Native FDAP SQL (`milvus-sql` / Flight SQL)

### 1. Direct Storage Root Mounting (`ATTACH STORAGE`) — Zero Proxy & Zero Snapshot

Mount an entire Milvus 3.0 storage root (`s3://<bucket>/<rootPath>`, `minio://...`, `gs://...`, or local directory) directly as a DataFusion schema — with **zero Snapshot creation** and (via direct etcd MetaStore `ETCD_ENDPOINTS` or pure S3-only mode) **zero Milvus Proxy dependency**:

```sql
-- Recommended: direct etcd MetaStore + S3 — zero Proxy, zero Snapshot, full Knowhere + Tantivy indexes!
ATTACH STORAGE 's3://my-bucket/files' AS lake (
    ETCD_ENDPOINTS    = 'http://etcd:2379',       -- comma-separated etcd v3 endpoints (auto-discovers etcd.rootPath!)
    ETCD_ROOT_PATH    = 'by-dev',                 -- optional explicit etcd.rootPath override
    LAZY              = true,                     -- 0 segment manifests opened at mount time (opens on first query)
    METADATA_TTL_SECS = 30,                       -- auto-refresh stale collection metadata after 30s
    -- ETCD_USERNAME = '...', ETCD_PASSWORD = '...',
    -- MILVUS_ENDPOINT = 'http://milvus:19530',   -- alternative: read-only Proxy DescribeCollection + DescribeSegments
    DB_NAME           = 'default',
    S3_ENDPOINT       = 'http://minio:9000',
    S3_REGION         = 'us-east-1',
    S3_ACCESS_KEY     = 'minioadmin',
    S3_SECRET_KEY     = 'minioadmin',
    S3_ALLOW_HTTP     = true,
    INCLUDE_DROPPED   = false
);

-- Proactively warm hot collection indexes into L2 t4 NVMe + L1 RAM LRU
WARMUP TABLE lake.articles;
WARMUP TABLE lake.articles COLUMNS (embedding, body);

-- Re-sync newly flushed / compacted segments from etcd/S3 on demand
REFRESH STORAGE lake;
REFRESH STORAGE;

-- Query any discovered collection with full analytical SQL, Knowhere HNSW/IVF ANN, Tantivy BM25, or Hybrid RRF
SELECT COUNT(*) FROM lake.articles;
SELECT id, vector_distance(embedding, [0.1, 0.2, 0.3, 0.4]) AS dist
FROM lake.articles WHERE category = 'infra' ORDER BY dist ASC LIMIT 10;

DETACH lake;
```

> `ATTACH 's3://<bucket>/<rootPath>' AS lake (...)` (without the `STORAGE` keyword) automatically routes to `ATTACH STORAGE` whenever the URI is a storage location rather than `milvus://`.
>
> **Three Direct-Storage Metadata Modes**:
> 1. **`ETCD_ENDPOINTS` (Direct etcd MetaStore — Zero Proxy, Zero Snapshot, Full Indexes)**: Reads `root-coord/database/collection-info`, `fields`, `datacoord-meta/s/` (`manifest_path`), `datacoord-meta/deltalog/`, and `field-index`/`segment-index` directly from etcd v3 `/v3/kv/range`. Eliminates S3 `ListObjects`, excludes pre-compaction `Dropped` (`state = 6`) segments, and loads published Knowhere (`v0` `index_files/`, `v1` `index_v1/`, `v2` `_index/`) + Tantivy indexes directly.
> 2. **`MILVUS_ENDPOINT` (Read-Only Proxy Metadata — Zero Snapshot)**: Calls `DescribeCollection` + `POST /v2/vectordb/segments/describe` to resolve logical names and exclude `Dropped` segments.
> 3. **Pure S3-Only (Neither `ETCD_ENDPOINTS` nor `MILVUS_ENDPOINT`)**: Lists `{rootPath}/insert_log/` and `{rootPath}/delta_log/` directly; falls back to existing snapshot schema hints or physical manifest columns (`col_<id>`).

### 1.1 Live Catalog Mounting (`ATTACH` / `DETACH`) & Online Read-Write DDL/DML (No Snapshot!)

Mount an entire live Milvus 3.0 database in one SQL statement — automatically discovering all collections and enabling **real-time Growing + Sealed reads and writes with zero Snapshot creation**:

```sql
ATTACH 'milvus://milvus-host:19530/default' AS prod (
    TOKEN = 'root:Milvus',
    READ_MODE = 'live',            -- real-time Growing + Sealed (no snapshot!)
    CONSISTENCY_LEVEL = 'Strong'
);

-- Create a collection in Milvus 3.0 (auto-creates AUTOINDEX on vector columns; TEXT enables BM25 analyzer+match)
CREATE TABLE [IF NOT EXISTS] prod.articles (
    id BIGINT PRIMARY KEY,
    category VARCHAR,
    score BIGINT,
    body TEXT,
    embedding FLOAT[16]
);

-- Insert literal rows OR stream from any DataFusion SQL query / Parquet / CSV / JOIN
INSERT INTO prod.articles (id, category, score, body, embedding)
VALUES (1, 'infra', 100, 'real-time growing row', [1.0, 0.0, ...]);

INSERT INTO prod.articles
SELECT id, category, score, body, embedding FROM read_parquet('/data/batch.parquet');

-- Upsert by primary key
UPSERT INTO prod.articles (id, category, score, body, embedding)
VALUES (1, 'infra', 999, 'updated row', [1.0, 0.0, ...]);

-- Real-time Growing + Sealed SELECT and Vector ANN search (pushed to Milvus REST v2, zero snapshot)
SELECT id, category, score FROM prod.articles WHERE category = 'infra';
SELECT id, vector_distance(embedding, [1.0, 0.0, ...]) AS dist
FROM prod.articles WHERE category = 'infra' ORDER BY dist ASC LIMIT 5;

-- Delete rows with SQL WHERE
DELETE FROM prod.articles WHERE id = 1;

-- Administrative commands
FLUSH TABLE prod.articles;
LOAD TABLE prod.articles;
DROP TABLE IF EXISTS prod.articles;
DETACH prod;
```

Supported SQL column types in `CREATE TABLE`: `BIGINT`/`INT64`, `INT`/`INTEGER`, `SMALLINT`, `TINYINT`, `FLOAT`, `DOUBLE`, `BOOLEAN`, `VARCHAR[(max_len)]`, `TEXT` (enables Milvus BM25 `enable_analyzer` + `enable_match`), `JSON`, `FLOAT[dim]`, `TINYINT[dim]`, `BINARY[dim]`.

### 1.2 External Table Mounting (`CREATE EXTERNAL TABLE ... STORED AS MILVUS`)

Mounts a Milvus 3.0 storage root (`s3://<bucket>/<rootPath>` + `'collection'`/`'collection_id'`), a collection `insert_log/<col_id>` directory, a Snapshot OCF (`*.json`), a single StorageV3 segment directory, or a live Milvus 3.0 collection (`milvus://...` with `'read_mode' 'live'` or `'snapshot'`) as a standard SQL table.

```sql
CREATE [OR REPLACE] EXTERNAL TABLE [IF NOT EXISTS] <table_name>
STORED AS MILVUS
LOCATION '<uri>'
[OPTIONS (
    'collection'       'articles',          -- for s3://<bucket>/<rootPath> direct storage roots
    'collection_id'    '470979690970419092',-- alternative numeric collection ID selector
    'etcd_endpoints'   'http://etcd:2379',  -- direct etcd MetaStore (zero Proxy!)
    'etcd_root_path'   'by-dev',            -- optional etcd.rootPath (auto-discovered if omitted)
    'milvus_endpoint'  'http://milvus:19530', -- alternative read-only Proxy metadata + active-segment filter
    'db_name'          'default',
    's3_endpoint'      'http://minio:9000',
    's3_region'        'us-east-1',
    's3_access_key'    '...',
    's3_secret_key'    '...',
    's3_allow_http'    'true',
    'token'            'root:Milvus',       -- for milvus:// or milvus_endpoint
    'snapshot_name'    'my_existing_snap',  -- optional existing snapshot name
    'ttl_seconds'      '300',               -- GC pin lease TTL for live URIs
    'manifest_ver'     '1',                 -- for direct segment directories
    'apply_deletes'    'true',              -- apply _delta & L0 tombstones
    'pk_column'        'id',                -- override PK column if needed
    'ts_column'        '__timestamp',       -- override timestamp column
    'include_system'   'false'              -- expose __row_id & __timestamp
)];
```

Supported `LOCATION` schemes:
- **Direct Storage Root (Zero Snapshot)**: `s3://bucket/rootPath`, `minio://host:9000/bucket/rootPath`, `s3://bucket/rootPath/insert_log/<collection_id>`, or local root directory
- **Snapshot OCF**: `s3://bucket/.../metadata/1.json`, `minio://host:9000/bucket/.../1.json`, `s3a://...`, `gs://...`, `file:///path/to/1.json`, `/local/path/1.json`
- **Live Milvus 3.0 Collection** (real-time `read_mode = 'live'` or RAII GC-pinned `'snapshot'`):
  - `milvus://host:19530/collection_name` (uses `default` database)
  - `milvus://host:19530/db_name/collection_name`
  - `milvus+https://host:19530/db_name/collection_name`
- **Single StorageV3 Segment Directory**: `/path/to/segment` or `s3://bucket/files/insert_log/<col>/<part>/<seg>`

#### `DROP TABLE [IF EXISTS] <table_name>`

Unregisters the table from DataFusion and releases any live Milvus GC pin lease immediately.

---

### 2. Analyzer DDL & Debugging

```sql
CREATE [OR REPLACE] ANALYZER <name> (
    [PRESET = 'standard' | 'chinese' | 'english' | 'whitespace' | 'raw',]
    [TOKENIZER = 'standard' | 'whitespace' | 'raw' | 'jieba' | 'ngram' | 'regex' | 'char_group',]
    [MODE = 'exact' | 'search',]                 -- jieba mode
    [HMM = true | false,]                        -- jieba HMM
    [DICT = ['_default_', 'term1', 'term2'],]    -- jieba custom words
    [DICT_PATH = '/path/to/userdict.txt',]       -- jieba dict file
    [MIN_GRAM = 2, MAX_GRAM = 3, PREFIX_ONLY = false,] -- ngram
    [PATTERN = '...', SPLIT_PATTERN = '...',]    -- regex tokenizer
    [TOKENIZE_ON_CHARS = ['whitespace', '-', '/'],]    -- char_group
    [FILTERS = ['lowercase', 'cnalphanumonly', ...],]
    [STOP_WORDS = ['_english_', 'the', '的'],]
    [STEMMER = 'english' | 'french' | ... ,]
    [SYNONYMS = ['milvus => milvusdb', 'a,b,c'],]
    [REGEX_PATTERN = '...', REGEX_REPLACEMENT = '...',]
    [MIN_LENGTH = 2, MAX_LENGTH = 40,]
    [CONFIG = '{"tokenizer": ...}']              -- raw Milvus JSON override
);

DROP ANALYZER [IF EXISTS] <name>;
SHOW ANALYZERS;
SET DEFAULT ANALYZER = '<name>';                 -- pass '' to reset to standard
ANALYZE TEXT '<sample text>' [USING <name>];
```

See [docs/analyzers.md](analyzers.md) for all tokenizer and filter options.

---

### 3. Automatic SQL Index Pushdown Rules

When querying a table registered with `STORED AS MILVUS`, `milvus-sql` automatically detects and pushes down index-accelerated patterns while letting DataFusion execute any surrounding projections, expressions, aliases, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, and residual `WHERE` predicates:

#### A. Knowhere Vector ANN Pushdown
Triggered when a query has `ORDER BY <vector_fn> [ASC|DESC] LIMIT k` (or aliases `<vector_fn> AS d` and orders by `d`):

```sql
SELECT id, category, vector_distance(embedding, [0.1, 0.2, ...]) AS dist
FROM docs
WHERE category = 'infra' AND score >= 10
ORDER BY dist ASC
LIMIT 10;
```

Supported vector functions:
- `vector_distance(col, [f32...][, 'L2' | 'COSINE' | 'IP'])`
- `l2_distance(col, [f32...])`
- `cosine_distance(col, [f32...])`
- `inner_product(col, [f32...])`

#### B. Tantivy V7 Full-Text Pushdown (BM25 / Phrase / Fuzzy)
Triggered by `text_match`, `phrase_match`, `fuzzy_match`, or `bm25_score`:

```sql
-- BM25 with custom analyzer & scalar pre-filter
SELECT id, title, bm25_score(body, '向量数据库 检索', 'cn_domain') AS score
FROM docs
WHERE text_match(body, '向量数据库 检索', 'cn_domain')
  AND category = 'infra'
ORDER BY score DESC
LIMIT 10;

-- Phrase search with slop
SELECT id, title, bm25_score(body, 'vamana graph') AS score
FROM docs
WHERE phrase_match(body, 'vamana graph', 1)
ORDER BY score DESC
LIMIT 5;

-- Fuzzy search with edit distance (0..=2)
SELECT id, title
FROM docs
WHERE fuzzy_match(body, 'milvuz', 1)
LIMIT 5;
```

#### C. Hybrid Knowhere ANN + Tantivy BM25 RRF Pushdown
Triggered by `rrf_score(vector_fn(...), bm25_score(...)[, rrf_k])`:

```sql
SELECT id, title,
       rrf_score(
           vector_distance(embedding, [0.1, 0.2, ...]),
           bm25_score(body, 'Milvus 向量数据库', 'cn_domain'),
           60.0
       ) AS score
FROM docs
WHERE category = 'infra'
ORDER BY score DESC
LIMIT 10;
```

> **Residual Filter Safety**: If `WHERE` contains predicates that cannot be pushed into `FilterExpr` (e.g., complex `LIKE`, regex, UDFs), `milvus-sql` automatically over-fetches (`max(limit * 4, 100)`) from Knowhere/Tantivy and leaves the residual predicate in `WHERE` for exact evaluation by DataFusion before enforcing `LIMIT`.

---

### 4. Scalar & Table Functions in `milvus-sql`

| Function | Signature | Description |
| :--- | :--- | :--- |
| `milvus_tokenize` | `(text [, analyzer]) -> List<Utf8>` | Tokenize any VARCHAR column or literal |
| `vector_distance` / `l2_distance` / `cosine_distance` / `inner_product` | `(vec, query [, metric]) -> Float32` | Vector distance/similarity (also Knowhere pushdown trigger) |
| `bm25_score` | `(text, query [, analyzer]) -> Float32` | BM25 score (also Tantivy pushdown trigger) |
| `text_match` / `phrase_match` / `fuzzy_match` | `(text, query [, ...]) -> Boolean` | Full-text predicate (also Tantivy pushdown trigger) |
| `rrf_score` | `(vec_expr, text_expr [, k]) -> Float32` | Reciprocal Rank Fusion (also Hybrid pushdown trigger) |
| `milvus_sparse_ip` | `(a, b) -> Float32` | Inner product on Milvus `SparseFloatVector` |
| `milvus_hamming_distance` | `(a, b) -> Int32` | Bit-level Hamming distance on `BinaryVector` |
| `milvus_f16_cosine` / `milvus_bf16_cosine` | `(a, b) -> Float32` | Cosine similarity on FP16 / BF16 raw binary vectors |
| `milvus_cache_stats()` | `() -> Utf8` (JSON) | L2 `t4` block cache & L1 LRU metrics |
| `milvus_index_stats()` | `() -> Utf8` (JSON) | Knowhere cache hits/misses & indexed vs fallback counts |
| `milvus_text_index_stats()` | `() -> Utf8` (JSON) | Tantivy BM25, `INVERTED` prune, zero-unpack & hybrid counts |
| `milvus_pruning_stats()` | `() -> Utf8` (JSON) | Vortex `milvus.v2_zoned_row_group` ZoneMap pruning counts |
| `milvus_analyzers()` | Table function | List built-in & registered custom analyzers |
| `milvus_analyze(text [, analyzer])` | Table function | Return `(position, token, offset_from, offset_to)` |

---

## Part II — DuckDB `v2.0.1` Extension

Load the extension (use `-unsigned` for locally built extensions):

```sql
LOAD './dist/milvus.duckdb_extension';
```

### 1. Shared S3 / Object Storage Named Parameters

All remote-capable table functions accept optional S3 overrides (when omitted, standard AWS/GCS/Azure credential chains and env vars apply):

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `s3_endpoint` | `VARCHAR` | `''` | Custom S3/MinIO endpoint URL (e.g. `http://127.0.0.1:9000`) |
| `s3_region` | `VARCHAR` | `''` | Region name (e.g. `us-east-1`) |
| `s3_access_key` | `VARCHAR` | `''` | Access key ID |
| `s3_secret_key` | `VARCHAR` | `''` | Secret access key |
| `s3_allow_http` | `BOOLEAN` | `false` | Permit plain HTTP endpoints |

### 2. StorageV3 Scan & Inspection Table Functions

- **`milvus_storage_collections(root_uri, milvus_endpoint := '', db_name := 'default', token := '', s3_* := ..., etcd_endpoints := '', etcd_root_path := '', etcd_username := '', etcd_password := '')`**
  - Discovers all StorageV3 collections directly under `s3://<bucket>/<rootPath>` (or via direct etcd MetaStore `etcd_endpoints` with zero Proxy and zero S3 listing) without creating a Snapshot. Returns `(collection_id, collection_name, segment_count, delta_log_count, max_manifest_version, has_schema, schema_source)`.
- **`milvus_storage_scan(root_uri, collection := '', collection_id := 0, milvus_endpoint := '', db_name := 'default', token := '', apply_deletes := true, include_system := false, pk_column := '', ts_column := '', s3_* := ..., etcd_endpoints := '', etcd_root_path := '', etcd_username := '', etcd_password := '')`**
  - Parallel (`claim_batch`) multi-segment StorageV3 scan directly from `s3://<bucket>/<rootPath>` (zero Snapshot created!), supporting direct etcd MetaStore `etcd_endpoints` (zero Proxy + full index metadata + exact active segments), optional `milvus_endpoint`, or pure S3-only mode, with DuckDB 2.0 filter/projection pushdown, Vortex ZoneMap + Tantivy `INVERTED` pruning, TEXT LOB decoding, and L0 + `_delta` tombstones.
- **`milvus_scan(snapshot_path, apply_deletes := true, include_system := false, pk_column := '', ts_column := '', s3_* := ...)`**
  - Parallel (`claim_batch`) multi-segment Snapshot v6+ OCF scan with DuckDB 2.0 filter/projection pushdown, Vortex ZoneMap + Tantivy `INVERTED` pruning, TEXT LOB decoding, and L0 + `_delta` tombstones.
- **`milvus_segment_scan(segment_path, manifest_ver := 1, apply_deletes := true, pk_column := '', ts_column := '', s3_* := ...)`**
  - Direct scan of a single StorageV3 segment directory.
- **`milvus_live_scan(endpoint, collection, db_name := 'default', snapshot_name := '', token := '', ttl_seconds := 300, apply_deletes := true, include_system := false, s3_* := ...)`**
  - On-demand cold scan of a live Milvus 3.0 collection via REST v2 with RAII GC pin lease.
- **`milvus_snapshot_info(snapshot_path, s3_* := ...)`**
  - Metadata-only inspection of Snapshot segments and L0 delete overlays.
- **`milvus_manifest_info(segment_path, manifest_ver := 1)`**
  - Metadata-only inspection of segment column groups (`vortex`/`parquet`), columns, file counts, and delta logs.
- **`milvus_index_info(path, manifest_ver := 1, s3_* := ...)`**
  - Metadata-only inspection of published Knowhere vector indexes, Tantivy scalar `INVERTED`/`NGRAM`, and `_stats/text_index.*` artifacts.

### 3. In-Process Vector, Full-Text & Hybrid Search Table Functions

- **`milvus_vector_search(path, vector_column, query_vector: FLOAT[], top_k := 10, metric_type := '', search_params := '', filter := '', manifest_ver := 1, apply_deletes := true, pk_column := '', ts_column := '', use_index := true, s3_* := ...)`**
  - In-process Knowhere ANN search for `FP32` (and auto-quantized `FP16`/`BF16`). Appends `_distance` and `_index_used`.
- **`milvus_vector_search_int8(path, vector_column, query_vector: TINYINT[], ...)`**
  - In-process Knowhere ANN search for `Int8Vector`.
- **`milvus_vector_search_bytes(path, vector_column, query_bytes: BLOB, dtype := '', ...)`**
  - In-process Knowhere raw-byte ANN search for `BinaryVector` (`BIN1`), `Float16Vector` (`FP16`), or `BFloat16Vector` (`BF16`).
- **`milvus_text_search(path, text_column, query_text, top_k := 10, mode := 'bm25', slop := 0, max_edit_distance := 1, filter := '', manifest_ver := 1, apply_deletes := true, pk_column := '', ts_column := '', s3_* := ..., analyzer := '')`**
  - In-process Tantivy V7 BM25 (`mode := 'bm25'`), Phrase (`mode := 'phrase'`), or Fuzzy (`mode := 'fuzzy'`) search. Appends `_score` and `_index_used`.
- **`milvus_hybrid_search(path, vector_column, query_vector: FLOAT[], text_column, query_text, top_k := 10, rrf_k := 60.0, vector_weight := 1.0, text_weight := 1.0, metric_type := '', search_params := '', text_mode := 'bm25', filter := '', manifest_ver := 1, apply_deletes := true, pk_column := '', ts_column := '', use_index := true, s3_* := ..., analyzer := '')`**
  - Single-SQL Hybrid Knowhere ANN + Tantivy BM25 + RRF fusion. Appends `_rrf_score`, `_vector_distance`, `_bm25_score`, and `_index_used`.
- **`milvus_search(endpoint, collection, vector: FLOAT[], anns_field := '', top_k := 10, filter := '', metric_type := '', db_name := 'default', token := '')`**
  - Live indexed ANN search via Milvus REST v2 (`POST /v2/vectordb/entities/search`), ready to `JOIN` with local DuckDB tables or lakehouse scans.

### 4. Real-Time (Non-Snapshot) Read-Write CRUD Functions in DuckDB

- **`milvus_live_query(endpoint, collection, filter := '', limit := 1000, offset := 0, db_name := 'default', token := '', consistency := 'Strong')`**
  - Real-time query seeing both Growing and Sealed data with Strong consistency (**zero Snapshot created**), returned via zero-copy Arrow.
- **`CALL milvus_insert(endpoint, collection, data_json, db_name := 'default', token := '')`**
  - Insert JSON row object or array of objects into Milvus via StreamingNode/WAL.
- **`CALL milvus_upsert(endpoint, collection, data_json, db_name := 'default', token := '')`**
  - Upsert JSON row(s) by primary key.
- **`CALL milvus_delete(endpoint, collection, filter, db_name := 'default', token := '')`**
  - Delete entities matching a Milvus boolean filter expression (e.g. `'id == 10'`).
- **`CALL milvus_flush(endpoint, collection, db_name := 'default', token := '')`**
  - Flush Growing segments to StorageV3.

### 5. Analyzer & Utility Functions in DuckDB

- `CALL milvus_create_analyzer(name, preset := '', tokenizer := '', mode := 'exact', hmm := true, dict := NULL, dict_path := '', min_gram := 2, max_gram := 3, prefix_only := false, pattern := '', split_pattern := '', tokenize_on_chars := NULL, filters := NULL, stop_words := NULL, stemmer := '', synonyms := NULL, regex_pattern := '', regex_replacement := '', min_length := 0, max_length := 0, config_json := '')`
- `CALL milvus_drop_analyzer(name)`
- `CALL milvus_set_default_analyzer(name)`
- `SELECT * FROM milvus_analyzers()`
- `SELECT * FROM milvus_analyze(text, analyzer := '')`
- `SELECT milvus_tokenize(text, analyzer)` -> `VARCHAR[]`
- `SELECT milvus_version()`, `milvus_cache_stats()`, `milvus_index_stats()`, `milvus_text_index_stats()`, `milvus_pruning_stats()`
- `milvus_sparse_ip(a, b)`, `milvus_hamming_distance(a, b)`, `milvus_f16_cosine(a, b)`, `milvus_bf16_cosine(a, b)`
