---
name: Bug report
about: Report a reproducible bug in milvus-duckdb or milvus-sql
title: "[Bug]: "
labels: ["bug"]
---

## Component
- [ ] `milvus-sql` (DataFusion 53 / Arrow Flight SQL 58)
- [ ] `milvus-duckdb-ext` (DuckDB 2.0.1 Extension)
- [ ] `milvus-reader-core` / StorageV3 / `t4` Cache / Tombstones
- [ ] `milvus-knowhere` (Vector ANN)
- [ ] `milvus-tantivy` (BM25 / Analyzers / INVERTED)

## Environment
- `milvus-duckdb` version / commit:
- Milvus 3.0 version / commit:
- DuckDB version (if applicable):
- OS & Architecture:

## Reproduction Steps
1. SQL / CLI command executed:
```sql

```
2. Expected behavior:
3. Actual behavior / error logs:

## Diagnostics (Optional)
Output of `milvus_cache_stats()`, `milvus_index_stats()`, `milvus_text_index_stats()`, or `milvus_manifest_info(...)`:
