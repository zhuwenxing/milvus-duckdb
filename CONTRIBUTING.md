# Contributing to milvus-duckdb

Thank you for your interest in contributing to **`milvus-duckdb`**!

## Development Workflow

1. **Fork & Branch**: Create a topic branch from `main` (e.g., `feat/my-feature` or `fix/issue-123`).
2. **Respect Crate Boundaries** (see [docs/architecture.md](docs/architecture.md)):
   - `milvus-vortex-layout`, `milvus-knowhere`, `milvus-tantivy`, and `milvus-reader-core` MUST remain completely free of DuckDB and DataFusion dependencies.
   - `milvus-duckdb-ext` MUST remain free of DataFusion/Flight SQL dependencies to keep the DuckDB extension lean.
   - `milvus-sql` owns DataFusion 53, native SQL DDL, AST index pushdown, CLI/REPL, and Arrow Flight SQL 58.
3. **Zero Legacy Debt**: Only target Milvus 3.0 StorageV3 (Vortex v2 + Parquet 58 + Avro OCF), Arrow 58, DataFusion 53, and DuckDB `v2.0.1` C Extension API v2.

## Building & Testing

We recommend Docker Buildx / BuildKit so Knowhere C++ (Conan + CMake + DiskANN) is built reproducibly inside a cached stage:

```bash
# Full build + Rust unit/Flight SQL tests + DuckDB E2E + milvus-sql E2E
make test-docker

# Or against a remote BuildKit server
BUILDKIT_ADDR=tcp://<buildkit-host>:1234 make test

# Format check
cargo fmt --all -- --check
```

### Verification Expectations

- **Unit tests**: Add focused tests in the owning crate (`milvus-tantivy`, `milvus-reader-core`, `milvus-sql`, etc.).
- **E2E tests**: Add SQL assertions to `scripts/test_vector_search_e2e.py` (DuckDB) and/or `Dockerfile` / `milvus-sql` tests.
- **Behavioral changes** (pushdown, caching, tombstones, analyzers, error handling): Trace failure and edge cases end-to-end (NULLs, empty tables, tombstones, `COUNT(*)`, mixed Vortex/Parquet segments).

## Commit & Pull Request Conventions

- **Conventional PR Titles**: `{type}: {short description}` (`feat:`, `fix:`, `enhance:`, `perf:`, `test:`, `docs:`, `ci:`, `chore:`).
- **DCO Sign-Off Required**: Sign every commit with `git commit -s` (`Signed-off-by: Name <email>`).
- **No Secrets or Internal Endpoints**: Never commit internal IPs, private hostnames, Harbor registries, or credentials.

## Release Process

Maintainers cutting releases should follow [docs/release-process.md](docs/release-process.md).
