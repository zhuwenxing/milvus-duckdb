# Release Process & Versioning Policy

This document defines the standardized versioning, release automation, artifact packaging, and compatibility policy for **`milvus-duckdb`**.

---

## 1. Semantic Versioning & Compatibility Matrix

`milvus-duckdb` follows [Semantic Versioning 2.0.0](https://semver.org/): `vMAJOR.MINOR.PATCH` (with optional pre-release suffixes `-alpha.N`, `-beta.N`, `-rc.N`).

- **MAJOR (`X.0.0`)**: Breaking SQL API / DDL changes, incompatible Milvus StorageV3 protocol upgrades, or dropping support for an older DuckDB / Arrow major version.
- **MINOR (`0.X.0`)**: New SQL capabilities, analyzers, index types, caching features, or backward-compatible upgrades to DataFusion / Arrow / Knowhere.
- **PATCH (`0.1.X`)**: Bug fixes, security patches, performance optimizations, and documentation improvements with zero breaking SQL changes.

### Binary & ABI Compatibility

| Artifact | Compatibility Scope |
| :--- | :--- |
| **`milvus.duckdb_extension`** | Stamped with the exact target DuckDB version (`DUCKDB_VERSION`, currently `v2.0.1`) and extension version (`EXT_VERSION = vX.Y.Z`) via `scripts/append_extension_metadata.py`. Bundled `knowhere/` libs are loaded via `$ORIGIN/knowhere`. |
| **`milvus-sql`** | Standalone Linux `x86_64` binary with `$ORIGIN/knowhere` rpath; speaks standard Apache Arrow Flight SQL (`arrow-flight 58`). |
| **`ghcr.io/<owner>/milvus-sql`** | Multi-stage Debian slim container image shipping `milvus-sql`, `milvus.duckdb_extension`, and bundled Knowhere shared libraries. |

---

## 2. Pre-Release Checklist

Before cutting a release tag `vX.Y.Z`:

1. **Green CI on `main`**: Confirm `.github/workflows/ci.yml` (`lint-and-hygiene` + `build-and-test`) is 100% green on the release commit.
2. **Live Milvus 3.0 Verification**: Run `verify-live` against a real Milvus 3.0 StorageV3 cluster (DuckDB + `milvus-sql` + `t4` cache + Knowhere + Tantivy `PackedV3Directory`).
3. **Version Alignment**: Ensure `[workspace.package].version` in `Cargo.toml` matches `X.Y.Z` (without leading `v`).
4. **Changelog**: Move items from `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` in [`CHANGELOG.md`](../CHANGELOG.md).
5. **Security & Sanitization Check**: Verify zero internal hosts, private tokens, or local paths exist in tracked files.

---

## 3. Cutting a Release (Automated Pipeline)

Use the helper script [`scripts/release.sh`](../scripts/release.sh) to bump versions, validate `CHANGELOG.md`, commit with DCO sign-off, and create the annotated tag:

```bash
# Example: cut v0.1.0 (or v0.2.0-rc.1 for a pre-release)
./scripts/release.sh 0.1.0

# Inspect the generated commit & tag, then push
git push origin main --follow-tags
```

Pushing any `v*.*.*` tag automatically triggers [`.github/workflows/release.yml`](../.github/workflows/release.yml), which performs:

1. **Version Guard**: Fails immediately if the git tag `vX.Y.Z` does not match `Cargo.toml` `[workspace.package].version`.
2. **Full Test Gate**: Runs the complete `target=test` suite (Rust unit + Arrow Flight SQL tests + DuckDB 2.0.1 E2E + `milvus-sql` E2E) before publishing any release artifact.
3. **Release Artifact Export (`BUILD_PROFILE=release`)**:
   - Builds `milvus.duckdb_extension` (with `EXT_VERSION=vX.Y.Z`), `milvus-sql`, and bundled `knowhere/` libs.
   - Packages `milvus-duckdb-vX.Y.Z-linux-amd64.tar.gz` and computes `SHA256SUMS.txt`.
4. **Container Image Publication (GHCR)**:
   - Builds `target=runtime` and pushes `ghcr.io/<owner>/milvus-sql:vX.Y.Z` (plus `:latest` for non-prerelease tags).
5. **GitHub Release Publication**:
   - Publishes the GitHub Release (automatically marked as pre-release when tag contains `-`) with auto-generated release notes, tarball, standalone `.duckdb_extension`, and `SHA256SUMS.txt`.

---

## 4. Verifying Downloaded Artifacts

```bash
sha256sum -c SHA256SUMS.txt
tar -xzf milvus-duckdb-v0.1.0-linux-amd64.tar.gz
./milvus-sql --help
duckdb -unsigned -c "LOAD './milvus.duckdb_extension'; SELECT milvus_version();"
```

---

## 5. Hotfix & Rollback Policy

- **Critical Bugs / CVEs**: Branch from the affected tag (`git checkout -b release/0.1 v0.1.0`), apply the minimal fix with regression tests, and cut patch tag `v0.1.1`.
- **Broken Release Rollback**: Mark the faulty GitHub Release as a pre-release or add a prominent warning pointing users to the patched version; never force-rewrite an already-published release tag.
