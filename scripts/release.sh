#!/usr/bin/env bash
# Standardized release helper for milvus-duckdb.
# Usage: ./scripts/release.sh <semver-without-v>   (e.g. 0.1.0 or 0.2.0-rc.1)
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <version>  (e.g., 0.1.0 or 0.2.0-rc.1)" >&2
  exit 2
fi

VERSION="$1"
TAG="v${VERSION}"

if [[ ! "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "ERROR: '${VERSION}' is not valid SemVer 2.0.0 (omit leading 'v')." >&2
  exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "ERROR: working tree is not clean; commit or stash changes first." >&2
  exit 1
fi

if git rev-parse "${TAG}" >/dev/null 2>&1; then
  echo "ERROR: git tag '${TAG}' already exists." >&2
  exit 1
fi

if ! grep -q "^## \[${VERSION}\]" CHANGELOG.md; then
  echo "ERROR: CHANGELOG.md is missing a '## [${VERSION}] - YYYY-MM-DD' section." >&2
  echo "Please update CHANGELOG.md before running $0." >&2
  exit 1
fi

# Update [workspace.package].version in Cargo.toml
python3 - "${VERSION}" <<'PY'
import re, sys
ver = sys.argv[1]
with open("Cargo.toml", "r", encoding="utf-8") as f:
    src = f.read()
new_src, count = re.subn(
    r'(\[workspace\.package\]\nversion\s*=\s*")[^"]+(")',
    rf'\g<1>{ver}\2',
    src,
    count=1,
)
if count != 1:
    raise SystemExit("Failed to update [workspace.package].version in Cargo.toml")
with open("Cargo.toml", "w", encoding="utf-8") as f:
    f.write(new_src)
PY

if [[ -n "$(git status --porcelain Cargo.toml)" ]]; then
  git add Cargo.toml
  git commit -s -m "chore(release): prepare ${TAG}"
fi

git tag -a "${TAG}" -m "Release ${TAG}"
echo "Created annotated tag ${TAG}."
echo "Next step: git push origin main --follow-tags"
