BUILDKIT_ADDR ?= unix:///run/buildkit/buildkitd.sock
BUILD_PROFILE ?= debug

.PHONY: check-buildkit test release-export

check-buildkit:
	buildctl --addr $(BUILDKIT_ADDR) debug workers

# Compile workspace, run unit/integration tests, and verify LOAD in DuckDB 2.0.1 on remote BuildKit
test:
	buildctl --addr $(BUILDKIT_ADDR) build \
		--progress=plain \
		--frontend dockerfile.v0 \
		--local context=. \
		--local dockerfile=. \
		--opt target=test \
		--opt build-arg:BUILD_PROFILE=$(BUILD_PROFILE)

# Build release extension on remote BuildKit and export ./dist/milvus.duckdb_extension
release-export:
	mkdir -p dist
	buildctl --addr $(BUILDKIT_ADDR) build \
		--progress=plain \
		--frontend dockerfile.v0 \
		--local context=. \
		--local dockerfile=. \
		--opt target=export \
		--opt build-arg:BUILD_PROFILE=release \
		--output type=local,dest=./dist
