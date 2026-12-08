BUILDKIT_ADDR ?= unix:///run/buildkit/buildkitd.sock
BUILD_PROFILE ?= debug
EXT_VERSION   ?= v0.1.0
IMAGE_TAG     ?= milvus-sql:$(EXT_VERSION)

.PHONY: help check-buildkit test test-docker runtime-image release-export verify-live fmt-check

help:
	@echo "milvus-duckdb build & verification targets:"
	@echo "  make test            Run full Rust + Flight SQL + DuckDB + milvus-sql E2E via buildctl"
	@echo "  make test-docker     Same as 'make test' using local 'docker buildx'"
	@echo "  make runtime-image   Build minimal non-root production Flight SQL image ($(IMAGE_TAG))"
	@echo "  make release-export  Export release ./dist/{milvus.duckdb_extension,milvus-sql,knowhere/}"
	@echo "  make verify-live     Run live E2E against a real Milvus 3.0 cluster (requires MILVUS_ENDPOINT, S3_ENDPOINT, S3_BUCKET)"
	@echo "  make fmt-check       Check Rust formatting across all workspace crates"
	@echo "  make check-buildkit  Verify remote/local BuildKit workers"

check-buildkit:
	buildctl --addr $(BUILDKIT_ADDR) debug workers

fmt-check:
	cargo fmt --all -- --check

# Compile workspace, run unit/integration/Flight SQL tests, and verify DuckDB 2.0.1 + milvus-sql E2E
test:
	buildctl --addr $(BUILDKIT_ADDR) build \
		--progress=plain \
		--frontend dockerfile.v0 \
		--local context=. \
		--local dockerfile=. \
		--opt target=test \
		--opt build-arg:BUILD_PROFILE=$(BUILD_PROFILE) \
		--opt build-arg:EXT_VERSION=$(EXT_VERSION)

test-docker:
	docker buildx build --progress=plain --target test \
		--build-arg BUILD_PROFILE=$(BUILD_PROFILE) \
		--build-arg EXT_VERSION=$(EXT_VERSION) .

runtime-image:
	docker buildx build --progress=plain --target runtime \
		--build-arg BUILD_PROFILE=release \
		--build-arg EXT_VERSION=$(EXT_VERSION) \
		-t $(IMAGE_TAG) .

# Build release extension + milvus-sql binary and export to ./dist/
release-export:
	mkdir -p dist
	buildctl --addr $(BUILDKIT_ADDR) build \
		--progress=plain \
		--frontend dockerfile.v0 \
		--local context=. \
		--local dockerfile=. \
		--opt target=export \
		--opt build-arg:BUILD_PROFILE=release \
		--opt build-arg:EXT_VERSION=$(EXT_VERSION) \
		--output type=local,dest=./dist

# Run live verification against a real Milvus 3.0 + MinIO/S3 cluster
verify-live:
	@test -n "$(MILVUS_ENDPOINT)" || (echo "MILVUS_ENDPOINT is required" && exit 1)
	@test -n "$(S3_ENDPOINT)" || (echo "S3_ENDPOINT is required" && exit 1)
	@test -n "$(S3_BUCKET)" || (echo "S3_BUCKET is required" && exit 1)
	buildctl --addr $(BUILDKIT_ADDR) build \
		--progress=plain \
		--frontend dockerfile.v0 \
		--local context=. \
		--local dockerfile=. \
		--opt target=verify-live \
		--opt build-arg:MILVUS_ENDPOINT=$(MILVUS_ENDPOINT) \
		--opt build-arg:MILVUS_TOKEN=$${MILVUS_TOKEN:-root:Milvus} \
		--opt build-arg:S3_ENDPOINT=$(S3_ENDPOINT) \
		--opt build-arg:S3_BUCKET=$(S3_BUCKET) \
		--opt build-arg:S3_ACCESS_KEY=$${S3_ACCESS_KEY:-minioadmin} \
		--opt build-arg:S3_SECRET_KEY=$${S3_SECRET_KEY:-minioadmin} \
		--opt build-arg:CACHE_BUST=$$(date +%s)
