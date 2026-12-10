# syntax=docker/dockerfile:1.7

ARG RUST_IMAGE=rust:1.94-bookworm
ARG DUCKDB_VERSION=v2.0.1
ARG EXT_VERSION=v0.1.0
ARG KNOWHERE_REV=b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747

# ---------------------------------------------------------------------------
# Stage: knowhere-builder — build zilliztech/knowhere (C API + DiskANN) once
# and cache the resulting /opt/knowhere bundle in BuildKit layer cache.
# ---------------------------------------------------------------------------
FROM debian:bookworm AS knowhere-builder

ARG KNOWHERE_REV

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc-12 \
    g++-12 \
    gfortran-12 \
    git \
    curl \
    ca-certificates \
    python3 \
    python3-pip \
    python3-venv \
    pkg-config \
    libaio-dev \
    patchelf \
    ninja-build \
    autoconf \
    automake \
    libtool \
    m4 \
    ccache \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir conan==2.28.1 cmake==3.28.1
ENV PATH="/opt/venv/bin:${PATH}" \
    CC=gcc-12 \
    CXX=g++-12 \
    FC=gfortran-12 \
    CMAKE_POLICY_VERSION_MINIMUM=3.5

WORKDIR /src/knowhere
RUN git init \
    && git remote add origin https://github.com/zilliztech/knowhere.git \
    && git fetch --depth 1 origin "${KNOWHERE_REV}" \
    && git checkout FETCH_HEAD

RUN --mount=type=cache,id=milvus-duckdb-conan2,target=/root/.conan2 \
    --mount=type=cache,id=milvus-duckdb-knowhere-ccache,target=/root/.ccache \
    set -eux; \
    conan profile detect --force; \
    mkdir -p /root/.conan2/profiles; \
    printf 'include(default)\n[platform_tool_requires]\ncmake/3.28.1\n' > /root/.conan2/profiles/knowhere; \
    conan remote add default-conan-local2 https://milvus01.jfrog.io/artifactory/api/conan/default-conan-local2 --index 0 --force; \
    conan install . -of build -pr:h knowhere -pr:b knowhere \
      -s compiler.cppstd=20 -s:b compiler.cppstd=20 -s build_type=Release \
      -o '&:with_c_api=True' \
      -o '&:with_c_api_tests=True' \
      -o '&:with_diskann=True' \
      -c tools.build:jobs="$(nproc)" \
      --build=missing; \
    cmake -S . -B build/Release \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_TOOLCHAIN_FILE="$PWD/build/Release/generators/conan_toolchain.cmake"; \
    cmake --build build/Release --parallel "$(nproc)"; \
    # Verify Knowhere C API + DiskANN smoke tests inside the build container
    bash -c 'source build/Release/generators/conanrun.sh && ctest --test-dir build/Release -R knowhere_c_api --output-on-failure'; \
    # Bundle libknowhere_c.so, libknowhere.so, and all non-system Conan shared libs into /opt/knowhere
    mkdir -p /opt/knowhere/lib /opt/knowhere/include/knowhere; \
    cp -a include/knowhere/c_api.h /opt/knowhere/include/knowhere/; \
    cp -a build/Release/libknowhere_c.so* /opt/knowhere/lib/; \
    cp -a build/Release/libknowhere.so* /opt/knowhere/lib/; \
    bash -c ' \
      set -eux; \
      source build/Release/generators/conanrun.sh; \
      export LD_LIBRARY_PATH="/opt/knowhere/lib:${LD_LIBRARY_PATH:-}"; \
      ldd /opt/knowhere/lib/libknowhere_c.so /opt/knowhere/lib/libknowhere.so \
        | awk "/=> \// {print \$3}" \
        | sort -u \
        | while read -r lib; do \
            case "$lib" in \
              /lib/*|/lib64/*|/usr/lib/*|/opt/knowhere/lib/*) ;; \
              *) cp -L "$lib" "/opt/knowhere/lib/$(basename "$lib")" ;; \
            esac; \
          done; \
      # One more pass for transitive deps of copied Conan libs
      ldd /opt/knowhere/lib/*.so* 2>/dev/null \
        | awk "/=> \// {print \$3}" \
        | sort -u \
        | while read -r lib; do \
            case "$lib" in \
              /lib/*|/lib64/*|/usr/lib/*|/opt/knowhere/lib/*) ;; \
              *) [ -e "/opt/knowhere/lib/$(basename "$lib")" ] || cp -L "$lib" "/opt/knowhere/lib/$(basename "$lib")" ;; \
            esac; \
          done; \
      for f in /opt/knowhere/lib/*.so*; do \
        if [ -f "$f" ] && [ ! -L "$f" ]; then \
          patchelf --set-rpath "\$ORIGIN" "$f" || true; \
        fi; \
      done; \
      ls -lh /opt/knowhere/lib; \
      ldd /opt/knowhere/lib/libknowhere_c.so; \
    '

# ---------------------------------------------------------------------------
# Stage: base — Rust 1.94 + DuckDB 2.0.1 CLI + prebuilt Knowhere C API bundle
# ---------------------------------------------------------------------------
FROM ${RUST_IMAGE} AS base

ARG DUCKDB_VERSION

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    libaio1 \
    libgomp1 \
    patchelf \
    clang \
    cmake \
    protobuf-compiler \
    python3 \
    curl \
    unzip \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=knowhere-builder /opt/knowhere /opt/knowhere
ENV KNOWHERE_DIR=/opt/knowhere \
    LD_LIBRARY_PATH=/opt/knowhere/lib

# Install matching DuckDB 2.0.1 CLI for end-to-end extension loading & SQL verification
RUN curl -fsSL "https://github.com/duckdb/duckdb/releases/download/${DUCKDB_VERSION}/duckdb-cli-linux-amd64.tar.gz" \
      -o /tmp/duckdb.tar.gz \
    && tar -xzf /tmp/duckdb.tar.gz -C /usr/local/bin \
    && chmod +x /usr/local/bin/duckdb \
    && rm -f /tmp/duckdb.tar.gz \
    && duckdb --version

WORKDIR /app
COPY . .

# ---------------------------------------------------------------------------
# Stage: test — compile workspace, run all Rust tests, package & load in DuckDB 2.0.1
# ---------------------------------------------------------------------------
FROM base AS test

ARG DUCKDB_VERSION
ARG EXT_VERSION=v0.1.0
ARG BUILD_PROFILE=debug

RUN --mount=type=cache,id=milvus-duckdb-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=milvus-duckdb-cargo-git,target=/usr/local/cargo/git \
    --mount=type=cache,id=milvus-duckdb-target,target=/app/target \
    set -eux; \
    cargo test --workspace --no-fail-fast; \
    if [ "${BUILD_PROFILE}" = "release" ]; then \
      cargo build --release -p milvus-duckdb-ext -p milvus-sql; \
      LIB_PATH="target/release/libmilvus.so"; \
      SQL_BIN="target/release/milvus-sql"; \
    else \
      cargo build -p milvus-duckdb-ext -p milvus-sql; \
      LIB_PATH="target/debug/libmilvus.so"; \
      SQL_BIN="target/debug/milvus-sql"; \
    fi; \
    mkdir -p /out/knowhere; \
    cp -a /opt/knowhere/lib/. /out/knowhere/; \
    cp "${SQL_BIN}" /out/milvus-sql; \
    patchelf --set-rpath '$ORIGIN/knowhere:/opt/knowhere/lib' /out/milvus-sql; \
    cp "${LIB_PATH}" /tmp/libmilvus_patched.so; \
    patchelf --set-rpath '$ORIGIN/knowhere:/opt/knowhere/lib' /tmp/libmilvus_patched.so; \
    python3 scripts/append_extension_metadata.py \
      -l /tmp/libmilvus_patched.so \
      -n milvus \
      -o /out/milvus.duckdb_extension \
      -p linux_amd64 \
      -dv "${DUCKDB_VERSION}" \
      -ev "${EXT_VERSION}" \
      --abi-type C_STRUCT_UNSTABLE; \
    duckdb -unsigned -c "LOAD '/out/milvus.duckdb_extension'; SELECT milvus_version();"; \
    cargo run -p milvus-reader-core --example gen_demo_segment -- /tmp/demo_seg; \
    duckdb -unsigned -c " \
      LOAD '/out/milvus.duckdb_extension'; \
      SELECT * FROM milvus_manifest_info('/tmp/demo_seg'); \
      SELECT id, category, vec, round(array_cosine_similarity(vec, [8.0, 1.0, 2.0, 3.0]::FLOAT[4]), 4) AS cos_sim \
      FROM milvus_segment_scan('/tmp/demo_seg', pk_column := 'id', ts_column := 'ts') \
      WHERE id >= 8 \
      ORDER BY id; \
      SELECT milvus_pruning_stats(); \
    "; \
    cargo run -p milvus-reader-core --example gen_demo_snapshot -- /tmp/demo_snap; \
    duckdb -unsigned -c " \
      LOAD '/out/milvus.duckdb_extension'; \
      SELECT * FROM milvus_snapshot_info('/tmp/demo_snap/snapshots/100/metadata/1.json'); \
      SELECT category, count(*) AS cnt, min(id) AS min_id, max(id) AS max_id \
      FROM milvus_scan('/tmp/demo_snap/snapshots/100/metadata/1.json') \
      GROUP BY category \
      ORDER BY category; \
    "; \
    python3 scripts/test_live_scan_e2e.py /out/milvus.duckdb_extension /tmp/demo_snap/snapshots/100/metadata/1.json; \
    cargo run -p milvus-reader-core --example gen_indexed_snapshot -- /tmp/demo_indexed_snap; \
    python3 scripts/test_vector_search_e2e.py /out/milvus.duckdb_extension /tmp/demo_indexed_snap; \
    /out/milvus-sql -c " \
      CREATE ANALYZER cn_domain (TOKENIZER = 'jieba', DICT = ['_default_', '向量数据库'], FILTERS = ['cnalphanumonly', 'lowercase'], SYNONYMS = ['milvus => milvusdb']); \
      CREATE ANALYZER en_syn (TOKENIZER = 'standard', FILTERS = ['lowercase'], SYNONYMS = ['vortexdb => vortex']); \
      SHOW ANALYZERS; \
      ANALYZE TEXT 'Milvus 向量数据库' USING cn_domain; \
      CREATE EXTERNAL TABLE docs STORED AS MILVUS LOCATION '/tmp/demo_indexed_snap/snapshots/200/metadata/1.json'; \
      SELECT category, COUNT(*) AS cnt FROM docs WHERE category = 'even' GROUP BY category; \
      SELECT id, category, vector_distance(embedding, [10.0, 10.05, 10.1, 10.15, 10.2, 10.25, 10.3, 10.35, 10.4, 10.45, 10.5, 10.55, 10.6, 10.65, 10.7, 10.75]) AS dist \
        FROM docs WHERE category = 'even' ORDER BY dist ASC LIMIT 3; \
      SELECT id, title, bm25_score(body, 'vortexdb hybrid', 'en_syn') AS score \
        FROM docs WHERE text_match(body, 'vortexdb hybrid', 'en_syn') ORDER BY score DESC LIMIT 3; \
      SELECT id, category, rrf_score( \
          vector_distance(embedding, [10.0, 10.05, 10.1, 10.15, 10.2, 10.25, 10.3, 10.35, 10.4, 10.45, 10.5, 10.55, 10.6, 10.65, 10.7, 10.75]), \
          bm25_score(body, 'milvus vortex hybrid'), 60.0 \
        ) AS score \
        FROM docs WHERE category = 'even' ORDER BY score DESC LIMIT 3; \
      SELECT milvus_index_stats(), milvus_text_index_stats(); \
    "

# ---------------------------------------------------------------------------
# Stage: verify-live — run DuckDB 2.0.1 live E2E against a real Milvus 3.0 cluster
# ---------------------------------------------------------------------------
FROM test AS verify-live
ARG MILVUS_ENDPOINT
ARG MILVUS_TOKEN=root:Milvus
ARG S3_ENDPOINT
ARG S3_BUCKET
ARG S3_ACCESS_KEY=minioadmin
ARG S3_SECRET_KEY=minioadmin
ARG ETCD_ENDPOINTS=""
ARG CACHE_BUST=1
RUN set -eux; \
    echo "Live verification run ${CACHE_BUST} against ${MILVUS_ENDPOINT} / ${S3_ENDPOINT}/${S3_BUCKET}"; \
    python3 scripts/test_real_milvus_v3_e2e.py \
      --ext /out/milvus.duckdb_extension \
      --milvus-endpoint "${MILVUS_ENDPOINT}" \
      --token "${MILVUS_TOKEN}" \
      --s3-endpoint "${S3_ENDPOINT}" \
      --s3-bucket "${S3_BUCKET}" \
      --s3-access-key "${S3_ACCESS_KEY}" \
      --s3-secret-key "${S3_SECRET_KEY}" \
      --etcd-endpoints "${ETCD_ENDPOINTS}"

# ---------------------------------------------------------------------------
# Stage: bench-build / bench-image — portable release benchmark image for K8s
# ---------------------------------------------------------------------------
FROM base AS bench-build
RUN --mount=type=cache,id=milvus-duckdb-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=milvus-duckdb-cargo-git,target=/usr/local/cargo/git \
    --mount=type=cache,id=milvus-duckdb-target,target=/app/target \
    set -eux; \
    cargo build --release -p milvus-sql; \
    cargo build --release -p milvus-reader-core --example gen_bench_parquet; \
    mkdir -p /out/knowhere; \
    cp -a /opt/knowhere/lib/. /out/knowhere/; \
    cp target/release/milvus-sql /out/milvus-sql; \
    cp target/release/examples/gen_bench_parquet /out/gen_bench_parquet; \
    patchelf --set-rpath '$ORIGIN/knowhere:/opt/knowhere/lib' /out/milvus-sql; \
    patchelf --set-rpath '$ORIGIN/knowhere:/opt/knowhere/lib' /out/gen_bench_parquet

FROM bench-build AS bench-image
ENV LD_LIBRARY_PATH=/out/knowhere
WORKDIR /app
ENTRYPOINT ["python3", "-u", "/app/scripts/bench_cold_ivf.py"]

# ---------------------------------------------------------------------------
# Stage: bench-live — run release-mode 768-D Cold IVF benchmark remotely
# ---------------------------------------------------------------------------
FROM base AS bench-live
ARG MILVUS_ENDPOINT
ARG MILVUS_TOKEN=root:Milvus
ARG S3_ENDPOINT
ARG S3_BUCKET
ARG S3_ACCESS_KEY=minioadmin
ARG S3_SECRET_KEY=minioadmin
ARG ETCD_ENDPOINTS
ARG BENCH_ROWS=50000
ARG BENCH_DIM=768
ARG BENCH_NLIST=256
ARG BENCH_NPROBE=16
ARG BENCH_QUERIES=20
ARG CACHE_BUST=1
RUN --mount=type=cache,id=milvus-duckdb-cargo-registry,target=/usr/local/cargo/registry \
    --mount=type=cache,id=milvus-duckdb-cargo-git,target=/usr/local/cargo/git \
    --mount=type=cache,id=milvus-duckdb-target,target=/app/target \
    set -eux; \
    cargo build --release -p milvus-sql; \
    cargo build --release -p milvus-reader-core --example gen_bench_parquet; \
    mkdir -p /out/knowhere; \
    cp -a /opt/knowhere/lib/. /out/knowhere/; \
    cp target/release/milvus-sql /out/milvus-sql; \
    cp target/release/examples/gen_bench_parquet /out/gen_bench_parquet; \
    patchelf --set-rpath '$ORIGIN/knowhere:/opt/knowhere/lib' /out/milvus-sql; \
    patchelf --set-rpath '$ORIGIN/knowhere:/opt/knowhere/lib' /out/gen_bench_parquet; \
    echo "Release benchmark run ${CACHE_BUST} (${BENCH_ROWS}x${BENCH_DIM}D via BulkImport)"; \
    python3 -u scripts/bench_cold_ivf.py \
      --milvus-sql /out/milvus-sql \
      --gen-parquet-bin /out/gen_bench_parquet \
      --milvus-endpoint "${MILVUS_ENDPOINT}" \
      --token "${MILVUS_TOKEN}" \
      --s3-endpoint "${S3_ENDPOINT}" \
      --s3-bucket "${S3_BUCKET}" \
      --s3-access-key "${S3_ACCESS_KEY}" \
      --s3-secret-key "${S3_SECRET_KEY}" \
      --etcd-endpoints "${ETCD_ENDPOINTS}" \
      --rows "${BENCH_ROWS}" \
      --dim "${BENCH_DIM}" \
      --nlist "${BENCH_NLIST}" \
      --nprobe "${BENCH_NPROBE}" \
      --queries "${BENCH_QUERIES}"

# ---------------------------------------------------------------------------
# Stage: runtime — minimal non-root production image for milvus-sql Flight SQL
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libaio1 \
    libatomic1 \
    libgfortran5 \
    libgomp1 \
    libssl3 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin milvus \
    && mkdir -p /var/cache/milvus-sql /opt/milvus \
    && chown -R milvus:milvus /var/cache/milvus-sql /opt/milvus

COPY --from=test /out/milvus-sql /usr/local/bin/milvus-sql
COPY --from=test /out/knowhere /usr/local/bin/knowhere
COPY --from=test /out/milvus.duckdb_extension /opt/milvus/milvus.duckdb_extension

ENV MILVUS_DUCKDB_CACHE_DIR=/var/cache/milvus-sql \
    LD_LIBRARY_PATH=/usr/local/bin/knowhere

USER milvus
RUN /usr/local/bin/milvus-sql --help && /usr/local/bin/milvus-sql -c "SELECT 1;"
EXPOSE 50051 9091
ENTRYPOINT ["/usr/local/bin/milvus-sql"]
CMD ["serve", "--listen", "0.0.0.0:50051", "--admin-listen", "0.0.0.0:9091", "--read-only"]

# ---------------------------------------------------------------------------
# Stage: export — extract milvus.duckdb_extension + milvus-sql + knowhere/
# ---------------------------------------------------------------------------
FROM scratch AS export
COPY --from=test /out/milvus.duckdb_extension /milvus.duckdb_extension
COPY --from=test /out/milvus-sql /milvus-sql
COPY --from=test /out/knowhere /knowhere
