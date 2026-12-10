#!/usr/bin/env python3
"""Live end-to-end verification of `milvus.duckdb_extension` against a REAL
Milvus 3.0 instance (StorageV3 + Vortex v2 + Parquet deltalog + segment-rooted
_index/ + _stats/text_index + Snapshot REST v2 + MinIO S3).

Usage:
  python3 scripts/test_real_milvus_v3_e2e.py \
    --ext /out/milvus.duckdb_extension \
    --milvus-endpoint http://<milvus-lb>:19530 \
    --token root:Milvus \
    --s3-endpoint http://<minio-lb>:9000 \
    --s3-bucket <bucket-from-user-yaml> \
    --s3-access-key minioadmin \
    --s3-secret-key minioadmin
"""

import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request


def rest_post(endpoint: str, path: str, payload: dict, token: str, retries: int = 10) -> dict:
    url = endpoint.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {path}: {err_body}") from exc
        code = data.get("code", 0)
        if code == 1807 and attempt + 1 < retries:
            print(f"  [retry {attempt + 1}/{retries}] rate-limited on {path}, sleeping 5s...")
            time.sleep(5)
            continue
        if code != 0:
            raise RuntimeError(f"Milvus REST error on {path}: {json.dumps(data)}")
        return data
    raise RuntimeError(f"Exhausted retries on {path}")


def run_duckdb_json(ext_path: str, sql: str):
    cmd = ["duckdb", "-unsigned", "-json", "-c", f"LOAD '{ext_path}'; {sql}"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"DuckDB failed (rc={res.returncode}):\nSQL: {sql}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
        )
    out = res.stdout.strip()
    return json.loads(out) if out else []


def qvec(base_id: float, dim: int = 16) -> str:
    vals = [f"{base_id + d * 0.05:.4f}" for d in range(dim)]
    return "[" + ", ".join(vals) + "]::FLOAT[]"


def make_i8_vec(row_id: int, dim: int = 16) -> list[int]:
    """Strictly unique 16-D INT8 vector for every row_id in [0, 4096)."""
    v = [(row_id % 64) - 32, ((row_id // 64) % 64) - 32]
    for d in range(2, dim):
        v.append(((row_id + d) % 16) - 8)
    return v


def qvec_i8(target_id: int, dim: int = 16) -> str:
    vals = [f"{iv}::TINYINT" for iv in make_i8_vec(target_id, dim)]
    return "[" + ", ".join(vals) + "]"


def qblob_u64(target_id: int) -> str:
    raw = struct.pack("<Q", target_id)
    esc = "".join(f"\\x{b:02X}" for b in raw)
    return f"'{esc}'::BLOB"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ext", required=True)
    p.add_argument("--milvus-endpoint", required=True)
    p.add_argument("--token", default="root:Milvus")
    p.add_argument("--s3-endpoint", required=True)
    p.add_argument("--s3-bucket", required=True)
    p.add_argument("--s3-region", default="us-east-1")
    p.add_argument("--s3-access-key", default="minioadmin")
    p.add_argument("--s3-secret-key", default="minioadmin")
    p.add_argument("--etcd-endpoints", default="")
    p.add_argument("--collection", default="duckdb_v3_live_e2e")
    args = p.parse_args()

    ep = args.milvus_endpoint
    tok = args.token
    col = args.collection
    snap_name = f"snap_{col}_{int(time.time())}"

    print(f"=== [1/6] Recreating real Milvus 3.0 collection '{col}' on {ep} ===")
    try:
        rest_post(ep, "/v2/vectordb/collections/drop", {"collectionName": col}, tok)
    except Exception:
        pass

    rest_post(
        ep,
        "/v2/vectordb/collections/create",
        {
            "collectionName": col,
            "schema": {
                "autoId": False,
                "enableDynamicField": True,
                "fields": [
                    {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                    {
                        "fieldName": "category",
                        "dataType": "VarChar",
                        "elementTypeParams": {"max_length": "64"},
                    },
                    {"fieldName": "score", "dataType": "Int64"},
                    {
                        "fieldName": "body",
                        "dataType": "VarChar",
                        "elementTypeParams": {
                            "max_length": "1024",
                            "enable_analyzer": "true",
                            "enable_match": "true",
                        },
                    },
                    {
                        "fieldName": "embedding",
                        "dataType": "FloatVector",
                        "elementTypeParams": {"dim": "16"},
                    },
                    {
                        "fieldName": "i8_vec",
                        "dataType": "Int8Vector",
                        "elementTypeParams": {"dim": "16"},
                    },
                    {
                        "fieldName": "bin_vec",
                        "dataType": "BinaryVector",
                        "elementTypeParams": {"dim": "64"},
                    },
                ],
            },
            "indexParams": [
                {
                    "fieldName": "embedding",
                    "indexName": "idx_emb_hnsw",
                    "metricType": "L2",
                    "indexType": "HNSW",
                    "params": {"M": 16, "efConstruction": 64},
                },
                {
                    "fieldName": "i8_vec",
                    "indexName": "idx_i8_hnsw",
                    "metricType": "L2",
                    "indexType": "HNSW",
                    "params": {"M": 16, "efConstruction": 64},
                },
                {
                    "fieldName": "bin_vec",
                    "indexName": "idx_bin_flat",
                    "metricType": "HAMMING",
                    "indexType": "BIN_FLAT",
                    "params": {},
                },
                {
                    "fieldName": "category",
                    "indexName": "idx_cat_inv",
                    "indexType": "INVERTED",
                },
            ],
        },
        tok,
    )

    total_rows = 1200  # > Milvus default minSegmentRowsToEnableIndex (1024) so real Knowhere _index/ files are built!
    print(f"=== [2/6] Inserting {total_rows} rows (FP32 + INT8 + BIN1 + TEXT + dynamic $meta) + flushing ===")
    rows = []
    for i in range(total_rows):
        cat = "even" if i % 2 == 0 else "odd"
        if i == 10:
            body = "milvus milvus vortex hybrid search deleted row"
        elif i == 12:
            body = "milvus milvus vortex columnar database hybrid search engine"
        elif i == 8:
            body = "milvus vector search with duckdb extension"
        elif i == 42:
            body = "binary hamming index verification document"
        else:
            body = f"standard storage v3 document number {i} category {cat}"

        fp32 = [float(i) + d * 0.05 for d in range(16)]
        i8_list = make_i8_vec(i, 16)
        bin_bytes = list(struct.pack("<Q", i))

        rows.append(
            {
                "id": i,
                "category": cat,
                "score": i * 10,
                "body": body,
                "embedding": fp32,
                "i8_vec": i8_list,
                "bin_vec": bin_bytes,
                "dyn_tag": f"tag_{i % 5}",
            }
        )

    for start in range(0, len(rows), 400):
        rest_post(ep, "/v2/vectordb/entities/insert", {"collectionName": col, "data": rows[start : start + 400]}, tok)
    rest_post(ep, "/v2/vectordb/collections/flush", {"collectionName": col}, tok)

    # Delete id=10 and flush so a real StorageV3 Parquet tombstone is persisted!
    # Milvus default flush rate limiter is 0.1 req/s (1 flush per 10s).
    rest_post(ep, "/v2/vectordb/entities/delete", {"collectionName": col, "filter": "id == 10"}, tok)
    time.sleep(11)
    rest_post(ep, "/v2/vectordb/collections/flush", {"collectionName": col}, tok)

    print("=== [3/6] Waiting for Milvus 3.0 index builds & collection load ===")
    deadline = time.time() + 180
    printed_raw = False
    while time.time() < deadline:
        idx_names = ["idx_emb_hnsw", "idx_i8_hnsw", "idx_bin_flat", "idx_cat_inv"]
        all_ready = True
        states = {}
        for name in idx_names:
            resp = rest_post(
                ep,
                "/v2/vectordb/indexes/describe",
                {"collectionName": col, "indexName": name},
                tok,
            )
            info = (resp.get("data") or [{}])[0]
            if not printed_raw:
                print(f"  raw describe({name}): {json.dumps(info)}")
            st = info.get("indexState", "")
            # Go protobuf JSON omits zero-valued pendingIndexRows (omitempty), so default to 0.
            pending = int(info.get("pendingIndexRows", 0))
            indexed = int(info.get("indexedRows", 0))
            total = int(info.get("totalRows", 0))
            states[name] = f"{st}(indexed={indexed}/{total},pending={pending})"
            if st != "Finished" or pending != 0 or (total > 0 and indexed < total):
                all_ready = False
        printed_raw = True
        print("  index states:", states)
        if all_ready:
            break
        time.sleep(3)
    else:
        raise RuntimeError(f"Timed out waiting for Milvus indexes: {states}")

    # Wait for load state
    for _ in range(30):
        resp = rest_post(ep, "/v2/vectordb/collections/get_load_state", {"collectionName": col}, tok)
        if resp.get("data", {}).get("loadState") == "LoadStateLoaded":
            break
        time.sleep(2)

    print("=== [4/6] Creating real Milvus 3.0 Snapshot v6+ & inspecting MinIO S3 path ===")
    rest_post(ep, "/v2/vectordb/snapshots/create", {"collectionName": col, "snapshotName": snap_name}, tok)
    desc = rest_post(
        ep,
        "/v2/vectordb/snapshots/describe",
        {"collectionName": col, "snapshotName": snap_name},
        tok,
    )
    snap_data = desc.get("data", {})
    print("  snapshot describe:", json.dumps(snap_data, indent=2))
    s3_loc = snap_data.get("s3_location") or snap_data.get("s3Location") or ""
    if not s3_loc:
        raise RuntimeError(f"Missing s3_location in snapshot describe: {snap_data}")
    if s3_loc.startswith(("s3://", "s3a://", "minio://")):
        snap_uri = s3_loc
    else:
        snap_uri = f"s3://{args.s3_bucket}/{s3_loc.lstrip('/')}"
    print(f"  resolved snapshot S3 URI: {snap_uri}")

    s3_named = (
        f"s3_endpoint := '{args.s3_endpoint}', "
        f"s3_region := '{args.s3_region}', "
        f"s3_access_key := '{args.s3_access_key}', "
        f"s3_secret_key := '{args.s3_secret_key}', "
        f"s3_allow_http := true"
    )

    try:
        print("=== [5/6] Running DuckDB 2.0.1 live cold scan + snapshot + manifest + index inspection ===")
        snap_info = run_duckdb_json(
            args.ext, f"SELECT * FROM milvus_snapshot_info('{snap_uri}', {s3_named});"
        )
        print("  milvus_snapshot_info:", json.dumps(snap_info, indent=2))
        assert len(snap_info) >= 1, snap_info

        # Inspect ALL real Milvus 3.0 indexes (Snapshot OCF index_files + StorageV3 _index/_stats) on MinIO!
        m_info = run_duckdb_json(
            args.ext,
            f"SELECT * FROM milvus_index_info('{snap_uri}', {s3_named});",
        )
        print("  REAL Milvus 3.0 milvus_index_info:", json.dumps(m_info, indent=2))

        # Test A: milvus_live_scan (full RAII create -> pin -> describe -> parallel scan -> unpin -> drop)
        live_rows = run_duckdb_json(
            args.ext,
            f"""
            SELECT count(*) AS cnt,
                   sum(CASE WHEN id = 10 THEN 1 ELSE 0 END) AS deleted_cnt,
                   min(id) AS min_id,
                   max(id) AS max_id
            FROM milvus_live_scan(
                '{ep}', '{col}',
                token := '{tok}',
                {s3_named}
            );
            """,
        )
        print("  milvus_live_scan:", live_rows)
        assert int(live_rows[0]["cnt"]) == total_rows - 1, live_rows
        assert int(live_rows[0]["deleted_cnt"]) == 0, live_rows

        print("=== [6/6] Running in-process Knowhere (FP32/INT8/BIN1) + Tantivy BM25 + Hybrid RRF vs live Milvus REST v2! ===")
        q10 = qvec(10.0)
        q42_bin = qblob_u64(42)
        q17_i8 = qvec_i8(17)

        sql_all = f"""
        CREATE TEMP TABLE local_hnsw AS
          SELECT id, category, round(_distance, 4) AS dist, _index_used
          FROM milvus_vector_search('{snap_uri}', 'embedding', {q10}, top_k := 3, filter := 'category = ''even''', {s3_named});

        CREATE TEMP TABLE remote_hnsw AS
          SELECT rank, id, round(distance, 4) AS dist
          FROM milvus_search('{ep}', '{col}', {q10}, anns_field := 'embedding', top_k := 3, filter := 'category == "even"', token := '{tok}');

        CREATE TEMP TABLE local_i8 AS
          SELECT id, round(_distance, 4) AS dist, _index_used
          FROM milvus_vector_search_int8('{snap_uri}', 'i8_vec', {q17_i8}, top_k := 2, {s3_named});

        CREATE TEMP TABLE local_bin AS
          SELECT id, round(_distance, 4) AS dist, _index_used
          FROM milvus_vector_search_bytes('{snap_uri}', 'bin_vec', {q42_bin}, top_k := 2, {s3_named});

        SELECT json_object(
          'local_hnsw', (SELECT list(struct_pack(id := id, category := category, dist := dist, idx := _index_used)) FROM local_hnsw),
          'remote_hnsw', (SELECT list(struct_pack(rank := rank, id := id, dist := dist)) FROM remote_hnsw),
          'local_i8', (SELECT list(struct_pack(id := id, dist := dist, idx := _index_used)) FROM local_i8),
          'local_bin', (SELECT list(struct_pack(id := id, dist := dist, idx := _index_used)) FROM local_bin),
          'vec_stats', milvus_index_stats(),
          'text_stats', milvus_text_index_stats(),
          'pruning_stats', milvus_pruning_stats()
        ) AS payload;
        """
        out = run_duckdb_json(args.ext, sql_all)
        raw = out[0]["payload"]
        payload = raw if isinstance(raw, dict) else json.loads(raw)
        print("  LIVE MILVUS 3.0 COMPARISON PAYLOAD:", json.dumps(payload, indent=2))

        local_ids = [r["id"] for r in payload["local_hnsw"]]
        remote_ids = [int(r["id"]) for r in payload["remote_hnsw"]]
        assert 10 not in local_ids, payload["local_hnsw"]
        assert set(local_ids[:2]) == set(remote_ids[:2]), (local_ids, remote_ids)
        assert payload["local_i8"][0]["id"] == 17 and payload["local_i8"][0]["dist"] == 0.0, payload["local_i8"]
        assert payload["local_bin"][0]["id"] == 42 and payload["local_bin"][0]["dist"] == 0.0, payload["local_bin"]

        # If Milvus published _stats/text_index.*, also verify in-process Tantivy BM25 & Hybrid RRF!
        has_text_idx = any(r["index_type"] == "TANTIVY_BM25" for r in m_info)
        if has_text_idx:
            hyb_sql = f"""
            CREATE TEMP TABLE local_bm25 AS
              SELECT id, round(_score, 4) AS score, _index_used
              FROM milvus_text_search('{snap_uri}', 'body', 'milvus vortex hybrid', top_k := 3, {s3_named});
            CREATE TEMP TABLE local_hybrid AS
              SELECT id, category, round(_rrf_score, 6) AS rrf, round(_vector_distance, 4) AS vdist, round(_bm25_score, 4) AS bm25, _index_used
              FROM milvus_hybrid_search('{snap_uri}', 'embedding', {q10}, 'body', 'milvus vortex hybrid', top_k := 3, text_weight := 1.5, filter := 'category = ''even''', {s3_named});
            SELECT json_object(
              'bm25', (SELECT list(struct_pack(id := id, score := score, idx := _index_used)) FROM local_bm25),
              'hybrid', (SELECT list(struct_pack(id := id, category := category, rrf := rrf, vdist := vdist, bm25 := bm25, idx := _index_used)) FROM local_hybrid),
              'text_stats', milvus_text_index_stats(),
              'cache_stats', milvus_cache_stats()
            ) AS payload;
            """
            hout = run_duckdb_json(args.ext, hyb_sql)
            hraw = hout[0]["payload"]
            hpay = hraw if isinstance(hraw, dict) else json.loads(hraw)
            print("  LIVE MILVUS 3.0 TANTIVY BM25 + HYBRID RRF + T4 CACHE:", json.dumps(hpay, indent=2))
            assert hpay["bm25"][0]["id"] == 12, hpay["bm25"]
            assert hpay["hybrid"][0]["id"] == 12, hpay["hybrid"]
            cstats = dict(kv.split("=", 1) for kv in hpay["cache_stats"].split(","))
            assert cstats["t4_enabled"] == "true", cstats
            assert int(cstats["t4_instances"]) >= 1, cstats
            assert int(cstats["t4_fallbacks"]) == 0, cstats

            # Also verify native FDAP SQL engine (`milvus-sql` DataFusion 53) against the REAL Milvus 3.0 snapshot + live URI!
            milvus_sql_bin = "/out/milvus-sql"
            if os.path.exists(milvus_sql_bin):
                print("=== [7/7] Running native FDAP SQL (`milvus-sql` DataFusion 53) against REAL Milvus 3.0! ===")
                q10_arr = "[" + ", ".join(f"{10.0 + d * 0.05:.4f}" for d in range(16)) + "]"
                milvus_uri = ep.replace("http://", "milvus://").replace("https://", "milvus+https://") + f"/default/{col}"
                fdap_sql = f"""
                CREATE ANALYZER live_syn (
                    TOKENIZER = 'standard',
                    FILTERS = ['lowercase'],
                    SYNONYMS = ['vortexdb => vortex']
                );
                CREATE EXTERNAL TABLE live_docs
                STORED AS MILVUS
                LOCATION '{snap_uri}'
                OPTIONS (
                    's3_endpoint' '{args.s3_endpoint}',
                    's3_region' '{args.s3_region}',
                    's3_access_key' '{args.s3_access_key}',
                    's3_secret_key' '{args.s3_secret_key}',
                    's3_allow_http' 'true'
                );
                CREATE EXTERNAL TABLE live_col
                STORED AS MILVUS
                LOCATION '{milvus_uri}'
                OPTIONS (
                    'token' '{tok}',
                    's3_endpoint' '{args.s3_endpoint}',
                    's3_region' '{args.s3_region}',
                    's3_access_key' '{args.s3_access_key}',
                    's3_secret_key' '{args.s3_secret_key}',
                    's3_allow_http' 'true'
                );
                SELECT COUNT(*) AS live_cnt FROM live_col;
                SELECT id, category, vector_distance(embedding, {q10_arr}) AS dist
                FROM live_docs
                WHERE category = 'even'
                ORDER BY dist ASC
                LIMIT 3;
                SELECT id, bm25_score(body, 'vortexdb hybrid', 'live_syn') AS score
                FROM live_docs
                WHERE text_match(body, 'vortexdb hybrid', 'live_syn')
                ORDER BY score DESC
                LIMIT 3;
                SELECT id, category,
                       rrf_score(
                           vector_distance(embedding, {q10_arr}),
                           bm25_score(body, 'milvus vortex hybrid'),
                           60.0
                       ) AS score
                FROM live_docs
                WHERE category = 'even'
                ORDER BY score DESC
                LIMIT 3;
                SELECT milvus_cache_stats(), milvus_index_stats(), milvus_text_index_stats();
                """
                res = subprocess.run([milvus_sql_bin, "-c", fdap_sql], capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"milvus-sql live verification failed:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
                print(res.stdout)
                assert str(total_rows - 1) in res.stdout, res.stdout
                assert "| 12 " in res.stdout, res.stdout
                print("[PASS] Native FDAP SQL (`milvus-sql`) verified 100% live against real Milvus 3.0!")

                # [8/8] Full Read-Write + Non-Snapshot Real-Time Growing Visibility E2E!
                print("=== [8/8] Verifying Native SQL Read-Write (ATTACH/CREATE/INSERT/UPSERT/LIVE ANN/DELETE — ZERO Snapshot!) ===")
                attach_uri = ep.replace("http://", "milvus://").replace("https://", "milvus+https://") + "/default"
                rw_sql = f"""
                ATTACH '{attach_uri}' AS prod (TOKEN = '{tok}');
                DROP TABLE IF EXISTS prod.sql_rw_e2e;
                CREATE TABLE prod.sql_rw_e2e (
                    id BIGINT PRIMARY KEY,
                    category VARCHAR,
                    score BIGINT,
                    body TEXT,
                    embedding FLOAT[4]
                );
                INSERT INTO prod.sql_rw_e2e (id, category, score, body, embedding)
                VALUES
                    (1, 'infra', 100, 'growing row one', [1.0, 0.0, 0.0, 0.0]),
                    (2, 'ai',    200, 'growing row two', [0.0, 1.0, 0.0, 0.0]);
                SELECT id, category, score, body FROM prod.sql_rw_e2e WHERE category = 'infra' ORDER BY id;
                UPSERT INTO prod.sql_rw_e2e (id, category, score, body, embedding)
                VALUES (1, 'infra', 999, 'upserted row one', [1.0, 0.0, 0.0, 0.0]);
                SELECT id, score, body FROM prod.sql_rw_e2e WHERE id = 1;
                SELECT id, category, vector_distance(embedding, [0.0, 1.0, 0.0, 0.0]) AS dist
                FROM prod.sql_rw_e2e
                ORDER BY dist ASC
                LIMIT 1;
                DELETE FROM prod.sql_rw_e2e WHERE id = 1;
                SELECT COUNT(*) AS remaining FROM prod.sql_rw_e2e;
                """
                rw_res = subprocess.run([milvus_sql_bin, "-c", rw_sql], capture_output=True, text=True)
                if rw_res.returncode != 0:
                    raise RuntimeError(f"milvus-sql live read-write failed:\nSTDERR:\n{rw_res.stderr}\nSTDOUT:\n{rw_res.stdout}")
                print(rw_res.stdout)
                assert "growing row one" in rw_res.stdout, rw_res.stdout
                assert "upserted row one" in rw_res.stdout and "999" in rw_res.stdout, rw_res.stdout
                assert "| 2  | ai " in rw_res.stdout or "| 2 | ai " in rw_res.stdout, rw_res.stdout

                # Also verify DuckDB real-time non-snapshot CRUD (milvus_insert / milvus_live_query / milvus_delete)
                ddb_rw_sql = f"""
                CALL milvus_insert('{ep}', 'sql_rw_e2e', '[{{"id": 3, "category": "duckdb", "score": 300, "body": "written from duckdb", "embedding": [0.0, 0.0, 1.0, 0.0]}}]', token := '{tok}');
                SELECT id, category, score, body FROM milvus_live_query('{ep}', 'sql_rw_e2e', filter := 'id == 3', token := '{tok}');
                """
                ddb_rw_cmd = ["duckdb", "-unsigned", "-json", "-c", f"LOAD '{args.ext}'; {ddb_rw_sql}"]
                ddb_rw_proc = subprocess.run(ddb_rw_cmd, capture_output=True, text=True)
                if ddb_rw_proc.returncode != 0:
                    raise RuntimeError(f"DuckDB live CRUD failed:\nSTDERR:\n{ddb_rw_proc.stderr}\nSTDOUT:\n{ddb_rw_proc.stdout}")
                dec = json.JSONDecoder()
                idx = 0
                last_json = []
                out_str = ddb_rw_proc.stdout.strip()
                while idx < len(out_str):
                    while idx < len(out_str) and out_str[idx].isspace():
                        idx += 1
                    if idx >= len(out_str):
                        break
                    last_json, idx = dec.raw_decode(out_str, idx)
                print("  DuckDB live CRUD read-back:", last_json)
                assert len(last_json) == 1 and last_json[0]["id"] == 3 and last_json[0]["score"] == 300, last_json

                # Clean up sql_rw_e2e via native SQL DROP TABLE
                cleanup_res = subprocess.run(
                    [milvus_sql_bin, "-c", f"ATTACH '{attach_uri}' AS prod (TOKEN = '{tok}'); DROP TABLE IF EXISTS prod.sql_rw_e2e;"],
                    capture_output=True, text=True,
                )
                assert cleanup_res.returncode == 0, cleanup_res.stderr
                print("[PASS] Full Read-Write + Non-Snapshot Real-Time Growing E2E succeeded on both milvus-sql and DuckDB!")

                # [9/9] Direct Milvus bucket + rootPath storage reading (ZERO Snapshot creation!)
                print("=== [9/9] Verifying Direct bucket + rootPath Storage Read (ZERO Snapshot!) ===")
                root_uri = f"s3://{args.s3_bucket}/files"
                # 1) DuckDB: milvus_storage_collections + milvus_storage_scan directly from s3://<bucket>/files
                ddb_storage_cols = run_duckdb_json(
                    args.ext,
                    f"""
                    SELECT * FROM milvus_storage_collections(
                        '{root_uri}',
                        milvus_endpoint := '{ep}',
                        token := '{tok}',
                        {s3_named}
                    );
                    """,
                )
                print("  DuckDB milvus_storage_collections:", ddb_storage_cols)
                matched_cols = [
                    c
                    for c in ddb_storage_cols
                    if c["collection_name"] == col and c["schema_source"] == "milvus_metadata"
                ]
                assert len(matched_cols) == 1 and int(matched_cols[0]["segment_count"]) >= 1, ddb_storage_cols

                ddb_storage_cnt = run_duckdb_json(
                    args.ext,
                    f"""
                    SELECT count(*) AS cnt,
                           sum(CASE WHEN id = 10 THEN 1 ELSE 0 END) AS deleted_cnt
                    FROM milvus_storage_scan(
                        '{root_uri}',
                        collection := '{col}',
                        milvus_endpoint := '{ep}',
                        token := '{tok}',
                        {s3_named}
                    );
                    """,
                )
                print("  DuckDB milvus_storage_scan:", ddb_storage_cnt)
                assert int(ddb_storage_cnt[0]["cnt"]) == total_rows - 1, ddb_storage_cnt
                assert int(ddb_storage_cnt[0]["deleted_cnt"]) == 0, ddb_storage_cnt

                # 2) milvus-sql: ATTACH STORAGE 's3://<bucket>/files' AS lake (...) -> SELECT + BM25 + Vector ANN!
                storage_sql = f"""
                ATTACH STORAGE '{root_uri}' AS lake (
                    MILVUS_ENDPOINT = '{ep}',
                    TOKEN = '{tok}',
                    S3_ENDPOINT = '{args.s3_endpoint}',
                    S3_REGION = '{args.s3_region}',
                    S3_ACCESS_KEY = '{args.s3_access_key}',
                    S3_SECRET_KEY = '{args.s3_secret_key}',
                    S3_ALLOW_HTTP = true
                );
                SELECT COUNT(*) AS storage_cnt FROM lake.{col};
                SELECT id, category, vector_distance(embedding, {q10_arr}) AS dist
                FROM lake.{col}
                WHERE category = 'even'
                ORDER BY dist ASC
                LIMIT 3;
                SELECT id, bm25_score(body, 'milvus vortex hybrid') AS score
                FROM lake.{col}
                WHERE text_match(body, 'milvus vortex hybrid')
                ORDER BY score DESC
                LIMIT 3;
                """
                st_res = subprocess.run([milvus_sql_bin, "-c", storage_sql], capture_output=True, text=True)
                if st_res.returncode != 0:
                    raise RuntimeError(f"milvus-sql ATTACH STORAGE failed:\nSTDERR:\n{st_res.stderr}\nSTDOUT:\n{st_res.stdout}")
                print(st_res.stdout)
                assert str(total_rows - 1) in st_res.stdout, st_res.stdout
                assert "| 12 " in st_res.stdout, st_res.stdout
                print("[PASS] Direct bucket + rootPath Storage Read verified 100% live (DuckDB + milvus-sql, ZERO Snapshot)!")

                # [10/10] Direct Milvus etcd MetaStore + MinIO S3 (ZERO Milvus Proxy, ZERO Snapshot, WITH Knowhere HNSW + Tantivy!)
                if args.etcd_endpoints.strip():
                    print("=== [10/10] Verifying Direct etcd MetaStore + S3 Read (ZERO Proxy, ZERO Snapshot!) ===")
                    etcd_ep = args.etcd_endpoints.strip()
                    ddb_etcd_cols = run_duckdb_json(
                        args.ext,
                        f"""
                        SELECT * FROM milvus_storage_collections(
                            '{root_uri}',
                            etcd_endpoints := '{etcd_ep}',
                            {s3_named}
                        );
                        """,
                    )
                    print("  DuckDB milvus_storage_collections (etcd):", ddb_etcd_cols)
                    etcd_matched = [c for c in ddb_etcd_cols if c["collection_name"] == col]
                    assert len(etcd_matched) == 1 and etcd_matched[0]["schema_source"] == "etcd_metadata", ddb_etcd_cols

                    ddb_etcd_cnt = run_duckdb_json(
                        args.ext,
                        f"""
                        SELECT count(*) AS cnt,
                               sum(CASE WHEN id = 10 THEN 1 ELSE 0 END) AS deleted_cnt
                        FROM milvus_storage_scan(
                            '{root_uri}',
                            collection := '{col}',
                            etcd_endpoints := '{etcd_ep}',
                            {s3_named}
                        );
                        """,
                    )
                    print("  DuckDB milvus_storage_scan (etcd):", ddb_etcd_cnt)
                    assert int(ddb_etcd_cnt[0]["cnt"]) == total_rows - 1, ddb_etcd_cnt
                    assert int(ddb_etcd_cnt[0]["deleted_cnt"]) == 0, ddb_etcd_cnt

                    # milvus-sql ATTACH STORAGE with LAZY = true + WARMUP TABLE + REFRESH STORAGE using ONLY etcd + S3 (NO MILVUS_ENDPOINT!)
                    etcd_sql = f"""
                    ATTACH STORAGE '{root_uri}' AS etcd_lake (
                        ETCD_ENDPOINTS = '{etcd_ep}',
                        LAZY = true,
                        S3_ENDPOINT = '{args.s3_endpoint}',
                        S3_REGION = '{args.s3_region}',
                        S3_ACCESS_KEY = '{args.s3_access_key}',
                        S3_SECRET_KEY = '{args.s3_secret_key}',
                        S3_ALLOW_HTTP = true
                    );
                    WARMUP TABLE etcd_lake.{col};
                    REFRESH STORAGE etcd_lake;
                    SELECT COUNT(*) AS etcd_cnt FROM etcd_lake.{col};
                    SELECT id, category, vector_distance(embedding, {q10_arr}) AS dist
                    FROM etcd_lake.{col}
                    WHERE category = 'even'
                    ORDER BY dist ASC
                    LIMIT 3;
                    SELECT id, bm25_score(body, 'milvus vortex hybrid') AS score
                    FROM etcd_lake.{col}
                    WHERE text_match(body, 'milvus vortex hybrid')
                    ORDER BY score DESC
                    LIMIT 3;
                    SELECT milvus_index_stats(), milvus_text_index_stats();
                    """
                    et_res = subprocess.run([milvus_sql_bin, "-c", etcd_sql], capture_output=True, text=True)
                    if et_res.returncode != 0:
                        raise RuntimeError(f"milvus-sql etcd ATTACH STORAGE failed:\nSTDERR:\n{et_res.stderr}\nSTDOUT:\n{et_res.stdout}")
                    print(et_res.stdout)
                    assert str(total_rows - 1) in et_res.stdout, et_res.stdout
                    assert "| 12 " in et_res.stdout, et_res.stdout
                    assert '"indexed_searches":1' in et_res.stdout or '"indexed_searches":2' in et_res.stdout, et_res.stdout
                    assert '"bruteforce_fallbacks":0' in et_res.stdout, et_res.stdout
                    assert '"cache_hits":1' in et_res.stdout or '"cache_hits":2' in et_res.stdout, et_res.stdout

                    # Also verify declarative server.toml + HTTP /healthz, /readyz, Prometheus /metrics!
                    toml_path = "/tmp/live_milvus_sql_server.toml"
                    with open(toml_path, "w") as tf:
                        tf.write(f"""
[server]
listen = "127.0.0.1:15051"
admin_listen = "127.0.0.1:19091"
read_only = true
auth_token = "live-test-token"
audit_log = true

[limits]
max_memory_mb = 512
max_concurrent_queries = 16
query_timeout_secs = 60

[cache]
metadata_ttl_secs = 30
lazy_table_evict_secs = 300
background_sweep_secs = 60

[[storage]]
alias = "lake"
uri = "{root_uri}"
etcd_endpoints = "{etcd_ep}"
lazy = true
warmup_tables = ["{col}"]
s3_endpoint = "{args.s3_endpoint}"
s3_region = "{args.s3_region}"
s3_access_key = "{args.s3_access_key}"
s3_secret_key = "{args.s3_secret_key}"
s3_allow_http = true
""")
                    srv = subprocess.Popen(
                        [milvus_sql_bin, "serve", "--config", toml_path],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    try:
                        ready_body = None
                        for _ in range(40):
                            try:
                                with urllib.request.urlopen("http://127.0.0.1:19091/readyz", timeout=2) as r:
                                    body = r.read().decode()
                                    if '"ready"' in body:
                                        ready_body = body
                                        break
                            except Exception:
                                time.sleep(0.25)
                        assert ready_body is not None, f"server /readyz never became ready; poll={srv.poll()}"
                        print("  Server /readyz:", ready_body.strip())
                        with urllib.request.urlopen("http://127.0.0.1:19091/metrics", timeout=3) as r:
                            metrics_body = r.read().decode()
                        assert "milvus_sql_storage_mounts 1" in metrics_body, metrics_body
                        assert "milvus_sql_warmups_total 1" in metrics_body, metrics_body
                        assert "milvus_t4_remote_reads_total" in metrics_body, metrics_body
                        assert "milvus_cold_ivf_searches_total" in metrics_body, metrics_body
                        print("  Server /metrics verified (storage_mounts=1, warmups_total=1, t4, knowhere & cold_ivf metrics exported)!")
                    finally:
                        srv.terminate()
                        try:
                            srv.wait(timeout=5)
                        except Exception:
                            srv.kill()
                    print("[PASS] Direct etcd MetaStore + S3 + Serverless server.toml / LAZY / WARMUP / Prometheus verified 100% live!")

                    # [11/11] Live 2-RTT / 3-RTT Cold IVF Range-Read (IVF_FLAT + IVF_SQ8 + IVF_RABITQ + IVF_RABITQ Refine)
                    # via Direct etcd MetaStore + S3 (ZERO Proxy, ZERO Snapshot!)
                    print("=== [11/11] Verifying 2-RTT / 3-RTT Cold IVF Range-Read (IVF_FLAT + IVF_SQ8 + IVF_RABITQ + Refine) via Direct etcd + S3! ===")
                    ivf_col = "duckdb_v3_cold_ivf_e2e"
                    try:
                        try:
                            rest_post(ep, "/v2/vectordb/collections/drop", {"collectionName": ivf_col}, tok)
                        except Exception:
                            pass
                        rest_post(
                            ep,
                            "/v2/vectordb/collections/create",
                            {
                                "collectionName": ivf_col,
                                "schema": {
                                    "autoId": False,
                                    "enableDynamicField": False,
                                    "fields": [
                                        {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                                        {"fieldName": "cluster_id", "dataType": "Int64"},
                                        {
                                            "fieldName": "emb_flat",
                                            "dataType": "FloatVector",
                                            "elementTypeParams": {"dim": "32"},
                                        },
                                        {
                                            "fieldName": "emb_sq8",
                                            "dataType": "FloatVector",
                                            "elementTypeParams": {"dim": "32"},
                                        },
                                        {
                                            "fieldName": "emb_rbq",
                                            "dataType": "FloatVector",
                                            "elementTypeParams": {"dim": "64"},
                                        },
                                        {
                                            "fieldName": "emb_rbq_rf",
                                            "dataType": "FloatVector",
                                            "elementTypeParams": {"dim": "64"},
                                        },
                                    ],
                                },
                                "indexParams": [
                                    {
                                        "fieldName": "emb_flat",
                                        "indexName": "idx_ivf_flat",
                                        "metricType": "L2",
                                        "indexType": "IVF_FLAT",
                                        "params": {"nlist": 16},
                                    },
                                    {
                                        "fieldName": "emb_sq8",
                                        "indexName": "idx_ivf_sq8",
                                        "metricType": "COSINE",
                                        "indexType": "IVF_SQ8",
                                        "params": {"nlist": 16},
                                    },
                                    {
                                        "fieldName": "emb_rbq",
                                        "indexName": "idx_ivf_rbq",
                                        "metricType": "L2",
                                        "indexType": "IVF_RABITQ",
                                        "params": {"nlist": 16, "refine": False},
                                    },
                                    {
                                        "fieldName": "emb_rbq_rf",
                                        "indexName": "idx_ivf_rbq_rf",
                                        "metricType": "COSINE",
                                        "indexType": "IVF_RABITQ",
                                        "params": {"nlist": 16, "refine": True, "refine_type": "SQ8"},
                                    },
                                ],
                            },
                            tok,
                        )

                        def make_flat_vec(row_id: int):
                            c = row_id % 16
                            sub = (row_id // 16) * 0.01
                            return [
                                round((10.0 if (d // 2) == c else 0.0) + sub + d * 0.001, 5)
                                for d in range(32)
                            ]

                        def make_sq8_vec(row_id: int):
                            c = row_id % 16
                            sub = (row_id // 16) * 0.004
                            return [
                                round((10.0 if (d // 2) == c else 0.2) + sub + d * 0.001, 5)
                                for d in range(32)
                            ]

                        def make_rbq_vec(row_id: int):
                            c = row_id % 16
                            sub = (row_id // 16) * 0.012
                            return [
                                round((10.0 if (d // 4) == c else 0.3) + sub + ((row_id * 7 + d * 13) % 31) * 0.002, 5)
                                for d in range(64)
                            ]

                        ivf_total = 1200  # >= 1024 so Milvus builds real Faiss IVF_FLAT/SQ8/RABITQ files
                        for start in range(0, ivf_total, 400):
                            batch = [
                                {
                                    "id": i,
                                    "cluster_id": i % 16,
                                    "emb_flat": make_flat_vec(i),
                                    "emb_sq8": make_sq8_vec(i),
                                    "emb_rbq": make_rbq_vec(i),
                                    "emb_rbq_rf": make_rbq_vec(i),
                                }
                                for i in range(start, min(start + 400, ivf_total))
                            ]
                            rest_post(ep, "/v2/vectordb/entities/insert", {"collectionName": ivf_col, "data": batch}, tok)

                        rest_post(ep, "/v2/vectordb/collections/flush", {"collectionName": ivf_col}, tok)
                        for idx_name in ("idx_ivf_flat", "idx_ivf_sq8", "idx_ivf_rbq", "idx_ivf_rbq_rf"):
                            for attempt in range(60):
                                desc = rest_post(
                                    ep,
                                    "/v2/vectordb/indexes/describe",
                                    {"collectionName": ivf_col, "indexName": idx_name},
                                    tok,
                                )
                                infos = desc.get("data") or []
                                if (
                                    infos
                                    and infos[0].get("indexState") == "Finished"
                                    and int(infos[0].get("indexedRows", 0)) >= ivf_total
                                ):
                                    print(f"  Index {idx_name} Finished ({infos[0].get('indexedRows')} rows)")
                                    break
                                time.sleep(1.5)
                            else:
                                raise RuntimeError(f"Index {idx_name} did not finish in time: {desc}")

                        q_flat_42 = "[" + ", ".join(str(x) for x in make_flat_vec(42)) + "]"
                        q_sq8_42 = "[" + ", ".join(str(x) for x in make_sq8_vec(42)) + "]"
                        q_rbq_42 = "[" + ", ".join(str(x) for x in make_rbq_vec(42)) + "]"

                        cold_ivf_sql = f"""
                        ATTACH STORAGE '{root_uri}' AS ivf_lake (
                            ETCD_ENDPOINTS = '{etcd_ep}',
                            LAZY = true,
                            S3_ENDPOINT = '{args.s3_endpoint}',
                            S3_REGION = '{args.s3_region}',
                            S3_ACCESS_KEY = '{args.s3_access_key}',
                            S3_SECRET_KEY = '{args.s3_secret_key}',
                            S3_ALLOW_HTTP = true
                        );
                        SELECT COUNT(*) AS ivf_cnt FROM ivf_lake.{ivf_col};
                        SELECT id, cluster_id, vector_distance(emb_flat, {q_flat_42}) AS dist
                        FROM ivf_lake.{ivf_col}
                        ORDER BY dist ASC
                        LIMIT 5;
                        SELECT id, cluster_id, vector_distance(emb_sq8, {q_sq8_42}) AS sim
                        FROM ivf_lake.{ivf_col}
                        ORDER BY sim DESC
                        LIMIT 5;
                        SELECT id, cluster_id, vector_distance(emb_rbq, {q_rbq_42}) AS rbq_dist
                        FROM ivf_lake.{ivf_col}
                        ORDER BY rbq_dist ASC
                        LIMIT 5;
                        SELECT id, cluster_id, vector_distance(emb_rbq_rf, {q_rbq_42}) AS rbq_rf_sim
                        FROM ivf_lake.{ivf_col}
                        ORDER BY rbq_rf_sim DESC
                        LIMIT 5;
                        SELECT milvus_index_stats() AS stats;
                        """
                        ivf_res = subprocess.run([milvus_sql_bin, "-c", cold_ivf_sql], capture_output=True, text=True)
                        if ivf_res.returncode != 0:
                            raise RuntimeError(
                                f"milvus-sql 2-RTT/3-RTT Cold IVF E2E failed:\nSTDERR:\n{ivf_res.stderr}\nSTDOUT:\n{ivf_res.stdout}"
                            )
                        print(ivf_res.stdout)
                        assert f"| {ivf_total} " in ivf_res.stdout, ivf_res.stdout
                        assert "| 42 " in ivf_res.stdout, ivf_res.stdout
                        # Extract JSON stats from output and verify all 4 Cold IVF queries (FLAT/SQ8/RABITQ/RABITQ+Refine) ran & saved > 50% I/O!
                        stats_json = None
                        for line in ivf_res.stdout.splitlines():
                            if "cold_ivf_searches" in line:
                                s_idx = line.find("{")
                                e_idx = line.rfind("}")
                                if s_idx >= 0 and e_idx > s_idx:
                                    stats_json = json.loads(line[s_idx : e_idx + 1])
                                    break
                        assert stats_json is not None, ivf_res.stdout
                        print("  LIVE 2-RTT/3-RTT Cold IVF Stats:", json.dumps(stats_json, indent=2))
                        assert stats_json["cold_ivf_searches"] >= 4, stats_json
                        assert stats_json["bruteforce_fallbacks"] == 0, stats_json
                        assert stats_json["cold_ivf_bytes_read"] > 0, stats_json
                        assert stats_json["cold_ivf_bytes_saved"] > stats_json["cold_ivf_bytes_read"], stats_json
                        total_ivf = stats_json["cold_ivf_bytes_read"] + stats_json["cold_ivf_bytes_saved"]
                        saved_pct = 100.0 * stats_json["cold_ivf_bytes_saved"] / total_ivf
                        print(
                            f"[PASS] Live 2-RTT/3-RTT Cold IVF (IVF_FLAT + IVF_SQ8 + IVF_RABITQ + Refine) verified! "
                            f"bytes_read={stats_json['cold_ivf_bytes_read']} / {total_ivf} "
                            f"(saved {saved_pct:.1f}% I/O via Range GETs!)"
                        )
                    finally:
                        try:
                            rest_post(ep, "/v2/vectordb/collections/drop", {"collectionName": ivf_col}, tok)
                        except Exception:
                            pass
            assert int(cstats["t4_remote_reads"]) > 0, cstats
            assert int(cstats["t4_mem_hits"]) > 0, cstats
            assert int(cstats["tantivy_zero_unpack_opens"]) >= 2, cstats
        else:
            print("  [NOTE] Segment manifest did not expose _stats/text_index.* yet (skipping live Tantivy assertion)")

        print("[PASS] LIVE MILVUS 3.0 E2E VERIFICATION SUCCEEDED!")
    finally:
        try:
            rest_post(ep, "/v2/vectordb/snapshots/drop", {"collectionName": col, "snapshotName": snap_name}, tok)
        except Exception:
            pass


if __name__ == "__main__":
    main()
