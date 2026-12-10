#!/usr/bin/env python3
"""Remote-ready 768-D Benchmark for Milvus 3.0 Cold-Tier Vector Search (`milvus-sql`).

Compares 2-RTT / 3-RTT Cold IVF Range-Read (`MILVUS_DUCKDB_COLD_IVF=1`) against
traditional full Knowhere index downloads (`MILVUS_DUCKDB_COLD_IVF=0`) and `HNSW`
directly over Milvus 3.0 etcd MetaStore + S3/MinIO (ZERO Proxy query traffic, ZERO Snapshots):

  1. Cold S3 query latency (fresh process + empty t4 cache)
  2. Warm NVMe query latency (fresh process reusing persisted t4 disk blocks)
  3. Hot in-process P50 / P95 latency (L1 Header LRU + t4 RAM across N queries)
  4. Exact S3 bytes read & % I/O saved per query
  5. Peak RSS memory (Linux VmHWM MiB)
  6. Exact Recall@10 vs FLAT ground truth
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def rest_post(endpoint: str, path: str, payload: dict, token: str, timeout: int = 120) -> dict:
    url = endpoint.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"POST {url} HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from e
    if data.get("code", 0) != 0:
        raise RuntimeError(f"POST {url} failed: {data}")
    return data


def generate_clustered_vectors(n: int, dim: int, n_clusters: int, seed: int = 42):
    """Generate realistic clustered unit-scale vectors with fast pure-Python math."""
    rng = random.Random(seed)
    # Orthogonal-ish cluster centers in R^dim
    centers = []
    block = max(1, dim // n_clusters)
    for c in range(n_clusters):
        v = [rng.gauss(0.0, 0.25) for _ in range(dim)]
        start = (c * block) % dim
        for k in range(block):
            v[(start + k) % dim] += 2.5
        centers.append(v)

    # Pre-generate 256 small noise templates to avoid 23M Python rng.gauss() calls
    noise_pool = [[rng.gauss(0.0, 0.12) for _ in range(dim)] for _ in range(256)]

    vecs = []
    for i in range(n):
        c = centers[i % n_clusters]
        n1 = noise_pool[(i * 13 + 7) & 255]
        n2 = noise_pool[(i * 29 + 19) & 255]
        scale = 0.7 + ((i * 17) % 11) * 0.05
        vecs.append([round(c[d] + scale * n1[d] + 0.35 * n2[d], 4) for d in range(dim)])
    return vecs


def fmt_vec_sql(v) -> str:
    return "[" + ",".join(f"{x:.4f}" for x in v) + "]"


def parse_milvus_sql_output(stdout: str, stderr: str):
    """Parse --timing stderr lines and Arrow pretty-printed IDs + stats JSON from stdout."""
    timings = {}
    peak_rss_kb = 0
    for line in stderr.splitlines():
        m = re.search(r"stmt_idx=(\d+)\s+elapsed_ms=([0-9.]+)\s+rows=(\d+)", line)
        if m:
            timings[int(m.group(1))] = (float(m.group(2)), int(m.group(3)))
        m2 = re.search(r"peak_rss_kb=(\d+)", line)
        if m2:
            peak_rss_kb = int(m2.group(1))

    # Extract tables of `| id | dist |` in order + last milvus_index_stats JSON
    tables = []
    cur_ids = None
    stats_json = None
    cache_stats = None
    for line in stdout.splitlines():
        if "cold_ivf_searches" in line:
            s, e = line.find("{"), line.rfind("}")
            if s >= 0 and e > s:
                stats_json = json.loads(line[s : e + 1])
            continue
        if "t4_enabled" in line:
            s, e = line.find("{"), line.rfind("}")
            if s >= 0 and e > s:
                cache_stats = json.loads(line[s : e + 1])
            else:
                m = re.search(r"(t4_enabled=[^\s|]+)", line)
                if m:
                    cache_stats = dict(kv.split("=", 1) for kv in m.group(1).split(",") if "=" in kv)
            continue
        if re.match(r"^\|\s*id\s*\|\s*dist\s*\|$", line.strip()):
            if cur_ids is not None:
                tables.append(cur_ids)
            cur_ids = []
            continue
        if cur_ids is not None:
            m = re.match(r"^\|\s*(\d+)\s*\|\s*[-0-9.eE+]+\s*\|$", line.strip())
            if m:
                cur_ids.append(int(m.group(1)))
    if cur_ids is not None:
        tables.append(cur_ids)

    return timings, peak_rss_kb, tables, stats_json, cache_stats


def run_sql_session(bin_path: str, sql_text: str, env_overrides: dict):
    env = os.environ.copy()
    env.update(env_overrides)
    with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False) as tf:
        tf.write(sql_text)
        sql_path = tf.name
    try:
        res = subprocess.run(
            [bin_path, "--timing", "-f", sql_path],
            capture_output=True,
            text=True,
            env=env,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"milvus-sql failed (rc={res.returncode}):\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout[:2000]}"
            )
        return parse_milvus_sql_output(res.stdout, res.stderr)
    finally:
        try:
            os.unlink(sql_path)
        except OSError:
            pass


def percentile(values, p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def wait_index_finished(ep: str, col: str, idx_name: str, expected_rows: int, tok: str):
    t0 = time.time()
    for attempt in range(900):
        desc = rest_post(
            ep,
            "/v2/vectordb/indexes/describe",
            {"collectionName": col, "indexName": idx_name},
            tok,
        )
        infos = desc.get("data") or []
        if infos:
            state = infos[0].get("indexState", "")
            indexed = int(infos[0].get("indexedRows", 0))
            if state == "Finished" and indexed >= expected_rows:
                return
            if state == "Failed":
                raise RuntimeError(f"Index {idx_name} failed: {infos[0]}")
            if attempt > 0 and attempt % 10 == 0:
                print(
                    f"    Index {idx_name}: state={state} indexedRows={indexed:,}/{expected_rows:,} ({time.time() - t0:.0f}s)"
                )
        time.sleep(2.0)
    raise RuntimeError(f"Index {idx_name} did not finish within timeout")


def wait_import_completed(ep: str, job_id: str, tok: str):
    t0 = time.time()
    for attempt in range(750):
        desc = rest_post(
            ep,
            "/v2/vectordb/jobs/import/describe",
            {"jobId": job_id},
            tok,
        )
        data = desc.get("data") or {}
        state = data.get("state", "")
        progress = data.get("progress", 0)
        if state == "Completed":
            print(f"  BulkImport job {job_id} Completed (100%, importedRows={data.get('totalRows', '?')})")
            return
        if state == "Failed":
            raise RuntimeError(f"BulkImport job {job_id} Failed: {data}")
        if attempt % 5 == 0:
            print(f"    BulkImport job {job_id}: state={state} progress={progress}% ({time.time() - t0:.0f}s)")
        time.sleep(2.0)
    raise RuntimeError(f"BulkImport job {job_id} timed out")


def main():
    ap = argparse.ArgumentParser(description="Benchmark Milvus 3.0 2-RTT/3-RTT Cold IVF vs Full Load")
    ap.add_argument("--milvus-sql", default="/out/milvus-sql")
    ap.add_argument("--gen-parquet-bin", default="/out/gen_bench_parquet")
    ap.add_argument("--milvus-endpoint", required=True)
    ap.add_argument("--token", default="root:Milvus")
    ap.add_argument("--s3-endpoint", required=True)
    ap.add_argument("--s3-bucket", required=True)
    ap.add_argument("--s3-region", default="us-east-1")
    ap.add_argument("--s3-access-key", default="minioadmin")
    ap.add_argument("--s3-secret-key", default="minioadmin")
    ap.add_argument("--etcd-endpoints", required=True)
    ap.add_argument("--rows", type=int, default=50000)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--nlist", type=int, default=256)
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--shard-rows", type=int, default=100000)
    ap.add_argument("--l1-vector-mb", type=int, default=4096)
    ap.add_argument("--l1-cold-ivf-mb", type=int, default=512)
    ap.add_argument("--t4-mem-mb", type=int, default=256)
    ap.add_argument("--t4-disk-mb", type=int, default=4096)
    ap.add_argument("--skip-hnsw", action="store_true")
    ap.add_argument(
        "--indexes",
        default="",
        help="Optional comma-separated substring filter on index labels (e.g. 'IVF_FLAT,SQ8 Refine')",
    )
    ap.add_argument("--collection", default="bench_cold_ivf_768d")
    args = ap.parse_args()

    ep = args.milvus_endpoint
    tok = args.token
    col = args.collection
    root_uri = f"s3://{args.s3_bucket}/files"
    idx_name = "idx_bench_vec"
    import_s3_key = f"bench_import/{col}/data.parquet"
    queries_json_path = f"/tmp/{col}_queries.json"
    shards_json_path = f"/tmp/{col}_shards.json"
    num_shards = max(1, (args.rows + args.shard_rows - 1) // args.shard_rows)
    shards_cleaned = False

    def cleanup_s3_shards():
        nonlocal shards_cleaned
        if shards_cleaned:
            return
        shards_cleaned = True
        subprocess.run(
            [
                args.gen_parquet_bin,
                "--delete",
                "--s3-endpoint", args.s3_endpoint,
                "--s3-bucket", args.s3_bucket,
                "--s3-key", import_s3_key,
                "--shards", str(num_shards),
                "--s3-access-key", args.s3_access_key,
                "--s3-secret-key", args.s3_secret_key,
                "--s3-region", args.s3_region,
            ],
            check=False,
        )

    print(
        f"=== Generating & uploading {args.rows:,} x {args.dim}-D Parquet ({num_shards} shard(s)) + exact Top-{args.top_k} ground truth ==="
    )
    gen_cmd = [
        args.gen_parquet_bin,
        "--rows", str(args.rows),
        "--dim", str(args.dim),
        "--clusters", str(args.nlist),
        "--queries", str(args.queries),
        "--top-k", str(args.top_k),
        "--shard-rows", str(args.shard_rows),
        "--s3-endpoint", args.s3_endpoint,
        "--s3-bucket", args.s3_bucket,
        "--s3-key", import_s3_key,
        "--s3-access-key", args.s3_access_key,
        "--s3-secret-key", args.s3_secret_key,
        "--s3-region", args.s3_region,
        "--queries-out", queries_json_path,
        "--shards-out", shards_json_path,
    ]
    subprocess.run(gen_cmd, check=True)
    with open(queries_json_path, "r") as qf:
        q_specs = json.load(qf)
    with open(shards_json_path, "r") as sf:
        shard_keys = json.load(sf)
    query_vecs = [item["query"] for item in q_specs]
    gt_sets = [set(int(x) for x in item["gt_l2_ids"][: args.top_k]) for item in q_specs]

    try:
        try:
            rest_post(ep, "/v2/vectordb/collections/drop", {"collectionName": col}, tok)
        except Exception:
            pass

        print(
            f"=== Creating collection {col} and BulkImporting {len(shard_keys)} Parquet shard(s) from s3://{args.s3_bucket}/bench_import/{col}/ ==="
        )
        rest_post(
            ep,
            "/v2/vectordb/collections/create",
            {
                "collectionName": col,
                "schema": {
                    "autoId": False,
                    "enableDynamicField": False,
                    "fields": [
                        {"fieldName": "id", "dataType": "Int64", "isPrimary": True},
                        {
                            "fieldName": "emb",
                            "dataType": "FloatVector",
                            "elementTypeParams": {"dim": str(args.dim)},
                        },
                    ],
                },
            },
            tok,
        )

        t_imp = time.time()
        imp_resp = rest_post(
            ep,
            "/v2/vectordb/jobs/import/create",
            {
                "collectionName": col,
                "files": [[k] for k in shard_keys],
            },
            tok,
        )
        job_id = str((imp_resp.get("data") or {}).get("jobId", ""))
        assert job_id, f"missing jobId in import create response: {imp_resp}"
        wait_import_completed(ep, job_id, tok)
        print(f"  BulkImported {args.rows:,} rows in {time.time() - t_imp:.2f}s (ZERO Proxy JSON insert!)")
        # Free temporary BulkImport Parquet objects immediately so S3/MinIO has plenty of headroom for indexes
        cleanup_s3_shards()

        attach_stmt = (
            f"ATTACH STORAGE '{root_uri}' AS bench (\n"
            f"  ETCD_ENDPOINTS = '{args.etcd_endpoints}',\n"
            f"  LAZY = true,\n"
            f"  S3_ENDPOINT = '{args.s3_endpoint}',\n"
            f"  S3_REGION = '{args.s3_region}',\n"
            f"  S3_ACCESS_KEY = '{args.s3_access_key}',\n"
            f"  S3_SECRET_KEY = '{args.s3_secret_key}',\n"
            f"  S3_ALLOW_HTTP = true\n"
            f");\n"
        )
        query_stmts = [
            f"SELECT id, vector_distance(emb, {fmt_vec_sql(qv)}) AS dist FROM bench.{col} ORDER BY dist ASC LIMIT {args.top_k};"
            for qv in query_vecs
        ]

        # Benchmark matrix: (label, indexType, params, test_cold_ivf_modes)
        matrix = [
            ("IVF_FLAT", "IVF_FLAT", {"nlist": args.nlist}, [True, False]),
            ("IVF_SQ8", "IVF_SQ8", {"nlist": args.nlist}, [True, False]),
            ("IVF_RABITQ (1-bit)", "IVF_RABITQ", {"nlist": args.nlist, "refine": False}, [True, False]),
            (
                "IVF_RABITQ (1-bit + SQ8 Refine)",
                "IVF_RABITQ",
                {"nlist": args.nlist, "refine": True, "refine_type": "SQ8"},
                [True, False],
            ),
        ]
        if not args.skip_hnsw:
            matrix.append(("HNSW (M=16, efC=128)", "HNSW", {"M": 16, "efConstruction": 128}, [False]))
        if args.indexes.strip():
            wanted = [tok.strip().lower() for tok in args.indexes.split(",") if tok.strip()]
            matrix = [row for row in matrix if any(w in row[0].lower() for w in wanted)]

        results = []
        for label, idx_type, params, modes in matrix:
            print(f"\n=== Building index: {label} ({idx_type}, {params}) ===")
            try:
                rest_post(ep, "/v2/vectordb/indexes/drop", {"collectionName": col, "indexName": idx_name}, tok)
                time.sleep(1.0)
            except Exception:
                pass
            t_b = time.time()
            rest_post(
                ep,
                "/v2/vectordb/indexes/create",
                {
                    "collectionName": col,
                    "indexParams": [
                        {
                            "fieldName": "emb",
                            "indexName": idx_name,
                            "metricType": "L2",
                            "indexType": idx_type,
                            "params": params,
                        }
                    ],
                },
                tok,
            )
            wait_index_finished(ep, col, idx_name, args.rows, tok)
            print(f"  Built {label} in {time.time() - t_b:.2f}s")

            for cold_ivf_on in modes:
                mode_tag = "2/3-RTT Range-Read" if cold_ivf_on else "Full Knowhere Load"
                t4_dir = tempfile.mkdtemp(prefix="t4_bench_")
                try:
                    base_env = {
                        "MILVUS_DUCKDB_T4_DIR": t4_dir,
                        "MILVUS_DUCKDB_T4_MEM_MB": str(args.t4_mem_mb),
                        "MILVUS_DUCKDB_T4_DISK_MB": str(args.t4_disk_mb),
                        "MILVUS_DUCKDB_T4_PERSIST": "1",
                        "MILVUS_DUCKDB_L1_VECTOR_MB": str(args.l1_vector_mb),
                        "MILVUS_DUCKDB_L1_COLD_IVF_MB": str(args.l1_cold_ivf_mb),
                        "MILVUS_DUCKDB_COLD_IVF": "1" if cold_ivf_on else "0",
                        "MILVUS_DUCKDB_COLD_IVF_NPROBE": str(args.nprobe),
                        "MILVUS_DUCKDB_COLD_IVF_REFINE_K": "10",
                    }

                    # 1. Cold S3 session: ATTACH (stmt 0) + Q0 Cold (stmt 1) + Q1..QN-1 Hot (stmts 2..N) + stats
                    all_sql = (
                        attach_stmt
                        + "\n".join(query_stmts)
                        + "\nSELECT milvus_index_stats();\nSELECT milvus_cache_stats();\n"
                    )
                    timings, peak_rss_kb, tables, idx_stats, c_stats = run_sql_session(
                        args.milvus_sql, all_sql, base_env
                    )
                    cold_ms = timings[1][0]
                    hot_ms_list = [timings[i][0] for i in range(2, 1 + args.queries)]
                    hot_p50 = percentile(hot_ms_list, 50)
                    hot_p95 = percentile(hot_ms_list, 95)

                    # Recall@10 across all queries
                    recalls = []
                    for q_idx in range(args.queries):
                        got = set(tables[q_idx][: args.top_k])
                        recalls.append(len(got & gt_sets[q_idx]) / float(args.top_k))
                    recall_at_10 = 100.0 * sum(recalls) / len(recalls)

                    # 2. Warm NVMe session: fresh process reusing persisted t4 disk cache -> Q0
                    warm_sql = attach_stmt + query_stmts[0] + "\nSELECT milvus_cache_stats();\n"
                    w_timings, _, _, _, w_cstats = run_sql_session(
                        args.milvus_sql, warm_sql, base_env
                    )
                    warm_nvme_ms = w_timings[1][0]

                    # Bytes read / saved per query across ALL segments (divide by args.queries, NOT segment searches!)
                    if cold_ivf_on and idx_stats and idx_stats.get("cold_ivf_searches", 0) > 0:
                        n_s = idx_stats["cold_ivf_searches"]
                        num_segments = max(1, round(n_s / float(args.queries)))
                        b_read_q = idx_stats["cold_ivf_bytes_read"] / float(args.queries)
                        b_saved_q = idx_stats["cold_ivf_bytes_saved"] / float(args.queries)
                        b_total = b_read_q + b_saved_q
                        saved_pct = 100.0 * b_saved_q / b_total if b_total > 0 else 0.0
                    else:
                        num_segments = None
                        b_read_q = None
                        b_total = None
                        saved_pct = 0.0

                    row = {
                        "index": label,
                        "mode": mode_tag,
                        "segments": num_segments,
                        "cold_ms": round(cold_ms, 1),
                        "warm_nvme_ms": round(warm_nvme_ms, 1),
                        "hot_p50_ms": round(hot_p50, 2),
                        "hot_p95_ms": round(hot_p95, 2),
                        "index_mib": round(b_total / (1024 * 1024), 2) if b_total else None,
                        "read_per_q_kib": round(b_read_q / 1024, 1) if b_read_q is not None else None,
                        "io_saved_pct": round(saved_pct, 1),
                        "peak_rss_mib": round(peak_rss_kb / 1024, 1),
                        "recall_at_10": round(recall_at_10, 1),
                        "t4_disk_hits_warm": int(w_cstats.get("t4_disk_hits", 0)) if w_cstats else 0,
                        "t4_remote_reads_warm": int(w_cstats.get("t4_remote_reads", 0)) if w_cstats else 0,
                    }
                    results.append(row)
                    print(f"  [{label} | {mode_tag}] {json.dumps(row)}")
                finally:
                    shutil.rmtree(t4_dir, ignore_errors=True)

        # Print Markdown summary table
        print("\n" + "=" * 110)
        print(
            f"BENCHMARK SUMMARY: {args.rows:,} rows x {args.dim}-D (nlist={args.nlist}, nprobe={args.nprobe}, top_k={args.top_k})"
        )
        print("=" * 110)
        print(
            "| Index | Mode | Cold S3 (ms) | Warm NVMe (ms) | Hot P50 (ms) | Hot P95 (ms) "
            "| Read / Q (KiB) | Index Size (MiB) | I/O Saved | Peak RSS (MiB) | Recall@10 |"
        )
        print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in results:
            read_str = f"{r['read_per_q_kib']:.1f}" if r["read_per_q_kib"] is not None else "Full"
            idx_str = f"{r['index_mib']:.2f}" if r["index_mib"] is not None else "-"
            saved_str = f"{r['io_saved_pct']:.1f}%" if r["io_saved_pct"] > 0 else "0%"
            print(
                f"| {r['index']} | {r['mode']} | {r['cold_ms']:.1f} | {r['warm_nvme_ms']:.1f} "
                f"| {r['hot_p50_ms']:.2f} | {r['hot_p95_ms']:.2f} | {read_str} | {idx_str} "
                f"| {saved_str} | {r['peak_rss_mib']:.1f} | {r['recall_at_10']:.1f}% |"
            )
        print("\nBENCHMARK_JSON=" + json.dumps(results))
    finally:
        try:
            rest_post(ep, "/v2/vectordb/collections/drop", {"collectionName": col}, tok)
            print(f"\nCleaned up temporary collection {col}.")
        except Exception:
            pass
        try:
            cleanup_s3_shards()
        except Exception:
            pass


if __name__ == "__main__":
    main()
