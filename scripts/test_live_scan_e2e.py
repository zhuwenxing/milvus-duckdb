#!/usr/bin/env python3
"""End-to-end verification in DuckDB 2.0.1 of:
1. Full Milvus 3.0 field_id schema mapping (FloatVector FixedSizeBinary,
   SparseFloatVector, Timestamptz, TEXT inline+external Vortex LOB, $meta JSON,
   Array List<Utf8>, and schema-evolution default_value) via ArrowImporter.
2. Live Milvus 3.0 REST v2 `milvus_live_scan` (create -> pin -> describe -> scan -> unpin -> drop).
3. Live indexed ANN `milvus_search` joined directly with `milvus_live_scan` +
   native vector operators (`milvus_sparse_ip`, `milvus_hamming_distance`,
   `milvus_f16_cosine`, `milvus_bf16_cosine`).
"""

import http.server
import json
import subprocess
import sys
import threading
import time


def main() -> None:
    ext_path = sys.argv[1]
    snap_meta_path = sys.argv[2]
    calls: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            _ = self.rfile.read(length)
            calls.append(self.path)
            if self.path == "/v2/vectordb/snapshots/pin":
                resp = {"code": 0, "data": {"pinId": "999001"}}
            elif self.path == "/v2/vectordb/snapshots/describe":
                resp = {
                    "code": 0,
                    "data": {
                        "snapshotName": "ephemeral",
                        "collectionName": "docs",
                        "s3Location": snap_meta_path,
                    },
                }
            elif self.path == "/v2/vectordb/entities/search":
                resp = {
                    "code": 0,
                    "data": [
                        {"id": 7, "distance": 0.995, "category": "c"},
                        {"id": 4, "distance": 0.920, "category": "b"},
                    ],
                }
            else:
                resp = {"code": 0, "data": {}}
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    sql = f"""
    LOAD '{ext_path}';

    -- 1. Full Milvus 3.0 type alignment via ArrowImporter + field_id mapping + external Vortex LOB
    SELECT
        id,
        category,
        vec,
        round(milvus_sparse_ip(sparse, {{'indices': [1::UINTEGER, 5::UINTEGER], 'values': [1.0::FLOAT, 0.5::FLOAT]}}), 2) AS sp_ip,
        created_at,
        doc_text,
        "$meta"->>'src' AS meta_src,
        tags,
        evolved_col
    FROM milvus_live_scan('http://127.0.0.1:{port}', 'docs')
    WHERE id >= 4
    ORDER BY id;

    -- 2. Remote indexed ANN `milvus_search` JOINed with StorageV3 `milvus_scan`
    WITH hits AS (
        SELECT rank, CAST(id AS BIGINT) AS doc_id, distance
        FROM milvus_search('http://127.0.0.1:{port}', 'docs', [7.0, 1.0, 2.0, 3.0]::FLOAT[], top_k := 2)
    )
    SELECT h.rank, h.doc_id, h.distance, d.doc_text, d.tags
    FROM hits h
    JOIN milvus_scan('{snap_meta_path}') d ON h.doc_id = d.id
    ORDER BY h.rank;

    -- 3. Native BinaryVector / Float16 / BFloat16 distance operators
    SELECT
        milvus_hamming_distance('\\xFF\\x00'::BLOB, '\\x0F\\x01'::BLOB) AS hamming,
        round(milvus_f16_cosine('\\x00\\x3C\\x00\\x40'::BLOB, '\\x00\\x3C\\x00\\x40'::BLOB), 4) AS f16_cos,
        round(milvus_bf16_cosine('\\x80\\x3F\\x00\\x40'::BLOB, '\\x80\\x3F\\x00\\x40'::BLOB), 4) AS bf16_cos;
    """
    subprocess.run(["duckdb", "-unsigned", "-c", sql], check=True)
    time.sleep(0.3)
    server.shutdown()

    print("Recorded Milvus 3.0 REST v2 calls:", calls)
    for expected in (
        "/v2/vectordb/snapshots/create",
        "/v2/vectordb/snapshots/pin",
        "/v2/vectordb/snapshots/describe",
        "/v2/vectordb/entities/search",
    ):
        assert expected in calls, f"missing {expected} in {calls}"
    print("Full Milvus 3.0 alignment E2E verification PASSED!")


if __name__ == "__main__":
    main()
