#!/usr/bin/env python3
"""Strict end-to-end DuckDB 2.0.1 verification for:
1. Knowhere native vector indexes: HNSW, IVF_FLAT, DISKANN, BRUTE_FORCE + IndexCache
2. Multi-DType Knowhere queries: FP32, INT8, BIN1 (HAMMING), FP16 (auto + raw BLOB), BF16 (auto)
3. Tantivy V7 full-text BM25 / Phrase / Fuzzy search + scalar INVERTED pushdown
4. In-process Hybrid Search (Knowhere ANN + Tantivy BM25 + RRF fusion)
"""

import json
import struct
import subprocess
import sys


def run_duckdb_json(ext_path: str, sql: str):
    cmd = ["duckdb", "-unsigned", "-json", "-c", f"LOAD '{ext_path}'; {sql}"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"DuckDB failed (rc={res.returncode}):\nSQL: {sql}\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
        )
    out = res.stdout.strip()
    if not out:
        return []
    dec = json.JSONDecoder()
    idx = 0
    last = []
    while idx < len(out):
        while idx < len(out) and out[idx].isspace():
            idx += 1
        if idx >= len(out):
            break
        last, idx = dec.raw_decode(out, idx)
    return last


def qvec(base_id: float, dim: int = 16, scale: float = 1.0) -> str:
    vals = [f"{base_id * scale + d * 0.05:.4f}" for d in range(dim)]
    return "[" + ", ".join(vals) + "]::FLOAT[]"


def qvec_i8(target_id: int, dim: int = 16) -> str:
    iv = (target_id % 120) - 60
    vals = [f"{iv}::TINYINT" for _ in range(dim)]
    return "[" + ", ".join(vals) + "]"


def qblob_u64(target_id: int) -> str:
    raw = struct.pack("<Q", target_id)
    esc = "".join(f"\\x{b:02X}" for b in raw)
    return f"'{esc}'::BLOB"


def main():
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <ext_path> <indexed_snap_root>", file=sys.stderr)
        sys.exit(2)
    ext_path = sys.argv[1]
    snap_root = sys.argv[2]
    snap_meta = f"{snap_root}/snapshots/200/metadata/1.json"

    # 1. Inspect published StorageV3 segment indexes + _stats/text_index via milvus_index_info
    for seg_id, expected_emb_type in [(3001, "HNSW"), (3002, "IVF_FLAT"), (3003, "DISKANN")]:
        seg_path = f"{snap_root}/files/insert_log/200/20/{seg_id}"
        rows = run_duckdb_json(ext_path, f"SELECT * FROM milvus_index_info('{seg_path}');")
        by_col = {r["column_name"]: r for r in rows}
        assert by_col["embedding"]["index_type"] == expected_emb_type, rows
        assert by_col["category"]["index_type"] == "INVERTED", rows
        assert by_col["i8_vec"]["index_type"] == "HNSW", rows
        assert by_col["bin_vec"]["index_type"] == "BIN_FLAT", rows
        assert by_col["fp16_vec"]["index_type"] == "HNSW", rows
        assert by_col["bf16_vec"]["index_type"] == "HNSW", rows
        assert by_col["104"]["index_type"] == "TANTIVY_BM25", rows
        print(
            f"[PASS] milvus_index_info(seg {seg_id}): emb={expected_emb_type}, "
            f"total_entries={len(rows)} (FP32/INT8/BIN1/FP16/BF16 + INVERTED + TANTIVY_BM25)"
        )

    # 2. Single DuckDB session running ALL vector + multi-dtype + text + hybrid queries!
    q10 = qvec(10.0)
    q80 = qvec(80.0)
    q150 = qvec(150.0)
    q280 = qvec(280.0)
    q_fp16_25 = qvec(25.0, scale=0.25)
    q_bf16_40 = qvec(40.0, scale=0.25)
    q_i8_17 = qvec_i8(17)
    q_bin_42 = qblob_u64(42)

    sql_batch = f"""
    CREATE TEMP TABLE res_hnsw AS
      SELECT id, category, title, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search('{snap_meta}', 'embedding', {q10}, top_k := 3, filter := 'category = ''even''');

    CREATE TEMP TABLE res_ivf AS
      SELECT id, title, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search('{snap_meta}', 'embedding', {q80}, top_k := 2, search_params := '{{"nprobe": 4}}');

    CREATE TEMP TABLE res_diskann AS
      SELECT id, title, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search('{snap_meta}', 'embedding', {q150}, top_k := 2);

    CREATE TEMP TABLE res_bf AS
      SELECT id, title, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search('{snap_meta}', 'embedding', {q280}, top_k := 2);

    CREATE TEMP TABLE res_int8 AS
      SELECT id, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search_int8('{snap_meta}', 'i8_vec', {q_i8_17}, top_k := 3);

    CREATE TEMP TABLE res_bin1 AS
      SELECT id, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search_bytes('{snap_meta}', 'bin_vec', {q_bin_42}, top_k := 2);

    CREATE TEMP TABLE res_fp16 AS
      SELECT id, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search('{snap_meta}', 'fp16_vec', {q_fp16_25}, top_k := 2);

    CREATE TEMP TABLE res_bf16 AS
      SELECT id, round(_distance, 4) AS dist, _index_used
      FROM milvus_vector_search('{snap_meta}', 'bf16_vec', {q_bf16_40}, top_k := 2);

    CREATE TEMP TABLE res_bm25 AS
      SELECT id, title, round(_score, 4) AS score, _index_used
      FROM milvus_text_search('{snap_meta}', 'body', 'milvus vortex hybrid', top_k := 3);

    CREATE TEMP TABLE res_phrase AS
      SELECT id, title, round(_score, 4) AS score, _index_used
      FROM milvus_text_search('{snap_meta}', 'body', 'vamana graph', top_k := 3, mode := 'phrase', slop := 0);

    CREATE TEMP TABLE res_fuzzy AS
      SELECT id, title, round(_score, 4) AS score, _index_used
      FROM milvus_text_search('{snap_meta}', 'body', 'milvuz', top_k := 3, mode := 'fuzzy', max_edit_distance := 1);

    CREATE TEMP TABLE res_hybrid AS
      SELECT id, category, title, round(_rrf_score, 6) AS rrf, round(_vector_distance, 4) AS vdist, round(_bm25_score, 4) AS bm25, _index_used
      FROM milvus_hybrid_search('{snap_meta}', 'embedding', {q10}, 'body', 'milvus vortex hybrid', top_k := 3, text_weight := 1.5, filter := 'category = ''even''');

    SELECT json_object(
      'hnsw', (SELECT list(struct_pack(id := id, category := category, title := title, dist := dist, idx := _index_used)) FROM res_hnsw),
      'ivf', (SELECT list(struct_pack(id := id, title := title, dist := dist, idx := _index_used)) FROM res_ivf),
      'diskann', (SELECT list(struct_pack(id := id, title := title, dist := dist, idx := _index_used)) FROM res_diskann),
      'bf', (SELECT list(struct_pack(id := id, title := title, dist := dist, idx := _index_used)) FROM res_bf),
      'int8', (SELECT list(struct_pack(id := id, dist := dist, idx := _index_used)) FROM res_int8),
      'bin1', (SELECT list(struct_pack(id := id, dist := dist, idx := _index_used)) FROM res_bin1),
      'fp16', (SELECT list(struct_pack(id := id, dist := dist, idx := _index_used)) FROM res_fp16),
      'bf16', (SELECT list(struct_pack(id := id, dist := dist, idx := _index_used)) FROM res_bf16),
      'bm25', (SELECT list(struct_pack(id := id, title := title, score := score, idx := _index_used)) FROM res_bm25),
      'phrase', (SELECT list(struct_pack(id := id, title := title, score := score, idx := _index_used)) FROM res_phrase),
      'fuzzy', (SELECT list(struct_pack(id := id, title := title, score := score, idx := _index_used)) FROM res_fuzzy),
      'hybrid', (SELECT list(struct_pack(id := id, category := category, title := title, rrf := rrf, vdist := vdist, bm25 := bm25, idx := _index_used)) FROM res_hybrid),
      'vec_stats', milvus_index_stats(),
      'text_stats', milvus_text_index_stats()
    ) AS payload;
    """
    out = run_duckdb_json(ext_path, sql_batch)
    raw = out[0]["payload"]
    payload = raw if isinstance(raw, dict) else json.loads(raw)
    print("E2E payload:", json.dumps(payload, indent=2))

    # --- FP32 HNSW / IVF_FLAT / DISKANN / BRUTE_FORCE ---
    hnsw = payload["hnsw"]
    assert len(hnsw) == 3 and all(r["id"] != 10 and r["category"] == "even" for r in hnsw), hnsw
    assert hnsw[0]["id"] in (8, 12) and hnsw[0]["idx"] == "HNSW", hnsw

    ivf = payload["ivf"]
    assert ivf[0]["id"] == 80 and ivf[0]["idx"] == "IVF_FLAT" and ivf[0]["dist"] < 0.01, ivf

    diskann = payload["diskann"]
    assert all(r["id"] != 150 for r in diskann) and diskann[0]["id"] in (149, 151) and diskann[0]["idx"] == "DISKANN", diskann

    bf = payload["bf"]
    assert bf[0]["id"] == 280 and bf[0]["idx"] == "BRUTE_FORCE" and bf[0]["dist"] < 0.01, bf

    # --- Multi-DType: INT8 / BIN1 / FP16 / BF16 ---
    int8 = payload["int8"]
    assert int8[0]["dist"] == 0.0 and int8[0]["id"] % 120 == 17 and int8[0]["idx"] == "HNSW", int8

    bin1 = payload["bin1"]
    assert bin1[0]["id"] == 42 and bin1[0]["dist"] == 0.0 and bin1[0]["idx"] == "BIN_FLAT", bin1

    fp16 = payload["fp16"]
    assert fp16[0]["id"] == 25 and fp16[0]["dist"] < 0.01 and fp16[0]["idx"] == "HNSW", fp16

    bf16 = payload["bf16"]
    assert bf16[0]["id"] == 40 and bf16[0]["dist"] < 0.1 and bf16[0]["idx"] == "HNSW", bf16

    # --- Tantivy V7: BM25 / Phrase / Fuzzy ---
    bm25 = payload["bm25"]
    assert len(bm25) >= 2 and all(r["id"] != 10 for r in bm25), bm25  # id=10 deleted by tombstone!
    assert bm25[0]["id"] == 12 and bm25[0]["idx"] == "TANTIVY_BM25", bm25

    phrase = payload["phrase"]
    assert len(phrase) == 1 and phrase[0]["id"] == 149 and phrase[0]["idx"] == "TANTIVY_BM25", phrase

    fuzzy = payload["fuzzy"]
    fuzzy_ids = {r["id"] for r in fuzzy}
    assert 12 in fuzzy_ids and 8 in fuzzy_ids and 10 not in fuzzy_ids, fuzzy

    # --- Hybrid Search (Knowhere HNSW + Tantivy BM25 + RRF + INVERTED pre-filter + Tombstone) ---
    hybrid = payload["hybrid"]
    assert len(hybrid) == 3, hybrid
    assert all(r["id"] != 10 and r["category"] == "even" for r in hybrid), hybrid
    assert hybrid[0]["id"] == 12, hybrid  # #1 in BM25 AND tied #1 in HNSW -> clear #1 in RRF!
    assert hybrid[0]["idx"] == "HNSW+TANTIVY_BM25", hybrid
    assert hybrid[0]["vdist"] is not None and hybrid[0]["bm25"] is not None, hybrid

    # --- Observability counters ---
    vec_kv = dict(item.split("=") for item in payload["vec_stats"].split(","))
    txt_kv = dict(item.split("=") for item in payload["text_stats"].split(","))
    assert int(vec_kv["cache_hits"]) > 0 and int(vec_kv["indexed_searches"]) > 0, vec_kv
    assert int(txt_kv["text_searches"]) >= 16, txt_kv  # 4 segments x (bm25 + phrase + fuzzy + hybrid)
    assert int(txt_kv["inverted_prunes"]) >= 8, txt_kv  # INVERTED index pushed down category='even'!
    assert int(txt_kv["hybrid_searches"]) == 1, txt_kv
    print(
        f"[PASS] All Knowhere (FP32/INT8/BIN1/FP16/BF16) + Tantivy (BM25/Phrase/Fuzzy/INVERTED) "
        f"+ Hybrid RRF E2E assertions succeeded!\n  vec_stats:  {payload['vec_stats']}\n  text_stats: {payload['text_stats']}"
    )

    # 3. SQL-native Analyzer DDL & Custom Analyzer verification in DuckDB 2.0.1
    analyzer_sql = f"""
    CALL milvus_create_analyzer(
      'cn_domain',
      tokenizer := 'jieba',
      mode := 'exact',
      hmm := true,
      dict := ['_default_', '向量数据库', '混合检索'],
      filters := ['cnalphanumonly', 'lowercase'],
      synonyms := ['milvus => milvusdb']
    );
    CALL milvus_create_analyzer(
      'en_syn',
      tokenizer := 'standard',
      filters := ['lowercase'],
      synonyms := ['vortexdb => vortex']
    );
    SELECT json_object(
      'analyzers', (SELECT list(struct_pack(name := name, kind := kind)) FROM milvus_analyzers()),
      'cn_tokens', (SELECT list(token) FROM milvus_analyze('Milvus 向量数据库支持混合检索！', analyzer := 'cn_domain')),
      'scalar_toks', milvus_tokenize('Milvus 向量数据库', 'cn_domain'),
      'syn_search', (SELECT list(struct_pack(id := id, score := round(_score, 4))) FROM milvus_text_search('{snap_meta}', 'body', 'vortexdb hybrid', top_k := 3, analyzer := 'en_syn'))
    ) AS out;
    """
    a_rows = run_duckdb_json(ext_path, analyzer_sql)
    a_raw = a_rows[-1]["out"]
    a_payload = a_raw if isinstance(a_raw, dict) else json.loads(a_raw)
    a_names = {r["name"] for r in a_payload["analyzers"]}
    assert {"standard", "chinese", "english", "cn_domain", "en_syn"}.issubset(a_names), a_names
    assert "milvusdb" in a_payload["cn_tokens"] and "向量数据库" in a_payload["cn_tokens"], a_payload["cn_tokens"]
    assert "milvusdb" in a_payload["scalar_toks"] and "向量数据库" in a_payload["scalar_toks"], a_payload["scalar_toks"]
    assert len(a_payload["syn_search"]) > 0 and a_payload["syn_search"][0]["id"] == 12, a_payload["syn_search"]
    print(f"[PASS] DuckDB SQL-native Analyzer DDL & custom synonym BM25 verified: cn_tokens={a_payload['cn_tokens']}")


if __name__ == "__main__":
    main()
