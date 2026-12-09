//! Lock-free runtime observability metrics, Prometheus text exposition,
//! and structured JSON query audit logging.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use milvus_reader_core::{
    local_index_search_stats, row_group_zone_map_pruning_stats, tantivy_search_stats,
};
#[cfg(unix)]
use milvus_reader_core::t4_cache_stats;

/// Latency histogram upper bounds in seconds (Prometheus standard buckets).
const LATENCY_BUCKETS_SECS: [f64; 10] = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];

/// Process-wide engine telemetry exposed via `/metrics` and `/readyz`.
pub struct EngineMetrics {
    pub ready: AtomicBool,
    pub queries_ok: AtomicU64,
    pub queries_error: AtomicU64,
    pub queries_timeout: AtomicU64,
    pub queries_in_flight: AtomicI64,
    /// Cumulative query duration in microseconds (exported as seconds).
    pub query_duration_us_sum: AtomicU64,
    pub query_duration_buckets: [AtomicU64; 10],
    pub lazy_table_loads: AtomicU64,
    pub lazy_table_evictions: AtomicU64,
    pub catalog_refreshes: AtomicU64,
    pub warmups_total: AtomicU64,
    pub audit_log_enabled: bool,
}

impl Default for EngineMetrics {
    fn default() -> Self {
        Self::new(false)
    }
}

impl EngineMetrics {
    pub fn new(audit_log_enabled: bool) -> Self {
        Self {
            ready: AtomicBool::new(true),
            queries_ok: AtomicU64::new(0),
            queries_error: AtomicU64::new(0),
            queries_timeout: AtomicU64::new(0),
            queries_in_flight: AtomicI64::new(0),
            query_duration_us_sum: AtomicU64::new(0),
            query_duration_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            lazy_table_loads: AtomicU64::new(0),
            lazy_table_evictions: AtomicU64::new(0),
            catalog_refreshes: AtomicU64::new(0),
            warmups_total: AtomicU64::new(0),
            audit_log_enabled,
        }
    }

    pub fn record_query_completion(
        &self,
        status: &'static str,
        duration_secs: f64,
        rows: usize,
        sql: &str,
    ) {
        match status {
            "ok" => {
                self.queries_ok.fetch_add(1, Ordering::Relaxed);
            }
            "timeout" => {
                self.queries_timeout.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.queries_error.fetch_add(1, Ordering::Relaxed);
            }
        }
        let us = (duration_secs * 1_000_000.0).max(0.0) as u64;
        self.query_duration_us_sum.fetch_add(us, Ordering::Relaxed);
        for (idx, bound) in LATENCY_BUCKETS_SECS.iter().enumerate() {
            if duration_secs <= *bound {
                self.query_duration_buckets[idx].fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.audit_log_enabled {
            let ts_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0);
            let mut preview: String = sql
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if preview.len() > 240 {
                preview.truncate(240);
                preview.push_str("...");
            }
            let entry = serde_json::json!({
                "event": "sql_query",
                "ts_ms": ts_ms,
                "status": status,
                "duration_ms": (duration_secs * 1000.0 * 100.0).round() / 100.0,
                "rows": rows,
                "sql": preview,
            });
            eprintln!("{entry}");
        }
    }

    /// Render Prometheus text exposition (`text/plain; version=0.0.4`).
    pub fn render_prometheus(&self, storage_mounts: usize, loaded_tables: usize) -> String {
        let mut out = String::with_capacity(4096);

        let q_ok = self.queries_ok.load(Ordering::Relaxed);
        let q_err = self.queries_error.load(Ordering::Relaxed);
        let q_to = self.queries_timeout.load(Ordering::Relaxed);
        let q_total = q_ok + q_err + q_to;
        let in_flight = self.queries_in_flight.load(Ordering::Relaxed);
        let dur_sum = self.query_duration_us_sum.load(Ordering::Relaxed) as f64 / 1_000_000.0;

        out.push_str("# HELP milvus_sql_queries_total Total SQL queries executed by status.\n");
        out.push_str("# TYPE milvus_sql_queries_total counter\n");
        out.push_str(&format!("milvus_sql_queries_total{{status=\"ok\"}} {q_ok}\n"));
        out.push_str(&format!(
            "milvus_sql_queries_total{{status=\"error\"}} {q_err}\n"
        ));
        out.push_str(&format!(
            "milvus_sql_queries_total{{status=\"timeout\"}} {q_to}\n"
        ));

        out.push_str("# HELP milvus_sql_queries_in_flight Currently executing SQL queries.\n");
        out.push_str("# TYPE milvus_sql_queries_in_flight gauge\n");
        out.push_str(&format!("milvus_sql_queries_in_flight {in_flight}\n"));

        out.push_str("# HELP milvus_sql_query_duration_seconds SQL query latency histogram.\n");
        out.push_str("# TYPE milvus_sql_query_duration_seconds histogram\n");
        for (idx, bound) in LATENCY_BUCKETS_SECS.iter().enumerate() {
            let c = self.query_duration_buckets[idx].load(Ordering::Relaxed);
            out.push_str(&format!(
                "milvus_sql_query_duration_seconds_bucket{{le=\"{bound}\"}} {c}\n"
            ));
        }
        out.push_str(&format!(
            "milvus_sql_query_duration_seconds_bucket{{le=\"+Inf\"}} {q_total}\n"
        ));
        out.push_str(&format!(
            "milvus_sql_query_duration_seconds_sum {dur_sum:.6}\n"
        ));
        out.push_str(&format!(
            "milvus_sql_query_duration_seconds_count {q_total}\n"
        ));

        out.push_str("# HELP milvus_sql_storage_mounts Mounted storage roots.\n");
        out.push_str("# TYPE milvus_sql_storage_mounts gauge\n");
        out.push_str(&format!("milvus_sql_storage_mounts {storage_mounts}\n"));

        out.push_str("# HELP milvus_sql_loaded_tables Currently loaded table providers in RAM.\n");
        out.push_str("# TYPE milvus_sql_loaded_tables gauge\n");
        out.push_str(&format!("milvus_sql_loaded_tables {loaded_tables}\n"));

        out.push_str("# HELP milvus_sql_lazy_table_loads_total Lazy table openings.\n");
        out.push_str("# TYPE milvus_sql_lazy_table_loads_total counter\n");
        out.push_str(&format!(
            "milvus_sql_lazy_table_loads_total {}\n",
            self.lazy_table_loads.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP milvus_sql_lazy_table_evictions_total Idle lazy table evictions.\n");
        out.push_str("# TYPE milvus_sql_lazy_table_evictions_total counter\n");
        out.push_str(&format!(
            "milvus_sql_lazy_table_evictions_total {}\n",
            self.lazy_table_evictions.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP milvus_sql_catalog_refreshes_total Catalog metadata refreshes.\n");
        out.push_str("# TYPE milvus_sql_catalog_refreshes_total counter\n");
        out.push_str(&format!(
            "milvus_sql_catalog_refreshes_total {}\n",
            self.catalog_refreshes.load(Ordering::Relaxed)
        ));

        out.push_str("# HELP milvus_sql_warmups_total Explicit WARMUP TABLE operations.\n");
        out.push_str("# TYPE milvus_sql_warmups_total counter\n");
        out.push_str(&format!(
            "milvus_sql_warmups_total {}\n",
            self.warmups_total.load(Ordering::Relaxed)
        ));

        // L2 t4 block cache metrics (RAM + NVMe + S3 remote reads)
        #[cfg(unix)]
        {
            let t4 = t4_cache_stats();
            out.push_str("# TYPE milvus_t4_mem_hits_total counter\n");
            out.push_str(&format!("milvus_t4_mem_hits_total {}\n", t4.memory_hits));
            out.push_str("# TYPE milvus_t4_disk_hits_total counter\n");
            out.push_str(&format!("milvus_t4_disk_hits_total {}\n", t4.disk_hits));
            out.push_str("# TYPE milvus_t4_remote_reads_total counter\n");
            out.push_str(&format!("milvus_t4_remote_reads_total {}\n", t4.remote_reads));
            out.push_str("# TYPE milvus_t4_fallbacks_total counter\n");
            out.push_str(&format!(
                "milvus_t4_fallbacks_total {}\n",
                t4.fallback_errors
            ));
        }

        // L1 Knowhere vector index metrics
        let kh = local_index_search_stats();
        out.push_str("# TYPE milvus_knowhere_indexed_searches_total counter\n");
        out.push_str(&format!(
            "milvus_knowhere_indexed_searches_total {}\n",
            kh.indexed_searches
        ));
        out.push_str("# TYPE milvus_knowhere_bruteforce_fallbacks_total counter\n");
        out.push_str(&format!(
            "milvus_knowhere_bruteforce_fallbacks_total {}\n",
            kh.bruteforce_fallbacks
        ));
        out.push_str("# TYPE milvus_knowhere_cache_hits_total counter\n");
        out.push_str(&format!(
            "milvus_knowhere_cache_hits_total {}\n",
            kh.cache_hits
        ));
        out.push_str("# TYPE milvus_knowhere_cache_misses_total counter\n");
        out.push_str(&format!(
            "milvus_knowhere_cache_misses_total {}\n",
            kh.cache_misses
        ));
        out.push_str("# TYPE milvus_l1_vector_cache_bytes gauge\n");
        out.push_str(&format!(
            "milvus_l1_vector_cache_bytes {}\n",
            kh.cached_bytes
        ));
        out.push_str("# TYPE milvus_cold_ivf_searches_total counter\n");
        out.push_str(&format!(
            "milvus_cold_ivf_searches_total {}\n",
            kh.cold_ivf_searches
        ));
        out.push_str("# TYPE milvus_cold_ivf_bytes_read_total counter\n");
        out.push_str(&format!(
            "milvus_cold_ivf_bytes_read_total {}\n",
            kh.cold_ivf_bytes_read
        ));
        out.push_str("# TYPE milvus_cold_ivf_bytes_saved_total counter\n");
        out.push_str(&format!(
            "milvus_cold_ivf_bytes_saved_total {}\n",
            kh.cold_ivf_bytes_saved
        ));

        // L1 Tantivy full-text & scalar INVERTED metrics
        let tv = tantivy_search_stats();
        out.push_str("# TYPE milvus_tantivy_text_searches_total counter\n");
        out.push_str(&format!(
            "milvus_tantivy_text_searches_total {}\n",
            tv.text_searches
        ));
        out.push_str("# TYPE milvus_tantivy_inverted_prunes_total counter\n");
        out.push_str(&format!(
            "milvus_tantivy_inverted_prunes_total {}\n",
            tv.inverted_prunes
        ));
        out.push_str("# TYPE milvus_tantivy_zero_unpack_opens_total counter\n");
        out.push_str(&format!(
            "milvus_tantivy_zero_unpack_opens_total {}\n",
            tv.zero_unpack_opens
        ));
        out.push_str("# TYPE milvus_tantivy_hybrid_searches_total counter\n");
        out.push_str(&format!(
            "milvus_tantivy_hybrid_searches_total {}\n",
            tv.hybrid_searches
        ));
        out.push_str("# TYPE milvus_l1_tantivy_cache_bytes gauge\n");
        out.push_str(&format!(
            "milvus_l1_tantivy_cache_bytes {}\n",
            tv.cached_bytes
        ));

        // Vortex ZoneMap pruning metrics
        let (evals, pruned) = row_group_zone_map_pruning_stats();
        out.push_str("# TYPE milvus_vortex_row_groups_pruned_total counter\n");
        out.push_str(&format!("milvus_vortex_row_groups_pruned_total {pruned}\n"));
        out.push_str("# TYPE milvus_vortex_row_groups_evaluated_total counter\n");
        out.push_str(&format!("milvus_vortex_row_groups_evaluated_total {evals}\n"));

        out
    }
}
