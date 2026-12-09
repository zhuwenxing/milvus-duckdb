use duckdb_neo::{
    DuckDBType, Result,
    extension::Extension,
    scalar::MicroScalar,
    signature::{FunctionDocumentationBuilder, SignatureBuilder},
    vector::Vector,
};

pub(crate) fn register(extension: &Extension) -> Result<()> {
    MicroScalar::with_signature(
        "milvus_version",
        SignatureBuilder::new()
            .return_type(String::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example("version", "SELECT milvus_version()")
                    .description(
                        "Return the milvus DuckDB 2.0 extension version and StorageV3 stack info.",
                    ),
            ),
        |_context, _input, mut output: Vector<'_, String>| {
            let mut writer = output.writer()?;
            for row in 0..writer.len() {
                writer.set(
                    row,
                    concat!(
                        "milvus ",
                        env!("CARGO_PKG_VERSION"),
                        " (StorageV3 · Vortex+Parquet · Knowhere C ABI v1 · Tantivy V7 · t4 L2 Cache · Arrow 58 · DuckDB 2.0.1)"
                    ),
                )?;
            }
            Ok(())
        },
    )
    .register(extension)?;

    MicroScalar::with_signature(
        "milvus_pruning_stats",
        SignatureBuilder::new()
            .return_type(String::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example("pruning stats", "SELECT milvus_pruning_stats()")
                    .description(
                        "Return Vortex milvus.v2_zoned_row_group ZoneMap pruning counters (evals, pruned_row_groups).",
                    ),
            ),
        |_context, _input, mut output: Vector<'_, String>| {
            let (evals, pruned) = milvus_reader_core::row_group_zone_map_pruning_stats();
            let summary = format!("evals={evals},pruned_row_groups={pruned}");
            let mut writer = output.writer()?;
            for row in 0..writer.len() {
                writer.set(row, summary.as_str())?;
            }
            Ok(())
        },
    )
    .register(extension)?;

    MicroScalar::with_signature(
        "milvus_index_stats",
        SignatureBuilder::new()
            .return_type(String::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example("index stats", "SELECT milvus_index_stats()")
                    .description(
                        "Return in-process Knowhere vector index cache and execution counters.",
                    ),
            ),
        |_context, _input, mut output: Vector<'_, String>| {
            let s = milvus_reader_core::local_index_search_stats();
            let summary = format!(
                "cache_hits={},cache_misses={},indexed_searches={},bruteforce_fallbacks={},cold_ivf_searches={},cold_ivf_bytes_read={},cold_ivf_bytes_saved={}",
                s.cache_hits,
                s.cache_misses,
                s.indexed_searches,
                s.bruteforce_fallbacks,
                s.cold_ivf_searches,
                s.cold_ivf_bytes_read,
                s.cold_ivf_bytes_saved
            );
            let mut writer = output.writer()?;
            for row in 0..writer.len() {
                writer.set(row, summary.as_str())?;
            }
            Ok(())
        },
    )
    .register(extension)?;

    MicroScalar::with_signature(
        "milvus_text_index_stats",
        SignatureBuilder::new()
            .return_type(String::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example("text index stats", "SELECT milvus_text_index_stats()")
                    .description(
                        "Return in-process Tantivy BM25, INVERTED pruning, zero-unpack MVSIDXV3, and Hybrid RRF counters.",
                    ),
            ),
        |_context, _input, mut output: Vector<'_, String>| {
            let s = milvus_reader_core::tantivy_search_stats();
            let summary = format!(
                "cache_hits={},cache_misses={},text_searches={},inverted_prunes={},hybrid_searches={},zero_unpack_opens={}",
                s.cache_hits,
                s.cache_misses,
                s.text_searches,
                s.inverted_prunes,
                s.hybrid_searches,
                s.zero_unpack_opens
            );
            let mut writer = output.writer()?;
            for row in 0..writer.len() {
                writer.set(row, summary.as_str())?;
            }
            Ok(())
        },
    )
    .register(extension)?;

    MicroScalar::with_signature(
        "milvus_cache_stats",
        SignatureBuilder::new()
            .return_type(String::logical_type(extension)?)
            .documentation(
                FunctionDocumentationBuilder::new()
                    .add_category("milvus")
                    .add_example("cache stats", "SELECT milvus_cache_stats()")
                    .description(
                        "Return unified L2 spiraldb/t4 object-store block cache and L1 LRU index handle cache counters.",
                    ),
            ),
        |_context, _input, mut output: Vector<'_, String>| {
            let t4 = milvus_reader_core::t4_cache_stats();
            let vec = milvus_reader_core::local_index_search_stats();
            let txt = milvus_reader_core::tantivy_search_stats();
            let summary = format!(
                "t4_enabled={},t4_instances={},t4_mem_hits={},t4_disk_hits={},t4_remote_reads={},t4_mem_evictions={},t4_disk_evictions={},t4_fallbacks={},l1_vec_bytes={},l1_vec_evictions={},l1_tantivy_bytes={},l1_tantivy_evictions={},tantivy_zero_unpack_opens={}",
                t4.enabled,
                t4.instances,
                t4.memory_hits,
                t4.disk_hits,
                t4.remote_reads,
                t4.memory_evictions,
                t4.disk_evictions,
                t4.fallback_errors,
                vec.cached_bytes,
                vec.evictions,
                txt.cached_bytes,
                txt.evictions,
                txt.zero_unpack_opens
            );
            let mut writer = output.writer()?;
            for row in 0..writer.len() {
                writer.set(row, summary.as_str())?;
            }
            Ok(())
        },
    )
    .register(extension)?;

    Ok(())
}
