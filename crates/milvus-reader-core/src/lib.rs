//! Pure-Rust Milvus 3.0 StorageV3 reader built on the lightweight FDAV/P stack
//! (`Arrow 58` + `Vortex` + `Parquet 58` + `object_store 0.13`).
//!
//! Zero legacy baggage: supports StorageV3 OCF manifests, Vortex v2
//! (`milvus.v2_zoned_row_group`), Parquet column groups, and StorageV3 `_delta`
//! / L0 Parquet tombstones.

pub mod catalog;
pub mod cold_ivf;
pub mod error;
pub mod etcd_meta;
pub mod expr;
pub mod format;
pub mod index_artifact;
pub mod io;
pub(crate) mod l1_lru;
pub mod live;
pub mod lob;
#[cfg(feature = "knowhere")]
pub mod local_search;
pub mod manifest;
pub mod rest_client;
pub mod schema;
pub mod search;
pub mod segment;
pub mod storage_root;
#[cfg(all(unix, feature = "t4-cache"))]
pub mod t4_cache;
#[cfg(feature = "tantivy")]
pub mod text_search;
pub mod tombstone;

pub use catalog::{
    CatalogResolver, CollectionSnapshot, SNAPSHOT_SEGMENT_OCF_SCHEMA, SegmentSplit,
    SnapshotOcfResolver,
};
pub use cold_ivf::{
    ColdIvfIndex, ColdIvfStats, clear_cold_ivf_cache, cold_ivf_stats, is_cold_ivf_enabled,
    reset_cold_ivf_stats,
};
pub use error::{Error, Result};
pub use etcd_meta::{EtcdMetaConfig, EtcdMetaResolver};
pub use expr::{CmpOp, FilterExpr, LiteralValue};
pub use index_artifact::{
    DecodedMemoryIndexArtifact, INDEX_FILE_SLICE_META, MILVUS_BINLOG_MAGIC, NullableRowMap,
    StagedDiskIndexArtifact, VALID_DATA_COUNT_KEY, VALID_DATA_KEY, assemble_sliced_entries,
    disassemble_entries, encode_milvus_index_binlog, load_memory_index_artifact,
    stage_disk_index_artifact, unwrap_milvus_index_file,
};
pub use io::{StorageClient, StorageOptions};
pub use live::{LiveMilvusConfig, LiveMilvusResolver, SnapshotLease};
pub use lob::{
    FLAG_INLINE_DATA, FLAG_LOB_REFERENCE, LOB_REFERENCE_SIZE, build_lob_file_path,
    decode_lob_column, encode_external_lob_ref, encode_inline_lob,
};
#[cfg(feature = "knowhere")]
pub use local_search::{
    LocalIndexSearchStats, LocalVectorHit, LocalVectorSearchRequest, clear_local_index_cache,
    float_query_to_vector_buffer, infer_vector_dtype, is_similarity_metric,
    local_index_search_stats, local_search_output_schema, reset_local_index_search_stats,
    search_segments_local, search_segments_local_hits, warmup_segment_vector_indexes,
};
pub use manifest::{
    ColumnGroup, ColumnGroupFile, ColumnGroupFormat, DeltaLogEntry, ManifestIndexInfo,
    ManifestStatsEntry, STORAGE_V3_MANIFEST_WITH_STATS_AVRO_SCHEMA, StorageV3Manifest,
    TantivyArtifactLocation,
};
#[cfg(feature = "tantivy")]
pub use milvus_tantivy::{
    AnalyzedToken, AnalyzerInfo, analyze_text, drop_custom_analyzer, get_default_analyzer,
    list_analyzers, register_custom_analyzer, set_default_analyzer,
};
#[cfg(feature = "tantivy")]
pub use text_search::{
    LocalTextHit, LocalTextSearchRequest, TantivySearchStats, clear_tantivy_index_cache,
    reset_tantivy_search_stats, search_segments_text, search_segments_text_hits,
    tantivy_search_stats, text_search_output_schema, try_eval_filter_via_inverted_index,
    warmup_segment_text_indexes,
};
#[cfg(all(feature = "knowhere", feature = "tantivy"))]
pub use text_search::{
    LocalHybridSearchRequest, hybrid_search_output_schema, search_segments_hybrid,
};
pub use milvus_vortex_layout::{
    TOKIO_RT, reset_row_group_zone_map_pruning_stats, row_group_zone_map_pruning_stats,
};
pub use rest_client::{
    CollectionDescription, CreateCollectionSpec, CreateFieldSpec, DescribedField,
    MilvusRestClient, MilvusRestConfig, SegmentMetaInfo, WriteSummary, filter_expr_to_milvus_expr,
    json_rows_to_record_batch, record_batch_to_json_rows,
};
pub use schema::{
    MilvusDataType, MilvusDefaultValue, MilvusField, MilvusSchema, ROW_ID_FIELD_ID,
    TIMESTAMP_FIELD_ID, sparse_vector_arrow_type,
};
pub use search::{SearchHit, SearchRequest, execute_remote_search};
pub use segment::{DEFAULT_BATCH_SIZE, SegmentScanOptions, SegmentScanStats, TwoPhaseSegmentReader};
pub use storage_root::{
    DiscoveredCollection, StorageCollectionTarget, StorageRootResolver,
    is_insert_log_collection_uri, parse_storage_root_uri,
};
#[cfg(all(unix, feature = "t4-cache"))]
pub use t4_cache::{
    T4CacheConfig, T4CacheStats, clear_t4_cache_registry, reset_t4_cache_stats, t4_cache_stats,
    wrap_remote_store_with_t4, wrap_store_with_t4_config,
};
pub use tombstone::TombstoneIndex;
