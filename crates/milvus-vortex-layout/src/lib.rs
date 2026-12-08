//! Milvus StorageV3 custom Vortex layout (`milvus.v2_zoned_row_group`) and
//! pre-configured [`VortexSession`] builder.
//!
//! Aligned with `milvus-storage` `main` (`953f0b5f`): registers the
//! `RowGroupZoneMapLayoutEncoding` vtable so Milvus Vortex v2 files can be read
//! with native RowGroup ZoneMap pruning and sparse row `take`.

mod layout_v2;

use std::sync::LazyLock;

use vortex::VortexSessionDefault;
use vortex::array::{ArrayRef, Canonical, ExecutionCtx, IntoArray};
use vortex::encodings::zstd::Zstd;
use vortex::error::VortexResult;
use vortex::io::runtime::BlockingRuntime;
use vortex::io::runtime::tokio::TokioRuntime;
use vortex::io::session::RuntimeSessionExt;
use vortex::layout::LayoutEncodingRef;
use vortex::layout::session::LayoutSessionExt;
use vortex::session::VortexSession;
use vortex_btrblocks::{ArrayAndStats, CascadingCompressor, CompressorContext, Scheme};
use vortex_compressor::estimate::{CompressionEstimate, EstimateVerdict};

pub use layout_v2::{
    ColumnZoneMetadata, LAYOUT_ID, RowGroupZoneMapLayout, RowGroupZoneMapLayoutEncoding,
    RowGroupZoneMapMetadata, RowGroupZoneMapStrategy, build_row_group_strategy,
    reset_row_group_zone_map_pruning_stats, row_group_zone_map_pruning_stats,
};

/// Shared Tokio runtime backing Vortex blocking I/O adapters.
pub static TOKIO_RT: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("milvus-vortex-rt")
        .build()
        .expect("failed to initialize shared tokio runtime")
});

/// Shared Vortex runtime adapter backed by [`TOKIO_RT`].
pub static VORTEX_RT: LazyLock<TokioRuntime> =
    LazyLock::new(|| TokioRuntime::new(TOKIO_RT.handle().clone()));

/// Global [`VortexSession`] with Milvus's `milvus.v2_zoned_row_group` layout
/// encoding registered.
pub static VORTEX_SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
    build_session_with_runtime(&VORTEX_RT)
});

/// Build a [`VortexSession`] attached to `runtime` with Milvus's custom
/// `milvus.v2_zoned_row_group` layout encoding registered.
pub fn build_session_with_runtime(runtime: &TokioRuntime) -> VortexSession {
    let session = VortexSession::default().with_handle(runtime.handle());
    session.layouts().register(LayoutEncodingRef::new_ref(
        RowGroupZoneMapLayoutEncoding.as_ref(),
    ));
    session
}

/// Return a clone of the shared Milvus-configured [`VortexSession`].
pub fn vortex_session() -> VortexSession {
    VORTEX_SESSION.clone()
}

/// Per-value Zstd level 3 compression scheme for UTF-8 columns (`values_per_frame = 1`),
/// matching `milvus-storage`'s writer policy for sparse row takes.
#[derive(Debug, Copy, Clone)]
pub struct StringZstdScheme;

impl Scheme for StringZstdScheme {
    fn scheme_name(&self) -> &'static str {
        "milvus.string.zstd"
    }

    fn matches(&self, canonical: &Canonical) -> bool {
        canonical.dtype().is_utf8()
    }

    fn expected_compression_ratio(
        &self,
        _data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        _exec_ctx: &mut ExecutionCtx,
    ) -> CompressionEstimate {
        CompressionEstimate::Verdict(EstimateVerdict::AlwaysUse)
    }

    fn compress(
        &self,
        _compressor: &CascadingCompressor,
        data: &ArrayAndStats,
        _compress_ctx: CompressorContext,
        exec_ctx: &mut ExecutionCtx,
    ) -> VortexResult<ArrayRef> {
        let compacted = data.array_as_varbinview().into_owned().compact_buffers()?;
        Ok(Zstd::from_var_bin_view_without_dict(&compacted, 3, 1, exec_ctx)?.into_array())
    }
}
