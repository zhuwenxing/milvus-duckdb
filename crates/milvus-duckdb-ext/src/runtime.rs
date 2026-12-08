//! Shared Tokio runtime helper for bridging DuckDB sync table callbacks to
//! async `object_store` / `vortex` / `parquet` I/O.

use std::future::Future;

use duckdb_neo::{Error, Result};
use milvus_reader_core::Error as CoreError;

/// Execute an async core operation on the shared Milvus Tokio runtime.
pub(crate) fn block_on<F, T>(fut: F) -> Result<T>
where
    F: Future<Output = std::result::Result<T, CoreError>>,
{
    milvus_reader_core::TOKIO_RT
        .block_on(fut)
        .map_err(map_core_err)
}

pub(crate) fn map_core_err(err: CoreError) -> Error {
    Error::invalid_input(err.to_string())
}
