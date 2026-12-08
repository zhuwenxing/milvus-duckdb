//! DuckDB 2.0.1 C Extension API v2 entrypoint for `milvus`.

mod arrow_bridge;
mod functions;
mod pushdown;
mod runtime;

use duckdb_loadable_macros::duckdb_entrypoint_c_api_v2;
use duckdb_neo::Result;
use duckdb_neo::extension::Extension;

pub fn register(extension: &Extension) -> Result<()> {
    functions::version::register(extension)?;
    functions::vector_ops::register(extension)?;
    functions::manifest_info::register(extension)?;
    functions::segment_scan::register(extension)?;
    functions::scan::register(extension)?;
    functions::live_scan::register(extension)?;
    functions::search::register(extension)?;
    functions::vector_search::register(extension)?;
    functions::text_search::register(extension)?;
    functions::analyzer::register(extension)?;
    functions::live_crud::register(extension)?;
    functions::storage_root::register(extension)?;
    Ok(())
}

#[duckdb_entrypoint_c_api_v2(extension_name = "milvus", api_version = "2.0.1")]
pub fn entrypoint(extension: &Extension) -> Result<()> {
    register(extension)
}
