//! Unified column-group readers for StorageV3 (`vortex` and `parquet`).

pub mod parquet;
pub mod vortex;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;

use crate::error::Result;
use crate::expr::FilterExpr;
use crate::io::StorageClient;
use crate::manifest::{ColumnGroup, ColumnGroupFormat};

/// Common interface implemented by both [`vortex::VortexGroupReader`] and
/// [`parquet::ParquetGroupReader`].
#[async_trait]
pub trait ColumnGroupReader: Send + Sync {
    /// Arrow 58 schema of this column group.
    fn schema(&self) -> SchemaRef;

    /// Total logical row count in this column group.
    fn row_count(&self) -> u64;

    /// Read the requested `columns` sequentially, optionally pushing down
    /// `filter` for coarse pruning (exact evaluation may still occur in Phase 1).
    /// Returns `(batch, original_row_indices)` where `original_row_indices` is
    /// `Some(ids)` when rows were pruned inside the reader and `None` when the
    /// batch covers contiguous rows starting at 0 across batches.
    async fn scan_columns(
        &self,
        columns: &[String],
        filter: Option<&FilterExpr>,
    ) -> Result<Vec<RecordBatch>>;

    /// Sparse/point read of exact logical `row_indices` (sorted ascending) for
    /// the requested `columns`.
    ///
    /// - Vortex uses compressed random `take` (`Selection::IncludeByIndex`).
    /// - Parquet uses `RowSelection` to skip unneeded pages/row groups.
    async fn take_rows(
        &self,
        columns: &[String],
        row_indices: &[u64],
    ) -> Result<Vec<RecordBatch>>;

    /// Optional fast path for Phase 1 pruning: return exact matching row indices
    /// via native format pushdown (e.g., Vortex `milvus.v2_zoned_row_group` ZoneMap).
    /// Returns `Ok(None)` if pushdown is not supported for this filter/format.
    async fn scan_matching_row_indices(&self, _filter: &FilterExpr) -> Result<Option<Vec<u64>>> {
        Ok(None)
    }
}

/// Open a StorageV3 column group according to its declared physical format.
pub async fn open_column_group(
    client: &StorageClient,
    group: &ColumnGroup,
) -> Result<Box<dyn ColumnGroupReader>> {
    match group.format {
        ColumnGroupFormat::Vortex => {
            let reader = vortex::VortexGroupReader::open(client, group).await?;
            Ok(Box::new(reader))
        }
        ColumnGroupFormat::Parquet => {
            let reader = parquet::ParquetGroupReader::open(client, group).await?;
            Ok(Box::new(reader))
        }
    }
}
