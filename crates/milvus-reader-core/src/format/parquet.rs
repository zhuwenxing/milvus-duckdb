//! Parquet column-group reader built on `arrow-rs` `parquet 58` async reader
//! over `object_store 0.13`, supporting projection pushdown and sparse
//! [`RowSelection`] materialization.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use futures::TryStreamExt;
use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
use parquet::arrow::async_reader::ParquetObjectReader;
use parquet::arrow::{ParquetRecordBatchStreamBuilder, ProjectionMask};

use crate::error::{Error, Result};
use crate::expr::FilterExpr;
use crate::format::ColumnGroupReader;
use crate::io::StorageClient;
use crate::manifest::ColumnGroup;

pub struct ParquetGroupReader {
    client: StorageClient,
    files: Vec<ParquetFileMeta>,
    schema: SchemaRef,
    total_rows: u64,
}

struct ParquetFileMeta {
    path: String,
    row_offset: u64,
    row_count: u64,
}

impl ParquetGroupReader {
    pub async fn open(client: &StorageClient, group: &ColumnGroup) -> Result<Self> {
        if group.files.is_empty() {
            return Err(Error::Manifest("Parquet column group has no files".into()));
        }
        let mut files = Vec::with_capacity(group.files.len());
        let mut total_rows = 0u64;
        let mut schema: Option<SchemaRef> = None;

        for entry in &group.files {
            let obj_path = client.resolve(&entry.path);
            let reader = ParquetObjectReader::new(client.store(), obj_path);
            let builder = ParquetRecordBatchStreamBuilder::new(reader).await?;
            let file_rows = builder.metadata().file_metadata().num_rows().max(0) as u64;
            if schema.is_none() {
                schema = Some(Arc::clone(builder.schema()));
            }
            files.push(ParquetFileMeta {
                path: entry.path.clone(),
                row_offset: total_rows,
                row_count: file_rows,
            });
            total_rows += file_rows;
        }

        let schema =
            schema.ok_or_else(|| Error::Manifest("failed to infer Parquet schema".into()))?;
        Ok(Self {
            client: client.clone(),
            files,
            schema,
            total_rows,
        })
    }

    fn projection_mask(
        schema_descr: &parquet::schema::types::SchemaDescriptor,
        arrow_schema: &SchemaRef,
        columns: &[String],
    ) -> Result<ProjectionMask> {
        let mut root_indices = Vec::with_capacity(columns.len());
        for col in columns {
            let idx = arrow_schema.index_of(col).map_err(|_| {
                Error::Manifest(format!("column {col:?} not found in Parquet column group"))
            })?;
            root_indices.push(idx);
        }
        Ok(ProjectionMask::roots(schema_descr, root_indices))
    }

    fn build_row_selection(local_indices: &[u64], file_rows: u64) -> RowSelection {
        let mut selectors = Vec::new();
        let mut cursor = 0u64;
        for &idx in local_indices {
            if idx > cursor {
                selectors.push(RowSelector::skip((idx - cursor) as usize));
            }
            selectors.push(RowSelector::select(1));
            cursor = idx + 1;
        }
        if file_rows > cursor {
            selectors.push(RowSelector::skip((file_rows - cursor) as usize));
        }
        RowSelection::from(selectors)
    }

    fn reorder_columns(batch: RecordBatch, requested: &[String]) -> Result<RecordBatch> {
        let mut cols = Vec::with_capacity(requested.len());
        let mut fields = Vec::with_capacity(requested.len());
        let schema = batch.schema();
        for name in requested {
            let idx = schema.index_of(name)?;
            fields.push(Arc::clone(&schema.fields()[idx]));
            cols.push(Arc::clone(batch.column(idx)));
        }
        Ok(RecordBatch::try_new(
            Arc::new(arrow_schema::Schema::new(fields)),
            cols,
        )?)
    }
}

#[async_trait]
impl ColumnGroupReader for ParquetGroupReader {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn row_count(&self) -> u64 {
        self.total_rows
    }

    async fn scan_columns(
        &self,
        columns: &[String],
        _filter: Option<&FilterExpr>,
    ) -> Result<Vec<RecordBatch>> {
        let mut out = Vec::new();
        for meta in &self.files {
            let obj_path = self.client.resolve(&meta.path);
            let reader = ParquetObjectReader::new(self.client.store(), obj_path);
            let builder = ParquetRecordBatchStreamBuilder::new(reader).await?;
            let mask = Self::projection_mask(builder.parquet_schema(), builder.schema(), columns)?;
            let mut stream = builder.with_projection(mask).build()?;
            while let Some(batch) = stream.try_next().await? {
                if batch.num_rows() == 0 {
                    continue;
                }
                out.push(Self::reorder_columns(batch, columns)?);
            }
        }
        Ok(out)
    }

    async fn take_rows(&self, columns: &[String], row_indices: &[u64]) -> Result<Vec<RecordBatch>> {
        if row_indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for meta in &self.files {
            let start = meta.row_offset;
            let end = start + meta.row_count;
            let local_indices: Vec<u64> = row_indices
                .iter()
                .copied()
                .filter(|&idx| idx >= start && idx < end)
                .map(|idx| idx - start)
                .collect();
            if local_indices.is_empty() {
                continue;
            }
            let selection = Self::build_row_selection(&local_indices, meta.row_count);
            let obj_path = self.client.resolve(&meta.path);
            let reader = ParquetObjectReader::new(self.client.store(), obj_path);
            let builder = ParquetRecordBatchStreamBuilder::new(reader).await?;
            let mask = Self::projection_mask(builder.parquet_schema(), builder.schema(), columns)?;
            let mut stream = builder
                .with_projection(mask)
                .with_row_selection(selection)
                .build()?;
            while let Some(batch) = stream.try_next().await? {
                if batch.num_rows() == 0 {
                    continue;
                }
                out.push(Self::reorder_columns(batch, columns)?);
            }
        }
        Ok(out)
    }
}
