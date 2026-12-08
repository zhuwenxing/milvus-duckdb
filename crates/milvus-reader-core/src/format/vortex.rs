//! Vortex column-group reader built on `zilliztech/vortex` +
//! `milvus-vortex-layout` (`milvus.v2_zoned_row_group`).

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_schema::{Field, Schema, SchemaRef};
use async_trait::async_trait;
use futures::TryStreamExt;
use milvus_vortex_layout::vortex_session;
use vortex::array::arrow::ArrowSessionExt;
use vortex::array::{ArrayRef, VortexSessionExecute};
use vortex::buffer::Buffer;
use vortex::dtype::{FieldName, Nullability};
use vortex::expr::{pack, root, select};
use vortex::file::{OpenOptionsSessionExt, VortexFile};
use vortex::layout::layouts::row_idx::row_idx;
use vortex::scan::selection::Selection;

use crate::error::{Error, Result};
use crate::expr::FilterExpr;
use crate::format::ColumnGroupReader;
use crate::io::StorageClient;
use crate::manifest::ColumnGroup;

/// Reader for a StorageV3 Vortex column group (one or more `.vortex` files).
pub struct VortexGroupReader {
    files: Vec<OpenedVortexFile>,
    schema: SchemaRef,
    total_rows: u64,
    declared_columns: Vec<String>,
}

struct OpenedVortexFile {
    file: VortexFile,
    row_offset: u64,
    row_count: u64,
    natural_splits: usize,
}

impl VortexGroupReader {
    pub async fn open(client: &StorageClient, group: &ColumnGroup) -> Result<Self> {
        if group.files.is_empty() {
            return Err(Error::Manifest("Vortex column group has no files".into()));
        }
        let session = vortex_session();
        let store = client.store();

        let mut files = Vec::with_capacity(group.files.len());
        let mut total_rows = 0u64;
        let mut schema: Option<SchemaRef> = None;

        for entry in &group.files {
            let file = if let Some(local_path) = client.resolve_local_path(&entry.path) {
                session.open_options().open_path(local_path).await?
            } else {
                let obj_path = client.resolve(&entry.path);
                session
                    .open_options()
                    .open_object_store(&store, obj_path.as_ref())
                    .await?
            };

            let file_rows = file.row_count();
            let natural_splits = file.splits()?.len().max(1);
            if schema.is_none() {
                let arrow_schema = file.dtype().to_arrow_schema()?;
                schema = Some(Arc::new(arrow_schema));
            }
            files.push(OpenedVortexFile {
                file,
                row_offset: total_rows,
                row_count: file_rows,
                natural_splits,
            });
            total_rows += file_rows;
        }

        let schema = schema.ok_or_else(|| Error::Manifest("failed to infer Vortex schema".into()))?;
        let declared_columns = if group.columns.is_empty() {
            schema.fields().iter().map(|f| f.name().clone()).collect()
        } else {
            group.columns.clone()
        };

        Ok(Self {
            files,
            schema,
            total_rows,
            declared_columns,
        })
    }

    fn vortex_array_to_batch(array: ArrayRef) -> Result<RecordBatch> {
        let session = vortex_session();
        let mut ctx = session.create_execution_ctx();
        let arrow_arr = session.arrow().execute_arrow(array, None, &mut ctx)?;
        Ok(RecordBatch::from(arrow_arr.as_struct().clone()))
    }

    fn projection_expr(columns: &[String]) -> vortex::expr::Expression {
        let names: Vec<FieldName> = columns.iter().map(|c| FieldName::from(c.as_str())).collect();
        select(names, root())
    }

    /// Evaluate `filter` directly inside Vortex (activating `milvus.v2_zoned_row_group`
    /// ZoneMap pruning) and return exact matching logical row indices across all
    /// files in this column group.
    pub async fn scan_matching_row_indices(&self, filter: &FilterExpr) -> Result<Option<Vec<u64>>> {
        let Some(vortex_expr) = filter.to_vortex_expr(&self.declared_columns) else {
            return Ok(None);
        };
        let row_idx_proj = pack(
            [(FieldName::from("__row_idx"), row_idx())],
            Nullability::NonNullable,
        );
        let mut indices = Vec::new();

        for opened in &self.files {
            let scan = opened
                .file
                .scan()?
                .with_projection(row_idx_proj.clone())
                .with_filter(vortex_expr.clone());
            let stream = scan.into_array_stream()?;
            futures::pin_mut!(stream);
            while let Some(array) = stream.try_next().await? {
                if array.is_empty() {
                    continue;
                }
                let batch = Self::vortex_array_to_batch(array)?;
                let col = batch
                    .column(0)
                    .as_primitive::<arrow_array::types::UInt64Type>();
                for i in 0..col.len() {
                    indices.push(opened.row_offset + col.value(i));
                }
            }
        }
        Ok(Some(indices))
    }
}

#[async_trait]
impl ColumnGroupReader for VortexGroupReader {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn row_count(&self) -> u64 {
        self.total_rows
    }

    async fn scan_columns(
        &self,
        columns: &[String],
        filter: Option<&FilterExpr>,
    ) -> Result<Vec<RecordBatch>> {
        let proj = Self::projection_expr(columns);
        let vortex_filter = filter.and_then(|f| f.to_vortex_expr(&self.declared_columns));
        let mut out = Vec::new();

        for opened in &self.files {
            let mut scan = opened.file.scan()?.with_projection(proj.clone());
            if let Some(expr) = &vortex_filter {
                scan = scan.with_filter(expr.clone());
            }
            let stream = scan.into_array_stream()?;
            futures::pin_mut!(stream);
            while let Some(array) = stream.try_next().await? {
                if array.is_empty() {
                    continue;
                }
                out.push(Self::vortex_array_to_batch(array)?);
            }
        }
        Ok(out)
    }

    async fn take_rows(&self, columns: &[String], row_indices: &[u64]) -> Result<Vec<RecordBatch>> {
        if row_indices.is_empty() {
            return Ok(Vec::new());
        }
        let proj = Self::projection_expr(columns);
        let mut out = Vec::new();

        for opened in &self.files {
            let start = opened.row_offset;
            let end = start + opened.row_count;
            let local_indices: Vec<u64> = row_indices
                .iter()
                .copied()
                .filter(|&idx| idx >= start && idx < end)
                .map(|idx| idx - start)
                .collect();
            if local_indices.is_empty() {
                continue;
            }

            let merge_into_ranges = local_indices.len() > opened.natural_splits;
            let selection = Selection::IncludeByIndex(Buffer::copy_from(local_indices.as_slice()));
            let scan = opened
                .file
                .scan()?
                .with_projection(proj.clone())
                .with_selection(selection)
                .with_concurrency(128)
                .with_split_row_indices(merge_into_ranges);

            let stream = scan.into_array_stream()?;
            futures::pin_mut!(stream);
            while let Some(array) = stream.try_next().await? {
                if array.is_empty() {
                    continue;
                }
                out.push(Self::vortex_array_to_batch(array)?);
            }
        }

        // Preserve exact output schema even if a batch was empty.
        if out.is_empty() {
            let fields: Vec<Arc<Field>> = columns
                .iter()
                .filter_map(|name| self.schema.field_with_name(name).ok().cloned().map(Arc::new))
                .collect();
            if fields.len() == columns.len() {
                out.push(RecordBatch::new_empty(Arc::new(Schema::new(fields))));
            }
        }

        Ok(out)
    }

    async fn scan_matching_row_indices(&self, filter: &FilterExpr) -> Result<Option<Vec<u64>>> {
        VortexGroupReader::scan_matching_row_indices(self, filter).await
    }
}
