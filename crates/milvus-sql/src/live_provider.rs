//! Real-time (non-snapshot) DataFusion 53 [`TableProvider`] backed by
//! [`milvus_reader_core::MilvusRestClient`].
//!
//! Sees real-time **Growing + Sealed** data with Strong consistency (no Snapshot
//! created) and supports `INSERT`, `UPSERT`, `DELETE`, `FLUSH`, `LOAD`, and
//! live vector ANN pushdown (`ORDER BY vector_distance(...) LIMIT k`).

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{Schema, SchemaRef};
use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::datasource::{TableProvider, TableType};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_expr::EquivalenceProperties;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use futures::{StreamExt, stream};
use milvus_reader_core::{
    CollectionDescription, FilterExpr, MilvusRestClient, filter_expr_to_milvus_expr,
};

use crate::provider::df_expr_to_filter;

/// Real-time read-write Milvus 3.0 table (no Snapshot required).
pub struct MilvusLiveTableProvider {
    pub qualified_name: String,
    pub collection_name: String,
    pub rest: MilvusRestClient,
    pub description: CollectionDescription,
    pub consistency_level: Option<String>,
}

impl fmt::Debug for MilvusLiveTableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MilvusLiveTableProvider")
            .field("qualified_name", &self.qualified_name)
            .field("collection_name", &self.collection_name)
            .field("endpoint", &self.rest.config().endpoint)
            .finish()
    }
}

impl MilvusLiveTableProvider {
    pub async fn connect(
        qualified_name: impl Into<String>,
        collection_name: impl Into<String>,
        rest: MilvusRestClient,
        consistency_level: Option<String>,
    ) -> DfResult<Self> {
        let collection_name = collection_name.into();
        let description = rest
            .describe_collection(&collection_name)
            .await
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        Ok(Self {
            qualified_name: qualified_name.into(),
            collection_name,
            rest,
            description,
            consistency_level,
        })
    }

    pub fn arrow_schema(&self) -> SchemaRef {
        Arc::clone(&self.description.arrow_schema)
    }
}

#[async_trait]
impl TableProvider for MilvusLiveTableProvider {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.description.arrow_schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|e| {
                if df_expr_to_filter(e).is_some() {
                    TableProviderFilterPushDown::Inexact
                } else {
                    TableProviderFilterPushDown::Unsupported
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let base_schema = &self.description.arrow_schema;
        let (projected_schema, fetch_schema, output_fields) = match projection {
            Some(indices) if indices.is_empty() => {
                // `SELECT COUNT(*)`: fetch only PK column to minimize network payload
                let pk = self
                    .description
                    .primary_key
                    .clone()
                    .or_else(|| base_schema.fields().first().map(|f| f.name().clone()))
                    .unwrap_or_else(|| "id".into());
                let pk_field = base_schema
                    .field_with_name(&pk)
                    .cloned()
                    .unwrap_or_else(|_| base_schema.field(0).clone());
                (
                    Arc::new(Schema::empty()),
                    Arc::new(Schema::new(vec![pk_field])),
                    vec![pk],
                )
            }
            Some(indices) => {
                let fields: Vec<_> = indices
                    .iter()
                    .map(|&i| base_schema.field(i).clone())
                    .collect();
                let names: Vec<String> = fields.iter().map(|f| f.name().clone()).collect();
                let s = Arc::new(Schema::new(fields));
                (Arc::clone(&s), s, names)
            }
            None => {
                let names: Vec<String> = base_schema
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect();
                (Arc::clone(base_schema), Arc::clone(base_schema), names)
            }
        };

        let milvus_filter = filters
            .iter()
            .filter_map(df_expr_to_filter)
            .reduce(FilterExpr::and)
            .map(|f| filter_expr_to_milvus_expr(&f))
            .unwrap_or_default();

        Ok(Arc::new(MilvusLiveScanExec::new(
            self.collection_name.clone(),
            self.rest.clone(),
            projected_schema,
            fetch_schema,
            output_fields,
            milvus_filter,
            limit,
            self.consistency_level.clone(),
        )))
    }
}

struct MilvusLiveScanExec {
    collection_name: String,
    rest: MilvusRestClient,
    projected_schema: SchemaRef,
    fetch_schema: SchemaRef,
    output_fields: Vec<String>,
    filter: String,
    limit: Option<usize>,
    consistency_level: Option<String>,
    properties: Arc<PlanProperties>,
}

impl fmt::Debug for MilvusLiveScanExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MilvusLiveScanExec")
            .field("collection", &self.collection_name)
            .field("filter", &self.filter)
            .field("limit", &self.limit)
            .finish()
    }
}

impl MilvusLiveScanExec {
    #[allow(clippy::too_many_arguments)]
    fn new(
        collection_name: String,
        rest: MilvusRestClient,
        projected_schema: SchemaRef,
        fetch_schema: SchemaRef,
        output_fields: Vec<String>,
        filter: String,
        limit: Option<usize>,
        consistency_level: Option<String>,
    ) -> Self {
        let properties = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&projected_schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            collection_name,
            rest,
            projected_schema,
            fetch_schema,
            output_fields,
            filter,
            limit,
            consistency_level,
            properties,
        }
    }
}

impl DisplayAs for MilvusLiveScanExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MilvusLiveScanExec: collection={}, filter={:?}, limit={:?}",
            self.collection_name, self.filter, self.limit
        )
    }
}

impl ExecutionPlan for MilvusLiveScanExec {
    fn name(&self) -> &str {
        "MilvusLiveScanExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let schema = Arc::clone(&self.projected_schema);
        if partition > 0 {
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                schema,
                stream::empty(),
            )));
        }

        let rest = self.rest.clone();
        let col = self.collection_name.clone();
        let filter = self.filter.clone();
        let output_fields = self.output_fields.clone();
        let limit = self.limit;
        let consistency = self.consistency_level.clone();
        let fetch_schema = Arc::clone(&self.fetch_schema);
        let projected_schema = Arc::clone(&self.projected_schema);

        let fut = async move {
            let batch = rest
                .query_live(
                    &col,
                    &filter,
                    &output_fields,
                    limit,
                    None,
                    consistency.as_deref(),
                    &fetch_schema,
                )
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;

            let final_batch = if projected_schema.fields().is_empty() {
                RecordBatch::try_new_with_options(
                    projected_schema,
                    vec![],
                    &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
                )?
            } else {
                batch
            };
            let out: Vec<DfResult<RecordBatch>> = if final_batch.num_rows() == 0 {
                vec![]
            } else {
                vec![Ok(final_batch)]
            };
            Ok::<_, DataFusionError>(stream::iter(out))
        };

        let flat = futures::stream::once(fut).flat_map(|res| match res {
            Ok(s) => futures::future::Either::Left(s),
            Err(e) => futures::future::Either::Right(stream::once(async move { Err(e) })),
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, flat)))
    }
}
