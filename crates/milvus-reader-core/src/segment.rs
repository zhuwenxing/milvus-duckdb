//! Two-phase late-materializing StorageV3 segment reader with full Milvus 3.0
//! schema alignment (`field_id` mapping, dense/sparse vector decoding, inline &
//! external Vortex TEXT LOB resolution, Timestamptz, JSON, and default values).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow::compute::concat_batches;
use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{Array, ArrayRef, RecordBatch, new_null_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};

use crate::error::{Error, Result};
use crate::expr::FilterExpr;
use crate::format::{ColumnGroupReader, open_column_group};
use crate::io::StorageClient;
use crate::manifest::StorageV3Manifest;
use crate::schema::{
    MilvusDataType, MilvusField, MilvusSchema, ROW_ID_FIELD_ID, TIMESTAMP_FIELD_ID,
    decode_milvus_column, materialize_missing_column,
};
use crate::tombstone::TombstoneIndex;

/// Default output batch size matching DuckDB's standard vector size (2048).
pub const DEFAULT_BATCH_SIZE: usize = 2048;

/// Execution options for [`TwoPhaseSegmentReader::scan`].
#[derive(Debug, Clone)]
pub struct SegmentScanOptions {
    /// Logical column names to output in order. `None` outputs all schema columns.
    pub projection: Option<Vec<String>>,
    /// Optional filter predicate (expressed in logical column names).
    pub filter: Option<FilterExpr>,
    /// Apply delta-log tombstones (`delete_ts > insert_ts`). Defaults to `true`.
    pub apply_deletes: bool,
    /// Logical or physical primary-key column name used for tombstone matching.
    pub pk_column: Option<String>,
    /// Logical or physical timestamp column name used for tombstone matching.
    pub ts_column: Option<String>,
    /// Maximum rows per emitted Arrow [`RecordBatch`].
    pub batch_size: usize,
}

impl Default for SegmentScanOptions {
    fn default() -> Self {
        Self {
            projection: None,
            filter: None,
            apply_deletes: true,
            pk_column: None,
            ts_column: None,
            batch_size: DEFAULT_BATCH_SIZE,
        }
    }
}

/// Statistics captured for a single segment scan (useful for observability & benchmarks).
#[derive(Debug, Clone, Default)]
pub struct SegmentScanStats {
    pub total_rows: u64,
    pub surviving_rows: u64,
    pub used_vortex_zone_map_pushdown: bool,
    pub skipped_wide_groups: bool,
}

/// Opened StorageV3 segment combining all column groups, Milvus schema mapping,
/// and applicable tombstones.
pub struct TwoPhaseSegmentReader {
    client: StorageClient,
    manifest: StorageV3Manifest,
    groups: Vec<Box<dyn ColumnGroupReader>>,
    /// Physical column name -> index into `groups`.
    physical_to_group: HashMap<String, usize>,
    /// Logical column name -> physical column name (present in `physical_to_group`).
    logical_to_physical: HashMap<String, String>,
    /// Optional Milvus field metadata per logical column name (for decoding & defaults).
    logical_fields: HashMap<String, MilvusField>,
    /// Output Arrow 58 logical schema.
    schema: SchemaRef,
    total_rows: u64,
    tombstones: TombstoneIndex,
}

impl TwoPhaseSegmentReader {
    /// Open a raw StorageV3 segment without an external Milvus CollectionSchema
    /// (columns are exposed under their physical Vortex/Parquet names).
    pub async fn open(
        client: &StorageClient,
        manifest: StorageV3Manifest,
        extra_l0_deltalogs: &[String],
    ) -> Result<Self> {
        Self::open_with_schema(client, manifest, extra_l0_deltalogs, None, false).await
    }

    /// Open a StorageV3 segment aligned with a Milvus 3.0 [`MilvusSchema`].
    ///
    /// Automatically resolves physical `field_id` (`"0"`, `"1"`, `"100"`, ...) or
    /// `external_field` columns to their logical field names, decodes vectors,
    /// sparse vectors, Timestamptz, JSON, and inline/external Vortex TEXT LOBs.
    pub async fn open_with_schema(
        client: &StorageClient,
        manifest: StorageV3Manifest,
        extra_l0_deltalogs: &[String],
        milvus_schema: Option<&MilvusSchema>,
        include_system: bool,
    ) -> Result<Self> {
        if manifest.column_groups.is_empty() {
            return Err(Error::Manifest(
                "StorageV3 manifest has no column groups".into(),
            ));
        }

        let mut groups = Vec::with_capacity(manifest.column_groups.len());
        let mut physical_to_group = HashMap::new();
        let mut physical_fields: Vec<Arc<Field>> = Vec::new();
        let mut expected_rows: Option<u64> = None;

        for (group_idx, cg) in manifest.column_groups.iter().enumerate() {
            let reader = open_column_group(client, cg).await?;
            let group_rows = reader.row_count();
            match expected_rows {
                None => expected_rows = Some(group_rows),
                Some(prev) if prev != group_rows => {
                    return Err(Error::Integrity(format!(
                        "column group {group_idx} ({}) has {group_rows} rows, expected {prev}",
                        cg.format.as_str()
                    )));
                }
                _ => {}
            }

            let group_schema = reader.schema();
            for field in group_schema.fields() {
                if !physical_to_group.contains_key(field.name()) {
                    physical_to_group.insert(field.name().clone(), group_idx);
                    physical_fields.push(Arc::clone(field));
                }
            }
            groups.push(reader);
        }

        let mut logical_to_physical = HashMap::new();
        let mut logical_fields = HashMap::new();
        let mut out_fields: Vec<Arc<Field>> = Vec::new();

        if let Some(ms) = milvus_schema {
            if include_system {
                for (sys_name, sys_id, alt) in [
                    ("__row_id", ROW_ID_FIELD_ID, "row_id"),
                    ("__timestamp", TIMESTAMP_FIELD_ID, "ts"),
                ] {
                    out_fields.push(Arc::new(Field::new(sys_name, DataType::Int64, false)));
                    if let Some(phys) =
                        find_physical(&physical_to_group, &[sys_id.to_string(), sys_name.into(), alt.into()])
                    {
                        logical_to_physical.insert(sys_name.to_string(), phys);
                    }
                }
            }
            for f in &ms.fields {
                // Skip internal system fields if duplicated in schema unless include_system=true.
                if (f.field_id == ROW_ID_FIELD_ID || f.field_id == TIMESTAMP_FIELD_ID)
                    && !include_system
                {
                    continue;
                }
                let candidates = f.physical_candidates();
                let resolved_phys = find_physical(&physical_to_group, &candidates);
                let arrow_field = if let Some(ref phys) = resolved_phys {
                    // For Array/Struct keep native physical Arrow schema when present;
                    // for vectors/sparse/timestamptz/text/json use logical Milvus Arrow type.
                    if matches!(f.data_type, MilvusDataType::Array | MilvusDataType::Struct) {
                        physical_fields
                            .iter()
                            .find(|pf| pf.name() == phys)
                            .map(|pf| Field::new(&f.name, pf.data_type().clone(), true))
                            .unwrap_or(f.arrow_field()?)
                    } else {
                        f.arrow_field()?
                    }
                } else {
                    f.arrow_field()?
                };

                if let Some(phys) = resolved_phys {
                    logical_to_physical.insert(f.name.clone(), phys);
                }
                logical_fields.insert(f.name.clone(), f.clone());
                out_fields.push(Arc::new(arrow_field));
            }
        } else {
            for pf in &physical_fields {
                logical_to_physical.insert(pf.name().clone(), pf.name().clone());
                out_fields.push(Arc::clone(pf));
            }
        }

        let mut delta_paths: Vec<String> = manifest
            .delta_logs
            .iter()
            .map(|d| d.path.clone())
            .collect();
        delta_paths.extend(extra_l0_deltalogs.iter().cloned());
        let tombstones = TombstoneIndex::load_parquet_files(client, &delta_paths).await?;

        Ok(Self {
            client: client.clone(),
            manifest,
            groups,
            physical_to_group,
            logical_to_physical,
            logical_fields,
            schema: Arc::new(Schema::new(out_fields)),
            total_rows: expected_rows.unwrap_or(0),
            tombstones,
        })
    }

    pub fn client(&self) -> &StorageClient {
        &self.client
    }

    pub fn manifest(&self) -> &StorageV3Manifest {
        &self.manifest
    }

    pub fn logical_field(&self, name: &str) -> Option<&MilvusField> {
        self.logical_fields.get(name)
    }

    pub fn physical_column_name(&self, logical: &str) -> String {
        self.resolve_physical(logical)
    }

    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    pub fn total_rows(&self) -> u64 {
        self.total_rows
    }

    pub fn tombstone_count(&self) -> usize {
        self.tombstones.len()
    }

    /// Execute Phase 1 (Vortex ZoneMap + scalar filter + tombstone evaluation)
    /// and return `Ok(None)` when every row `[0..total_rows)` survives with no
    /// exclusions, or `Ok(Some(sorted_row_indices))` for the surviving subset.
    pub async fn compute_surviving_rows(
        &self,
        opts: &SegmentScanOptions,
    ) -> Result<Option<Vec<u64>>> {
        if self.total_rows == 0 {
            return Ok(Some(Vec::new()));
        }
        let apply_deletes = opts.apply_deletes && !self.tombstones.is_empty();
        if opts.filter.is_none() && !apply_deletes {
            return Ok(None);
        }

        let mut candidate_indices: Option<Vec<u64>> = None;
        if let Some(logical_filter) = &opts.filter {
            #[cfg(feature = "tantivy")]
            if let Some(indices) =
                crate::text_search::try_eval_filter_via_inverted_index(self, logical_filter).await?
            {
                candidate_indices = Some(indices);
            }

            if candidate_indices.is_none() {
                let phys_filter =
                    logical_filter.map_columns(&|logical| self.resolve_physical(logical));
                let phys_filter_cols: Vec<String> =
                    phys_filter.referenced_columns().into_iter().collect();
                let unique_group = self.single_owning_physical_group(&phys_filter_cols);
                if let Some(group_idx) = unique_group
                    && let Some(indices) = self.groups[group_idx]
                        .scan_matching_row_indices(&phys_filter)
                        .await?
                {
                    candidate_indices = Some(indices);
                } else {
                    let logical_cols: Vec<String> =
                        logical_filter.referenced_columns().into_iter().collect();
                    let filter_schema = self.projected_schema(&logical_cols);
                    let filter_batch = self.materialize_all(&logical_cols, &filter_schema).await?;
                    let mask = logical_filter.eval_batch(&filter_batch)?;
                    let mut indices = Vec::new();
                    for row in 0..mask.len() {
                        if !mask.is_null(row) && mask.value(row) {
                            indices.push(row as u64);
                        }
                    }
                    candidate_indices = Some(indices);
                }
            }
        }

        if let Some(indices) = &candidate_indices
            && indices.is_empty()
        {
            return Ok(Some(Vec::new()));
        }

        if apply_deletes {
            let pk_phys = self.resolve_pk_physical(opts.pk_column.as_deref())?;
            let ts_phys = self.resolve_ts_physical(opts.ts_column.as_deref())?;
            let pk_ts_phys = vec![pk_phys, ts_phys];

            let (pk_ts_batch, base_indices) = match candidate_indices {
                Some(indices) => {
                    let batch = self.read_physical_rows(&pk_ts_phys, &indices).await?;
                    (batch, indices)
                }
                None => {
                    let batch = self.read_physical_all(&pk_ts_phys).await?;
                    let all: Vec<u64> = (0..batch.num_rows() as u64).collect();
                    (batch, all)
                }
            };

            Ok(Some(filter_tombstones(
                &self.tombstones,
                &pk_ts_batch,
                &base_indices,
            )?))
        } else {
            Ok(candidate_indices)
        }
    }

    /// Execute Phase 2 late materialization for an ascending-sorted list of row
    /// indices (e.g. winning Top-K vector search offsets) and decode to logical types.
    pub async fn materialize_selected_rows(
        &self,
        projected_cols: &[String],
        sorted_row_indices: &[u64],
    ) -> Result<RecordBatch> {
        let out_schema = self.projected_schema(projected_cols);
        if sorted_row_indices.is_empty() {
            return Ok(RecordBatch::new_empty(out_schema));
        }
        if sorted_row_indices.len() as u64 == self.total_rows
            && sorted_row_indices
                .iter()
                .enumerate()
                .all(|(i, &v)| v == i as u64)
        {
            self.materialize_all(projected_cols, &out_schema).await
        } else {
            self.materialize_rows(projected_cols, &out_schema, sorted_row_indices)
                .await
        }
    }

    /// Execute a two-phase late-materializing scan, returning aligned Arrow 58
    /// [`RecordBatch`]es decoded to logical Milvus types.
    pub async fn scan(
        &self,
        opts: &SegmentScanOptions,
    ) -> Result<(Vec<RecordBatch>, SegmentScanStats)> {
        let projected_cols: Vec<String> = match &opts.projection {
            Some(cols) => cols.clone(),
            None => self.schema.fields().iter().map(|f| f.name().clone()).collect(),
        };
        let out_schema = self.projected_schema(&projected_cols);
        let mut stats = SegmentScanStats {
            total_rows: self.total_rows,
            ..Default::default()
        };

        if self.total_rows == 0 || projected_cols.is_empty() {
            return Ok((Vec::new(), stats));
        }

        let apply_deletes = opts.apply_deletes && !self.tombstones.is_empty();

        // Fast path: no filter and no deletes -> direct projection scan.
        if opts.filter.is_none() && !apply_deletes {
            let full_batch = self.materialize_all(&projected_cols, &out_schema).await?;
            stats.surviving_rows = full_batch.num_rows() as u64;
            return Ok((slice_batches(full_batch, opts.batch_size), stats));
        }

        // --- Phase 1: Compute exact surviving logical row indices ---
        let mut candidate_indices: Option<Vec<u64>> = None;

        if let Some(logical_filter) = &opts.filter {
            #[cfg(feature = "tantivy")]
            if let Some(indices) =
                crate::text_search::try_eval_filter_via_inverted_index(self, logical_filter).await?
            {
                candidate_indices = Some(indices);
            }

            if candidate_indices.is_none() {
                // Rewrite logical filter column names -> physical column names (e.g. "id" -> "100").
                let phys_filter =
                    logical_filter.map_columns(&|logical| self.resolve_physical(logical));
                let phys_filter_cols: Vec<String> =
                    phys_filter.referenced_columns().into_iter().collect();

                let unique_group = self.single_owning_physical_group(&phys_filter_cols);
                if let Some(group_idx) = unique_group
                    && let Some(indices) = self.groups[group_idx]
                        .scan_matching_row_indices(&phys_filter)
                        .await?
                {
                    stats.used_vortex_zone_map_pushdown = true;
                    candidate_indices = Some(indices);
                } else {
                    // Fallback: read narrow filter columns (decoded to logical types) and evaluate in Arrow.
                    let logical_cols: Vec<String> =
                        logical_filter.referenced_columns().into_iter().collect();
                    let filter_schema = self.projected_schema(&logical_cols);
                    let filter_batch = self.materialize_all(&logical_cols, &filter_schema).await?;
                    let mask = logical_filter.eval_batch(&filter_batch)?;
                    let mut indices = Vec::new();
                    for row in 0..mask.len() {
                        if !mask.is_null(row) && mask.value(row) {
                            indices.push(row as u64);
                        }
                    }
                    candidate_indices = Some(indices);
                }
            }
        }

        if let Some(indices) = &candidate_indices
            && indices.is_empty()
        {
            stats.skipped_wide_groups = true;
            return Ok((Vec::new(), stats));
        }

        // Apply Milvus tombstones (`delete_ts > insert_ts`) on candidate rows.
        let surviving_indices: Vec<u64> = if apply_deletes {
            let pk_phys = self.resolve_pk_physical(opts.pk_column.as_deref())?;
            let ts_phys = self.resolve_ts_physical(opts.ts_column.as_deref())?;
            let pk_ts_phys = vec![pk_phys, ts_phys];

            let (pk_ts_batch, base_indices) = match candidate_indices {
                Some(indices) => {
                    let batch = self.read_physical_rows(&pk_ts_phys, &indices).await?;
                    (batch, indices)
                }
                None => {
                    let batch = self.read_physical_all(&pk_ts_phys).await?;
                    let all: Vec<u64> = (0..batch.num_rows() as u64).collect();
                    (batch, all)
                }
            };

            filter_tombstones(&self.tombstones, &pk_ts_batch, &base_indices)?
        } else {
            candidate_indices.unwrap_or_else(|| (0..self.total_rows).collect())
        };

        stats.surviving_rows = surviving_indices.len() as u64;
        if surviving_indices.is_empty() {
            stats.skipped_wide_groups = true;
            return Ok((Vec::new(), stats));
        }

        // --- Phase 2: Late materialization of projected columns ---
        let batch = if surviving_indices.len() as u64 == self.total_rows {
            self.materialize_all(&projected_cols, &out_schema).await?
        } else {
            self.materialize_rows(&projected_cols, &out_schema, &surviving_indices)
                .await?
        };

        Ok((slice_batches(batch, opts.batch_size), stats))
    }

    fn resolve_physical(&self, logical: &str) -> String {
        self.logical_to_physical
            .get(logical)
            .cloned()
            .unwrap_or_else(|| logical.to_string())
    }

    fn projected_schema(&self, cols: &[String]) -> SchemaRef {
        let fields: Vec<Arc<Field>> = cols
            .iter()
            .map(|name| {
                self.schema
                    .field_with_name(name)
                    .map(|f| Arc::new(f.clone()))
                    .unwrap_or_else(|_| Arc::new(Field::new(name, DataType::Null, true)))
            })
            .collect();
        Arc::new(Schema::new(fields))
    }

    fn single_owning_physical_group(&self, phys_cols: &[String]) -> Option<usize> {
        let mut owner: Option<usize> = None;
        for col in phys_cols {
            let group_idx = *self.physical_to_group.get(col)?;
            match owner {
                None => owner = Some(group_idx),
                Some(prev) if prev != group_idx => return None,
                _ => {}
            }
        }
        owner
    }

    fn resolve_pk_physical(&self, explicit: Option<&str>) -> Result<String> {
        if let Some(name) = explicit {
            let phys = self.resolve_physical(name);
            if self.physical_to_group.contains_key(&phys) {
                return Ok(phys);
            }
            return Err(Error::InvalidArgument(format!(
                "primary key column {name:?} (physical {phys:?}) not found in segment"
            )));
        }
        if let Some(f) = self.logical_fields.values().find(|f| f.is_primary_key) {
            let phys = self.resolve_physical(&f.name);
            if self.physical_to_group.contains_key(&phys) {
                return Ok(phys);
            }
        }
        Err(Error::InvalidArgument(
            "segment has tombstones and apply_deletes=true, but pk_column could not be inferred"
                .into(),
        ))
    }

    fn resolve_ts_physical(&self, explicit: Option<&str>) -> Result<String> {
        if let Some(name) = explicit {
            let phys = self.resolve_physical(name);
            if self.physical_to_group.contains_key(&phys) {
                return Ok(phys);
            }
            return Err(Error::InvalidArgument(format!(
                "timestamp column {name:?} (physical {phys:?}) not found in segment"
            )));
        }
        for candidate in ["1", "__timestamp", "ts"] {
            if self.physical_to_group.contains_key(candidate) {
                return Ok(candidate.to_string());
            }
        }
        Err(Error::InvalidArgument(
            "cannot infer timestamp column for tombstone filtering; specify ts_column explicitly"
                .into(),
        ))
    }

    async fn read_physical_all(&self, phys_cols: &[String]) -> Result<RecordBatch> {
        let by_group = self.group_physical_columns(phys_cols);
        let mut arrays: HashMap<String, ArrayRef> = HashMap::new();

        for (group_idx, group_cols) in by_group {
            let batches = self.groups[group_idx].scan_columns(&group_cols, None).await?;
            let merged = concat_group_batches(&batches)?;
            for (i, name) in group_cols.into_iter().enumerate() {
                arrays.insert(name, Arc::clone(merged.column(i)));
            }
        }

        let mut cols = Vec::with_capacity(phys_cols.len());
        let mut fields = Vec::with_capacity(phys_cols.len());
        for name in phys_cols {
            let arr = arrays.get(name).ok_or_else(|| {
                Error::Integrity(format!("physical column {name:?} missing during scan"))
            })?;
            fields.push(Arc::new(Field::new(name, arr.data_type().clone(), true)));
            cols.push(Arc::clone(arr));
        }
        Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?)
    }

    async fn read_physical_rows(
        &self,
        phys_cols: &[String],
        row_indices: &[u64],
    ) -> Result<RecordBatch> {
        let by_group = self.group_physical_columns(phys_cols);
        let mut arrays: HashMap<String, ArrayRef> = HashMap::new();

        for (group_idx, group_cols) in by_group {
            let batches = self.groups[group_idx]
                .take_rows(&group_cols, row_indices)
                .await?;
            let merged = concat_group_batches(&batches)?;
            if merged.num_rows() != row_indices.len() {
                return Err(Error::Integrity(format!(
                    "column group {group_idx} returned {} rows for {} requested indices",
                    merged.num_rows(),
                    row_indices.len()
                )));
            }
            for (i, name) in group_cols.into_iter().enumerate() {
                arrays.insert(name, Arc::clone(merged.column(i)));
            }
        }

        let mut cols = Vec::with_capacity(phys_cols.len());
        let mut fields = Vec::with_capacity(phys_cols.len());
        for name in phys_cols {
            let arr = arrays.get(name).ok_or_else(|| {
                Error::Integrity(format!("physical column {name:?} missing during take"))
            })?;
            fields.push(Arc::new(Field::new(name, arr.data_type().clone(), true)));
            cols.push(Arc::clone(arr));
        }
        Ok(RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?)
    }

    async fn materialize_all(
        &self,
        logical_cols: &[String],
        out_schema: &SchemaRef,
    ) -> Result<RecordBatch> {
        let present_phys: Vec<String> = logical_cols
            .iter()
            .filter_map(|l| self.logical_to_physical.get(l).cloned())
            .collect();
        let raw_map = if present_phys.is_empty() {
            HashMap::new()
        } else {
            let batch = self.read_physical_all(&present_phys).await?;
            present_phys
                .into_iter()
                .enumerate()
                .map(|(i, name)| (name, Arc::clone(batch.column(i))))
                .collect()
        };

        self.decode_and_assemble(logical_cols, out_schema, &raw_map, self.total_rows as usize)
            .await
    }

    async fn materialize_rows(
        &self,
        logical_cols: &[String],
        out_schema: &SchemaRef,
        row_indices: &[u64],
    ) -> Result<RecordBatch> {
        let present_phys: Vec<String> = logical_cols
            .iter()
            .filter_map(|l| self.logical_to_physical.get(l).cloned())
            .collect();
        let raw_map = if present_phys.is_empty() {
            HashMap::new()
        } else {
            let batch = self.read_physical_rows(&present_phys, row_indices).await?;
            present_phys
                .into_iter()
                .enumerate()
                .map(|(i, name)| (name, Arc::clone(batch.column(i))))
                .collect()
        };

        self.decode_and_assemble(logical_cols, out_schema, &raw_map, row_indices.len())
            .await
    }

    async fn decode_and_assemble(
        &self,
        logical_cols: &[String],
        out_schema: &SchemaRef,
        raw_by_phys: &HashMap<String, ArrayRef>,
        row_count: usize,
    ) -> Result<RecordBatch> {
        let mut columns = Vec::with_capacity(logical_cols.len());
        let mut actual_fields = Vec::with_capacity(logical_cols.len());

        for (i, logical_name) in logical_cols.iter().enumerate() {
            let arr = if let Some(phys) = self.logical_to_physical.get(logical_name)
                && let Some(raw) = raw_by_phys.get(phys)
            {
                if let Some(mf) = self.logical_fields.get(logical_name) {
                    decode_milvus_column(
                        Arc::clone(raw),
                        mf,
                        &self.client,
                        &self.manifest.base_path,
                    )
                    .await?
                } else {
                    Arc::clone(raw)
                }
            } else if let Some(mf) = self.logical_fields.get(logical_name) {
                materialize_missing_column(mf, row_count)?
            } else {
                new_null_array(out_schema.field(i).data_type(), row_count)
            };

            if arr.len() != row_count {
                return Err(Error::Integrity(format!(
                    "column {logical_name:?} has {} rows, expected {row_count}",
                    arr.len()
                )));
            }
            actual_fields.push(Arc::new(Field::new(
                logical_name,
                arr.data_type().clone(),
                true,
            )));
            columns.push(arr);
        }

        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(actual_fields)),
            columns,
        )?)
    }

    fn group_physical_columns(&self, phys_cols: &[String]) -> BTreeMap<usize, Vec<String>> {
        let mut map: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for col in phys_cols {
            if let Some(&group_idx) = self.physical_to_group.get(col) {
                let entry = map.entry(group_idx).or_default();
                if !entry.iter().any(|existing| existing == col) {
                    entry.push(col.clone());
                }
            }
        }
        map
    }
}

fn find_physical(
    physical_to_group: &HashMap<String, usize>,
    candidates: &[String],
) -> Option<String> {
    candidates
        .iter()
        .find(|c| physical_to_group.contains_key(c.as_str()))
        .cloned()
}

fn concat_group_batches(batches: &[RecordBatch]) -> Result<RecordBatch> {
    if batches.is_empty() {
        return Err(Error::Integrity("unexpected empty batch list".into()));
    }
    if batches.len() == 1 {
        return Ok(batches[0].clone());
    }
    Ok(concat_batches(&batches[0].schema(), batches)?)
}

fn slice_batches(batch: RecordBatch, batch_size: usize) -> Vec<RecordBatch> {
    if batch.num_rows() == 0 {
        return Vec::new();
    }
    let step = batch_size.max(1);
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < batch.num_rows() {
        let len = (batch.num_rows() - offset).min(step);
        out.push(batch.slice(offset, len));
        offset += len;
    }
    out
}

fn filter_tombstones(
    tombstones: &TombstoneIndex,
    pk_ts_batch: &RecordBatch,
    base_indices: &[u64],
) -> Result<Vec<u64>> {
    let pk_col = pk_ts_batch.column(0);
    let ts_col = pk_ts_batch.column(1);
    let ts_arr = ts_col.as_primitive::<Int64Type>();
    let mut surviving = Vec::with_capacity(base_indices.len());

    match pk_col.data_type() {
        DataType::Int64 => {
            let pk_arr = pk_col.as_primitive::<Int64Type>();
            for (i, &row_idx) in base_indices.iter().enumerate() {
                let pk = pk_arr.value(i);
                let ts = ts_arr.value(i) as u64;
                if !tombstones.is_deleted_i64(pk, ts) {
                    surviving.push(row_idx);
                }
            }
        }
        DataType::Utf8 => {
            let pk_arr = pk_col.as_string::<i32>();
            for (i, &row_idx) in base_indices.iter().enumerate() {
                let pk = pk_arr.value(i);
                let ts = ts_arr.value(i) as u64;
                if !tombstones.is_deleted_str(pk, ts) {
                    surviving.push(row_idx);
                }
            }
        }
        DataType::Utf8View => {
            let pk_arr = pk_col.as_string_view();
            for (i, &row_idx) in base_indices.iter().enumerate() {
                let pk = pk_arr.value(i);
                let ts = ts_arr.value(i) as u64;
                if !tombstones.is_deleted_str(pk, ts) {
                    surviving.push(row_idx);
                }
            }
        }
        other => {
            return Err(Error::Integrity(format!(
                "unsupported primary key type {other:?} for tombstone filtering"
            )));
        }
    }

    Ok(surviving)
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::path::Path;

    use apache_avro::{Schema as AvroSchema, Writer as AvroWriter};
    use arrow_array::builder::FixedSizeBinaryBuilder;
    use arrow_array::{
        BinaryArray, FixedSizeListArray, Float32Array, Int64Array, StringArray,
        TimestampMicrosecondArray,
    };
    use milvus_vortex_layout::{
        VORTEX_SESSION, build_row_group_strategy, reset_row_group_zone_map_pruning_stats,
        row_group_zone_map_pruning_stats,
    };
    use parquet::arrow::ArrowWriter;
    use uuid::Uuid;
    use vortex::array::ArrayRef as VortexArrayRef;
    use vortex::array::arrow::FromArrowArray;
    use vortex::expr::stats::Stat;
    use vortex::file::VortexWriteOptions;

    use super::*;
    use crate::expr::{CmpOp, LiteralValue};
    use crate::io::StorageOptions;
    use crate::lob::{encode_external_lob_ref, encode_inline_lob};
    use crate::manifest::STORAGE_V3_MANIFEST_AVRO_SCHEMA;
    use crate::schema::MilvusDefaultValue;

    async fn write_milvus_vortex_v2_file(path: &Path, batch: &RecordBatch) {
        let vortex_arr = VortexArrayRef::from_arrow(batch.clone(), false)
            .expect("convert Arrow RecordBatch to Vortex array");
        let stats = [
            Stat::Min,
            Stat::Max,
            Stat::NullCount,
            Stat::UncompressedSizeInBytes,
        ];
        let strategy = build_row_group_strategy(4, true, Arc::from(stats), false);
        let mut buf = Vec::new();
        VortexWriteOptions::new(VORTEX_SESSION.clone())
            .with_strategy(strategy)
            .write(&mut buf, vortex_arr.to_array_stream())
            .await
            .expect("write Vortex v2 file");
        std::fs::write(path, buf).expect("persist Vortex file");
    }

    fn write_parquet_file(path: &Path, batch: &RecordBatch) {
        let file = File::create(path).expect("create parquet file");
        let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("parquet writer");
        writer.write(batch).expect("write parquet batch");
        writer.close().expect("close parquet writer");
    }

    #[derive(serde::Serialize)]
    struct ManifestRec<'a> {
        column_groups: Vec<CgRec<'a>>,
        delta_logs: Vec<DeltaRec<'a>>,
        indexes: Vec<()>,
    }
    #[derive(serde::Serialize)]
    struct CgRec<'a> {
        columns: Vec<&'a str>,
        format: &'a str,
        files: Vec<FileRec<'a>>,
    }
    #[derive(serde::Serialize)]
    struct FileRec<'a> {
        path: &'a str,
        start_index: Option<i64>,
        end_index: Option<i64>,
        properties: HashMap<String, String>,
    }
    #[derive(serde::Serialize)]
    struct DeltaRec<'a> {
        path: &'a str,
        num_entries: i64,
    }

    fn write_manifest_ocf(path: &Path, rec: ManifestRec<'_>) {
        let schema = AvroSchema::parse_str(STORAGE_V3_MANIFEST_AVRO_SCHEMA).expect("avro schema");
        let mut writer = AvroWriter::new(&schema, Vec::new());
        writer.append_ser(rec).expect("append manifest record");
        std::fs::write(path, writer.into_inner().unwrap()).unwrap();
    }

    #[tokio::test]
    async fn mixed_vortex_v2_and_parquet_two_phase_scan_with_tombstones() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seg_root = dir.path();
        std::fs::create_dir_all(seg_root.join("_metadata")).unwrap();
        std::fs::create_dir_all(seg_root.join("_data")).unwrap();
        std::fs::create_dir_all(seg_root.join("_delta")).unwrap();

        let scalar_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("ts", DataType::Int64, false),
            Field::new("category", DataType::Utf8, false),
        ]));
        let scalar_batch = RecordBatch::try_new(
            scalar_schema,
            vec![
                Arc::new(Int64Array::from((0..12i64).collect::<Vec<_>>())),
                Arc::new(Int64Array::from(vec![100i64; 12])),
                Arc::new(StringArray::from(vec![
                    "a", "a", "a", "a", "b", "b", "b", "b", "c", "c", "c", "c",
                ])),
            ],
        )
        .unwrap();
        write_milvus_vortex_v2_file(&seg_root.join("_data/scalars.vortex"), &scalar_batch).await;

        let values: Vec<f32> = (0..12).flat_map(|i| [i as f32, 1.0, 2.0, 3.0]).collect();
        let vec_arr = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, false)),
            4,
            Arc::new(Float32Array::from(values)),
            None,
        )
        .unwrap();
        let vec_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "vec",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 4),
                false,
            )])),
            vec![Arc::new(vec_arr)],
        )
        .unwrap();
        write_parquet_file(&seg_root.join("_data/vectors.parquet"), &vec_batch);

        let delta_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("pk", DataType::Int64, false),
                Field::new("ts", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![9i64, 10i64])),
                Arc::new(Int64Array::from(vec![101i64, 100i64])),
            ],
        )
        .unwrap();
        write_parquet_file(&seg_root.join("_delta/delta_0.parquet"), &delta_batch);

        write_manifest_ocf(
            &seg_root.join("_metadata/manifest-1.avro"),
            ManifestRec {
                column_groups: vec![
                    CgRec {
                        columns: vec!["id", "ts", "category"],
                        format: "vortex",
                        files: vec![FileRec {
                            path: "scalars.vortex",
                            start_index: Some(0),
                            end_index: Some(12),
                            properties: HashMap::new(),
                        }],
                    },
                    CgRec {
                        columns: vec!["vec"],
                        format: "parquet",
                        files: vec![FileRec {
                            path: "vectors.parquet",
                            start_index: Some(0),
                            end_index: Some(12),
                            properties: HashMap::new(),
                        }],
                    },
                ],
                delta_logs: vec![DeltaRec {
                    path: "delta_0.parquet",
                    num_entries: 2,
                }],
                indexes: vec![],
            },
        );

        let client = StorageClient::open(seg_root.to_str().unwrap(), &StorageOptions::default())
            .expect("open local storage");
        let manifest = StorageV3Manifest::load(&client, "", 1).await.unwrap();
        let reader = TwoPhaseSegmentReader::open(&client, manifest, &[])
            .await
            .unwrap();

        reset_row_group_zone_map_pruning_stats();
        let (batches, stats) = reader
            .scan(&SegmentScanOptions {
                projection: Some(vec!["id".into(), "vec".into()]),
                filter: Some(FilterExpr::cmp("id", CmpOp::Gte, LiteralValue::Int64(8))),
                apply_deletes: true,
                pk_column: Some("id".into()),
                ts_column: Some("ts".into()),
                batch_size: 1024,
            })
            .await
            .unwrap();

        assert!(stats.used_vortex_zone_map_pushdown);
        let (_evals, pruned_rgs) = row_group_zone_map_pruning_stats();
        assert!(pruned_rgs >= 2);

        let ids: Vec<i64> = batches[0]
            .column(0)
            .as_primitive::<Int64Type>()
            .values()
            .to_vec();
        assert_eq!(ids, vec![8, 10, 11]);
    }

    #[tokio::test]
    async fn full_milvus_v3_field_id_types_lob_sparse_timestamptz_and_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let seg_base = "insert_log/100/10/999";
        let seg_dir = root.join(seg_base);
        std::fs::create_dir_all(seg_dir.join("_metadata")).unwrap();
        std::fs::create_dir_all(seg_dir.join("_data")).unwrap();

        // External Vortex LOB file for TEXT field 104:
        // {partition_base}/lobs/104/_data/{uuid}.vx
        let lob_uuid = Uuid::new_v4();
        let lob_dir = root.join("insert_log/100/10/lobs/104/_data");
        std::fs::create_dir_all(&lob_dir).unwrap();
        let lob_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("val", DataType::Utf8, false)])),
            vec![Arc::new(StringArray::from(vec![
                "external_lob_doc_0",
                "external_lob_doc_1_huge_payload",
            ]))],
        )
        .unwrap();
        write_milvus_vortex_v2_file(&lob_dir.join(format!("{lob_uuid}.vx")), &lob_batch).await;

        // Physical Milvus 3.0 column names are stringified field_ids:
        // "0" (row_id), "1" (ts), "100" (id), "101" (FixedSizeBinary FloatVector dim=2),
        // "102" (Binary SparseFloatVector), "103" (Int64 Timestamptz UTC us),
        // "104" (Binary TEXT LOB: row0 inline, row1 external ref to offset 1),
        // "105" (Binary JSON), and "106" is absent (schema evolution with default_value="v3_default")!
        let mut fb = FixedSizeBinaryBuilder::with_capacity(2, 8);
        let mut v0 = Vec::new();
        v0.extend_from_slice(&1.5f32.to_le_bytes());
        v0.extend_from_slice(&2.5f32.to_le_bytes());
        let mut v1 = Vec::new();
        v1.extend_from_slice(&3.5f32.to_le_bytes());
        v1.extend_from_slice(&4.5f32.to_le_bytes());
        fb.append_value(&v0).unwrap();
        fb.append_value(&v1).unwrap();

        let mut sp0 = Vec::new();
        sp0.extend_from_slice(&3u32.to_le_bytes());
        sp0.extend_from_slice(&0.5f32.to_le_bytes());
        sp0.extend_from_slice(&7u32.to_le_bytes());
        sp0.extend_from_slice(&2.0f32.to_le_bytes());
        let mut sp1 = Vec::new();
        sp1.extend_from_slice(&7u32.to_le_bytes());
        sp1.extend_from_slice(&3.0f32.to_le_bytes());

        let lob0 = encode_inline_lob("inline_short_text");
        let lob1 = encode_external_lob_ref(lob_uuid, 1);

        let data_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("0", DataType::Int64, false),
                Field::new("1", DataType::Int64, false),
                Field::new("100", DataType::Int64, false),
                Field::new("101", DataType::FixedSizeBinary(8), false),
                Field::new("102", DataType::Binary, false),
                Field::new("103", DataType::Int64, false),
                Field::new("104", DataType::Binary, false),
                Field::new("105", DataType::Binary, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![5000i64, 5001])),
                Arc::new(Int64Array::from(vec![100i64, 100])),
                Arc::new(Int64Array::from(vec![10i64, 20])),
                Arc::new(fb.finish()),
                Arc::new(BinaryArray::from(vec![sp0.as_slice(), sp1.as_slice()])),
                Arc::new(Int64Array::from(vec![1_700_000_000_000_000i64, 1_700_000_001_000_000])),
                Arc::new(BinaryArray::from(vec![lob0.as_slice(), lob1.as_slice()])),
                Arc::new(BinaryArray::from(vec![
                    br#"{"k":"v0"}"#.as_slice(),
                    br#"{"k":"v1"}"#.as_slice(),
                ])),
            ],
        )
        .unwrap();
        write_parquet_file(&seg_dir.join("_data/all.parquet"), &data_batch);

        write_manifest_ocf(
            &seg_dir.join("_metadata/manifest-1.avro"),
            ManifestRec {
                column_groups: vec![CgRec {
                    columns: vec!["0", "1", "100", "101", "102", "103", "104", "105"],
                    format: "parquet",
                    files: vec![FileRec {
                        path: "all.parquet",
                        start_index: Some(0),
                        end_index: Some(2),
                        properties: HashMap::new(),
                    }],
                }],
                delta_logs: vec![],
                indexes: vec![],
            },
        );

        let schema = MilvusSchema {
            fields: vec![
                MilvusField {
                    field_id: 100,
                    name: "id".into(),
                    data_type: MilvusDataType::Int64,
                    is_primary_key: true,
                    is_dynamic: false,
                    nullable: false,
                    dim: None,
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: None,
                },
                MilvusField {
                    field_id: 101,
                    name: "emb".into(),
                    data_type: MilvusDataType::FloatVector,
                    is_primary_key: false,
                    is_dynamic: false,
                    nullable: false,
                    dim: Some(2),
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: None,
                },
                MilvusField {
                    field_id: 102,
                    name: "sparse".into(),
                    data_type: MilvusDataType::SparseFloatVector,
                    is_primary_key: false,
                    is_dynamic: false,
                    nullable: false,
                    dim: None,
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: None,
                },
                MilvusField {
                    field_id: 103,
                    name: "created_at".into(),
                    data_type: MilvusDataType::Timestamptz,
                    is_primary_key: false,
                    is_dynamic: false,
                    nullable: false,
                    dim: None,
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: None,
                },
                MilvusField {
                    field_id: 104,
                    name: "doc_text".into(),
                    data_type: MilvusDataType::Text,
                    is_primary_key: false,
                    is_dynamic: false,
                    nullable: false,
                    dim: None,
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: None,
                },
                MilvusField {
                    field_id: 105,
                    name: "$meta".into(),
                    data_type: MilvusDataType::Json,
                    is_primary_key: false,
                    is_dynamic: true,
                    nullable: false,
                    dim: None,
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: None,
                },
                MilvusField {
                    field_id: 106,
                    name: "evolved_col".into(),
                    data_type: MilvusDataType::VarChar,
                    is_primary_key: false,
                    is_dynamic: false,
                    nullable: true,
                    dim: None,
                    element_type: None,
                    external_field: None,
                    default_value: Some(MilvusDefaultValue::String("v3_default".into())),
                    analyzer_params: None,
                },
            ],
        };

        let client =
            StorageClient::open(root.to_str().unwrap(), &StorageOptions::default()).unwrap();
        let manifest = StorageV3Manifest::load(&client, seg_base, 1).await.unwrap();
        let reader = TwoPhaseSegmentReader::open_with_schema(
            &client,
            manifest,
            &[],
            Some(&schema),
            true,
        )
        .await
        .unwrap();

        let (batches, _) = reader.scan(&SegmentScanOptions::default()).await.unwrap();
        assert_eq!(batches.len(), 1);
        let b = &batches[0];
        assert_eq!(b.num_rows(), 2);

        // Verify system columns + logical names + decoded values
        assert_eq!(b.column_by_name("__row_id").unwrap().as_primitive::<Int64Type>().value(0), 5000);
        assert_eq!(b.column_by_name("id").unwrap().as_primitive::<Int64Type>().value(1), 20);
        assert_eq!(
            b.column_by_name("emb")
                .unwrap()
                .as_fixed_size_list()
                .value(1)
                .as_primitive::<arrow_array::types::Float32Type>()
                .values(),
            &[3.5f32, 4.5f32]
        );
        let docs = b.column_by_name("doc_text").unwrap().as_string::<i32>();
        assert_eq!(docs.value(0), "inline_short_text");
        assert_eq!(docs.value(1), "external_lob_doc_1_huge_payload");
        assert_eq!(
            b.column_by_name("$meta").unwrap().as_string::<i32>().value(0),
            r#"{"k":"v0"}"#
        );
        assert_eq!(
            b.column_by_name("evolved_col").unwrap().as_string::<i32>().value(0),
            "v3_default"
        );
        let ts_arr = b
            .column_by_name("created_at")
            .unwrap()
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .unwrap();
        assert_eq!(ts_arr.value(0), 1_700_000_000_000_000);
    }
}
