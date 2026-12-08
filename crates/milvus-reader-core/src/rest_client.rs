//! Engine-neutral Milvus 3.0 RESTful v2 client for live (non-snapshot) Catalog,
//! real-time Query/Search (Growing + Sealed), DML (Insert/Upsert/Delete), DDL
//! (Create/Drop/Flush/Load/Index), and BulkImport operations.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, FixedSizeBinaryBuilder, FixedSizeListBuilder, Float32Builder,
    Float64Builder, Int8Builder, Int16Builder, Int32Builder, Int64Builder, StringBuilder,
};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, FixedSizeBinaryArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{Error, Result};
use crate::expr::{CmpOp, FilterExpr, LiteralValue};

/// Connection configuration for a live Milvus 3.0 REST v2 endpoint.
#[derive(Debug, Clone)]
pub struct MilvusRestConfig {
    pub endpoint: String,
    pub db_name: String,
    pub token: Option<String>,
}

impl MilvusRestConfig {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into().trim().trim_end_matches('/').to_string(),
            db_name: "default".into(),
            token: None,
        }
    }

    pub fn with_db(mut self, db: impl Into<String>) -> Self {
        let db = db.into();
        if !db.trim().is_empty() {
            self.db_name = db;
        }
        self
    }

    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.token = token.filter(|t| !t.trim().is_empty());
        self
    }
}

/// Described Milvus 3.0 collection metadata & Arrow 58 schema.
#[derive(Debug, Clone)]
pub struct CollectionDescription {
    pub db_name: String,
    pub collection_name: String,
    pub collection_id: i64,
    pub primary_key: Option<String>,
    pub auto_id: bool,
    pub enable_dynamic_field: bool,
    pub load_state: String,
    pub fields: Vec<DescribedField>,
    pub arrow_schema: SchemaRef,
}

#[derive(Debug, Clone)]
pub struct DescribedField {
    pub field_id: i64,
    pub name: String,
    pub milvus_type: String,
    pub is_primary: bool,
    pub auto_id: bool,
    pub nullable: bool,
    pub dim: Option<i32>,
    pub max_length: Option<i32>,
    pub analyzer_params: Option<String>,
}

impl CollectionDescription {
    /// Convert REST v2 `DescribeCollection` metadata into a [`crate::schema::MilvusSchema`]
    /// so StorageV3 segments under `s3://<bucket>/<rootPath>/insert_log/<collection_id>/`
    /// can be decoded to logical field names & types without creating a Snapshot.
    pub fn to_milvus_schema(&self) -> crate::schema::MilvusSchema {
        use crate::schema::{MilvusDataType, MilvusField, MilvusSchema};

        let fields: Vec<MilvusField> = self
            .fields
            .iter()
            .map(|f| {
                let data_type = match f.milvus_type.as_str() {
                    "Bool" => MilvusDataType::Bool,
                    "Int8" => MilvusDataType::Int8,
                    "Int16" => MilvusDataType::Int16,
                    "Int32" => MilvusDataType::Int32,
                    "Int64" => MilvusDataType::Int64,
                    "Float" => MilvusDataType::Float,
                    "Double" => MilvusDataType::Double,
                    "String" => MilvusDataType::String,
                    "VarChar" => MilvusDataType::VarChar,
                    "Text" => MilvusDataType::Text,
                    "JSON" => MilvusDataType::Json,
                    "Geometry" => MilvusDataType::Geometry,
                    "Timestamptz" => MilvusDataType::Timestamptz,
                    "Array" => MilvusDataType::Array,
                    "BinaryVector" => MilvusDataType::BinaryVector,
                    "FloatVector" => MilvusDataType::FloatVector,
                    "Float16Vector" => MilvusDataType::Float16Vector,
                    "BFloat16Vector" => MilvusDataType::BFloat16Vector,
                    "SparseFloatVector" => MilvusDataType::SparseFloatVector,
                    "Int8Vector" => MilvusDataType::Int8Vector,
                    _ => MilvusDataType::VarChar,
                };
                MilvusField {
                    field_id: f.field_id,
                    name: f.name.clone(),
                    data_type,
                    is_primary_key: f.is_primary,
                    is_dynamic: false,
                    nullable: f.nullable,
                    dim: f.dim.map(|d| d as usize),
                    element_type: None,
                    external_field: None,
                    default_value: None,
                    analyzer_params: f.analyzer_params.clone(),
                }
            })
            .collect();

        MilvusSchema { fields }
    }
}

/// Column definition for `CREATE TABLE` -> `/v2/vectordb/collections/create`.
#[derive(Debug, Clone)]
pub struct CreateFieldSpec {
    pub name: String,
    pub milvus_type: String,
    pub is_primary: bool,
    pub auto_id: bool,
    pub nullable: bool,
    pub dim: Option<i32>,
    pub max_length: Option<i32>,
    pub enable_analyzer: bool,
    pub enable_match: bool,
}

/// Specification for creating a new Milvus 3.0 collection with default indexes.
#[derive(Debug, Clone)]
pub struct CreateCollectionSpec {
    pub collection_name: String,
    pub fields: Vec<CreateFieldSpec>,
    pub enable_dynamic_field: bool,
    pub auto_index: bool,
}

/// Segment lifecycle metadata returned by `POST /v2/vectordb/segments/describe`.
#[derive(Debug, Clone)]
pub struct SegmentMetaInfo {
    pub segment_id: i64,
    pub collection_id: i64,
    pub partition_id: i64,
    pub num_rows: i64,
    /// `commonpb.SegmentState`: 2=Growing, 3=Sealed, 4=Flushed, 5=Flushing, 6=Dropped.
    pub state: i32,
    /// `datapb.SegmentLevel`: 0=Legacy, 1=L0, 2=L1, 3=L2.
    pub level: i32,
    pub is_sorted: bool,
}

impl SegmentMetaInfo {
    /// Returns `true` for live sealed/flushed data segments (excluding `Dropped`
    /// pre-compaction segments awaiting Milvus GC and L0 delete-only segments).
    pub fn is_active_data_segment(&self) -> bool {
        matches!(self.state, 3 | 4 | 5) && self.level != 1
    }
}

/// Reusable async Milvus 3.0 REST v2 client.
#[derive(Debug, Clone)]
pub struct MilvusRestClient {
    cfg: MilvusRestConfig,
    http: Client,
}

impl MilvusRestClient {
    pub fn new(cfg: MilvusRestConfig) -> Result<Self> {
        if cfg.endpoint.trim().is_empty() {
            return Err(Error::InvalidArgument("Milvus endpoint cannot be empty".into()));
        }
        let http = Client::builder().build()?;
        Ok(Self { cfg, http })
    }

    pub fn config(&self) -> &MilvusRestConfig {
        &self.cfg
    }

    async fn post_raw(&self, path: &str, body: &Value) -> Result<Value> {
        let url = format!("{}{}", self.cfg.endpoint, path);
        let mut req = self.http.post(&url).json(body);
        if let Some(tok) = &self.cfg.token {
            req = req.bearer_auth(tok);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(Error::InvalidArgument(format!(
                "Milvus REST {path} returned HTTP {status}: {text}"
            )));
        }
        let parsed: Value = serde_json::from_str(&text).map_err(|e| {
            Error::InvalidArgument(format!("Milvus REST {path} invalid JSON: {e} ({text})"))
        })?;
        let code = parsed.get("code").and_then(|v| v.as_i64()).unwrap_or(0);
        if code != 0 {
            let msg = parsed
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown error");
            return Err(Error::InvalidArgument(format!(
                "Milvus REST {path} failed (code={code}): {msg}"
            )));
        }
        Ok(parsed.get("data").cloned().unwrap_or(Value::Null))
    }

    /// List all collection names in the configured database.
    pub async fn list_collections(&self) -> Result<Vec<String>> {
        let data = self
            .post_raw(
                "/v2/vectordb/collections/list",
                &json!({ "dbName": self.cfg.db_name }),
            )
            .await?;
        let mut out = Vec::new();
        if let Some(arr) = data.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.to_string());
                }
            }
        }
        Ok(out)
    }

    /// Query active segment lifecycle states via `POST /v2/vectordb/segments/describe`.
    ///
    /// Used by direct storage-root scanning (`s3://<bucket>/<rootPath>`) to exclude
    /// pre-compaction `Dropped` (`state = 6`) segments that still linger on object
    /// storage awaiting Milvus GC — without ever creating a Snapshot.
    pub async fn describe_segments(
        &self,
        collection_id: i64,
        segment_ids: &[i64],
    ) -> Result<HashMap<i64, SegmentMetaInfo>> {
        let mut out = HashMap::new();
        if segment_ids.is_empty() {
            return Ok(out);
        }
        for chunk in segment_ids.chunks(500) {
            let data = self
                .post_raw(
                    "/v2/vectordb/segments/describe",
                    &json!({
                        "dbName": self.cfg.db_name,
                        "collectionID": collection_id,
                        "segmentIDs": chunk,
                    }),
                )
                .await?;
            if let Some(arr) = data.get("segmentInfos").and_then(|v| v.as_array()) {
                for item in arr {
                    let seg_id = item.get("segmentID").and_then(|v| v.as_i64()).unwrap_or(0);
                    if seg_id == 0 {
                        continue;
                    }
                    out.insert(
                        seg_id,
                        SegmentMetaInfo {
                            segment_id: seg_id,
                            collection_id: item
                                .get("collectionID")
                                .and_then(|v| v.as_i64())
                                .unwrap_or(collection_id),
                            partition_id: item
                                .get("partitionID")
                                .and_then(|v| v.as_i64())
                                .unwrap_or(0),
                            num_rows: item.get("numRows").and_then(|v| v.as_i64()).unwrap_or(0),
                            state: item.get("state").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
                            level: item.get("level").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
                            is_sorted: item
                                .get("isSorted")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false),
                        },
                    );
                }
            }
        }
        Ok(out)
    }

    /// Describe a live Milvus 3.0 collection and synthesize its Arrow 58 schema.
    pub async fn describe_collection(&self, collection: &str) -> Result<CollectionDescription> {
        let data = self
            .post_raw(
                "/v2/vectordb/collections/describe",
                &json!({
                    "dbName": self.cfg.db_name,
                    "collectionName": collection,
                }),
            )
            .await?;

        let collection_id = data
            .get("collectionID")
            .or_else(|| data.get("collectionId"))
            .and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
            .unwrap_or(0);
        let enable_dynamic_field = data
            .get("enableDynamicField")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let auto_id = data.get("autoId").and_then(|v| v.as_bool()).unwrap_or(false);
        let load_state = data
            .get("load")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let raw_fields = data
            .get("fields")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "describe_collection({collection}) missing `fields` array"
                ))
            })?;

        let mut fields = Vec::with_capacity(raw_fields.len());
        let mut arrow_fields = Vec::with_capacity(raw_fields.len());
        let mut primary_key = None;

        for f in raw_fields {
            let field_id = f
                .get("id")
                .and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.parse().ok())))
                .unwrap_or(0);
            let name = f
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let milvus_type = f
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("VarChar")
                .to_string();
            let is_primary = f.get("primaryKey").and_then(|v| v.as_bool()).unwrap_or(false);
            let f_auto_id = f.get("autoId").and_then(|v| v.as_bool()).unwrap_or(false);
            let nullable = f
                .get("nullable")
                .and_then(|v| v.as_bool())
                .unwrap_or(!is_primary);
            let params = parse_kv_params(f.get("params"));
            let dim = params.get("dim").and_then(|s| s.parse::<i32>().ok());
            let max_length = params.get("max_length").and_then(|s| s.parse::<i32>().ok());
            let analyzer_params = params.get("analyzer_params").cloned();

            if is_primary {
                primary_key = Some(name.clone());
            }
            let arrow_dt = milvus_type_name_to_arrow(&milvus_type, dim);
            arrow_fields.push(Field::new(&name, arrow_dt, nullable));
            fields.push(DescribedField {
                field_id,
                name,
                milvus_type,
                is_primary,
                auto_id: f_auto_id,
                nullable,
                dim,
                max_length,
                analyzer_params,
            });
        }

        Ok(CollectionDescription {
            db_name: self.cfg.db_name.clone(),
            collection_name: collection.to_string(),
            collection_id,
            primary_key,
            auto_id,
            enable_dynamic_field,
            load_state,
            fields,
            arrow_schema: Arc::new(Schema::new(arrow_fields)),
        })
    }

    /// Create a new Milvus 3.0 collection (with optional default vector indexes and auto-load).
    pub async fn create_collection(&self, spec: &CreateCollectionSpec) -> Result<()> {
        let mut fields_json = Vec::with_capacity(spec.fields.len());
        let mut index_params = Vec::new();

        for f in &spec.fields {
            let mut tp = Map::new();
            if let Some(dim) = f.dim {
                tp.insert("dim".into(), Value::String(dim.to_string()));
            }
            if f.milvus_type.eq_ignore_ascii_case("VarChar") {
                tp.insert(
                    "max_length".into(),
                    Value::String(f.max_length.unwrap_or(65535).to_string()),
                );
                if f.enable_analyzer {
                    tp.insert("enable_analyzer".into(), Value::String("true".into()));
                }
                if f.enable_match {
                    tp.insert("enable_match".into(), Value::String("true".into()));
                }
            }
            let mut fobj = Map::new();
            fobj.insert("fieldName".into(), Value::String(f.name.clone()));
            fobj.insert("dataType".into(), Value::String(f.milvus_type.clone()));
            if f.is_primary {
                fobj.insert("isPrimary".into(), Value::Bool(true));
            }
            if f.auto_id {
                fobj.insert("autoID".into(), Value::Bool(true));
            }
            if f.nullable && !f.is_primary {
                fobj.insert("nullable".into(), Value::Bool(true));
            }
            if !tp.is_empty() {
                fobj.insert("elementTypeParams".into(), Value::Object(tp));
            }
            fields_json.push(Value::Object(fobj));

            if spec.auto_index {
                match f.milvus_type.as_str() {
                    "FloatVector" | "Float16Vector" | "BFloat16Vector" | "Int8Vector" => {
                        index_params.push(json!({
                            "fieldName": f.name,
                            "indexName": format!("idx_{}", f.name),
                            "metricType": "L2",
                            "indexType": "AUTOINDEX",
                            "params": {}
                        }));
                    }
                    "BinaryVector" => {
                        index_params.push(json!({
                            "fieldName": f.name,
                            "indexName": format!("idx_{}", f.name),
                            "metricType": "HAMMING",
                            "indexType": "BIN_FLAT",
                            "params": {}
                        }));
                    }
                    _ => {}
                }
            }
        }

        let mut body = json!({
            "dbName": self.cfg.db_name,
            "collectionName": spec.collection_name,
            "schema": {
                "autoId": spec.fields.iter().any(|f| f.is_primary && f.auto_id),
                "enableDynamicField": spec.enable_dynamic_field,
                "fields": fields_json,
            }
        });
        if !index_params.is_empty() {
            body["indexParams"] = Value::Array(index_params);
        }

        self.post_raw("/v2/vectordb/collections/create", &body)
            .await?;
        Ok(())
    }

    /// Drop a Milvus 3.0 collection.
    pub async fn drop_collection(&self, collection: &str) -> Result<()> {
        self.post_raw(
            "/v2/vectordb/collections/drop",
            &json!({
                "dbName": self.cfg.db_name,
                "collectionName": collection,
            }),
        )
        .await?;
        Ok(())
    }

    /// Flush a collection so Growing segments are sealed to StorageV3.
    pub async fn flush_collection(&self, collection: &str) -> Result<()> {
        self.post_raw(
            "/v2/vectordb/collections/flush",
            &json!({
                "dbName": self.cfg.db_name,
                "collectionName": collection,
            }),
        )
        .await?;
        Ok(())
    }

    /// Load a collection into QueryNodes for live RPC reads/searches.
    pub async fn load_collection(&self, collection: &str) -> Result<()> {
        self.post_raw(
            "/v2/vectordb/collections/load",
            &json!({
                "dbName": self.cfg.db_name,
                "collectionName": collection,
            }),
        )
        .await?;
        Ok(())
    }

    /// Execute a real-time Milvus 3.0 query (Growing + Sealed, NO snapshot) and
    /// return a strongly-typed Arrow 58 [`RecordBatch`].
    #[allow(clippy::too_many_arguments)]
    pub async fn query_live(
        &self,
        collection: &str,
        filter: &str,
        output_fields: &[String],
        limit: Option<usize>,
        offset: Option<usize>,
        consistency_level: Option<&str>,
        target_schema: &SchemaRef,
    ) -> Result<RecordBatch> {
        let mut body = Map::new();
        body.insert("dbName".into(), Value::String(self.cfg.db_name.clone()));
        body.insert("collectionName".into(), Value::String(collection.to_string()));
        body.insert("filter".into(), Value::String(filter.to_string()));
        if !output_fields.is_empty() {
            body.insert(
                "outputFields".into(),
                Value::Array(output_fields.iter().cloned().map(Value::String).collect()),
            );
        } else {
            body.insert("outputFields".into(), json!(["*"]));
        }
        if let Some(lim) = limit {
            body.insert("limit".into(), Value::from(lim as i64));
        } else if filter.trim().is_empty() {
            // Milvus requires a positive limit when filter is empty.
            body.insert("limit".into(), Value::from(16384i64));
        }
        if let Some(off) = offset {
            body.insert("offset".into(), Value::from(off as i64));
        }
        if let Some(cl) = consistency_level
            && !cl.trim().is_empty()
        {
            body.insert("consistencyLevel".into(), Value::String(cl.to_string()));
        } else {
            body.insert("consistencyLevel".into(), Value::String("Strong".into()));
        }

        let data = self
            .post_raw("/v2/vectordb/entities/query", &Value::Object(body))
            .await?;
        let rows = data.as_array().cloned().unwrap_or_default();
        json_rows_to_record_batch(&rows, target_schema)
    }

    /// Execute a real-time Milvus 3.0 ANN search (Growing + Sealed, NO snapshot)
    /// and return a typed Arrow 58 [`RecordBatch`] containing all schema columns plus `_distance`.
    #[allow(clippy::too_many_arguments)]
    pub async fn search_live(
        &self,
        collection: &str,
        anns_field: &str,
        query_vec: &[f32],
        top_k: usize,
        filter: Option<&str>,
        metric_type: Option<&str>,
        consistency_level: Option<&str>,
        base_schema: &SchemaRef,
    ) -> Result<RecordBatch> {
        let output_fields: Vec<String> = base_schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let mut body = Map::new();
        body.insert("dbName".into(), Value::String(self.cfg.db_name.clone()));
        body.insert("collectionName".into(), Value::String(collection.to_string()));
        body.insert("annsField".into(), Value::String(anns_field.to_string()));
        body.insert("data".into(), json!([query_vec]));
        body.insert("limit".into(), Value::from(top_k as i64));
        body.insert(
            "outputFields".into(),
            Value::Array(output_fields.into_iter().map(Value::String).collect()),
        );
        if let Some(flt) = filter
            && !flt.trim().is_empty()
        {
            body.insert("filter".into(), Value::String(flt.to_string()));
        }
        if let Some(mt) = metric_type
            && !mt.trim().is_empty()
        {
            body.insert("searchParams".into(), json!({ "metricType": mt }));
        }
        body.insert(
            "consistencyLevel".into(),
            Value::String(consistency_level.unwrap_or("Strong").to_string()),
        );

        let data = self
            .post_raw("/v2/vectordb/entities/search", &Value::Object(body))
            .await?;
        let raw_hits = data.as_array().cloned().unwrap_or_default();

        // Build schema = base_schema + `_distance: Float32` + `_index_used: Utf8`
        let mut fields: Vec<Field> = base_schema.fields().iter().map(|f| (**f).clone()).collect();
        fields.push(Field::new("_distance", DataType::Float32, false));
        fields.push(Field::new("_index_used", DataType::Utf8, false));
        let out_schema = Arc::new(Schema::new(fields));

        let mut normalized_rows = Vec::with_capacity(raw_hits.len());
        for hit in raw_hits {
            if let Some(mut obj) = hit.as_object().cloned() {
                let dist = obj
                    .get("distance")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                obj.insert("_distance".into(), json!(dist));
                obj.insert("_index_used".into(), Value::String("MILVUS_LIVE_RPC".into()));
                normalized_rows.push(Value::Object(obj));
            }
        }
        json_rows_to_record_batch(&normalized_rows, &out_schema)
    }

    /// Insert Arrow 58 [`RecordBatch`]es into a live Milvus 3.0 collection via WAL/StreamingNode.
    pub async fn insert_batches(
        &self,
        collection: &str,
        batches: &[RecordBatch],
    ) -> Result<u64> {
        self.write_batches("/v2/vectordb/entities/insert", collection, batches)
            .await
    }

    /// Upsert Arrow 58 [`RecordBatch`]es into a live Milvus 3.0 collection via WAL/StreamingNode.
    pub async fn upsert_batches(
        &self,
        collection: &str,
        batches: &[RecordBatch],
    ) -> Result<u64> {
        self.write_batches("/v2/vectordb/entities/upsert", collection, batches)
            .await
    }

    /// Insert raw JSON row array (`[{...}, ...]`) directly into Milvus.
    pub async fn insert_json_rows(&self, collection: &str, rows: &[Value]) -> Result<u64> {
        self.post_json_rows("/v2/vectordb/entities/insert", collection, rows)
            .await
    }

    /// Upsert raw JSON row array (`[{...}, ...]`) directly into Milvus.
    pub async fn upsert_json_rows(&self, collection: &str, rows: &[Value]) -> Result<u64> {
        self.post_json_rows("/v2/vectordb/entities/upsert", collection, rows)
            .await
    }

    async fn write_batches(
        &self,
        path: &str,
        collection: &str,
        batches: &[RecordBatch],
    ) -> Result<u64> {
        let mut all_rows = Vec::new();
        for batch in batches {
            all_rows.extend(record_batch_to_json_rows(batch)?);
        }
        self.post_json_rows(path, collection, &all_rows).await
    }

    async fn post_json_rows(&self, path: &str, collection: &str, rows: &[Value]) -> Result<u64> {
        if rows.is_empty() {
            return Ok(0);
        }
        const CHUNK: usize = 500;
        let mut total = 0u64;
        for chunk in rows.chunks(CHUNK) {
            let data = self
                .post_raw(
                    path,
                    &json!({
                        "dbName": self.cfg.db_name,
                        "collectionName": collection,
                        "data": chunk,
                    }),
                )
                .await?;
            let cnt = data
                .get("insertCount")
                .or_else(|| data.get("upsertCount"))
                .and_then(|v| v.as_u64())
                .unwrap_or(chunk.len() as u64);
            total += cnt;
        }
        Ok(total)
    }

    /// Delete rows matching a Milvus boolean filter expression (e.g. `id == 10` or `category == "tmp"`).
    pub async fn delete_by_filter(&self, collection: &str, filter: &str) -> Result<u64> {
        if filter.trim().is_empty() {
            return Err(Error::InvalidArgument(
                "DELETE requires a non-empty filter expression".into(),
            ));
        }
        let data = self
            .post_raw(
                "/v2/vectordb/entities/delete",
                &json!({
                    "dbName": self.cfg.db_name,
                    "collectionName": collection,
                    "filter": filter,
                }),
            )
            .await?;
        Ok(data
            .get("deleteCount")
            .and_then(|v| v.as_u64())
            .unwrap_or(0))
    }

    /// Submit an asynchronous BulkImport job for staged Parquet/JSON files in object storage.
    pub async fn create_import_job(
        &self,
        collection: &str,
        files: Vec<Vec<String>>,
        options: HashMap<String, String>,
    ) -> Result<String> {
        let data = self
            .post_raw(
                "/v2/vectordb/jobs/import/create",
                &json!({
                    "dbName": self.cfg.db_name,
                    "collectionName": collection,
                    "files": files,
                    "options": options,
                }),
            )
            .await?;
        let job_id = data
            .get("jobId")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        Ok(job_id)
    }
}

/// Translate engine-neutral [`FilterExpr`] into a Milvus 3.0 boolean filter expression.
pub fn filter_expr_to_milvus_expr(expr: &FilterExpr) -> String {
    match expr {
        FilterExpr::Cmp { column, op, value } => {
            let op_s = match op {
                CmpOp::Eq => "==",
                CmpOp::Ne => "!=",
                CmpOp::Lt => "<",
                CmpOp::Lte => "<=",
                CmpOp::Gt => ">",
                CmpOp::Gte => ">=",
            };
            let lit_s = match value {
                LiteralValue::Bool(b) => b.to_string(),
                LiteralValue::Int64(i) => i.to_string(),
                LiteralValue::Float64(f) => f.to_string(),
                LiteralValue::Utf8(s) => serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")),
            };
            format!("{column} {op_s} {lit_s}")
        }
        FilterExpr::IsNull(c) => format!("{c} is null"),
        FilterExpr::IsNotNull(c) => format!("{c} is not null"),
        FilterExpr::And(a, b) => format!(
            "({}) && ({})",
            filter_expr_to_milvus_expr(a),
            filter_expr_to_milvus_expr(b)
        ),
        FilterExpr::Or(a, b) => format!(
            "({}) || ({})",
            filter_expr_to_milvus_expr(a),
            filter_expr_to_milvus_expr(b)
        ),
    }
}

// ===========================================================================
// Schema & Arrow <-> JSON Conversion Helpers
// ===========================================================================

fn parse_kv_params(val: Option<&Value>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(v) = val else {
        return map;
    };
    if let Some(arr) = v.as_array() {
        for kv in arr {
            if let (Some(k), Some(val_s)) = (
                kv.get("key").and_then(|x| x.as_str()),
                kv.get("value").and_then(|x| x.as_str()),
            ) {
                map.insert(k.to_string(), val_s.to_string());
            }
        }
    } else if let Some(obj) = v.as_object() {
        for (k, val_v) in obj {
            let s = val_v
                .as_str()
                .map(|x| x.to_string())
                .unwrap_or_else(|| val_v.to_string());
            map.insert(k.clone(), s);
        }
    }
    map
}

fn milvus_type_name_to_arrow(ty: &str, dim: Option<i32>) -> DataType {
    match ty {
        "Bool" => DataType::Boolean,
        "Int8" => DataType::Int8,
        "Int16" => DataType::Int16,
        "Int32" => DataType::Int32,
        "Int64" => DataType::Int64,
        "Float" => DataType::Float32,
        "Double" => DataType::Float64,
        "VarChar" | "String" | "Text" | "JSON" | "Geometry" => DataType::Utf8,
        "FloatVector" => DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim.unwrap_or(1),
        ),
        "Int8Vector" => DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Int8, true)),
            dim.unwrap_or(1),
        ),
        "Float16Vector" | "BFloat16Vector" => DataType::FixedSizeBinary(dim.unwrap_or(1) * 2),
        "BinaryVector" => DataType::FixedSizeBinary((dim.unwrap_or(8) + 7) / 8),
        _ => DataType::Utf8,
    }
}

/// Convert Milvus REST v2 JSON entity objects into a typed Arrow 58 [`RecordBatch`].
pub fn json_rows_to_record_batch(rows: &[Value], schema: &SchemaRef) -> Result<RecordBatch> {
    if rows.is_empty() {
        return Ok(RecordBatch::new_empty(Arc::clone(schema)));
    }
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for field in schema.fields() {
        let col = build_arrow_column(rows, field.name(), field.data_type())?;
        columns.push(col);
    }
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

fn build_arrow_column(rows: &[Value], name: &str, dt: &DataType) -> Result<ArrayRef> {
    let n = rows.len();
    match dt {
        DataType::Boolean => {
            let mut b = BooleanBuilder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_bool()) {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int8 => {
            let mut b = Int8Builder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_i64()) {
                    Some(v) => b.append_value(v as i8),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int16 => {
            let mut b = Int16Builder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_i64()) {
                    Some(v) => b.append_value(v as i16),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int32 => {
            let mut b = Int32Builder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_i64()) {
                    Some(v) => b.append_value(v as i32),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Int64 => {
            let mut b = Int64Builder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_i64()) {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Float32 => {
            let mut b = Float32Builder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_f64()) {
                    Some(v) => b.append_value(v as f32),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Float64 => {
            let mut b = Float64Builder::with_capacity(n);
            for r in rows {
                match r.get(name).and_then(|v| v.as_f64()) {
                    Some(v) => b.append_value(v),
                    None => b.append_null(),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::FixedSizeList(item_field, dim) => {
            let dim_usize = *dim as usize;
            match item_field.data_type() {
                DataType::Float32 => {
                    let mut b =
                        FixedSizeListBuilder::new(Float32Builder::with_capacity(n * dim_usize), *dim);
                    for r in rows {
                        if let Some(arr) = r.get(name).and_then(|v| v.as_array()) {
                            for i in 0..dim_usize {
                                let v = arr.get(i).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                                b.values().append_value(v);
                            }
                            b.append(true);
                        } else {
                            for _ in 0..dim_usize {
                                b.values().append_value(0.0);
                            }
                            b.append(false);
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                DataType::Int8 => {
                    let mut b =
                        FixedSizeListBuilder::new(Int8Builder::with_capacity(n * dim_usize), *dim);
                    for r in rows {
                        if let Some(arr) = r.get(name).and_then(|v| v.as_array()) {
                            for i in 0..dim_usize {
                                let v = arr.get(i).and_then(|x| x.as_i64()).unwrap_or(0) as i8;
                                b.values().append_value(v);
                            }
                            b.append(true);
                        } else {
                            for _ in 0..dim_usize {
                                b.values().append_value(0);
                            }
                            b.append(false);
                        }
                    }
                    Ok(Arc::new(b.finish()))
                }
                _ => build_utf8_column(rows, name),
            }
        }
        DataType::FixedSizeBinary(byte_len) => {
            let len_usize = *byte_len as usize;
            let mut b = FixedSizeBinaryBuilder::with_capacity(n, *byte_len);
            for r in rows {
                if let Some(arr) = r.get(name).and_then(|v| v.as_array()) {
                    let mut bytes = vec![0u8; len_usize];
                    for (i, item) in arr.iter().take(len_usize).enumerate() {
                        bytes[i] = item.as_u64().unwrap_or(0) as u8;
                    }
                    b.append_value(&bytes)?;
                } else {
                    b.append_null();
                }
            }
            Ok(Arc::new(b.finish()))
        }
        DataType::Binary => {
            let mut b = BinaryBuilder::with_capacity(n, n * 16);
            for r in rows {
                if let Some(arr) = r.get(name).and_then(|v| v.as_array()) {
                    let bytes: Vec<u8> = arr
                        .iter()
                        .map(|x| x.as_u64().unwrap_or(0) as u8)
                        .collect();
                    b.append_value(&bytes);
                } else {
                    b.append_null();
                }
            }
            Ok(Arc::new(b.finish()))
        }
        _ => build_utf8_column(rows, name),
    }
}

fn build_utf8_column(rows: &[Value], name: &str) -> Result<ArrayRef> {
    let mut b = StringBuilder::with_capacity(rows.len(), rows.len() * 32);
    for r in rows {
        match r.get(name) {
            None | Some(Value::Null) => b.append_null(),
            Some(Value::String(s)) => b.append_value(s),
            Some(other) => b.append_value(other.to_string()),
        }
    }
    Ok(Arc::new(b.finish()))
}

/// Convert an Arrow 58 [`RecordBatch`] into Milvus REST v2 JSON entity rows.
pub fn record_batch_to_json_rows(batch: &RecordBatch) -> Result<Vec<Value>> {
    let schema = batch.schema();
    let mut rows = Vec::with_capacity(batch.num_rows());
    for row in 0..batch.num_rows() {
        let mut obj = Map::with_capacity(batch.num_columns());
        for (col_idx, field) in schema.fields().iter().enumerate() {
            let arr = batch.column(col_idx);
            let val = array_value_to_json(arr, row)?;
            if !val.is_null() {
                obj.insert(field.name().clone(), val);
            }
        }
        rows.push(Value::Object(obj));
    }
    Ok(rows)
}

fn array_value_to_json(arr: &ArrayRef, row: usize) -> Result<Value> {
    if arr.is_null(row) {
        return Ok(Value::Null);
    }
    Ok(match arr.data_type() {
        DataType::Boolean => Value::Bool(arr.as_boolean().value(row)),
        DataType::Int8 => Value::from(arr.as_primitive::<Int8Type>().value(row)),
        DataType::Int16 => Value::from(arr.as_primitive::<Int16Type>().value(row)),
        DataType::Int32 => Value::from(arr.as_primitive::<Int32Type>().value(row)),
        DataType::Int64 => Value::from(arr.as_primitive::<Int64Type>().value(row)),
        DataType::UInt8 => Value::from(arr.as_primitive::<UInt8Type>().value(row)),
        DataType::UInt16 => Value::from(arr.as_primitive::<UInt16Type>().value(row)),
        DataType::UInt32 => Value::from(arr.as_primitive::<UInt32Type>().value(row)),
        DataType::UInt64 => Value::from(arr.as_primitive::<UInt64Type>().value(row)),
        DataType::Float32 => Value::from(arr.as_primitive::<Float32Type>().value(row)),
        DataType::Float64 => Value::from(arr.as_primitive::<Float64Type>().value(row)),
        DataType::Utf8 => Value::String(arr.as_string::<i32>().value(row).to_string()),
        DataType::LargeUtf8 => Value::String(arr.as_string::<i64>().value(row).to_string()),
        DataType::Utf8View => Value::String(arr.as_string_view().value(row).to_string()),
        DataType::Binary => Value::Array(
            arr.as_binary::<i32>()
                .value(row)
                .iter()
                .map(|&b| Value::from(b))
                .collect(),
        ),
        DataType::FixedSizeBinary(_) => Value::Array(
            arr.as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap()
                .value(row)
                .iter()
                .map(|&b| Value::from(b))
                .collect(),
        ),
        DataType::FixedSizeList(_, _) => {
            let sub = arr.as_fixed_size_list().value(row);
            let mut elems = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                elems.push(array_value_to_json(&sub, i)?);
            }
            Value::Array(elems)
        }
        DataType::List(_) => {
            let sub = arr.as_list::<i32>().value(row);
            let mut elems = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                elems.push(array_value_to_json(&sub, i)?);
            }
            Value::Array(elems)
        }
        DataType::LargeList(_) => {
            let sub = arr.as_list::<i64>().value(row);
            let mut elems = Vec::with_capacity(sub.len());
            for i in 0..sub.len() {
                elems.push(array_value_to_json(&sub, i)?);
            }
            Value::Array(elems)
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported Arrow type for Milvus REST JSON write: {other:?}"
            )));
        }
    })
}

/// Helper struct returned by `describe` / `query` diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WriteSummary {
    pub operation: String,
    pub collection: String,
    pub rows_affected: u64,
}
