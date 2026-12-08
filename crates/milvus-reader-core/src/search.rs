//! Milvus 3.0 REST v2 indexed ANN search client (`POST /v2/vectordb/entities/search`).
//!
//! Completes the Milvus read matrix for 10M-1B+ indexed ANN retrieval (HNSW /
//! IVF / DiskANN / SCANN), returning ranked hits ready to JOIN with StorageV3
//! scans or external lake tables inside DuckDB SQL.

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::{Error, Result};

/// Request parameters for [`MilvusSearchClient::search`].
#[derive(Debug, Clone)]
pub struct SearchRequest {
    pub endpoint: String,
    pub db_name: String,
    pub collection_name: String,
    pub vector: Vec<f32>,
    pub anns_field: Option<String>,
    pub limit: i64,
    pub filter: Option<String>,
    pub metric_type: Option<String>,
    pub output_fields: Vec<String>,
    pub token: Option<String>,
}

/// One ranked hit returned by Milvus indexed ANN search.
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub rank: i64,
    pub id: String,
    pub distance: f64,
    pub entity_json: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RestSearchBody<'a> {
    db_name: &'a str,
    collection_name: &'a str,
    data: Vec<&'a [f32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anns_field: Option<&'a str>,
    limit: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    filter: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    output_fields: &'a Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_params: Option<RestSearchParams<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RestSearchParams<'a> {
    metric_type: &'a str,
}

#[derive(Deserialize)]
struct RestSearchEnvelope {
    code: i64,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    data: Vec<JsonValue>,
}

pub async fn execute_remote_search(req: &SearchRequest) -> Result<Vec<SearchHit>> {
    let endpoint = req.endpoint.trim().trim_end_matches('/');
    if endpoint.is_empty() {
        return Err(Error::InvalidArgument("Milvus endpoint cannot be empty".into()));
    }
    if req.vector.is_empty() {
        return Err(Error::InvalidArgument("query vector cannot be empty".into()));
    }

    let http = Client::builder().build()?;
    let url = format!("{endpoint}/v2/vectordb/entities/search");
    let body = RestSearchBody {
        db_name: &req.db_name,
        collection_name: &req.collection_name,
        data: vec![req.vector.as_slice()],
        anns_field: req.anns_field.as_deref().filter(|s| !s.is_empty()),
        limit: req.limit.max(1),
        filter: req.filter.as_deref().filter(|s| !s.is_empty()),
        output_fields: &req.output_fields,
        search_params: req
            .metric_type
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|m| RestSearchParams { metric_type: m }),
    };

    let mut builder = http.post(&url).json(&body);
    if let Some(tok) = req.token.as_deref()
        && !tok.is_empty()
    {
        builder = builder.bearer_auth(tok);
    }

    let resp = builder.send().await?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(Error::ControlPlane(format!(
            "Milvus REST /v2/vectordb/entities/search HTTP {status}: {text}"
        )));
    }

    let env: RestSearchEnvelope = resp.json().await?;
    if env.code != 0 {
        return Err(Error::ControlPlane(format!(
            "Milvus search failed (code={}): {}",
            env.code,
            env.message.unwrap_or_default()
        )));
    }

    let mut hits = Vec::with_capacity(env.data.len());
    for (idx, mut item) in env.data.into_iter().enumerate() {
        let id = match item.get("id") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(JsonValue::Number(n)) => n.to_string(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let distance = item
            .get("distance")
            .and_then(JsonValue::as_f64)
            .unwrap_or(f64::NAN);
        // Strip top-level id/distance from entity JSON so `entity` holds user fields cleanly.
        if let Some(obj) = item.as_object_mut() {
            obj.remove("id");
            obj.remove("distance");
        }
        hits.push(SearchHit {
            rank: (idx + 1) as i64,
            id,
            distance,
            entity_json: serde_json::to_string(&item)?,
        });
    }
    Ok(hits)
}
