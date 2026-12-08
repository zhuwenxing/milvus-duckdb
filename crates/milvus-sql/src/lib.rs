//! **Milvus 3.0 FDAP SQL Engine** (**F**light SQL + **D**ataFusion 53 + **A**rrow 58
//! + **P**arquet 58 / **V**ortex + Knowhere C ABI + Tantivy V7 + `t4` Cache).
//!
//! Provides a 100% SQL-native interface over Milvus 3.0 StorageV3 snapshots,
//! segments, and live collections:
//!
//! - Native DDL: `CREATE [OR REPLACE] ANALYZER`, `DROP ANALYZER`, `SHOW ANALYZERS`,
//!   `SET DEFAULT ANALYZER`, `ANALYZE TEXT ... USING ...`,
//!   `CREATE [OR REPLACE] EXTERNAL TABLE ... STORED AS MILVUS LOCATION '...' OPTIONS (...)`
//! - Native analytical SQL with Vortex ZoneMap + Tantivy scalar `INVERTED`/`NGRAM` + Tombstone pushdown
//! - Native vector ANN SQL (`ORDER BY vector_distance(vec, [...]) LIMIT k`) pushed down to Knowhere
//! - Native BM25 / Phrase / Fuzzy SQL (`WHERE text_match(body, '...', 'cn_domain')`, `bm25_score(...)`)
//!   pushed down to Tantivy V7 with local/custom/schema analyzers
//! - Native Hybrid RRF SQL (`rrf_score(vector_distance(...), bm25_score(...), 60.0)`)
//! - Apache Arrow Flight SQL 58 gRPC server ([`flight_sql::serve_flight_sql`])

pub mod ddl;
pub mod flight_sql;
pub mod provider;
pub mod pushdown;
pub mod udfs;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{BooleanArray, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use datafusion::common::{DataFusionError, Result as DfResult};
use datafusion::prelude::{SessionConfig, SessionContext};
use tokio::sync::RwLock;

use crate::ddl::{
    MilvusDdl, execute_analyzer_ddl, split_sql_statements, try_parse_milvus_ddl,
};
use crate::provider::{MilvusTableConfig, MilvusTableProvider};
use crate::pushdown::try_execute_index_pushdown;
use crate::udfs::register_all_udfs;

/// Stateful native FDAP SQL engine for Milvus 3.0.
pub struct MilvusSqlEngine {
    ctx: SessionContext,
    tables: RwLock<HashMap<String, Arc<MilvusTableProvider>>>,
}

impl Default for MilvusSqlEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MilvusSqlEngine {
    /// Create a new DataFusion 53 SQL engine with all Milvus UDFs and UDTFs registered.
    pub fn new() -> Self {
        let cfg = SessionConfig::new().with_information_schema(true);
        let ctx = SessionContext::new_with_config(cfg);
        register_all_udfs(&ctx);
        Self {
            ctx,
            tables: RwLock::new(HashMap::new()),
        }
    }

    /// Access the underlying DataFusion [`SessionContext`].
    pub fn context(&self) -> &SessionContext {
        &self.ctx
    }

    /// List all currently mounted Milvus table names.
    pub async fn list_tables(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tables.read().await.keys().cloned().collect();
        names.sort();
        names
    }

    /// Programmatically register a Milvus Snapshot, Segment, or Live Collection as a SQL table.
    pub async fn register_milvus_table(
        &self,
        name: impl Into<String>,
        cfg: &MilvusTableConfig,
        replace: bool,
    ) -> DfResult<Arc<MilvusTableProvider>> {
        let name = name.into();
        let key = name.to_ascii_lowercase();
        if !replace && self.tables.read().await.contains_key(&key) {
            return Err(DataFusionError::Plan(format!(
                "table {name:?} already exists (use CREATE OR REPLACE EXTERNAL TABLE)"
            )));
        }
        let provider = Arc::new(MilvusTableProvider::open(name.clone(), cfg).await?);
        if replace {
            let _ = self.ctx.deregister_table(&name);
        }
        self.ctx
            .register_table(&name, Arc::clone(&provider) as Arc<dyn datafusion::datasource::TableProvider>)?;
        self.tables.write().await.insert(key, Arc::clone(&provider));
        Ok(provider)
    }

    /// Execute a single SQL statement (DDL, index-accelerated query, or general DataFusion SQL).
    pub async fn execute_sql(&self, sql: &str) -> DfResult<Vec<RecordBatch>> {
        let trimmed = sql.trim();
        if trimmed.is_empty() {
            return Ok(vec![]);
        }

        // 1. Native Milvus DDL / utility statements
        if let Some(ddl) = try_parse_milvus_ddl(trimmed)? {
            if let Some(batches) = execute_analyzer_ddl(&ddl)? {
                return Ok(batches);
            }
            match ddl {
                MilvusDdl::CreateMilvusTable {
                    name,
                    replace,
                    location,
                    options,
                } => {
                    let cfg = MilvusTableConfig::from_location_and_options(&location, &options)?;
                    let provider = self.register_milvus_table(&name, &cfg, replace).await?;
                    let schema = Arc::new(Schema::new(vec![
                        Field::new("table_name", DataType::Utf8, false),
                        Field::new("location", DataType::Utf8, false),
                        Field::new("segments", DataType::Int64, false),
                        Field::new("columns", DataType::Int64, false),
                    ]));
                    let batch = RecordBatch::try_new(
                        schema,
                        vec![
                            Arc::new(StringArray::from(vec![name.as_str()])),
                            Arc::new(StringArray::from(vec![location.as_str()])),
                            Arc::new(Int64Array::from(vec![provider.segments.len() as i64])),
                            Arc::new(Int64Array::from(vec![provider.schema.fields().len() as i64])),
                        ],
                    )?;
                    return Ok(vec![batch]);
                }
                MilvusDdl::DropTable { name, if_exists } => {
                    let key = name.to_ascii_lowercase();
                    let removed_milvus = self.tables.write().await.remove(&key).is_some();
                    let removed_df = self.ctx.deregister_table(&name)?.is_some();
                    let dropped = removed_milvus || removed_df;
                    if !dropped && !if_exists {
                        return Err(DataFusionError::Plan(format!(
                            "table {name:?} does not exist"
                        )));
                    }
                    let schema = Arc::new(Schema::new(vec![
                        Field::new("table_name", DataType::Utf8, false),
                        Field::new("dropped", DataType::Boolean, false),
                    ]));
                    let batch = RecordBatch::try_new(
                        schema,
                        vec![
                            Arc::new(StringArray::from(vec![name.as_str()])),
                            Arc::new(BooleanArray::from(vec![dropped])),
                        ],
                    )?;
                    return Ok(vec![batch]);
                }
                _ => {}
            }
        }

        // 2. Native SQL index pushdown (Knowhere ANN / Tantivy BM25 / Hybrid RRF)
        let tables_snapshot = self.tables.read().await.clone();
        if let Some(batches) = try_execute_index_pushdown(&self.ctx, &tables_snapshot, trimmed).await? {
            return Ok(batches);
        }

        // 3. General DataFusion 53 SQL (automatically uses MilvusTableProvider with
        //    Vortex ZoneMap + Tantivy INVERTED/NGRAM + Tombstone pushdown)
        let df = self.ctx.sql(trimmed).await?;
        df.collect().await
    }

    /// Execute a multi-statement SQL script (separated by `;`), returning the last
    /// statement's result batches.
    pub async fn execute_script(&self, script: &str) -> DfResult<Vec<RecordBatch>> {
        let stmts = split_sql_statements(script);
        let mut last = Vec::new();
        for stmt in stmts {
            last = self.execute_sql(&stmt).await?;
        }
        Ok(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_flight::sql::client::FlightSqlServiceClient;
    use futures::TryStreamExt;
    use tokio::net::TcpListener;
    use tonic::transport::Channel;

    #[tokio::test]
    async fn native_sql_analyzer_ddl_and_tokenize_work() {
        let engine = MilvusSqlEngine::new();

        // 1. CREATE ANALYZER with native SQL DDL (no raw JSON!)
        let res = engine
            .execute_sql(
                "CREATE OR REPLACE ANALYZER sql_cn_test (
                    TOKENIZER = 'jieba',
                    MODE = 'exact',
                    HMM = true,
                    DICT = ['_default_', '向量数据库', '混合检索'],
                    FILTERS = ['cnalphanumonly', 'lowercase'],
                    SYNONYMS = ['milvus => milvusdb']
                )",
            )
            .await
            .unwrap();
        assert_eq!(res[0].num_rows(), 1);
        assert_eq!(res[0].column(0).as_string::<i32>().value(0), "sql_cn_test");

        // 2. SHOW ANALYZERS lists built-ins + custom
        let listed = engine.execute_sql("SHOW ANALYZERS").await.unwrap();
        let names: Vec<&str> = (0..listed[0].num_rows())
            .map(|i| listed[0].column(0).as_string::<i32>().value(i))
            .collect();
        assert!(names.contains(&"chinese"));
        assert!(names.contains(&"sql_cn_test"));

        // 3. ANALYZE TEXT ... USING ...
        let analyzed = engine
            .execute_sql("ANALYZE TEXT 'Milvus 向量数据库支持混合检索！' USING sql_cn_test")
            .await
            .unwrap();
        let tokens: Vec<&str> = (0..analyzed[0].num_rows())
            .map(|i| analyzed[0].column(1).as_string::<i32>().value(i))
            .collect();
        assert!(tokens.contains(&"milvusdb"), "got tokens: {tokens:?}");
        assert!(tokens.contains(&"向量数据库"), "got tokens: {tokens:?}");
        assert!(tokens.contains(&"混合检索"), "got tokens: {tokens:?}");

        // 4. Scalar UDF milvus_tokenize inside standard SQL
        let tok_res = engine
            .execute_sql("SELECT milvus_tokenize('Milvus 向量数据库', 'sql_cn_test') AS toks")
            .await
            .unwrap();
        assert_eq!(tok_res[0].num_rows(), 1);

        // 5. DROP ANALYZER
        let dropped = engine
            .execute_sql("DROP ANALYZER sql_cn_test")
            .await
            .unwrap();
        assert!(dropped[0].column(1).as_boolean().value(0));
    }

    #[tokio::test]
    async fn flight_sql_round_trip_executes_native_sql() {
        let engine = Arc::new(MilvusSqlEngine::new());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let engine_srv = Arc::clone(&engine);
        let server_task = tokio::spawn(async move {
            let _ = flight_sql::serve_flight_sql(engine_srv, addr).await;
        });

        // Wait briefly for server socket to bind
        let channel = loop {
            match Channel::from_shared(format!("http://{addr}"))
                .unwrap()
                .connect()
                .await
            {
                Ok(ch) => break ch,
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(20)).await,
            }
        };
        let mut client = FlightSqlServiceClient::new(channel);

        // Execute CREATE ANALYZER over Flight SQL
        let info = client
            .execute(
                "CREATE ANALYZER flight_cn (TOKENIZER = 'jieba', DICT = ['_default_', '飞箭传输'], FILTERS = ['cnalphanumonly'])".into(),
                None,
            )
            .await
            .unwrap();
        let ticket = info.endpoint[0].ticket.clone().unwrap();
        let stream = client.do_get(ticket).await.unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches[0].num_rows(), 1);

        // Execute ANALYZE TEXT over Flight SQL
        let info2 = client
            .execute("ANALYZE TEXT '支持飞箭传输协议！' USING flight_cn".into(), None)
            .await
            .unwrap();
        let ticket2 = info2.endpoint[0].ticket.clone().unwrap();
        let stream2 = client.do_get(ticket2).await.unwrap();
        let batches2: Vec<RecordBatch> = stream2.try_collect().await.unwrap();
        let tokens: Vec<&str> = (0..batches2[0].num_rows())
            .map(|i| batches2[0].column(1).as_string::<i32>().value(i))
            .collect();
        assert!(tokens.contains(&"飞箭传输"), "got tokens: {tokens:?}");

        let _ = engine.execute_sql("DROP ANALYZER IF EXISTS flight_cn").await;
        server_task.abort();
    }
}
