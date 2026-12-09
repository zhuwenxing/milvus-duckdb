//! Apache Arrow Flight SQL 58 gRPC Server (`MilvusFlightSqlService`) for
//! serving native Milvus 3.0 SQL queries with zero-copy Arrow 58 streaming,
//! Bearer/Basic authentication, optional TLS, ticket TTL eviction, and
//! live schema/table catalog introspection.
//!
//! Compatible with any Arrow Flight SQL client (ADBC, `pyarrow.flight`,
//! Flight SQL JDBC/ODBC drivers, DBeaver, DataGrip, Grafana).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::{RecordBatch, StringArray};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_server::{FlightService, FlightServiceServer};
use arrow_flight::sql::server::{FlightSqlService, PeekableFlightDataStream};
use arrow_flight::sql::{
    Any as FlightAny, CommandGetCatalogs, CommandGetDbSchemas, CommandGetSqlInfo,
    CommandGetTableTypes, CommandGetTables, CommandStatementQuery, CommandStatementUpdate,
    ProstMessageExt, SqlInfo, TicketStatementQuery,
};
use arrow_flight::{
    FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest, HandshakeResponse, Ticket,
};
use arrow_schema::{DataType, Field, Schema};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use futures::{Stream, TryStreamExt, stream};
use prost::Message;
use tokio::sync::RwLock;
use tonic::metadata::{MetadataMap, MetadataValue};
use tonic::transport::{Identity, ServerTlsConfig};
use tonic::{Request, Response, Status, Streaming};
use uuid::Uuid;

use crate::MilvusSqlEngine;

/// Maximum lifetime of an unconsumed Flight SQL query ticket before eviction.
const TICKET_TTL: Duration = Duration::from_secs(300);

/// Authentication & TLS options for [`MilvusFlightSqlService`].
#[derive(Debug, Clone, Default)]
pub struct FlightServerOptions {
    /// Optional Bearer token required in `authorization: Bearer <token>`.
    pub auth_token: Option<String>,
    /// Optional Basic auth username (also accepted via `do_handshake` -> issues Bearer token).
    pub basic_auth_user: Option<String>,
    /// Optional Basic auth password.
    pub basic_auth_password: Option<String>,
    /// Optional PEM certificate file path for TLS.
    pub tls_cert_path: Option<String>,
    /// Optional PEM private key file path for TLS.
    pub tls_key_path: Option<String>,
}

impl FlightServerOptions {
    pub fn auth_enabled(&self) -> bool {
        self.auth_token.as_deref().is_some_and(|s| !s.is_empty())
            || self
                .basic_auth_user
                .as_deref()
                .is_some_and(|s| !s.is_empty())
    }

    fn issued_bearer_token(&self) -> Option<String> {
        if let Some(tok) = &self.auth_token
            && !tok.is_empty()
        {
            return Some(tok.clone());
        }
        if let (Some(u), Some(p)) = (&self.basic_auth_user, &self.basic_auth_password)
            && !u.is_empty()
        {
            return Some(BASE64.encode(format!("{u}:{p}")));
        }
        None
    }

    /// Verify `authorization` gRPC metadata header (accepts matching Bearer OR Basic credentials).
    pub fn authorize(&self, meta: &MetadataMap) -> Result<(), Status> {
        if !self.auth_enabled() {
            return Ok(());
        }
        let raw = meta
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| Status::unauthenticated("missing authorization header"))?
            .trim();

        if let Some(bearer) = raw
            .strip_prefix("Bearer ")
            .or_else(|| raw.strip_prefix("bearer "))
        {
            if let Some(expected) = self.issued_bearer_token()
                && bearer.trim() == expected
            {
                return Ok(());
            }
            return Err(Status::unauthenticated("invalid bearer token"));
        }

        if let Some(b64) = raw
            .strip_prefix("Basic ")
            .or_else(|| raw.strip_prefix("basic "))
            && let Ok(decoded) = BASE64.decode(b64.trim())
            && let Ok(pair) = String::from_utf8(decoded)
            && let Some((user, pass)) = pair.split_once(':')
            && let Some(expected_user) = &self.basic_auth_user
            && user == expected_user
            && pass == self.basic_auth_password.as_deref().unwrap_or("")
        {
            return Ok(());
        }

        Err(Status::unauthenticated("invalid credentials"))
    }
}

struct StoredTicket {
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
    created_at: Instant,
}

/// Arrow Flight SQL 58 gRPC service backed by [`MilvusSqlEngine`].
#[derive(Clone)]
pub struct MilvusFlightSqlService {
    engine: Arc<MilvusSqlEngine>,
    opts: Arc<FlightServerOptions>,
    /// Short-lived ticket store mapping query handles -> materialized Arrow batches.
    results: Arc<RwLock<HashMap<String, StoredTicket>>>,
}

impl MilvusFlightSqlService {
    pub fn new(engine: Arc<MilvusSqlEngine>) -> Self {
        Self::with_options(engine, FlightServerOptions::default())
    }

    pub fn with_options(engine: Arc<MilvusSqlEngine>, opts: FlightServerOptions) -> Self {
        Self {
            engine,
            opts: Arc::new(opts),
            results: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn into_server(self) -> FlightServiceServer<Self> {
        FlightServiceServer::new(self)
    }

    async fn sweep_expired_tickets(&self) {
        let now = Instant::now();
        self.results
            .write()
            .await
            .retain(|_, v| now.duration_since(v.created_at) < TICKET_TTL);
    }
}

/// Start an Arrow Flight SQL 58 gRPC server on `addr` with default options.
pub async fn serve_flight_sql(
    engine: Arc<MilvusSqlEngine>,
    addr: SocketAddr,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    serve_flight_sql_with_options(engine, addr, FlightServerOptions::default()).await
}

/// Start an Arrow Flight SQL 58 gRPC server on `addr` with Auth & optional TLS.
pub async fn serve_flight_sql_with_options(
    engine: Arc<MilvusSqlEngine>,
    addr: SocketAddr,
    opts: FlightServerOptions,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut builder = tonic::transport::Server::builder();
    if let (Some(cert_path), Some(key_path)) = (&opts.tls_cert_path, &opts.tls_key_path)
        && !cert_path.trim().is_empty()
        && !key_path.trim().is_empty()
    {
        let cert = std::fs::read(cert_path)?;
        let key = std::fs::read(key_path)?;
        let identity = Identity::from_pem(cert, key);
        builder = builder.tls_config(ServerTlsConfig::new().identity(identity))?;
    }
    let svc = MilvusFlightSqlService::with_options(engine, opts);
    builder.add_service(svc.into_server()).serve(addr).await?;
    Ok(())
}

fn batches_to_flight_stream(
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
) -> Pin<Box<dyn Stream<Item = Result<arrow_flight::FlightData, Status>> + Send + 'static>> {
    let batch_stream = stream::iter(batches.into_iter().map(Ok::<_, FlightError>));
    let flight_data_stream = FlightDataEncoderBuilder::new()
        .with_schema(schema)
        .build(batch_stream)
        .map_err(|e| Status::internal(e.to_string()));
    Box::pin(flight_data_stream)
}

#[tonic::async_trait]
impl FlightSqlService for MilvusFlightSqlService {
    type FlightService = MilvusFlightSqlService;

    async fn do_handshake(
        &self,
        request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<
        Response<Pin<Box<dyn Stream<Item = Result<HandshakeResponse, Status>> + Send>>>,
        Status,
    > {
        self.opts.authorize(request.metadata())?;
        let resp = HandshakeResponse {
            protocol_version: 0,
            payload: bytes::Bytes::new(),
        };
        let out = stream::once(async move { Ok(resp) });
        let mut response = Response::new(Box::pin(out)
            as Pin<Box<dyn Stream<Item = Result<HandshakeResponse, Status>> + Send>>);
        if let Some(tok) = self.opts.issued_bearer_token()
            && let Ok(val) = MetadataValue::try_from(format!("Bearer {tok}"))
        {
            response.metadata_mut().insert("authorization", val);
        }
        Ok(response)
    }

    async fn get_flight_info_statement(
        &self,
        query: CommandStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.opts.authorize(request.metadata())?;
        self.sweep_expired_tickets().await;

        let batches = self
            .engine
            .execute_sql(&query.query)
            .await
            .map_err(|e| Status::invalid_argument(e.to_string()))?;

        let schema = batches
            .first()
            .map(|b| b.schema())
            .unwrap_or_else(|| Arc::new(Schema::empty()));
        let total_rows: i64 = batches.iter().map(|b| b.num_rows() as i64).sum();

        let handle = Uuid::new_v4().to_string();
        self.results.write().await.insert(
            handle.clone(),
            StoredTicket {
                schema: Arc::clone(&schema),
                batches,
                created_at: Instant::now(),
            },
        );

        let ticket_cmd = TicketStatementQuery {
            statement_handle: handle.into_bytes().into(),
        };
        let ticket_bytes = ticket_cmd.as_any().encode_to_vec();
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(ticket_bytes));

        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint)
            .with_total_records(total_rows);
        Ok(Response::new(info))
    }

    async fn do_get_statement(
        &self,
        ticket: TicketStatementQuery,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        let handle = String::from_utf8(ticket.statement_handle.to_vec())
            .map_err(|e| Status::invalid_argument(format!("invalid ticket handle: {e}")))?;
        let stored = self
            .results
            .write()
            .await
            .remove(&handle)
            .ok_or_else(|| Status::not_found(format!("unknown or expired handle {handle}")))?;
        Ok(Response::new(batches_to_flight_stream(
            stored.schema,
            stored.batches,
        )))
    }

    async fn do_put_statement_update(
        &self,
        ticket: CommandStatementUpdate,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        self.opts.authorize(request.metadata())?;
        let batches = self
            .engine
            .execute_sql(&ticket.query)
            .await
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let rows: i64 = batches.iter().map(|b| b.num_rows() as i64).sum();
        Ok(rows)
    }

    async fn get_flight_info_catalogs(
        &self,
        query: CommandGetCatalogs,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.opts.authorize(request.metadata())?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "catalog_name",
            DataType::Utf8,
            false,
        )]));
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(query.as_any().encode_to_vec()));
        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint)
            .with_total_records(1);
        Ok(Response::new(info))
    }

    async fn do_get_catalogs(
        &self,
        _query: CommandGetCatalogs,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "catalog_name",
            DataType::Utf8,
            false,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec!["milvus"]))],
        )
        .map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(batches_to_flight_stream(schema, vec![batch])))
    }

    async fn get_flight_info_schemas(
        &self,
        query: CommandGetDbSchemas,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.opts.authorize(request.metadata())?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, false),
        ]));
        let count = self.engine.list_schemas().await.len() as i64;
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(query.as_any().encode_to_vec()));
        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint)
            .with_total_records(count);
        Ok(Response::new(info))
    }

    async fn do_get_schemas(
        &self,
        _query: CommandGetDbSchemas,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        let schemas = self.engine.list_schemas().await;
        let n = schemas.len();
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["milvus"; n])),
                Arc::new(StringArray::from(schemas)),
            ],
        )
        .map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(batches_to_flight_stream(schema, vec![batch])))
    }

    async fn get_flight_info_table_types(
        &self,
        query: CommandGetTableTypes,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.opts.authorize(request.metadata())?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "table_type",
            DataType::Utf8,
            false,
        )]));
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(query.as_any().encode_to_vec()));
        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint)
            .with_total_records(1);
        Ok(Response::new(info))
    }

    async fn do_get_table_types(
        &self,
        _query: CommandGetTableTypes,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "table_type",
            DataType::Utf8,
            false,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec!["TABLE"]))],
        )
        .map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(batches_to_flight_stream(schema, vec![batch])))
    }

    async fn get_flight_info_tables(
        &self,
        query: CommandGetTables,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.opts.authorize(request.metadata())?;
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, true),
            Field::new("table_name", DataType::Utf8, false),
            Field::new("table_type", DataType::Utf8, false),
        ]));
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(query.as_any().encode_to_vec()));
        let count = self.engine.list_tables().await.len() as i64;
        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint)
            .with_total_records(count);
        Ok(Response::new(info))
    }

    async fn do_get_tables(
        &self,
        _query: CommandGetTables,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        let names = self.engine.list_tables().await;
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, true),
            Field::new("table_name", DataType::Utf8, false),
            Field::new("table_type", DataType::Utf8, false),
        ]));
        let n = names.len();
        let mut db_schemas = Vec::with_capacity(n);
        let mut table_names = Vec::with_capacity(n);
        for full in names {
            if let Some((sc, tb)) = full.split_once('.') {
                db_schemas.push(sc.to_string());
                table_names.push(tb.to_string());
            } else {
                db_schemas.push("public".to_string());
                table_names.push(full);
            }
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["milvus"; n])),
                Arc::new(StringArray::from(db_schemas)),
                Arc::new(StringArray::from(table_names)),
                Arc::new(StringArray::from(vec!["TABLE"; n])),
            ],
        )
        .map_err(|e| Status::internal(e.to_string()))?;
        Ok(Response::new(batches_to_flight_stream(schema, vec![batch])))
    }

    async fn get_flight_info_sql_info(
        &self,
        query: CommandGetSqlInfo,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        self.opts.authorize(request.metadata())?;
        let builder = arrow_flight::sql::metadata::SqlInfoDataBuilder::new();
        let data = builder
            .build()
            .map_err(|e| Status::internal(e.to_string()))?;
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(query.as_any().encode_to_vec()));
        let info = FlightInfo::new()
            .try_with_schema(data.schema().as_ref())
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint);
        Ok(Response::new(info))
    }

    async fn do_get_sql_info(
        &self,
        query: CommandGetSqlInfo,
        request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        let mut builder = arrow_flight::sql::metadata::SqlInfoDataBuilder::new();
        builder.append(SqlInfo::FlightSqlServerName, "milvus-sql (Serverless Lakehouse)");
        builder.append(SqlInfo::FlightSqlServerVersion, env!("CARGO_PKG_VERSION"));
        builder.append(SqlInfo::FlightSqlServerArrowVersion, "58.0.0");
        builder.append(SqlInfo::FlightSqlServerReadOnly, self.engine.is_read_only());
        let data = builder
            .build()
            .map_err(|e| Status::internal(e.to_string()))?;
        let batch = data
            .record_batch(query.info)
            .map_err(|e| Status::internal(e.to_string()))?;
        let schema = batch.schema();
        Ok(Response::new(batches_to_flight_stream(schema, vec![batch])))
    }

    async fn register_sql_info(&self, _id: i32, _result: &arrow_flight::sql::SqlInfo) {}

    async fn do_get_fallback(
        &self,
        request: Request<Ticket>,
        message: FlightAny,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.opts.authorize(request.metadata())?;
        Err(Status::unimplemented(format!(
            "unsupported Flight SQL ticket type: {}",
            message.type_url
        )))
    }
}
