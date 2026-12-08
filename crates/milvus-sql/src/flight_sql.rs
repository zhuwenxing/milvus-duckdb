//! Apache Arrow Flight SQL 58 gRPC Server (`MilvusFlightSqlService`) for
//! serving native Milvus 3.0 SQL queries with zero-copy Arrow 58 streaming.
//!
//! Compatible with any Arrow Flight SQL client (ADBC, `pyarrow.flight`,
//! Flight SQL JDBC/ODBC drivers, DBeaver, DataGrip, Grafana).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;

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
use futures::{Stream, TryStreamExt, stream};
use prost::Message;
use tokio::sync::RwLock;
use tonic::{Request, Response, Status, Streaming};
use uuid::Uuid;

use crate::MilvusSqlEngine;

/// Arrow Flight SQL 58 gRPC service backed by [`MilvusSqlEngine`].
#[derive(Clone)]
pub struct MilvusFlightSqlService {
    engine: Arc<MilvusSqlEngine>,
    /// Short-lived ticket store mapping query handles -> materialized Arrow batches.
    /// Executing on `get_flight_info_statement` allows exact schema reporting AND
    /// instant DDL feedback before streaming in `do_get_statement`.
    results: Arc<RwLock<HashMap<String, (Arc<Schema>, Vec<RecordBatch>)>>>,
}

impl MilvusFlightSqlService {
    pub fn new(engine: Arc<MilvusSqlEngine>) -> Self {
        Self {
            engine,
            results: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn into_server(self) -> FlightServiceServer<Self> {
        FlightServiceServer::new(self)
    }
}

/// Start an Arrow Flight SQL 58 gRPC server on `addr`.
pub async fn serve_flight_sql(
    engine: Arc<MilvusSqlEngine>,
    addr: SocketAddr,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let svc = MilvusFlightSqlService::new(engine);
    tonic::transport::Server::builder()
        .add_service(svc.into_server())
        .serve(addr)
        .await?;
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
        _request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<
        Response<Pin<Box<dyn Stream<Item = Result<HandshakeResponse, Status>> + Send>>>,
        Status,
    > {
        let resp = HandshakeResponse {
            protocol_version: 0,
            payload: bytes::Bytes::new(),
        };
        let out = stream::once(async move { Ok(resp) });
        Ok(Response::new(Box::pin(out)))
    }

    async fn get_flight_info_statement(
        &self,
        query: CommandStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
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
        self.results
            .write()
            .await
            .insert(handle.clone(), (Arc::clone(&schema), batches));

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
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let handle = String::from_utf8(ticket.statement_handle.to_vec())
            .map_err(|e| Status::invalid_argument(format!("invalid ticket handle: {e}")))?;
        let (schema, batches) = self
            .results
            .write()
            .await
            .remove(&handle)
            .ok_or_else(|| Status::not_found(format!("unknown or expired handle {handle}")))?;
        Ok(Response::new(batches_to_flight_stream(schema, batches)))
    }

    async fn do_put_statement_update(
        &self,
        ticket: CommandStatementUpdate,
        _request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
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
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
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
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, false),
        ]));
        let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(query.as_any().encode_to_vec()));
        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|e| Status::internal(e.to_string()))?
            .with_descriptor(request.into_inner())
            .with_endpoint(endpoint)
            .with_total_records(1);
        Ok(Response::new(info))
    }

    async fn do_get_schemas(
        &self,
        _query: CommandGetDbSchemas,
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["milvus"])),
                Arc::new(StringArray::from(vec!["public"])),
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
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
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
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let names = self.engine.list_tables().await;
        let schema = Arc::new(Schema::new(vec![
            Field::new("catalog_name", DataType::Utf8, true),
            Field::new("db_schema_name", DataType::Utf8, true),
            Field::new("table_name", DataType::Utf8, false),
            Field::new("table_type", DataType::Utf8, false),
        ]));
        let n = names.len();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["milvus"; n])),
                Arc::new(StringArray::from(vec!["public"; n])),
                Arc::new(StringArray::from(names)),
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
        _request: Request<Ticket>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        let mut builder = arrow_flight::sql::metadata::SqlInfoDataBuilder::new();
        builder.append(SqlInfo::FlightSqlServerName, "milvus-sql (FDAP)");
        builder.append(SqlInfo::FlightSqlServerVersion, env!("CARGO_PKG_VERSION"));
        builder.append(SqlInfo::FlightSqlServerArrowVersion, "58.0.0");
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
        _request: Request<Ticket>,
        message: FlightAny,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        Err(Status::unimplemented(format!(
            "unsupported Flight SQL ticket type: {}",
            message.type_url
        )))
    }
}
