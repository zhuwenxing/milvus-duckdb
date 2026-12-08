//! `milvus-sql` — Native FDAP SQL CLI, interactive REPL, and Arrow Flight SQL 58 Server
//! for Milvus 3.0 StorageV3, Knowhere ANN, and Tantivy BM25.
//!
//! Usage:
//!   milvus-sql -c "CREATE ANALYZER ...; SELECT ..."
//!   milvus-sql -f script.sql
//!   milvus-sql serve --listen 0.0.0.0:50051
//!   milvus-sql                              # interactive REPL

use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::sync::Arc;

use arrow::util::pretty::pretty_format_batches;
use milvus_sql::MilvusSqlEngine;
use milvus_sql::ddl::split_sql_statements;
use milvus_sql::flight_sql::serve_flight_sql;

fn print_usage() {
    eprintln!(
        "milvus-sql (FDAP: Flight SQL 58 + DataFusion 53 + Arrow 58 + Parquet/Vortex + Knowhere + Tantivy)\n\
         \n\
         Usage:\n\
           milvus-sql -c \"<SQL script>\"          Execute SQL statements and print Arrow tables\n\
           milvus-sql -f <file.sql>              Execute SQL script file\n\
           milvus-sql serve [--listen ADDR]      Start Arrow Flight SQL 58 gRPC server (default 127.0.0.1:50051)\n\
           milvus-sql                            Start interactive SQL REPL"
    );
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let engine = Arc::new(MilvusSqlEngine::new());

    if args.is_empty() {
        return run_repl(&engine).await;
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-c" | "--command" => {
            let sql = args.get(1).ok_or("missing SQL string after -c")?;
            run_script(&engine, sql).await
        }
        "-f" | "--file" => {
            let path = args.get(1).ok_or("missing file path after -f")?;
            let sql = std::fs::read_to_string(path)?;
            run_script(&engine, &sql).await
        }
        "serve" => {
            let mut listen = "127.0.0.1:50051".to_string();
            let mut init_sql: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--listen" | "-l" => {
                        i += 1;
                        listen = args.get(i).ok_or("missing address after --listen")?.clone();
                    }
                    "--init" => {
                        i += 1;
                        let path = args.get(i).ok_or("missing SQL path after --init")?;
                        init_sql = Some(std::fs::read_to_string(path)?);
                    }
                    other => {
                        return Err(format!("unknown serve option: {other}").into());
                    }
                }
                i += 1;
            }
            if let Some(script) = init_sql {
                run_script(&engine, &script).await?;
            }
            let addr: SocketAddr = listen.parse()?;
            eprintln!("milvus-sql Arrow Flight SQL 58 server listening on grpc://{addr}");
            serve_flight_sql(engine, addr).await
        }
        other => {
            eprintln!("unknown argument: {other}");
            print_usage();
            std::process::exit(2);
        }
    }
}

async fn run_script(
    engine: &MilvusSqlEngine,
    script: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    for stmt in split_sql_statements(script) {
        let batches = engine.execute_sql(&stmt).await?;
        if !batches.is_empty() {
            println!("{}", pretty_format_batches(&batches)?);
        }
    }
    Ok(())
}

async fn run_repl(
    engine: &MilvusSqlEngine,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    eprintln!("milvus-sql FDAP REPL (type SQL ending with ';', or 'quit' to exit)");
    let stdin = io::stdin();
    let mut buf = String::new();
    let mut stdout = io::stdout();

    loop {
        if buf.is_empty() {
            print!("milvus-sql> ");
        } else {
            print!("        ... ");
        }
        stdout.flush()?;

        let mut line = String::new();
        let n = stdin.lock().read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if buf.is_empty() && matches!(trimmed, "quit" | "exit" | "\\q") {
            break;
        }
        buf.push_str(&line);
        if trimmed.ends_with(';') {
            let stmts = split_sql_statements(&buf);
            buf.clear();
            for stmt in stmts {
                match engine.execute_sql(&stmt).await {
                    Ok(batches) => {
                        if !batches.is_empty() {
                            println!("{}", pretty_format_batches(&batches)?);
                        }
                    }
                    Err(e) => eprintln!("ERROR: {e}"),
                }
            }
        }
    }
    Ok(())
}
