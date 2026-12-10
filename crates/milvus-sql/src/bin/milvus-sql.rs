//! `milvus-sql` — Serverless Cold-Tier & Lakehouse SQL Engine CLI, interactive REPL,
//! and Apache Arrow Flight SQL 58 Server for Milvus 3.0 StorageV3.
//!
//! Usage:
//!   milvus-sql serve --config server.toml
//!   milvus-sql serve --listen 0.0.0.0:50051 --admin-listen 0.0.0.0:9091 --read-only
//!   milvus-sql -c "ATTACH STORAGE ...; SELECT ..."
//!   milvus-sql -f script.sql
//!   milvus-sql                              # interactive REPL

use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::sync::Arc;

use arrow::util::pretty::pretty_format_batches;
use milvus_sql::MilvusSqlEngine;
use milvus_sql::admin::serve_admin_http;
use milvus_sql::config::ServerConfig;
use milvus_sql::ddl::split_sql_statements;
use milvus_sql::flight_sql::{FlightServerOptions, serve_flight_sql_with_options};

fn print_usage() {
    eprintln!(
        "milvus-sql — Milvus 3.0 Serverless Lakehouse SQL Engine (Arrow Flight SQL 58 + DataFusion 53)\n\
         \n\
         Usage:\n\
           milvus-sql serve [OPTIONS]            Start Arrow Flight SQL 58 server\n\
             --config <server.toml>              Declarative config (storage mounts, limits, auth, admin)\n\
             --listen, -l <ADDR>                 Flight SQL listen addr (default 127.0.0.1:50051)\n\
             --admin-listen <ADDR>               HTTP admin addr for /healthz, /readyz, /metrics\n\
             --read-only                         Enforce strict read-only lakehouse mode\n\
             --auth-token <TOKEN>                Require Bearer token on Flight SQL RPCs\n\
             --max-memory-mb <N>                 DataFusion FairSpillPool memory limit in MiB\n\
             --query-timeout-secs <N>            Per-query execution timeout in seconds\n\
             --init <file.sql>                   Run initialization SQL script on startup\n\
           milvus-sql -c \"<SQL script>\"          Execute SQL statements and print Arrow tables\n\
           milvus-sql -f <file.sql>              Execute SQL script file\n\
           milvus-sql                            Start interactive SQL REPL"
    );
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let mut timing = std::env::var("MILVUS_SQL_TIMING")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"));
    let mut rest = args.as_slice();
    if rest.first().map(String::as_str) == Some("--timing") {
        timing = true;
        rest = &rest[1..];
    }

    if rest.is_empty() {
        let engine = Arc::new(MilvusSqlEngine::new());
        return run_repl(&engine).await;
    }

    match rest[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-c" | "--command" => {
            let engine = Arc::new(MilvusSqlEngine::new());
            let sql = rest.get(1).ok_or("missing SQL string after -c")?;
            run_script(&engine, sql, timing).await
        }
        "-f" | "--file" => {
            let engine = Arc::new(MilvusSqlEngine::new());
            let path = rest.get(1).ok_or("missing file path after -f")?;
            let sql = std::fs::read_to_string(path)?;
            run_script(&engine, &sql, timing).await
        }
        "serve" => run_serve(&rest[1..]).await,
        other => {
            eprintln!("unknown argument: {other}");
            print_usage();
            std::process::exit(2);
        }
    }
}

async fn run_serve(args: &[String]) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut cfg = ServerConfig::default();
    let mut config_path: Option<String> = None;
    let mut listen_override: Option<String> = None;
    let mut admin_override: Option<String> = None;
    let mut read_only_override = false;
    let mut auth_token_override: Option<String> = None;
    let mut max_mem_override: Option<usize> = None;
    let mut timeout_override: Option<u64> = None;
    let mut init_sql: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" | "-C" => {
                i += 1;
                config_path = Some(args.get(i).ok_or("missing path after --config")?.clone());
            }
            "--listen" | "-l" => {
                i += 1;
                listen_override = Some(args.get(i).ok_or("missing addr after --listen")?.clone());
            }
            "--admin-listen" => {
                i += 1;
                admin_override = Some(
                    args.get(i)
                        .ok_or("missing addr after --admin-listen")?
                        .clone(),
                );
            }
            "--read-only" => {
                read_only_override = true;
            }
            "--auth-token" => {
                i += 1;
                auth_token_override = Some(
                    args.get(i)
                        .ok_or("missing token after --auth-token")?
                        .clone(),
                );
            }
            "--max-memory-mb" => {
                i += 1;
                let v = args.get(i).ok_or("missing number after --max-memory-mb")?;
                max_mem_override = Some(v.parse()?);
            }
            "--query-timeout-secs" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("missing number after --query-timeout-secs")?;
                timeout_override = Some(v.parse()?);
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

    if let Some(ref p) = config_path {
        cfg = ServerConfig::from_file(p)?;
    } else {
        cfg.apply_env_overrides();
    }
    if let Some(l) = listen_override {
        cfg.server.listen = l;
    }
    if let Some(a) = admin_override {
        cfg.server.admin_listen = Some(a);
    }
    if read_only_override {
        cfg.server.read_only = true;
    }
    if let Some(t) = auth_token_override {
        cfg.server.auth_token = Some(t);
    }
    if let Some(m) = max_mem_override {
        cfg.limits.max_memory_mb = m;
    }
    if let Some(t) = timeout_override {
        cfg.limits.query_timeout_secs = t;
    }

    let engine = Arc::new(MilvusSqlEngine::with_config(cfg.engine_config())?);

    // Start admin HTTP server early so K8s liveness/readiness probes work during initial mount
    if let Some(ref admin_addr_str) = cfg.server.admin_listen
        && !admin_addr_str.trim().is_empty()
    {
        let admin_addr: SocketAddr = admin_addr_str.parse()?;
        let admin_engine = Arc::clone(&engine);
        eprintln!(
            "milvus-sql admin HTTP listening on http://{admin_addr} (/healthz, /readyz, /metrics)"
        );
        tokio::spawn(async move {
            if let Err(e) = serve_admin_http(admin_engine, admin_addr).await {
                eprintln!("admin HTTP server exited: {e}");
            }
        });
    }

    // Apply declarative [[storage]] mounts + optional startup warmups
    if !cfg.storage.is_empty() {
        engine.apply_server_config(&cfg).await?;
    }
    if let Some(script) = init_sql {
        run_script(&engine, &script, false).await?;
    }

    // Spawn background metadata refresh + idle lazy table eviction
    engine.spawn_background_maintenance(cfg.cache.background_sweep_secs);

    let addr: SocketAddr = cfg.server.listen.parse()?;
    let flight_opts = FlightServerOptions {
        auth_token: cfg.server.auth_token.clone(),
        basic_auth_user: cfg.server.basic_auth_user.clone(),
        basic_auth_password: cfg.server.basic_auth_password.clone(),
        tls_cert_path: cfg.server.tls_cert.clone(),
        tls_key_path: cfg.server.tls_key.clone(),
    };
    let scheme = if flight_opts.tls_cert_path.is_some() {
        "grpc+tls"
    } else {
        "grpc"
    };
    eprintln!(
        "milvus-sql Arrow Flight SQL 58 listening on {scheme}://{addr} (read_only={}, auth={}, mounts={})",
        cfg.server.read_only,
        flight_opts.auth_enabled(),
        engine.storage_mount_count().await
    );
    serve_flight_sql_with_options(engine, addr, flight_opts).await
}

async fn run_script(
    engine: &MilvusSqlEngine,
    script: &str,
    timing: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    for (idx, stmt) in split_sql_statements(script).into_iter().enumerate() {
        let t0 = std::time::Instant::now();
        let batches = engine.execute_sql(&stmt).await?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        if timing {
            eprintln!("[timing] stmt_idx={idx} elapsed_ms={elapsed_ms:.3} rows={rows}");
        }
        if !batches.is_empty() {
            println!("{}", pretty_format_batches(&batches)?);
        }
    }
    if timing && let Some(kb) = read_linux_vm_hwm_kb() {
        eprintln!("[timing] peak_rss_kb={kb}");
    }
    Ok(())
}

fn read_linux_vm_hwm_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

async fn run_repl(
    engine: &MilvusSqlEngine,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    eprintln!("milvus-sql Serverless Lakehouse REPL (type SQL ending with ';', or 'quit' to exit)");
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
