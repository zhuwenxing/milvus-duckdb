//! Zero-dependency HTTP/1.1 cloud-native admin server exposing:
//! - `GET /healthz`  — Kubernetes liveness probe (`200 OK`)
//! - `GET /readyz`   — Kubernetes readiness probe (`200 OK` or `503 Service Unavailable`)
//! - `GET /metrics`  — Prometheus text exposition (`text/plain; version=0.0.4`)

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::MilvusSqlEngine;

/// Start the lightweight HTTP admin server on `addr`.
pub async fn serve_admin_http(
    engine: Arc<MilvusSqlEngine>,
    addr: SocketAddr,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let listener = TcpListener::bind(addr).await?;
    loop {
        let (mut socket, _) = listener.accept().await?;
        let eng = Arc::clone(&engine);
        tokio::spawn(async move {
            let mut buf = [0u8; 4096];
            let n = match socket.read(&mut buf).await {
                Ok(n) if n > 0 => n,
                _ => return,
            };
            let req = String::from_utf8_lossy(&buf[..n]);
            let first_line = req.lines().next().unwrap_or("");
            let path = first_line
                .split_whitespace()
                .nth(1)
                .unwrap_or("/")
                .split('?')
                .next()
                .unwrap_or("/");

            let (status, content_type, body) = match path {
                "/healthz" | "/livez" => (
                    "200 OK",
                    "application/json",
                    "{\"status\":\"ok\"}\n".to_string(),
                ),
                "/readyz" => {
                    let ready = eng.metrics().ready.load(Ordering::Relaxed);
                    let mounts = eng.storage_mount_count().await;
                    let loaded = eng.loaded_table_count().await;
                    if ready {
                        (
                            "200 OK",
                            "application/json",
                            format!(
                                "{{\"status\":\"ready\",\"storage_mounts\":{mounts},\"loaded_tables\":{loaded}}}\n"
                            ),
                        )
                    } else {
                        (
                            "503 Service Unavailable",
                            "application/json",
                            "{\"status\":\"starting\"}\n".to_string(),
                        )
                    }
                }
                "/metrics" => {
                    let mounts = eng.storage_mount_count().await;
                    let loaded = eng.loaded_table_count().await;
                    let text = eng.metrics().render_prometheus(mounts, loaded);
                    ("200 OK", "text/plain; version=0.0.4; charset=utf-8", text)
                }
                _ => (
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"not found; available endpoints: /healthz, /readyz, /metrics\"}\n"
                        .to_string(),
                ),
            };

            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = socket.write_all(resp.as_bytes()).await;
            let _ = socket.shutdown().await;
        });
    }
}
