//! Run the deterministic mock OpenAI-compatible server, for trying the proxy
//! without a GPU, Docker or an API key.
//!
//! ```text
//! cargo run -p semgate-proxy --example mock_upstream               # 127.0.0.1:8001
//! cargo run -p semgate-proxy --example mock_upstream -- 127.0.0.1:9000
//! ```

#[path = "../tests/support/mock.rs"]
mod mock;

use std::net::SocketAddr;
use std::sync::Arc;

#[tokio::main]
async fn main() {
    let addr: SocketAddr = std::env::args()
        .nth(1)
        .map(|a| a.parse().expect("address like 127.0.0.1:8001"))
        .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], 8001)));
    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
    println!("mock upstream listening on http://{addr}");
    axum::serve(listener, mock::router(Arc::new(mock::MockState::default())))
        .await
        .expect("server");
}
