//! End-to-end tests: the real proxy in front of the in-process mock upstream.

#[path = "support/mock.rs"]
mod mock;

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use mock::MockState;
use semgate_core::response::{ChatStreamAssembler, responses_completed};
use semgate_core::sse::SseParser;
use semgate_proxy::config::{AuthMode, ClientConfig};
use semgate_proxy::{AppState, Config, router};
use serde_json::{Value, json};

struct Harness {
    proxy: String,
    mock: Arc<MockState>,
    clock: Arc<AtomicU64>,
    http: reqwest::Client,
}

impl Harness {
    async fn start() -> Harness {
        Harness::with_config(|_| {}).await
    }

    async fn with_config(tweak: impl FnOnce(&mut Config)) -> Harness {
        let (mock_addr, mock) = mock::spawn().await;
        let mut config = Config::for_upstream(&format!("http://{mock_addr}/v1"));
        config.cache.ttl_secs = 60;
        tweak(&mut config);
        let clock = Arc::new(AtomicU64::new(1_000_000));
        let clock_fn = {
            let clock = Arc::clone(&clock);
            Arc::new(move || clock.load(Ordering::Relaxed)) as semgate_proxy::Clock
        };
        let state = AppState::new(&config, clock_fn).expect("valid config");
        let app = router(Arc::new(state), config.server.max_request_bytes);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr: SocketAddr = listener.local_addr().expect("addr");
        tokio::spawn(async move { axum::serve(listener, app).await.expect("proxy") });
        Harness {
            proxy: format!("http://{addr}"),
            mock,
            clock,
            http: reqwest::Client::new(),
        }
    }

    async fn post(&self, path: &str, body: &Value, headers: &[(&str, &str)]) -> Reply {
        let mut req = self.http.post(format!("{}{path}", self.proxy)).json(body);
        if !headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("authorization"))
        {
            req = req.header("authorization", "Bearer sk-test");
        }
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let resp = req.send().await.expect("request");
        let status = resp.status().as_u16();
        let header = |name: &str| {
            resp.headers()
                .get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        };
        let decision = header("x-semgate-decision");
        let veto = header("x-semgate-veto");
        let saved_output = header("x-semgate-saved-output-tokens");
        let content_type = header("content-type").unwrap_or_default();
        let text = resp.text().await.expect("body");
        Reply {
            status,
            decision,
            veto,
            saved_output,
            content_type,
            text,
        }
    }

    async fn chat(&self, body: &Value) -> Reply {
        self.post("/v1/chat/completions", body, &[]).await
    }

    fn upstream_chat_calls(&self) -> usize {
        self.mock.calls("/v1/chat/completions")
    }

    fn advance(&self, secs: u64) {
        self.clock.fetch_add(secs, Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct Reply {
    status: u16,
    decision: Option<String>,
    veto: Option<String>,
    saved_output: Option<String>,
    content_type: String,
    text: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.text).unwrap_or_else(|_| panic!("not JSON: {}", self.text))
    }

    fn served(&self) -> bool {
        self.decision.as_deref() == Some("serve")
    }

    fn veto(&self) -> &str {
        self.veto.as_deref().unwrap_or("")
    }

    /// Content of a streamed chat reply, reassembled.
    fn chat_stream_content(&self) -> Value {
        let mut parser = SseParser::new();
        let mut assembler = ChatStreamAssembler::new();
        for event in parser.push(self.text.as_bytes()) {
            assembler.push(&event.data);
        }
        assembler.finish().expect("well-formed stream")
    }
}

fn chat_body(question: &str) -> Value {
    json!({
        "model": "gpt-6.1-sol",
        "messages": [
            {"role": "system", "content": "You are a support bot."},
            {"role": "user", "content": question}
        ]
    })
}

#[tokio::test]
async fn identical_request_is_served_from_cache() {
    let h = Harness::start().await;
    let first = h.chat(&chat_body("How do I reset my password?")).await;
    assert_eq!(first.status, 200);
    assert_eq!(first.decision.as_deref(), Some("miss"));
    assert_eq!(first.veto(), "no_partition");

    let second = h.chat(&chat_body("How do I reset my password?")).await;
    assert!(second.served(), "{second:?}");
    assert_eq!(h.upstream_chat_calls(), 1);
    let (a, b) = (first.json(), second.json());
    assert_eq!(a["choices"], b["choices"]);
    assert_eq!(a["usage"], b["usage"]);
    assert_ne!(a["id"], b["id"]);
    assert!(
        b["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("chatcmpl-sg"))
    );
    assert_eq!(
        second.saved_output,
        Some(a["usage"]["completion_tokens"].to_string())
    );
}

#[tokio::test]
async fn different_question_misses_but_shares_the_partition() {
    let h = Harness::start().await;
    h.chat(&chat_body("How do I reset my password?")).await;
    let other = h.chat(&chat_body("How do I delete my account?")).await;
    assert_eq!(other.decision.as_deref(), Some("miss"));
    assert_eq!(other.veto(), "no_candidate");
    assert_eq!(h.upstream_chat_calls(), 2);
}

#[tokio::test]
async fn fields_outside_the_key_still_hit() {
    let h = Harness::start().await;
    h.chat(&chat_body("Where is my order?")).await;
    let mut noisy = chat_body("Where is my order?");
    noisy["user"] = json!("user-42");
    noisy["temperature"] = json!(0.4);
    noisy["max_tokens"] = json!(500);
    assert!(h.chat(&noisy).await.served());
}

#[tokio::test]
async fn streamed_miss_is_stored_and_replayed_both_ways() {
    let h = Harness::start().await;
    let mut streamed = chat_body("Can I return an opened item?");
    streamed["stream"] = json!(true);
    let first = h.chat(&streamed).await;
    assert_eq!(first.decision.as_deref(), Some("miss"));
    assert!(first.content_type.starts_with("text/event-stream"));
    // The proxy asked upstream for usage, but the client did not, so the
    // usage chunk must not reach the client.
    assert_eq!(
        h.mock.last_body().expect("body")["stream_options"]["include_usage"],
        true
    );
    assert!(
        !first.text.contains("\"choices\":[]"),
        "usage chunk leaked: {}",
        first.text
    );
    let original = first.chat_stream_content();

    // A non-streaming request for the same thing is served the assembled body.
    let plain = h.chat(&chat_body("Can I return an opened item?")).await;
    assert!(plain.served(), "{plain:?}");
    assert_eq!(
        plain.json()["choices"][0]["message"]["content"],
        original["choices"][0]["message"]["content"]
    );

    // And a streaming one is replayed as a stream, with usage when asked.
    let mut with_usage = streamed.clone();
    with_usage["stream_options"] = json!({"include_usage": true});
    let replayed = h.chat(&with_usage).await;
    assert!(replayed.served());
    assert!(replayed.content_type.starts_with("text/event-stream"));
    assert!(replayed.text.trim_end().ends_with("data: [DONE]"));
    let rebuilt = replayed.chat_stream_content();
    assert_eq!(
        rebuilt["choices"][0]["message"]["content"],
        original["choices"][0]["message"]["content"]
    );
    assert_eq!(rebuilt["usage"], plain.json()["usage"]);
    assert_eq!(h.upstream_chat_calls(), 1);
}

#[tokio::test]
async fn tenants_never_share_entries() {
    let h = Harness::with_config(|c| {
        c.auth.mode = AuthMode::Keys;
        c.upstream.api_key = Some("sk-upstream".to_owned());
        c.auth.clients = ["acme", "globex"]
            .iter()
            .map(|tenant| ClientConfig {
                key: Some(format!("sk-{tenant}")),
                key_env: None,
                tenant: (*tenant).to_owned(),
                scope: "default".to_owned(),
                read_only_tools: None,
            })
            .collect();
    })
    .await;
    let body = chat_body("What are your opening hours?");
    let as_tenant = |key: &'static str| {
        let h = &h;
        let body = body.clone();
        async move {
            h.post("/v1/chat/completions", &body, &[("authorization", key)])
                .await
        }
    };
    assert_eq!(
        as_tenant("Bearer sk-acme").await.decision.as_deref(),
        Some("miss")
    );
    assert!(as_tenant("Bearer sk-acme").await.served());
    let other = as_tenant("Bearer sk-globex").await;
    assert_eq!(other.decision.as_deref(), Some("miss"));
    assert_eq!(other.veto(), "no_partition");
    // Upstream sees the proxy's key, never the client's.
    assert_eq!(
        h.mock.last_authorization().as_deref(),
        Some("Bearer sk-upstream")
    );
    assert_eq!(as_tenant("Bearer sk-nobody").await.status, 401);
}

#[tokio::test]
async fn cache_directives_are_respected() {
    let h = Harness::start().await;
    let body = chat_body("Do you ship to Canada?");
    // no-store: neither served nor stored.
    let r = h
        .post(
            "/v1/chat/completions",
            &body,
            &[("cache-control", "no-store")],
        )
        .await;
    assert_eq!(r.veto(), "bypass");
    assert_eq!(h.chat(&body).await.decision.as_deref(), Some("miss"));
    // Now cached; refresh skips it but stores the new answer.
    assert!(h.chat(&body).await.served());
    let r = h
        .post(
            "/v1/chat/completions",
            &body,
            &[("x-semgate-cache", "refresh")],
        )
        .await;
    assert_eq!(r.veto(), "bypass");
    assert!(h.chat(&body).await.served());
    assert_eq!(h.upstream_chat_calls(), 3);
}

#[tokio::test]
async fn stale_entries_are_not_served() {
    let h = Harness::start().await;
    let body = chat_body("What is the warranty period?");
    h.chat(&body).await;
    h.advance(61);
    let r = h.chat(&body).await;
    assert_eq!(r.veto(), "stale");
    assert!(h.chat(&body).await.served());
}

#[tokio::test]
async fn output_limit_is_enforced() {
    let h = Harness::start().await;
    h.chat(&chat_body("Explain the refund policy.")).await;
    let mut tight = chat_body("Explain the refund policy.");
    tight["max_tokens"] = json!(3);
    assert_eq!(h.chat(&tight).await.veto(), "exceeds_output_limit");
}

#[tokio::test]
async fn model_revision_change_invalidates() {
    let h = Harness::start().await;
    let body = chat_body("Which plan includes SSO?");
    h.chat(&body).await;
    assert!(h.chat(&body).await.served());
    // Upstream rolls out a new revision; the next miss reveals it.
    h.mock.set_system_fingerprint("fp_mock_2");
    h.chat(&chat_body("Something else entirely")).await;
    assert_eq!(h.chat(&body).await.veto(), "model_revision_changed");
}

#[tokio::test]
async fn incomplete_and_failed_answers_are_not_stored() {
    let h = Harness::start().await;
    for question in ["Tell me everything [length]", "Look it up [tool]"] {
        h.chat(&chat_body(question)).await;
        assert_eq!(
            h.chat(&chat_body(question)).await.decision.as_deref(),
            Some("miss")
        );
    }
    let failed = h.chat(&chat_body("Break [error]")).await;
    assert_eq!(failed.status, 500);
    assert_eq!(failed.decision.as_deref(), Some("miss"));
    assert_eq!(h.chat(&chat_body("Break [error]")).await.status, 500);
}

#[tokio::test]
async fn not_cacheable_requests_pass_through_with_a_reason() {
    let h = Harness::start().await;
    let mut two = chat_body("Give me two options");
    two["n"] = json!(2);
    let r = h.chat(&two).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.veto(), "not_cacheable:multiple_choices");
    assert_eq!(r.json()["choices"].as_array().map(Vec::len), Some(2));
}

fn responses_body(question: &str, store: Option<bool>) -> Value {
    let mut body = json!({"model": "gpt-6.1-sol", "instructions": "You are a support bot.", "input": question});
    if let Some(store) = store {
        body["store"] = json!(store);
    }
    body
}

#[tokio::test]
async fn responses_are_served_only_when_store_is_false() {
    let h = Harness::start().await;
    let stored = responses_body("What is your returns address?", None);
    h.post("/v1/responses", &stored, &[]).await;
    let again = h.post("/v1/responses", &stored, &[]).await;
    assert_eq!(again.veto(), "store_requested");

    // The answer recorded above serves a `store: false` request.
    let unstored = responses_body("What is your returns address?", Some(false));
    let served = h.post("/v1/responses", &unstored, &[]).await;
    assert!(served.served(), "{served:?}");
    let body = served.json();
    assert_eq!(body["store"], false);
    assert!(
        body["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("resp_sg"))
    );
    assert_eq!(h.mock.calls("/v1/responses"), 2);
}

#[tokio::test]
async fn responses_stream_replay_ends_with_the_full_response() {
    let h = Harness::start().await;
    let mut body = responses_body("How long does shipping take?", Some(false));
    body["stream"] = json!(true);
    let first = h.post("/v1/responses", &body, &[]).await;
    assert_eq!(first.decision.as_deref(), Some("miss"));
    let replay = h.post("/v1/responses", &body, &[]).await;
    assert!(replay.served(), "{replay:?}");
    let completed = |text: &str| {
        let mut parser = SseParser::new();
        parser
            .push(text.as_bytes())
            .iter()
            .find_map(|e| responses_completed(&e.data))
            .expect("completed event")
    };
    assert_eq!(
        completed(&first.text)["output"],
        completed(&replay.text)["output"]
    );
}

#[tokio::test]
async fn previous_response_id_chains_are_fingerprinted() {
    let h = Harness::start().await;
    let first = h
        .post(
            "/v1/responses",
            &responses_body("Do you sell gift cards?", None),
            &[],
        )
        .await;
    let first_id = first.json()["id"].as_str().expect("id").to_owned();

    let follow_up = json!({"model": "gpt-6.1-sol", "previous_response_id": first_id,
                           "input": "Can I buy one online?", "store": false});
    let a = h.post("/v1/responses", &follow_up, &[]).await;
    assert_eq!(a.status, 200);
    assert_eq!(a.veto(), "no_partition");
    let b = h.post("/v1/responses", &follow_up, &[]).await;
    assert!(b.served(), "{b:?}");

    let unknown = json!({"model": "gpt-6.1-sol", "previous_response_id": "resp_never_seen",
                         "input": "Hello?", "store": false});
    let r = h.post("/v1/responses", &unknown, &[]).await;
    assert_eq!(r.veto(), "not_cacheable:unknown_state");
}

#[tokio::test]
async fn other_routes_and_metrics() {
    let h = Harness::start().await;
    let models = h
        .http
        .get(format!("{}/v1/models", h.proxy))
        .send()
        .await
        .expect("models");
    assert_eq!(models.status(), 200);
    assert!(models.headers().get("x-semgate-decision").is_none());

    let body = chat_body("Is there a student discount?");
    h.chat(&body).await;
    h.chat(&body).await;
    let metrics = h
        .http
        .get(format!("{}/metrics", h.proxy))
        .send()
        .await
        .expect("metrics")
        .text()
        .await
        .expect("text");
    assert!(
        metrics.contains(
            r#"semgate_requests_total{api="chat.completions",decision="serve",veto=""} 1"#
        ),
        "{metrics}"
    );
    assert!(metrics.contains(r#"veto="no_partition"} 1"#));
    assert!(
        metrics
            .contains(r#"semgate_cache_inserts_total{api="chat.completions",result="stored"} 1"#)
    );
    assert!(metrics.contains("semgate_cache_entries 1"));
    assert!(metrics.contains(r#"semgate_saved_tokens_total{direction="output"}"#));
}
