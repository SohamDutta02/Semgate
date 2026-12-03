//! A small, deterministic OpenAI-compatible server for tests and local runs.
//!
//! It answers `POST /v1/chat/completions` and `POST /v1/responses`
//! (streaming and not) by echoing the question, and `GET /v1/models`.
//! Special markers in the question change its behaviour:
//!
//! | Marker | Effect |
//! |---|---|
//! | `[length]` | Chat: `finish_reason: "length"` |
//! | `[tool]` | Chat: answers with a tool call |
//! | `[error]` | HTTP 500 |
//!
//! Like the real Responses API, it stores responses unless `store` is
//! `false`, and rejects a `previous_response_id` it did not store with 404.
#![allow(dead_code)]

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Value, json};

/// Shared mock state, inspectable from tests.
#[derive(Default)]
pub struct MockState {
    calls: Mutex<HashMap<String, usize>>,
    counter: AtomicU64,
    system_fingerprint: Mutex<String>,
    stored_responses: Mutex<HashSet<String>>,
    last_body: Mutex<Option<Value>>,
    last_authorization: Mutex<Option<String>>,
}

impl MockState {
    /// Number of upstream calls to `path`.
    pub fn calls(&self, path: &str) -> usize {
        lock(&self.calls).get(path).copied().unwrap_or(0)
    }

    /// The `system_fingerprint` reported from now on.
    pub fn set_system_fingerprint(&self, fp: &str) {
        *lock(&self.system_fingerprint) = fp.to_owned();
    }

    /// The last request body received.
    pub fn last_body(&self) -> Option<Value> {
        lock(&self.last_body).clone()
    }

    /// The last `Authorization` header received.
    pub fn last_authorization(&self) -> Option<String> {
        lock(&self.last_authorization).clone()
    }

    fn record(&self, path: &str, headers: &HeaderMap, body: &Value) {
        *lock(&self.calls).entry(path.to_owned()).or_insert(0) += 1;
        *lock(&self.last_body) = Some(body.clone());
        *lock(&self.last_authorization) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
    }

    fn next(&self) -> u64 {
        self.counter.fetch_add(1, Ordering::Relaxed) + 1
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The mock's routes.
pub fn router(state: Arc<MockState>) -> Router {
    if lock(&state.system_fingerprint).is_empty() {
        state.set_system_fingerprint("fp_mock_1");
    }
    Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/responses", post(responses))
        .route("/v1/models", get(models))
        .with_state(state)
}

/// Start the mock on an ephemeral local port.
pub async fn spawn() -> (SocketAddr, Arc<MockState>) {
    let state = Arc::new(MockState::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock");
    let addr = listener.local_addr().expect("addr");
    let app = router(Arc::clone(&state));
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("mock server");
    });
    (addr, state)
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn answer_for(question: &str) -> String {
    format!("Echo: {question}. This is a deterministic answer from the mock upstream.")
}

fn tokens(text: &str) -> u64 {
    text.split_whitespace().count() as u64
}

fn sse(events: Vec<String>) -> Response {
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from(events.concat()))
        .expect("response")
}

fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": "mock_error", "param": null, "code": null}})),
    )
        .into_response()
}

async fn models() -> Json<Value> {
    Json(
        json!({"object": "list", "data": [{"id": "mock-model", "object": "model", "owned_by": "mock"}]}),
    )
}

async fn chat(
    State(state): State<Arc<MockState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    state.record("/v1/chat/completions", &headers, &body);
    let messages = body["messages"].as_array().cloned().unwrap_or_default();
    let question = messages
        .last()
        .map(|m| text_of(&m["content"]))
        .unwrap_or_default();
    if question.contains("[error]") {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "mock failure");
    }
    let model = body["model"].as_str().unwrap_or("mock-model").to_owned();
    let id = format!("chatcmpl-mock{}", state.next());
    let fingerprint = lock(&state.system_fingerprint).clone();
    let answer = answer_for(&question);
    let prompt_tokens = messages
        .iter()
        .map(|m| tokens(&text_of(&m["content"])))
        .sum::<u64>()
        + 3;
    let completion_tokens = tokens(&answer);
    let usage = json!({"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                       "total_tokens": prompt_tokens + completion_tokens});
    let finish = if question.contains("[length]") {
        "length"
    } else {
        "stop"
    };
    let tool = question.contains("[tool]");
    let n = body["n"].as_u64().unwrap_or(1).max(1);

    if body["stream"].as_bool() == Some(true) {
        let include_usage = body["stream_options"]["include_usage"].as_bool() == Some(true);
        let chunk = |choices: Value, usage_value: Option<Value>| {
            let mut c = json!({"id": id, "object": "chat.completion.chunk", "created": 1_700_000_000,
                               "model": model, "system_fingerprint": fingerprint, "choices": choices});
            if include_usage {
                c["usage"] = usage_value.unwrap_or(Value::Null);
            }
            format!("data: {c}\n\n")
        };
        let mut events = vec![chunk(
            json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]),
            None,
        )];
        if tool {
            events.push(chunk(json!([{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "lookup_order", "arguments": "{}"}}]}, "finish_reason": null}]), None));
        } else {
            for word in answer.split_inclusive(' ') {
                events.push(chunk(
                    json!([{"index": 0, "delta": {"content": word}, "finish_reason": null}]),
                    None,
                ));
            }
        }
        let reason = if tool { "tool_calls" } else { finish };
        events.push(chunk(
            json!([{"index": 0, "delta": {}, "finish_reason": reason}]),
            None,
        ));
        if include_usage {
            events.push(chunk(json!([]), Some(usage)));
        }
        events.push("data: [DONE]\n\n".to_owned());
        return sse(events);
    }

    let choices: Vec<Value> = (0..n)
        .map(|i| {
            if tool {
                json!({"index": i, "message": {"role": "assistant", "content": null, "refusal": null,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": "{}"}}]},
                    "logprobs": null, "finish_reason": "tool_calls"})
            } else {
                json!({"index": i, "message": {"role": "assistant", "content": answer, "refusal": null},
                       "logprobs": null, "finish_reason": finish})
            }
        })
        .collect();
    Json(
        json!({"id": id, "object": "chat.completion", "created": 1_700_000_000, "model": model,
                "system_fingerprint": fingerprint, "choices": choices, "usage": usage}),
    )
    .into_response()
}

async fn responses(
    State(state): State<Arc<MockState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    state.record("/v1/responses", &headers, &body);
    if let Some(prev) = body["previous_response_id"].as_str()
        && !lock(&state.stored_responses).contains(prev)
    {
        return error(
            StatusCode::NOT_FOUND,
            &format!("Previous response with id '{prev}' not found."),
        );
    }
    let question = match &body["input"] {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .last()
            .map(|i| text_of(&i["content"]))
            .unwrap_or_default(),
        _ => String::new(),
    };
    if question.contains("[error]") {
        return error(StatusCode::INTERNAL_SERVER_ERROR, "mock failure");
    }
    let n = state.next();
    let id = format!("resp_mock{n}");
    let store = body["store"].as_bool().unwrap_or(true);
    if store {
        lock(&state.stored_responses).insert(id.clone());
    }
    let answer = answer_for(&question);
    let input_tokens =
        tokens(&question) + tokens(body["instructions"].as_str().unwrap_or_default()) + 3;
    let output_tokens = tokens(&answer);
    let item = json!({"id": format!("msg_mock{n}"), "type": "message", "status": "completed", "role": "assistant",
                      "content": [{"type": "output_text", "text": answer, "annotations": []}]});
    let response = json!({
        "id": id, "object": "response", "created_at": 1_700_000_000, "status": "completed",
        "model": body["model"].as_str().unwrap_or("mock-model"), "output": [item],
        "parallel_tool_calls": true, "tool_choice": "auto", "tools": [],
        "temperature": body.get("temperature").cloned().unwrap_or(json!(1.0)),
        "top_p": body.get("top_p").cloned().unwrap_or(json!(1.0)),
        "store": store, "previous_response_id": body.get("previous_response_id").cloned().unwrap_or(Value::Null),
        "metadata": body.get("metadata").cloned().unwrap_or(json!({})),
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                  "total_tokens": input_tokens + output_tokens,
                  "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
        "error": null, "incomplete_details": null, "text": {"format": {"type": "text"}}
    });
    if body["stream"].as_bool() != Some(true) {
        return Json(response).into_response();
    }
    let mut seq = 0;
    let mut events = Vec::new();
    let mut emit = |kind: &str, mut payload: Value| {
        payload["type"] = json!(kind);
        payload["sequence_number"] = json!(seq);
        seq += 1;
        events.push(format!("event: {kind}\ndata: {payload}\n\n"));
    };
    let mut started = response.clone();
    started["status"] = json!("in_progress");
    started["output"] = json!([]);
    started["usage"] = Value::Null;
    emit("response.created", json!({"response": started}));
    let item_id = format!("msg_mock{n}");
    emit(
        "response.output_item.added",
        json!({"output_index": 0, "item":
        {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}}),
    );
    emit(
        "response.content_part.added",
        json!({"item_id": item_id, "output_index": 0, "content_index": 0,
        "part": {"type": "output_text", "text": "", "annotations": []}}),
    );
    for word in answer.split_inclusive(' ') {
        emit(
            "response.output_text.delta",
            json!({"item_id": item_id, "output_index": 0, "content_index": 0, "delta": word, "logprobs": []}),
        );
    }
    emit(
        "response.output_text.done",
        json!({"item_id": item_id, "output_index": 0, "content_index": 0, "text": answer, "logprobs": []}),
    );
    emit(
        "response.content_part.done",
        json!({"item_id": item_id, "output_index": 0, "content_index": 0,
        "part": {"type": "output_text", "text": answer, "annotations": []}}),
    );
    emit(
        "response.output_item.done",
        json!({"output_index": 0, "item": response["output"][0]}),
    );
    emit("response.completed", json!({"response": response}));
    sse(events)
}
