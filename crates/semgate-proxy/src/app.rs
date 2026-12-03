//! The HTTP application: routes, the cache decision, serving stored
//! responses, and forwarding everything else upstream.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::StreamExt;
use semgate_core::response::{
    ChatChunk, ChatStreamAssembler, Rejection, admit, prepare_served, replay_chat,
    replay_responses, responses_completed,
};
use semgate_core::sse::SseParser;
use semgate_core::{
    Api, ConversationStates, ExactStore, Fingerprinted, Lookup, ServeVeto, StoreConfig,
    StoredResponse, conversation_state, fingerprint_request,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::auth::{AuthError, Authenticator, Principal};
use crate::config::{Config, ConfigError};
use crate::metrics::Metrics;

/// Response header: `serve` or `miss`.
pub const DECISION_HEADER: &str = "x-semgate-decision";
/// Response header: why the request was not served from cache.
pub const VETO_HEADER: &str = "x-semgate-veto";
/// Response header: input tokens the served response originally consumed.
pub const SAVED_INPUT_HEADER: &str = "x-semgate-saved-input-tokens";
/// Response header: output tokens the served response originally generated.
pub const SAVED_OUTPUT_HEADER: &str = "x-semgate-saved-output-tokens";
/// Request header: `bypass` (neither serve nor store) or `refresh` (do not
/// serve, but store the new response).
pub const CACHE_HEADER: &str = "x-semgate-cache";

/// Source of the current Unix time in seconds; replaceable in tests.
pub type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

/// The system clock.
pub fn system_clock() -> Clock {
    Arc::new(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    })
}

/// Shared state for all requests.
pub struct AppState {
    upstream_base: String,
    max_response_bytes: usize,
    cache_enabled: bool,
    auth: Authenticator,
    store: ExactStore,
    states: ConversationStates,
    http: reqwest::Client,
    metrics: Metrics,
    clock: Clock,
    id_seed: [u8; 16],
    id_counter: AtomicU64,
}

impl AppState {
    /// Build the state from configuration.
    pub fn new(config: &Config, clock: Clock) -> Result<AppState, ConfigError> {
        let auth = Authenticator::new(config)?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.upstream.timeout_secs))
            .build()
            .map_err(|e| ConfigError(format!("cannot build HTTP client: {e}")))?;
        let store = ExactStore::new(StoreConfig {
            ttl_secs: (config.cache.ttl_secs > 0).then_some(config.cache.ttl_secs),
            max_entries: config.cache.max_entries,
            max_bytes: config.cache.max_bytes,
        });
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut seed = Sha256::new();
        seed.update(nanos.to_le_bytes());
        seed.update(std::process::id().to_le_bytes());
        let seed: [u8; 32] = seed.finalize().into();
        let mut id_seed = [0u8; 16];
        id_seed.copy_from_slice(&seed[..16]);
        Ok(AppState {
            upstream_base: config.upstream_base(),
            max_response_bytes: config.cache.max_response_bytes,
            cache_enabled: config.cache.enabled,
            auth,
            store,
            states: ConversationStates::new(config.cache.conversation_states),
            http,
            metrics: Metrics::new(),
            clock,
            id_seed,
            id_counter: AtomicU64::new(0),
        })
    }

    fn now(&self) -> u64 {
        (self.clock)()
    }

    /// A fresh, unpredictable response ID for a served response.
    fn new_id(&self, api: Api) -> String {
        let n = self.id_counter.fetch_add(1, Ordering::Relaxed);
        let mut h = Sha256::new();
        h.update(self.id_seed);
        h.update(n.to_le_bytes());
        let digest = h.finalize();
        let hex: String = digest[..12].iter().map(|b| format!("{b:02x}")).collect();
        match api {
            Api::ChatCompletions => format!("chatcmpl-sg{hex}"),
            Api::Responses => format!("resp_sg{hex}"),
        }
    }
}

/// Build the router.
pub fn router(state: Arc<AppState>, max_request_bytes: usize) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses))
        .route("/metrics", get(metrics))
        .route("/healthz", get(|| async { "ok" }))
        .fallback(passthrough)
        .layer(DefaultBodyLimit::max(max_request_bytes))
        .with_state(state)
}

async fn chat_completions(
    State(app): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle(app, Api::ChatCompletions, headers, body).await
}

async fn responses(State(app): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle(app, Api::Responses, headers, body).await
}

async fn metrics(State(app): State<Arc<AppState>>) -> Response {
    (
        [(
            header::CONTENT_TYPE,
            "application/openmetrics-text; version=1.0.0; charset=utf-8",
        )],
        app.metrics.render(app.store.stats()),
    )
        .into_response()
}

fn api_name(api: Api) -> &'static str {
    api.as_str()
}

fn api_path(api: Api) -> &'static str {
    match api {
        Api::ChatCompletions => "/v1/chat/completions",
        Api::Responses => "/v1/responses",
    }
}

/// An OpenAI-style error response.
fn openai_error(status: StatusCode, message: &str, kind: &str, code: Option<&str>) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "param": null, "code": code}});
    (status, axum::Json(body)).into_response()
}

/// What the client allows for this request, from `x-semgate-cache` and
/// `Cache-Control`.
#[derive(Debug, Clone, Copy)]
struct Directives {
    serve: bool,
    store: bool,
}

impl Directives {
    fn from_headers(headers: &HeaderMap) -> Directives {
        let mut d = Directives {
            serve: true,
            store: true,
        };
        let semgate = headers
            .get(CACHE_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::trim);
        match semgate {
            Some(v) if v.eq_ignore_ascii_case("bypass") => {
                d.serve = false;
                d.store = false;
            }
            Some(v) if v.eq_ignore_ascii_case("refresh") => d.serve = false,
            _ => {}
        }
        let cache_control = headers
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_ascii_lowercase();
        for directive in cache_control.split(',').map(str::trim) {
            match directive {
                "no-store" => {
                    d.serve = false;
                    d.store = false;
                }
                "no-cache" => d.serve = false,
                _ => {}
            }
        }
        d
    }
}

/// What to do with the upstream response of a miss.
struct InsertPlan {
    api: Api,
    fingerprint: Fingerprinted,
    store: bool,
    /// The request was rewritten to ask for a usage chunk the client did not
    /// ask for; drop it before forwarding.
    strip_usage_chunk: bool,
}

async fn handle(app: Arc<AppState>, api: Api, headers: HeaderMap, body: Bytes) -> Response {
    let principal = match app.auth.authenticate(&headers) {
        Ok(p) => p,
        Err(AuthError::Missing) => {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "Missing API key. Send `Authorization: Bearer <key>`.",
                "invalid_request_error",
                Some("missing_api_key"),
            );
        }
        Err(AuthError::Unknown) => {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "Incorrect API key provided.",
                "invalid_request_error",
                Some("invalid_api_key"),
            );
        }
    };
    let directives = Directives::from_headers(&headers);
    let started = Instant::now();

    if !app.cache_enabled {
        app.metrics
            .request(api_name(api), "miss", ServeVeto::Bypass.label());
        return forward(
            &app,
            Some(api),
            Method::POST,
            api_path(api),
            &headers,
            body,
            &principal,
            None,
            Some(ServeVeto::Bypass),
        )
        .await;
    }

    let fingerprint =
        match fingerprint_request(api, &principal.auth, &body, &principal.policy, &app.states) {
            Ok(fp) => fp,
            Err(reason) => {
                app.metrics.decision(started.elapsed().as_secs_f64());
                let veto = ServeVeto::NotCacheable(reason);
                app.metrics.request(api_name(api), "miss", veto.label());
                return forward(
                    &app,
                    Some(api),
                    Method::POST,
                    api_path(api),
                    &headers,
                    body,
                    &principal,
                    None,
                    Some(veto),
                )
                .await;
            }
        };

    let serve_veto = if !directives.serve {
        Some(ServeVeto::Bypass)
    } else if api == Api::Responses && fingerprint.request.flags.store != Some(false) {
        Some(ServeVeto::StoreRequested)
    } else {
        None
    };
    let veto = match serve_veto {
        Some(veto) => veto,
        None => match app.store.lookup(
            &fingerprint.context,
            &fingerprint.query_key,
            &fingerprint.request,
            app.now(),
        ) {
            Lookup::Hit { response, .. } => {
                app.metrics.decision(started.elapsed().as_secs_f64());
                app.metrics.request(api_name(api), "serve", "");
                return serve(&app, api, &fingerprint, &response, &body);
            }
            Lookup::Miss(veto) => veto,
        },
    };
    app.metrics.decision(started.elapsed().as_secs_f64());
    app.metrics.request(api_name(api), "miss", veto.label());

    let flags = &fingerprint.request.flags;
    let strip_usage_chunk = api == Api::ChatCompletions && flags.stream && !flags.include_usage;
    let body = if strip_usage_chunk {
        request_with_usage(&body).unwrap_or(body)
    } else {
        body
    };
    let plan = InsertPlan {
        api,
        fingerprint,
        store: directives.store,
        strip_usage_chunk,
    };
    forward(
        &app,
        Some(api),
        Method::POST,
        api_path(api),
        &headers,
        body,
        &principal,
        Some(plan),
        Some(veto),
    )
    .await
}

/// Ask upstream for a final usage chunk, so a streamed answer can be stored
/// with its token counts.
fn request_with_usage(body: &[u8]) -> Option<Bytes> {
    let mut value: Value = serde_json::from_slice(body).ok()?;
    let options = value
        .as_object_mut()?
        .entry("stream_options")
        .or_insert_with(|| json!({}));
    options
        .as_object_mut()?
        .insert("include_usage".to_owned(), json!(true));
    serde_json::to_vec(&value).ok().map(Bytes::from)
}

fn serve(
    app: &AppState,
    api: Api,
    fingerprint: &Fingerprinted,
    stored: &StoredResponse,
    request_body: &[u8],
) -> Response {
    let request: Value = serde_json::from_slice(request_body).unwrap_or(Value::Null);
    let served = prepare_served(stored, &app.new_id(api), app.now(), &request);
    app.metrics.saved(stored.input_tokens, stored.output_tokens);

    let mut response = if fingerprint.request.flags.stream {
        let events = match api {
            Api::ChatCompletions => replay_chat(&served, fingerprint.request.flags.include_usage),
            Api::Responses => replay_responses(&served),
        };
        let mut r = Response::new(Body::from(events.concat()));
        let h = r.headers_mut();
        h.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        r
    } else {
        axum::Json(served).into_response()
    };
    let h = response.headers_mut();
    h.insert(DECISION_HEADER, HeaderValue::from_static("serve"));
    h.insert(SAVED_INPUT_HEADER, HeaderValue::from(stored.input_tokens));
    h.insert(SAVED_OUTPUT_HEADER, HeaderValue::from(stored.output_tokens));
    tracing::info!(api = api.as_str(), decision = "serve", "served from cache");
    response
}

/// Headers never copied between client and upstream.
fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-connection"
            | "transfer-encoding"
            | "te"
            | "trailer"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

#[allow(clippy::too_many_arguments)]
async fn forward(
    app: &Arc<AppState>,
    api: Option<Api>,
    method: Method,
    path_and_query: &str,
    headers: &HeaderMap,
    body: Bytes,
    principal: &Principal,
    plan: Option<InsertPlan>,
    veto: Option<ServeVeto>,
) -> Response {
    let url = format!("{}{}", app.upstream_base, path_and_query);
    let mut request = app.http.request(method, &url);
    for (name, value) in headers {
        let skip = is_hop_by_hop(name)
            || name == header::AUTHORIZATION
            || name == header::ACCEPT_ENCODING
            || name.as_str().starts_with("x-semgate-");
        if !skip {
            request = request.header(name, value);
        }
    }
    if let Some(auth) = &principal.upstream_authorization {
        request = request.header(header::AUTHORIZATION, auth);
    }

    let api_label = api.map_or("other", api_name);
    let sent = Instant::now();
    let upstream = match request.body(body).send().await {
        Ok(r) => r,
        Err(e) => {
            app.metrics
                .upstream(api_label, "error", sent.elapsed().as_secs_f64());
            tracing::warn!(error = %e, "upstream request failed");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                &format!("Semgate could not reach the upstream server: {e}"),
                "semgate_upstream_error",
                None,
            );
        }
    };
    let status = upstream.status();
    app.metrics.upstream(
        api_label,
        &format!("{}xx", status.as_u16() / 100),
        sent.elapsed().as_secs_f64(),
    );

    let mut builder = Response::builder().status(status.as_u16());
    for (name, value) in upstream.headers() {
        if !is_hop_by_hop(name) {
            builder = builder.header(name.as_str(), value.as_bytes());
        }
    }
    if api.is_some() {
        builder = builder.header(DECISION_HEADER, "miss");
        if let Some(veto) = &veto {
            builder = builder.header(VETO_HEADER, veto.to_string());
        }
    }
    if let Some(veto) = &veto {
        tracing::info!(api = api_label, decision = "miss", veto = %veto, status = status.as_u16(), "forwarded");
    }

    let is_sse = upstream
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.starts_with("text/event-stream"));

    let body = match plan {
        Some(plan) if status.is_success() && is_sse => tee_stream(Arc::clone(app), plan, upstream),
        Some(plan) if status.is_success() => {
            let bytes = match upstream.bytes().await {
                Ok(b) => b,
                Err(e) => {
                    return openai_error(
                        StatusCode::BAD_GATEWAY,
                        &format!("Semgate lost the upstream response: {e}"),
                        "semgate_upstream_error",
                        None,
                    );
                }
            };
            if bytes.len() <= app.max_response_bytes {
                let parsed =
                    serde_json::from_slice::<Value>(&bytes).map_err(|_| Rejection::NotJson);
                finish_insert(app, &plan, parsed, bytes.len());
            } else {
                app.metrics.insert(api_name(plan.api), "too_large");
            }
            Body::from(bytes)
        }
        _ => Body::from_stream(upstream.bytes_stream()),
    };
    builder.body(body).unwrap_or_else(|_| {
        openai_error(
            StatusCode::BAD_GATEWAY,
            "Invalid upstream response headers.",
            "semgate_upstream_error",
            None,
        )
    })
}

/// Forward a streamed upstream response event by event, while assembling the
/// complete answer for storage.
fn tee_stream(app: Arc<AppState>, plan: InsertPlan, upstream: reqwest::Response) -> Body {
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let mut stream = upstream.bytes_stream();
        let mut parser = SseParser::new();
        let mut chat = ChatStreamAssembler::new();
        let mut completed: Option<Value> = None;
        let mut size = 0usize;
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(c) => c,
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::other(e))).await;
                    app.metrics.insert(api_name(plan.api), "stream_error");
                    return;
                }
            };
            let mut out = Vec::with_capacity(chunk.len());
            for event in parser.push(&chunk) {
                size += event.raw.len();
                let mut keep = true;
                match plan.api {
                    Api::ChatCompletions => {
                        let kind = chat.push(&event.data);
                        keep = !(plan.strip_usage_chunk && kind == ChatChunk::UsageOnly);
                    }
                    Api::Responses => {
                        if let Some(response) = responses_completed(&event.data) {
                            completed = Some(response);
                        }
                    }
                }
                if keep {
                    out.extend_from_slice(&event.raw);
                }
            }
            if !out.is_empty() && tx.send(Ok(Bytes::from(out))).await.is_err() {
                // The client went away. Dropping the upstream stream cancels
                // the generation; an unfinished answer is never stored.
                app.metrics
                    .insert(api_name(plan.api), "client_disconnected");
                return;
            }
        }
        // Store before closing the client's stream, so a client that retries
        // the moment its stream ends already gets a hit.
        if size > app.max_response_bytes {
            app.metrics.insert(api_name(plan.api), "too_large");
        } else {
            let body = match plan.api {
                Api::ChatCompletions => chat.finish(),
                Api::Responses => completed.ok_or(Rejection::Incomplete),
            };
            finish_insert(&app, &plan, body, size);
        }
        let rest = parser.remainder();
        if !rest.is_empty() {
            let _ = tx.send(Ok(Bytes::copy_from_slice(rest))).await;
        }
    });
    Body::from_stream(ReceiverStream::new(rx))
}

/// Record what a successful upstream response teaches us, and store it if
/// admissible.
fn finish_insert(app: &AppState, plan: &InsertPlan, body: Result<Value, Rejection>, size: usize) {
    let api = api_name(plan.api);
    let body = match body {
        Ok(b) => b,
        Err(r) => {
            app.metrics.insert(api, r.label());
            return;
        }
    };
    if let (Some(model), Some(revision)) = (
        body.get("model").and_then(Value::as_str),
        body.get("system_fingerprint").and_then(Value::as_str),
    ) {
        app.store.observe_revision(model, revision);
    }
    let fp = &plan.fingerprint;
    if plan.api == Api::Responses
        && body.get("status").and_then(Value::as_str) == Some("completed")
        && let (Some(id), Some(output)) =
            (body.get("id").and_then(Value::as_str), body.get("output"))
    {
        app.states
            .record(id, conversation_state(&fp.context, &fp.query_key, output));
    }
    if !plan.store {
        app.metrics.insert(api, "bypassed");
        return;
    }
    match admit(plan.api, body) {
        Ok(stored) => {
            let result = match app
                .store
                .insert(fp.context, fp.query_key, stored, size, app.now())
            {
                Some(_) => "stored",
                None => "too_large",
            };
            app.metrics.insert(api, result);
        }
        Err(r) => app.metrics.insert(api, r.label()),
    }
}

/// Every other route is forwarded unchanged.
async fn passthrough(
    State(app): State<Arc<AppState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match app.auth.authenticate(&headers) {
        Ok(p) => p,
        Err(_) => {
            return openai_error(
                StatusCode::UNAUTHORIZED,
                "Incorrect or missing API key.",
                "invalid_request_error",
                Some("invalid_api_key"),
            );
        }
    };
    let path = uri.path_and_query().map_or("/", |p| p.as_str());
    forward(
        &app, None, method, path, &headers, body, &principal, None, None,
    )
    .await
}
