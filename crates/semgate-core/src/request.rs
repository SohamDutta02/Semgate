//! Request canonicalization: split a request into query and context, and
//! serialize the context so that equivalent requests produce identical bytes.
//!
//! The rules follow `docs/DESIGN.md` §3. In short, every top-level field is
//! handled by exactly one rule:
//!
//! | Rule | Fields |
//! |---|---|
//! | Dropped | [`DROPPED_FIELDS`] |
//! | Collapsed into the temperature bucket | [`SAMPLING_FIELDS`] |
//! | Moved to the output-limit guard | [`OUTPUT_LIMIT_FIELDS`] |
//! | Makes the request not cacheable | see [`NotCacheableReason`] |
//! | **Everything else: kept in the context** | |
//!
//! Keeping unknown fields is deliberate: a new API parameter can make the
//! fingerprint stricter than necessary, but never silently ignored.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

use crate::fingerprint::ConversationState;
use crate::normalize::{nfc_in_place, nfc_string};
use crate::{NotCacheableReason, jcs, strict};

/// Fields removed before hashing because they cannot change a correct answer.
pub const DROPPED_FIELDS: &[&str] = &[
    "user",
    "metadata",
    "stream",
    "stream_options",
    "store",
    "service_tier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "safety_identifier",
];

/// Sampling knobs collapsed into [`TemperatureBucket`]: a cached sample is a
/// valid answer for any sampled request.
pub const SAMPLING_FIELDS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
];

/// Output-length limits, moved out of the key into
/// [`CanonicalRequest::output_limit`] and checked by a guard instead.
pub const OUTPUT_LIMIT_FIELDS: &[&str] =
    &["max_tokens", "max_completion_tokens", "max_output_tokens"];

/// Keys whose value names media by URL inside messages or input items.
const MEDIA_URL_KEYS: &[&str] = &["image_url", "file_url", "audio_url", "video_url"];

/// Which OpenAI-compatible API a request body belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Api {
    /// `POST /v1/chat/completions`
    ChatCompletions,
    /// `POST /v1/responses`
    Responses,
}

impl Api {
    /// Stable name used in the fingerprint.
    pub fn as_str(self) -> &'static str {
        match self {
            Api::ChatCompletions => "chat.completions",
            Api::Responses => "responses",
        }
    }
}

/// Per-route settings that affect cacheability.
#[derive(Debug, Clone, Default)]
pub struct RoutePolicy {
    /// Tools that only read data and have no side effects. A request that
    /// exposes any other tool is not cacheable unless `tool_choice` is
    /// `"none"`. Function tools are named by their function name; built-in
    /// Responses API tools by their `type` (for example `"web_search"`).
    pub read_only_tools: BTreeSet<String>,
}

impl RoutePolicy {
    /// A policy that treats the given tools as read-only.
    pub fn with_read_only_tools<I, S>(tools: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        RoutePolicy {
            read_only_tools: tools.into_iter().map(Into::into).collect(),
        }
    }
}

/// Looks up the state of an earlier response, for Responses API requests that
/// continue a conversation with `previous_response_id`.
///
/// The proxy (milestone M1) records a [`ConversationState`] for every response
/// it relays. Until then, [`NoConversationState`] makes such requests not
/// cacheable.
pub trait ConversationStateResolver {
    /// Return the state digest for `response_id`, if it is known.
    fn resolve(&self, response_id: &str) -> Option<ConversationState>;
}

/// A resolver that knows no earlier responses.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoConversationState;

impl ConversationStateResolver for NoConversationState {
    fn resolve(&self, _response_id: &str) -> Option<ConversationState> {
        None
    }
}

/// How the request samples, as far as cache validity is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TemperatureBucket {
    /// `temperature` is exactly 0: the client expects a deterministic answer.
    Deterministic,
    /// Anything else, including an unset temperature.
    Sampled,
}

impl TemperatureBucket {
    /// Stable name stored in the canonical context.
    pub fn as_str(self) -> &'static str {
        match self {
            TemperatureBucket::Deterministic => "deterministic",
            TemperatureBucket::Sampled => "sampled",
        }
    }
}

/// A request split into its query and its canonical context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalRequest {
    /// The API the request was made against.
    pub api: Api,
    /// Text of the final user turn, in NFC. Multiple text parts are joined
    /// with `\n`.
    pub query: String,
    /// RFC 8785 serialization of everything else that can change a correct
    /// answer.
    pub context: Vec<u8>,
    /// The request's temperature bucket (also recorded inside `context`).
    pub temperature: TemperatureBucket,
    /// The request's output-token limit, if it set one.
    pub output_limit: Option<u64>,
    /// State of the conversation this request continues, if any.
    pub state: Option<ConversationState>,
    /// Flags read from the request that do not enter the key but that the
    /// proxy needs to answer it.
    pub flags: RequestFlags,
}

/// Request settings outside the fingerprint that shape how a response is
/// delivered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestFlags {
    /// The `model` the request names.
    pub model: Option<String>,
    /// The client asked for a server-sent-event stream.
    pub stream: bool,
    /// Chat Completions: the client asked for a final usage chunk
    /// (`stream_options.include_usage`).
    pub include_usage: bool,
    /// The request's `store` value, if set. For the Responses API an unset
    /// value means `true`.
    pub store: Option<bool>,
}

/// Parse `body` strictly and canonicalize it.
pub fn canonicalize(
    api: Api,
    body: &[u8],
    policy: &RoutePolicy,
    states: &dyn ConversationStateResolver,
) -> Result<CanonicalRequest, NotCacheableReason> {
    canonicalize_value(api, strict::parse(body)?, policy, states)
}

/// Canonicalize an already-parsed request body.
///
/// Prefer [`canonicalize`] for raw bodies: it rejects duplicate keys, which a
/// parsed [`Value`] can no longer reveal.
pub fn canonicalize_value(
    api: Api,
    body: Value,
    policy: &RoutePolicy,
    states: &dyn ConversationStateResolver,
) -> Result<CanonicalRequest, NotCacheableReason> {
    let Value::Object(mut obj) = body else {
        return Err(NotCacheableReason::NotAnObject);
    };

    check_cacheable(&obj, policy)?;

    let (query, state) = match api {
        Api::ChatCompletions => (extract_chat_query(&mut obj)?, None),
        Api::Responses => extract_responses_query(&mut obj, states)?,
    };

    let temperature = match obj.get("temperature").and_then(Value::as_f64) {
        // Matches -0.0 too, since float patterns compare with `==`.
        Some(0.0) => TemperatureBucket::Deterministic,
        _ => TemperatureBucket::Sampled,
    };
    let output_limit = OUTPUT_LIMIT_FIELDS
        .iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_u64));
    let flags = RequestFlags {
        model: obj.get("model").and_then(Value::as_str).map(str::to_owned),
        stream: obj.get("stream").and_then(Value::as_bool) == Some(true),
        include_usage: obj
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            == Some(true),
        store: obj.get("store").and_then(Value::as_bool),
    };

    for key in DROPPED_FIELDS
        .iter()
        .chain(SAMPLING_FIELDS)
        .chain(OUTPUT_LIMIT_FIELDS)
    {
        obj.remove(*key);
    }
    obj.insert(
        "temperature".to_owned(),
        Value::String(temperature.as_str().to_owned()),
    );
    if let Some(Value::Array(tools)) = obj.get_mut("tools") {
        tools.sort_by(|a, b| tool_name(a).cmp(&tool_name(b)));
    }

    let mut context = Value::Object(obj);
    nfc_in_place(&mut context)?;

    Ok(CanonicalRequest {
        api,
        query: nfc_string(query),
        context: jcs::to_vec(&context),
        temperature,
        output_limit,
        state,
        flags,
    })
}

/// Checks that apply to the whole body, before anything is extracted.
fn check_cacheable(
    obj: &Map<String, Value>,
    policy: &RoutePolicy,
) -> Result<(), NotCacheableReason> {
    use NotCacheableReason as R;

    if obj.get("n").and_then(Value::as_u64).is_some_and(|n| n > 1) {
        return Err(R::MultipleChoices);
    }
    let wants_logprobs = obj.get("logprobs").and_then(Value::as_bool) == Some(true)
        || obj
            .get("top_logprobs")
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0)
        || array_contains_str(obj.get("include"), |s| s.contains("logprobs"));
    if wants_logprobs {
        return Err(R::LogprobsRequested);
    }
    if array_contains_str(obj.get("modalities"), |s| s == "audio") || is_present(obj.get("audio")) {
        return Err(R::AudioOutput);
    }
    if obj.get("background").and_then(Value::as_bool) == Some(true) {
        return Err(R::BackgroundMode);
    }
    if is_present(obj.get("conversation")) {
        return Err(R::ServerSideConversation);
    }

    let tool_choice = obj.get("tool_choice");
    if tool_choice.is_some_and(forces_tool_call) {
        return Err(R::ForcedToolCall);
    }
    let tools_disabled = tool_choice.and_then(Value::as_str) == Some("none");
    if !tools_disabled
        && let Some(Value::Array(tools)) = obj.get("tools")
        && !tools
            .iter()
            .all(|tool| tool_name(tool).is_some_and(|name| policy.read_only_tools.contains(name)))
    {
        return Err(R::UnapprovedTool);
    }

    // Legacy Chat Completions function calling follows the same rules.
    let function_call = obj.get("function_call");
    if function_call.is_some_and(Value::is_object) {
        return Err(R::ForcedToolCall);
    }
    if function_call.and_then(Value::as_str) != Some("none")
        && let Some(Value::Array(functions)) = obj.get("functions")
        && !functions.iter().all(|f| {
            f.get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| policy.read_only_tools.contains(name))
        })
    {
        return Err(R::UnapprovedTool);
    }

    let conversation = obj.get("messages").or_else(|| obj.get("input"));
    if conversation.is_some_and(references_media_by_url) {
        return Err(R::MediaByUrl);
    }
    Ok(())
}

/// Chat Completions: the final message must be a user message with text.
fn extract_chat_query(obj: &mut Map<String, Value>) -> Result<String, NotCacheableReason> {
    let Some(Value::Array(messages)) = obj.get_mut("messages") else {
        return Err(NotCacheableReason::MissingInput);
    };
    let Some(last) = messages.last_mut() else {
        return Err(NotCacheableReason::MissingInput);
    };
    take_user_text(last)
}

/// Responses: `input` is a string, or a list of items whose last item is a
/// user message with text. `previous_response_id` is replaced by the state of
/// that response.
fn extract_responses_query(
    obj: &mut Map<String, Value>,
    states: &dyn ConversationStateResolver,
) -> Result<(String, Option<ConversationState>), NotCacheableReason> {
    let state = match obj.remove("previous_response_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(id)) => Some(
            states
                .resolve(&id)
                .ok_or(NotCacheableReason::UnknownState)?,
        ),
        Some(_) => return Err(NotCacheableReason::MalformedInput),
    };

    let query = match obj.get_mut("input") {
        Some(Value::String(text)) => {
            let query = std::mem::take(text);
            obj.remove("input");
            query
        }
        Some(Value::Array(items)) => {
            // `{"role": ...}` and `{"type": "message", "role": ...}` are the
            // same item; give every message an explicit type.
            for item in items.iter_mut() {
                if let Value::Object(item) = item
                    && item.contains_key("role")
                    && !item.contains_key("type")
                {
                    item.insert("type".to_owned(), Value::String("message".to_owned()));
                }
            }
            let Some(last) = items.last_mut() else {
                return Err(NotCacheableReason::MissingInput);
            };
            let query = take_user_text(last)?;
            // A lone text-only user item is the same request as string input.
            let lone_bare_item = items.len() == 1
                && items[0]
                    .as_object()
                    .is_some_and(|item| item.keys().all(|k| k == "role" || k == "type"));
            if lone_bare_item {
                obj.remove("input");
            }
            query
        }
        _ => return Err(NotCacheableReason::MissingInput),
    };
    Ok((query, state))
}

/// Remove the text of a final user message and return it as the query.
///
/// Non-text parts (inline images, files) stay in the message, and so in the
/// context. If only text was present, the `content` key is removed entirely,
/// so `"content": "hi"` and `"content": [{"type": "text", "text": "hi"}]`
/// produce the same context.
fn take_user_text(message: &mut Value) -> Result<String, NotCacheableReason> {
    let Value::Object(message) = message else {
        return Err(NotCacheableReason::MalformedInput);
    };
    if message.get("role").and_then(Value::as_str) != Some("user") {
        return Err(NotCacheableReason::LastTurnNotUser);
    }

    let query = match message.remove("content") {
        Some(Value::String(text)) => text,
        Some(Value::Array(parts)) => {
            let mut texts = Vec::new();
            let mut rest = Vec::new();
            for part in parts {
                match text_of_part(&part) {
                    Some(text) => texts.push(text.to_owned()),
                    None => rest.push(part),
                }
            }
            if !rest.is_empty() {
                message.insert("content".to_owned(), Value::Array(rest));
            }
            texts.join("\n")
        }
        None | Some(Value::Null) => String::new(),
        Some(_) => return Err(NotCacheableReason::MalformedInput),
    };

    if query.trim().is_empty() {
        return Err(NotCacheableReason::EmptyQuery);
    }
    Ok(query)
}

/// The text of a content part, if it is a text part.
fn text_of_part(part: &Value) -> Option<&str> {
    let part = part.as_object()?;
    match part.get("type").and_then(Value::as_str) {
        Some("text" | "input_text") => part.get("text").and_then(Value::as_str),
        _ => None,
    }
}

/// The name a [`RoutePolicy`] uses for a tool: the function name for
/// function tools (Chat or Responses shape), otherwise the tool's `type`.
fn tool_name(tool: &Value) -> Option<&str> {
    let tool = tool.as_object()?;
    tool.get("function")
        .and_then(|f| f.get("name"))
        .or_else(|| tool.get("name"))
        .or_else(|| tool.get("type"))
        .and_then(Value::as_str)
}

/// Whether `tool_choice` forces the model to call a tool.
fn forces_tool_call(choice: &Value) -> bool {
    match choice {
        Value::String(s) => s == "required",
        Value::Object(o) => {
            let allowed_tools_auto = o.get("type").and_then(Value::as_str) == Some("allowed_tools")
                && o.get("mode").and_then(Value::as_str) != Some("required");
            !allowed_tools_auto
        }
        _ => false,
    }
}

/// Whether any media inside `value` is referenced by a non-`data:` URL.
fn references_media_by_url(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(references_media_by_url),
        Value::Object(map) => map.iter().any(|(key, item)| {
            if MEDIA_URL_KEYS.contains(&key.as_str()) {
                let url = match item {
                    Value::String(url) => Some(url.as_str()),
                    Value::Object(o) => o.get("url").and_then(Value::as_str),
                    _ => None,
                };
                if url.is_some_and(|u| !u.starts_with("data:")) {
                    return true;
                }
            }
            references_media_by_url(item)
        }),
        _ => false,
    }
}

fn is_present(value: Option<&Value>) -> bool {
    value.is_some_and(|v| !v.is_null())
}

fn array_contains_str(value: Option<&Value>, pred: impl Fn(&str) -> bool) -> bool {
    value
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().filter_map(Value::as_str).any(pred))
}
