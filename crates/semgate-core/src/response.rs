//! OpenAI response formats: which responses may be stored, how a streamed
//! response is assembled into a storable one, and how a stored response is
//! served again (as JSON or replayed as a stream).

use serde_json::{Map, Value, json};

use crate::sse::format_event;
use crate::{Api, StoredResponse};

/// Why a response was not stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Rejection {
    /// The body is not a JSON object.
    NotJson,
    /// The response reports an error.
    Error,
    /// Generation did not finish normally (for example it hit a length
    /// limit, or the Responses status is not `completed`).
    Incomplete,
    /// More than one choice was returned.
    MultipleChoices,
    /// The answer calls tools.
    ToolCalls,
    /// The model refused.
    Refusal,
    /// The answer contains output types M1 does not replay (for example
    /// built-in tool calls).
    UnsupportedOutput,
    /// The answer has no text.
    EmptyOutput,
    /// Token usage is missing, so output-limit checks would be impossible.
    MissingUsage,
}

impl Rejection {
    /// Stable snake_case label for metrics.
    pub fn label(&self) -> &'static str {
        match self {
            Rejection::NotJson => "not_json",
            Rejection::Error => "error",
            Rejection::Incomplete => "incomplete",
            Rejection::MultipleChoices => "multiple_choices",
            Rejection::ToolCalls => "tool_calls",
            Rejection::Refusal => "refusal",
            Rejection::UnsupportedOutput => "unsupported_output",
            Rejection::EmptyOutput => "empty_output",
            Rejection::MissingUsage => "missing_usage",
        }
    }
}

/// Decide whether a complete, non-streaming response body may be stored.
pub fn admit(api: Api, body: Value) -> Result<StoredResponse, Rejection> {
    if !body.is_object() {
        return Err(Rejection::NotJson);
    }
    if body.get("error").is_some_and(|e| !e.is_null()) {
        return Err(Rejection::Error);
    }
    let (input_tokens, output_tokens, model_revision) = match api {
        Api::ChatCompletions => {
            admit_chat(&body)?;
            let usage = body.get("usage");
            (
                usage_field(usage, "prompt_tokens")?,
                usage_field(usage, "completion_tokens")?,
                body.get("system_fingerprint")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )
        }
        Api::Responses => {
            admit_responses(&body)?;
            let usage = body.get("usage");
            (
                usage_field(usage, "input_tokens")?,
                usage_field(usage, "output_tokens")?,
                None,
            )
        }
    };
    Ok(StoredResponse {
        api,
        model: body.get("model").and_then(Value::as_str).map(str::to_owned),
        model_revision,
        input_tokens,
        output_tokens,
        body,
    })
}

fn usage_field(usage: Option<&Value>, key: &str) -> Result<u64, Rejection> {
    usage
        .and_then(|u| u.get(key))
        .and_then(Value::as_u64)
        .ok_or(Rejection::MissingUsage)
}

fn admit_chat(body: &Value) -> Result<(), Rejection> {
    let choices = body
        .get("choices")
        .and_then(Value::as_array)
        .ok_or(Rejection::NotJson)?;
    let [choice] = choices.as_slice() else {
        return Err(if choices.is_empty() {
            Rejection::EmptyOutput
        } else {
            Rejection::MultipleChoices
        });
    };
    let message = choice.get("message").ok_or(Rejection::NotJson)?;
    if message
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
        || message.get("function_call").is_some_and(|f| !f.is_null())
    {
        return Err(Rejection::ToolCalls);
    }
    if message.get("refusal").is_some_and(|r| !r.is_null()) {
        return Err(Rejection::Refusal);
    }
    if choice.get("finish_reason").and_then(Value::as_str) != Some("stop") {
        return Err(Rejection::Incomplete);
    }
    let has_text = message
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|c| !c.trim().is_empty());
    if !has_text {
        return Err(Rejection::EmptyOutput);
    }
    Ok(())
}

fn admit_responses(body: &Value) -> Result<(), Rejection> {
    if body.get("status").and_then(Value::as_str) != Some("completed") {
        return Err(Rejection::Incomplete);
    }
    let output = body
        .get("output")
        .and_then(Value::as_array)
        .ok_or(Rejection::NotJson)?;
    let mut has_text = false;
    for item in output {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                for part in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => {
                            has_text |= part
                                .get("text")
                                .and_then(Value::as_str)
                                .is_some_and(|t| !t.trim().is_empty());
                        }
                        Some("refusal") => return Err(Rejection::Refusal),
                        _ => return Err(Rejection::UnsupportedOutput),
                    }
                }
            }
            Some("reasoning") => {}
            Some("function_call" | "custom_tool_call") => return Err(Rejection::ToolCalls),
            _ => return Err(Rejection::UnsupportedOutput),
        }
    }
    if !has_text {
        return Err(Rejection::EmptyOutput);
    }
    Ok(())
}

/// What a streamed Chat Completions chunk was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatChunk {
    /// A normal chunk carrying choices.
    Delta,
    /// The final usage-only chunk (`choices` empty, `usage` set).
    UsageOnly,
    /// The `[DONE]` sentinel.
    Done,
    /// Not valid chunk JSON.
    Invalid,
}

/// Assembles a streamed Chat Completions response into the equivalent
/// non-streaming body, so it can be stored.
#[derive(Debug, Default)]
pub struct ChatStreamAssembler {
    head: Option<Map<String, Value>>,
    content: String,
    finish_reason: Option<String>,
    usage: Option<Value>,
    extra_choices: bool,
    tool_calls: bool,
    refusal: bool,
    invalid: bool,
}

impl ChatStreamAssembler {
    /// Create an empty assembler.
    pub fn new() -> Self {
        ChatStreamAssembler::default()
    }

    /// Feed the `data` of one server-sent event.
    pub fn push(&mut self, data: &str) -> ChatChunk {
        if data.trim() == "[DONE]" {
            return ChatChunk::Done;
        }
        let Ok(Value::Object(chunk)) = serde_json::from_str::<Value>(data) else {
            self.invalid = true;
            return ChatChunk::Invalid;
        };
        if self.head.is_none() {
            let mut head = Map::new();
            for key in [
                "id",
                "created",
                "model",
                "system_fingerprint",
                "service_tier",
            ] {
                if let Some(v) = chunk.get(key) {
                    head.insert(key.to_owned(), v.clone());
                }
            }
            self.head = Some(head);
        }
        if let Some(usage) = chunk.get("usage").filter(|u| !u.is_null()) {
            self.usage = Some(usage.clone());
        }
        let choices = chunk.get("choices").and_then(Value::as_array);
        let Some(choices) = choices.filter(|c| !c.is_empty()) else {
            return ChatChunk::UsageOnly;
        };
        for choice in choices {
            if choice.get("index").and_then(Value::as_u64).unwrap_or(0) != 0 {
                self.extra_choices = true;
                continue;
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(text) = delta.get("content").and_then(Value::as_str) {
                    self.content.push_str(text);
                }
                if delta.get("tool_calls").is_some_and(|t| !t.is_null())
                    || delta.get("function_call").is_some_and(|f| !f.is_null())
                {
                    self.tool_calls = true;
                }
                if delta.get("refusal").is_some_and(|r| !r.is_null()) {
                    self.refusal = true;
                }
            }
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(reason.to_owned());
            }
        }
        ChatChunk::Delta
    }

    /// Build the non-streaming body, or say why it cannot be stored.
    pub fn finish(self) -> Result<Value, Rejection> {
        if self.invalid {
            return Err(Rejection::NotJson);
        }
        if self.extra_choices {
            return Err(Rejection::MultipleChoices);
        }
        if self.tool_calls {
            return Err(Rejection::ToolCalls);
        }
        if self.refusal {
            return Err(Rejection::Refusal);
        }
        let mut body = self.head.ok_or(Rejection::EmptyOutput)?;
        body.insert("object".to_owned(), json!("chat.completion"));
        body.insert(
            "choices".to_owned(),
            json!([{
                "index": 0,
                "message": {"role": "assistant", "content": self.content, "refusal": null},
                "logprobs": null,
                "finish_reason": self.finish_reason,
            }]),
        );
        body.insert("usage".to_owned(), self.usage.unwrap_or(Value::Null));
        Ok(Value::Object(body))
    }
}

/// If `data` is a Responses API `response.completed` event, return the full
/// response object it carries.
pub fn responses_completed(data: &str) -> Option<Value> {
    let mut event: Value = serde_json::from_str(data).ok()?;
    if event.get("type").and_then(Value::as_str) != Some("response.completed") {
        return None;
    }
    event.get_mut("response").map(Value::take)
}

/// Request fields the Responses API echoes back in its response object. On a
/// cache hit they are overwritten with the new request's values, so the
/// served body describes the request that received it.
const RESPONSES_ECHOED: &[&str] = &[
    "metadata",
    "user",
    "temperature",
    "top_p",
    "max_output_tokens",
    "safety_identifier",
    "prompt_cache_key",
];

/// Prepare a stored body to be served for a new request: fresh `id` and
/// timestamp and, for the Responses API, the new request's echoed fields.
pub fn prepare_served(response: &StoredResponse, new_id: &str, now: u64, request: &Value) -> Value {
    let mut body = response.body.clone();
    let Value::Object(map) = &mut body else {
        return body;
    };
    map.insert("id".to_owned(), json!(new_id));
    match response.api {
        Api::ChatCompletions => {
            map.insert("created".to_owned(), json!(now));
        }
        Api::Responses => {
            map.insert("created_at".to_owned(), json!(now));
            // Only `store: false` requests are served (see `ServeVeto::StoreRequested`).
            map.insert("store".to_owned(), json!(false));
            map.insert(
                "previous_response_id".to_owned(),
                request
                    .get("previous_response_id")
                    .cloned()
                    .unwrap_or(Value::Null),
            );
            for key in RESPONSES_ECHOED {
                if let Some(v) = request.get(*key) {
                    map.insert((*key).to_owned(), v.clone());
                }
            }
        }
    }
    body
}

/// Split text into stream-sized pieces at word boundaries.
fn pieces(text: &str) -> Vec<&str> {
    const TARGET: usize = 24;
    let mut out = Vec::new();
    let mut start = 0;
    for (i, ch) in text.char_indices() {
        let end = i + ch.len_utf8();
        if ch.is_whitespace() && end - start >= TARGET {
            out.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Replay a served Chat Completions body as a stream of server-sent events,
/// ending with `[DONE]`.
pub fn replay_chat(body: &Value, include_usage: bool) -> Vec<String> {
    let mut head = Map::new();
    for key in [
        "id",
        "created",
        "model",
        "system_fingerprint",
        "service_tier",
    ] {
        if let Some(v) = body.get(key) {
            head.insert(key.to_owned(), v.clone());
        }
    }
    head.insert("object".to_owned(), json!("chat.completion.chunk"));
    let chunk = |choices: Value, usage: Option<&Value>| {
        let mut c = head.clone();
        c.insert("choices".to_owned(), choices);
        if let Some(u) = usage {
            c.insert("usage".to_owned(), u.clone());
        }
        format_event(None, &Value::Object(c).to_string())
    };

    let choice = &body["choices"][0];
    let content = choice["message"]["content"].as_str().unwrap_or_default();
    let mut events = vec![chunk(
        json!([{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null}]),
        None,
    )];
    for piece in pieces(content) {
        events.push(chunk(
            json!([{"index": 0, "delta": {"content": piece}, "logprobs": null, "finish_reason": null}]),
            None,
        ));
    }
    events.push(chunk(
        json!([{"index": 0, "delta": {}, "logprobs": null, "finish_reason": choice["finish_reason"]}]),
        None,
    ));
    if include_usage {
        events.push(chunk(json!([]), body.get("usage")));
    }
    events.push(format_event(None, "[DONE]"));
    events
}

/// Replay a served Responses API body as the sequence of typed events the
/// API streams, ending with `response.completed`.
pub fn replay_responses(body: &Value) -> Vec<String> {
    let mut events = Vec::new();
    let mut seq = 0u64;
    let mut emit = |kind: &str, mut payload: Map<String, Value>| {
        payload.insert("type".to_owned(), json!(kind));
        payload.insert("sequence_number".to_owned(), json!(seq));
        seq += 1;
        events.push(format_event(
            Some(kind),
            &Value::Object(payload).to_string(),
        ));
    };
    let fields = |pairs: Vec<(&str, Value)>| -> Map<String, Value> {
        pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
    };

    let mut in_progress = body.clone();
    in_progress["status"] = json!("in_progress");
    in_progress["output"] = json!([]);
    in_progress["usage"] = Value::Null;
    emit(
        "response.created",
        fields(vec![("response", in_progress.clone())]),
    );
    emit(
        "response.in_progress",
        fields(vec![("response", in_progress)]),
    );

    let output = body["output"].as_array().cloned().unwrap_or_default();
    for (output_index, item) in output.iter().enumerate() {
        let mut skeleton = item.clone();
        if skeleton.get("status").is_some() {
            skeleton["status"] = json!("in_progress");
        }
        let is_message = item["type"] == "message";
        if is_message {
            skeleton["content"] = json!([]);
        }
        emit(
            "response.output_item.added",
            fields(vec![
                ("output_index", json!(output_index)),
                ("item", skeleton),
            ]),
        );
        if is_message {
            let item_id = item["id"].clone();
            let parts = item["content"].as_array().cloned().unwrap_or_default();
            for (content_index, part) in parts.iter().enumerate() {
                let at = |extra: Vec<(&str, Value)>| {
                    let mut base = vec![
                        ("item_id", item_id.clone()),
                        ("output_index", json!(output_index)),
                        ("content_index", json!(content_index)),
                    ];
                    base.extend(extra);
                    fields(base)
                };
                if part["type"] == "output_text" {
                    let text = part["text"].as_str().unwrap_or_default();
                    emit(
                        "response.content_part.added",
                        at(vec![(
                            "part",
                            json!({"type": "output_text", "text": "", "annotations": []}),
                        )]),
                    );
                    for piece in pieces(text) {
                        emit(
                            "response.output_text.delta",
                            at(vec![("delta", json!(piece)), ("logprobs", json!([]))]),
                        );
                    }
                    emit(
                        "response.output_text.done",
                        at(vec![("text", json!(text)), ("logprobs", json!([]))]),
                    );
                } else {
                    emit(
                        "response.content_part.added",
                        at(vec![("part", part.clone())]),
                    );
                }
                emit(
                    "response.content_part.done",
                    at(vec![("part", part.clone())]),
                );
            }
        }
        emit(
            "response.output_item.done",
            fields(vec![
                ("output_index", json!(output_index)),
                ("item", item.clone()),
            ]),
        );
    }
    emit(
        "response.completed",
        fields(vec![("response", body.clone())]),
    );
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::SseParser;

    fn chat_body(content: &str, finish: &str) -> Value {
        json!({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
            "system_fingerprint": "fp_a",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "refusal": null},
                         "logprobs": null, "finish_reason": finish}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}
        })
    }

    fn responses_body(text: &str) -> Value {
        json!({
            "id": "resp_1", "object": "response", "created_at": 1, "status": "completed", "model": "m",
            "output": [
                {"id": "rs_1", "type": "reasoning", "summary": []},
                {"id": "msg_1", "type": "message", "status": "completed", "role": "assistant",
                 "content": [{"type": "output_text", "text": text, "annotations": []}]}
            ],
            "usage": {"input_tokens": 20, "output_tokens": 9, "total_tokens": 29},
            "store": true, "temperature": 1.0
        })
    }

    #[test]
    fn admits_completed_answers_only() {
        let stored =
            admit(Api::ChatCompletions, chat_body("Hello there", "stop")).expect("admitted");
        assert_eq!((stored.input_tokens, stored.output_tokens), (12, 7));
        assert_eq!(stored.model_revision.as_deref(), Some("fp_a"));
        assert_eq!(
            admit(Api::ChatCompletions, chat_body("Hello", "length")).map(|_| ()),
            Err(Rejection::Incomplete)
        );
        assert_eq!(
            admit(Api::ChatCompletions, chat_body("  ", "stop")).map(|_| ()),
            Err(Rejection::EmptyOutput)
        );
        let mut no_usage = chat_body("Hello", "stop");
        no_usage["usage"] = Value::Null;
        assert_eq!(
            admit(Api::ChatCompletions, no_usage).map(|_| ()),
            Err(Rejection::MissingUsage)
        );
        let mut tools = chat_body("", "tool_calls");
        tools["choices"][0]["message"]["tool_calls"] = json!([{"id": "call_1"}]);
        assert_eq!(
            admit(Api::ChatCompletions, tools).map(|_| ()),
            Err(Rejection::ToolCalls)
        );

        assert!(admit(Api::Responses, responses_body("Hi")).is_ok());
        let mut web = responses_body("Hi");
        web["output"]
            .as_array_mut()
            .expect("array")
            .push(json!({"type": "web_search_call"}));
        assert_eq!(
            admit(Api::Responses, web).map(|_| ()),
            Err(Rejection::UnsupportedOutput)
        );
        let mut failed = responses_body("Hi");
        failed["status"] = json!("incomplete");
        assert_eq!(
            admit(Api::Responses, failed).map(|_| ()),
            Err(Rejection::Incomplete)
        );
    }

    #[test]
    fn chat_replay_reassembles_to_the_same_answer() {
        let text = "Reset it from Settings, then Security, then Password. You will get a confirmation email within five minutes.";
        let body = chat_body(text, "stop");
        let events = replay_chat(&body, true);
        let mut parser = SseParser::new();
        let mut assembler = ChatStreamAssembler::new();
        let mut kinds = Vec::new();
        for event in parser.push(events.concat().as_bytes()) {
            kinds.push(assembler.push(&event.data));
        }
        assert!(events.len() > 4, "text should be split into several deltas");
        assert_eq!(kinds.last(), Some(&ChatChunk::Done));
        assert!(kinds.contains(&ChatChunk::UsageOnly));
        let rebuilt = assembler.finish().expect("assembles");
        assert_eq!(rebuilt["choices"][0]["message"]["content"], text);
        assert_eq!(rebuilt["usage"], body["usage"]);
        assert!(admit(Api::ChatCompletions, rebuilt).is_ok());
    }

    #[test]
    fn responses_replay_ends_with_the_full_body() {
        let body = responses_body(
            "Digital goods are refundable within 14 days if they were not downloaded.",
        );
        let events = replay_responses(&body);
        let mut parser = SseParser::new();
        let parsed = parser.push(events.concat().as_bytes());
        let deltas: String = parsed
            .iter()
            .filter(|e| e.event.as_deref() == Some("response.output_text.delta"))
            .map(|e| {
                serde_json::from_str::<Value>(&e.data).expect("json")["delta"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned()
            })
            .collect();
        assert_eq!(deltas, body["output"][1]["content"][0]["text"]);
        let last = parsed.last().expect("events");
        assert_eq!(responses_completed(&last.data), Some(body.clone()));
        let sequence: Vec<u64> = parsed
            .iter()
            .map(|e| {
                serde_json::from_str::<Value>(&e.data).expect("json")["sequence_number"]
                    .as_u64()
                    .unwrap_or(u64::MAX)
            })
            .collect();
        assert!(sequence.iter().enumerate().all(|(i, s)| *s == i as u64));
    }

    #[test]
    fn served_responses_describe_the_new_request() {
        let stored = admit(Api::Responses, responses_body("Hi")).expect("admitted");
        let request =
            json!({"input": "q", "store": false, "temperature": 0.2, "metadata": {"k": "v"}});
        let served = prepare_served(&stored, "resp_sgabc", 99, &request);
        assert_eq!(served["id"], "resp_sgabc");
        assert_eq!(served["created_at"], 99);
        assert_eq!(served["store"], false);
        assert_eq!(served["temperature"], 0.2);
        assert_eq!(served["metadata"], json!({"k": "v"}));
        assert_eq!(served["previous_response_id"], Value::Null);
        assert_eq!(served["output"], stored.body["output"]);
    }

    #[test]
    fn pieces_cover_the_text_exactly() {
        for text in [
            "",
            "short",
            "a much longer sentence that needs to be split into several pieces, ok",
            "日本語のテキスト と English mixed together in one line",
        ] {
            assert_eq!(pieces(text).concat(), text);
        }
    }
}
