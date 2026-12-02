//! Fingerprint behaviour: what must stay the same, what must change, and when
//! a request is not cacheable at all.

use proptest::prelude::*;
use semgate_core::{
    Api, Auth, ContextFingerprint, ConversationState, ConversationStateResolver, Fingerprinted,
    NoConversationState, NotCacheableReason, RoutePolicy, TemperatureBucket, fingerprint_request,
};
use serde_json::{Value, json};

const TOOLS: [&str; 3] = ["get_weather", "lookup_order", "search_docs"];

fn auth() -> Auth {
    Auth::new("acme", "support")
}

fn policy() -> RoutePolicy {
    RoutePolicy::with_read_only_tools(TOOLS)
}

fn fp_with(
    api: Api,
    auth: &Auth,
    body: &Value,
    states: &dyn ConversationStateResolver,
) -> Result<Fingerprinted, NotCacheableReason> {
    let bytes = serde_json::to_vec(body).expect("serializes");
    fingerprint_request(api, auth, &bytes, &policy(), states)
}

fn chat(body: &Value) -> Result<Fingerprinted, NotCacheableReason> {
    fp_with(Api::ChatCompletions, &auth(), body, &NoConversationState)
}

fn responses(body: &Value) -> Result<Fingerprinted, NotCacheableReason> {
    fp_with(Api::Responses, &auth(), body, &NoConversationState)
}

fn ctx(result: Result<Fingerprinted, NotCacheableReason>) -> ContextFingerprint {
    result.expect("cacheable").context
}

fn tool(name: &str) -> Value {
    json!({"type": "function", "function": {
        "name": name,
        "description": format!("{name} tool"),
        "parameters": {"type": "object", "properties": {}}
    }})
}

fn basic_chat(query: &str) -> Value {
    json!({
        "model": "gpt-6.1-sol",
        "messages": [
            {"role": "system", "content": "You are a support bot."},
            {"role": "user", "content": query}
        ]
    })
}

// ---------------------------------------------------------------------------
// Equivalences: different spellings of the same request share a fingerprint.
// ---------------------------------------------------------------------------

#[test]
fn string_content_equals_single_text_part() {
    let mut parts = basic_chat("x");
    parts["messages"][1]["content"] = json!([{"type": "text", "text": "Where is my order?"}]);
    assert_eq!(
        ctx(chat(&basic_chat("Where is my order?"))),
        ctx(chat(&parts))
    );
}

#[test]
fn query_text_does_not_enter_the_context() {
    let a = chat(&basic_chat("Where is my order?")).expect("cacheable");
    let b = chat(&basic_chat("Can I change my address?")).expect("cacheable");
    assert_eq!(a.context, b.context);
    assert_ne!(a.query_key, b.query_key);
    assert_eq!(a.request.query, "Where is my order?");
}

#[test]
fn responses_input_spellings_are_equivalent() {
    let string_input = json!({"model": "m", "input": "Where is my order?"});
    let item = json!({"model": "m", "input": [{"role": "user", "content": "Where is my order?"}]});
    let typed_parts = json!({"model": "m", "input": [{
        "type": "message", "role": "user",
        "content": [{"type": "input_text", "text": "Where is my order?"}]
    }]});
    let fp = ctx(responses(&string_input));
    assert_eq!(fp, ctx(responses(&item)));
    assert_eq!(fp, ctx(responses(&typed_parts)));
}

#[test]
fn sampled_temperatures_share_a_bucket_but_zero_does_not() {
    let mut unset = basic_chat("q");
    let mut warm = basic_chat("q");
    let mut hot = basic_chat("q");
    let mut zero = basic_chat("q");
    warm["temperature"] = json!(0.3);
    hot["temperature"] = json!(1.4);
    zero["temperature"] = json!(0);
    unset["top_p"] = json!(0.9);
    let sampled = ctx(chat(&unset));
    assert_eq!(sampled, ctx(chat(&warm)));
    assert_eq!(sampled, ctx(chat(&hot)));
    let deterministic = chat(&zero).expect("cacheable");
    assert_ne!(sampled, deterministic.context);
    assert_eq!(
        deterministic.request.temperature,
        TemperatureBucket::Deterministic
    );
}

#[test]
fn output_limit_is_recorded_not_hashed() {
    let mut short = basic_chat("q");
    let mut long = basic_chat("q");
    short["max_tokens"] = json!(16);
    long["max_completion_tokens"] = json!(4096);
    let a = chat(&short).expect("cacheable");
    let b = chat(&long).expect("cacheable");
    assert_eq!(a.context, b.context);
    assert_eq!(a.request.output_limit, Some(16));
    assert_eq!(b.request.output_limit, Some(4096));
}

#[test]
fn dropped_fields_do_not_matter() {
    let mut noisy = basic_chat("q");
    noisy["user"] = json!("user-123");
    noisy["metadata"] = json!({"trace": "abc"});
    noisy["stream"] = json!(true);
    noisy["stream_options"] = json!({"include_usage": true});
    noisy["store"] = json!(false);
    noisy["service_tier"] = json!("flex");
    noisy["prompt_cache_key"] = json!("k");
    noisy["seed"] = json!(7);
    assert_eq!(ctx(chat(&basic_chat("q"))), ctx(chat(&noisy)));
}

#[test]
fn tool_order_does_not_matter() {
    let mut ab = basic_chat("q");
    let mut ba = basic_chat("q");
    ab["tools"] = json!([tool("lookup_order"), tool("search_docs")]);
    ba["tools"] = json!([tool("search_docs"), tool("lookup_order")]);
    assert_eq!(ctx(chat(&ab)), ctx(chat(&ba)));
}

#[test]
fn unicode_normalization_forms_are_equivalent() {
    let mut composed = basic_chat("q");
    let mut decomposed = basic_chat("q");
    composed["messages"][0]["content"] = json!("Caf\u{e9} support bot.");
    decomposed["messages"][0]["content"] = json!("Cafe\u{301} support bot.");
    assert_eq!(ctx(chat(&composed)), ctx(chat(&decomposed)));
}

// ---------------------------------------------------------------------------
// Sensitivity: anything that can change the right answer changes the key.
// ---------------------------------------------------------------------------

#[test]
fn context_changes_change_the_fingerprint() {
    let base = ctx(chat(&basic_chat("q")));
    let variants: Vec<(&str, Value)> = vec![
        ("model", {
            let mut v = basic_chat("q");
            v["model"] = json!("gpt-6.2-sol");
            v
        }),
        ("system prompt", {
            let mut v = basic_chat("q");
            v["messages"][0]["content"] = json!("You are a billing bot.");
            v
        }),
        ("extra history", {
            let mut v = basic_chat("q");
            v["messages"]
                .as_array_mut()
                .expect("array")
                .insert(1, json!({"role": "user", "content": "Hi"}));
            v
        }),
        ("response format", {
            let mut v = basic_chat("q");
            v["response_format"] = json!({"type": "json_object"});
            v
        }),
        ("reasoning effort", {
            let mut v = basic_chat("q");
            v["reasoning_effort"] = json!("high");
            v
        }),
        ("unknown field", {
            let mut v = basic_chat("q");
            v["some_future_parameter"] = json!(1);
            v
        }),
        ("tools", {
            let mut v = basic_chat("q");
            v["tools"] = json!([tool("lookup_order")]);
            v
        }),
    ];
    for (what, variant) in variants {
        assert_ne!(
            base,
            ctx(chat(&variant)),
            "{what} should change the fingerprint"
        );
    }
}

#[test]
fn tenant_scope_and_api_are_part_of_the_key() {
    let body = basic_chat("q");
    let base = ctx(chat(&body));
    let other_tenant = Auth::new("globex", "support");
    let other_scope = Auth::new("acme", "admins");
    assert_ne!(
        base,
        ctx(fp_with(
            Api::ChatCompletions,
            &other_tenant,
            &body,
            &NoConversationState
        ))
    );
    assert_ne!(
        base,
        ctx(fp_with(
            Api::ChatCompletions,
            &other_scope,
            &body,
            &NoConversationState
        ))
    );
    // Field boundaries cannot be shifted: ("ab", "c") differs from ("a", "bc").
    assert_ne!(
        ctx(fp_with(
            Api::ChatCompletions,
            &Auth::new("ab", "c"),
            &body,
            &NoConversationState
        )),
        ctx(fp_with(
            Api::ChatCompletions,
            &Auth::new("a", "bc"),
            &body,
            &NoConversationState
        )),
    );
    let as_responses =
        json!({"model": "gpt-6.1-sol", "instructions": "You are a support bot.", "input": "q"});
    assert_ne!(base, ctx(responses(&as_responses)));
}

#[test]
fn inline_media_stays_in_the_context() {
    let with_image = |data: &str| {
        json!({"model": "m", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{data}")}}
        ]}]})
    };
    let a = chat(&with_image("AAAA")).expect("cacheable");
    let b = chat(&with_image("BBBB")).expect("cacheable");
    assert_eq!(a.request.query, b.request.query);
    assert_ne!(a.context, b.context);
}

struct OneState;

impl ConversationStateResolver for OneState {
    fn resolve(&self, response_id: &str) -> Option<ConversationState> {
        (response_id == "resp_1").then_some(ConversationState([7; 32]))
    }
}

#[test]
fn conversation_state_is_part_of_the_key() {
    let fresh = json!({"model": "m", "input": "And in blue?"});
    let mut continued = fresh.clone();
    continued["previous_response_id"] = json!("resp_1");
    let fresh_fp = ctx(fp_with(Api::Responses, &auth(), &fresh, &OneState));
    let continued_fp =
        fp_with(Api::Responses, &auth(), &continued, &OneState).expect("known state");
    assert_ne!(fresh_fp, continued_fp.context);
    assert_eq!(continued_fp.request.state, Some(ConversationState([7; 32])));
}

// ---------------------------------------------------------------------------
// Not cacheable.
// ---------------------------------------------------------------------------

fn reason(result: Result<Fingerprinted, NotCacheableReason>) -> NotCacheableReason {
    result.expect_err("should not be cacheable")
}

#[test]
fn not_cacheable_requests() {
    use NotCacheableReason as R;
    let with = |key: &str, value: Value| {
        let mut v = basic_chat("q");
        v[key] = value;
        v
    };
    let cases: Vec<(R, Value)> = vec![
        (R::MultipleChoices, with("n", json!(2))),
        (R::LogprobsRequested, with("logprobs", json!(true))),
        (R::AudioOutput, with("modalities", json!(["text", "audio"]))),
        (R::ForcedToolCall, {
            let mut v = with("tools", json!([tool("lookup_order")]));
            v["tool_choice"] = json!("required");
            v
        }),
        (R::ForcedToolCall, {
            let mut v = with("tools", json!([tool("lookup_order")]));
            v["tool_choice"] = json!({"type": "function", "function": {"name": "lookup_order"}});
            v
        }),
        (
            R::UnapprovedTool,
            with("tools", json!([tool("refund_order")])),
        ),
        (
            R::UnapprovedTool,
            with("functions", json!([{"name": "refund_order"}])),
        ),
        (R::LastTurnNotUser, {
            let mut v = basic_chat("q");
            v["messages"]
                .as_array_mut()
                .expect("array")
                .push(json!({"role": "assistant", "content": "Sure."}));
            v
        }),
        (R::EmptyQuery, basic_chat("   ")),
        (R::MissingInput, json!({"model": "m", "messages": []})),
        (
            R::MediaByUrl,
            json!({"model": "m", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
            ]}]}),
        ),
        (R::NotAnObject, json!([1, 2, 3])),
    ];
    for (expected, body) in cases {
        assert_eq!(reason(chat(&body)), expected, "body: {body}");
    }

    let responses_cases: Vec<(R, Value)> = vec![
        (
            R::BackgroundMode,
            json!({"model": "m", "input": "q", "background": true}),
        ),
        (
            R::ServerSideConversation,
            json!({"model": "m", "input": "q", "conversation": "conv_1"}),
        ),
        (
            R::UnknownState,
            json!({"model": "m", "input": "q", "previous_response_id": "resp_9"}),
        ),
        (
            R::LogprobsRequested,
            json!({"model": "m", "input": "q", "include": ["message.output_text.logprobs"]}),
        ),
        (
            R::UnapprovedTool,
            json!({"model": "m", "input": "q", "tools": [{"type": "web_search"}]}),
        ),
        (R::MissingInput, json!({"model": "m"})),
    ];
    for (expected, body) in responses_cases {
        assert_eq!(reason(responses(&body)), expected, "body: {body}");
    }
}

#[test]
fn tools_are_fine_when_they_cannot_be_called_or_are_read_only() {
    let mut disabled = basic_chat("q");
    disabled["tools"] = json!([tool("refund_order")]);
    disabled["tool_choice"] = json!("none");
    assert!(chat(&disabled).is_ok());

    let mut allowed_auto = basic_chat("q");
    allowed_auto["tools"] = json!([tool("lookup_order")]);
    allowed_auto["tool_choice"] = json!({"type": "allowed_tools", "mode": "auto", "tools": []});
    assert!(chat(&allowed_auto).is_ok());
}

#[test]
fn duplicate_keys_are_rejected_even_after_normalization() {
    let raw = br#"{"model":"a","model":"b","messages":[{"role":"user","content":"q"}]}"#;
    assert_eq!(
        fingerprint_request(
            Api::ChatCompletions,
            &auth(),
            raw,
            &policy(),
            &NoConversationState
        ),
        Err(NotCacheableReason::DuplicateKey)
    );
    // Two keys that differ only in Unicode normalization form.
    let mut body = basic_chat("q");
    body["response_format"] = json!({"caf\u{e9}": 1, "cafe\u{301}": 2});
    assert_eq!(reason(chat(&body)), NotCacheableReason::DuplicateKey);
}

// ---------------------------------------------------------------------------
// Properties over generated requests.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ChatRequest {
    model: String,
    system: String,
    history: Vec<(bool, String)>,
    query: String,
    temperature: Option<f64>,
    tools: Vec<&'static str>,
}

impl ChatRequest {
    fn to_value(&self) -> Value {
        let mut messages = vec![json!({"role": "system", "content": self.system})];
        for (from_user, text) in &self.history {
            let role = if *from_user { "user" } else { "assistant" };
            messages.push(json!({"role": role, "content": text}));
        }
        messages.push(json!({"role": "user", "content": self.query}));
        let mut body = json!({"model": self.model, "messages": messages});
        if let Some(t) = self.temperature {
            body["temperature"] = json!(t);
        }
        if !self.tools.is_empty() {
            body["tools"] = Value::Array(self.tools.iter().map(|n| tool(n)).collect());
        }
        body
    }
}

fn text() -> impl Strategy<Value = String> {
    "[a-zA-Z0-9 ,.?!'\u{e9}\u{fc}\u{4e2d}\u{1f600}-]{1,40}"
        .prop_filter("not blank", |s| !s.trim().is_empty())
}

fn chat_request() -> impl Strategy<Value = ChatRequest> {
    (
        prop::sample::select(vec!["gpt-6.1-sol", "gpt-6.2-sol", "qwen3-32b"]),
        text(),
        prop::collection::vec((any::<bool>(), text()), 0..4),
        text(),
        prop::option::of(prop::sample::select(vec![0.0, 0.2, 0.7, 1.3])),
        prop::sample::subsequence(TOOLS.to_vec(), 0..=3),
    )
        .prop_map(
            |(model, system, history, query, temperature, tools)| ChatRequest {
                model: model.to_owned(),
                system,
                history,
                query,
                temperature,
                tools,
            },
        )
}

/// Serialize `value` with shuffled object keys, random whitespace and random
/// (but equivalent) string escaping.
fn render(value: &Value, seed: &mut u64, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            for i in (1..entries.len()).rev() {
                let j = (next(seed) % (i as u64 + 1)) as usize;
                entries.swap(i, j);
            }
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                whitespace(seed, out);
                render_string(key, seed, out);
                whitespace(seed, out);
                out.push(':');
                whitespace(seed, out);
                render(item, seed, out);
            }
            whitespace(seed, out);
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                whitespace(seed, out);
                render(item, seed, out);
            }
            out.push(']');
        }
        Value::String(s) => render_string(s, seed, out),
        other => out.push_str(&other.to_string()),
    }
}

fn render_string(s: &str, seed: &mut u64, out: &mut String) {
    if !next(seed).is_multiple_of(3) {
        out.push_str(&Value::String(s.to_owned()).to_string());
        return;
    }
    // Escape every character as UTF-16 escapes (surrogate pairs above the BMP).
    out.push('"');
    for unit in s.encode_utf16() {
        out.push_str(&format!("\\u{unit:04x}"));
    }
    out.push('"');
}

fn whitespace(seed: &mut u64, out: &mut String) {
    match next(seed) % 4 {
        0 => {}
        1 => out.push(' '),
        2 => out.push_str("\n  "),
        _ => out.push('\t'),
    }
}

fn next(seed: &mut u64) -> u64 {
    // xorshift64*
    *seed ^= *seed >> 12;
    *seed ^= *seed << 25;
    *seed ^= *seed >> 27;
    seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn fp_text(body: &str) -> Fingerprinted {
    fingerprint_request(
        Api::ChatCompletions,
        &auth(),
        body.as_bytes(),
        &policy(),
        &NoConversationState,
    )
    .expect("cacheable")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// Key order, whitespace and string escaping never change the fingerprint.
    #[test]
    fn spelling_does_not_change_the_fingerprint(req in chat_request(), s1 in 1..u64::MAX, s2 in 1..u64::MAX) {
        let value = req.to_value();
        let (mut a, mut b) = (String::new(), String::new());
        render(&value, &mut s1.clone(), &mut a);
        render(&value, &mut s2.clone(), &mut b);
        let (fa, fb) = (fp_text(&a), fp_text(&b));
        prop_assert_eq!(fa.context, fb.context);
        prop_assert_eq!(fa.query_key, fb.query_key);
    }

    /// Changing the final question changes only the query key.
    #[test]
    fn query_changes_only_the_query_key(req in chat_request(), other in text()) {
        prop_assume!(other.trim() != req.query.trim() && other != req.query);
        let mut changed = req.clone();
        changed.query = other;
        let (a, b) = (ctx_ok(&req), ctx_ok(&changed));
        prop_assert_eq!(a.context, b.context);
        prop_assert_ne!(a.query_key, b.query_key);
    }

    /// Changing any history turn changes the fingerprint.
    #[test]
    fn history_changes_change_the_fingerprint(req in chat_request(), replacement in text(), pick in any::<prop::sample::Index>()) {
        prop_assume!(!req.history.is_empty());
        let i = pick.index(req.history.len());
        prop_assume!(req.history[i].1 != replacement);
        let mut changed = req.clone();
        changed.history[i].1 = replacement;
        prop_assert_ne!(ctx_ok(&req).context, ctx_ok(&changed).context);
    }

    /// Changing the system prompt or model changes the fingerprint.
    #[test]
    fn system_and_model_changes_change_the_fingerprint(req in chat_request(), system in text()) {
        prop_assume!(system != req.system);
        let mut changed = req.clone();
        changed.system = system;
        prop_assert_ne!(ctx_ok(&req).context, ctx_ok(&changed).context);
        let mut other_model = req.clone();
        other_model.model = format!("{}-ft", req.model);
        prop_assert_ne!(ctx_ok(&req).context, ctx_ok(&other_model).context);
    }
}

fn ctx_ok(req: &ChatRequest) -> Fingerprinted {
    chat(&req.to_value()).expect("generated requests are cacheable")
}
