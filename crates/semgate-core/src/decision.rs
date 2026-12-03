//! The gate's outcome for one request, and the reasons for not serving.

use std::fmt;

/// Identifier of a stored cache entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntryId(pub u64);

/// Outcome of the gate for one request.
#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    /// Return the stored response.
    Serve {
        /// The entry being served.
        entry: EntryId,
        /// Calibrated probability that serving this entry is unacceptable.
        risk: f32,
    },
    /// Check the stored response with the verifier before serving it.
    Verify {
        /// The entry to verify.
        entry: EntryId,
        /// Calibrated probability that serving this entry is unacceptable.
        risk: f32,
    },
    /// Call the model.
    Miss {
        /// Why no stored response was served.
        veto: ServeVeto,
    },
}

/// Why Semgate did not serve a cached response.
///
/// Every variant has a stable [`label`](ServeVeto::label) for metrics, logs
/// and the `x-semgate-veto` response header.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ServeVeto {
    // Before lookup
    /// The request cannot be served from cache at all.
    NotCacheable(NotCacheableReason),
    /// The client or route policy asked to skip the cache.
    Bypass,
    /// A Responses API request asks the provider to store the response
    /// (`store` unset or `true`). A cached answer would carry an ID the
    /// provider has never seen, so a later `previous_response_id` call to the
    /// provider would fail. Such requests are recorded but never served.
    StoreRequested,
    /// The live false-hit bound for this route exceeds its target.
    CircuitOpen,
    // Lookup
    /// No stored entry shares this request's context fingerprint.
    NoPartition,
    /// The partition exists, but no entry clears the recall floor.
    NoCandidate,
    /// The best entry is still private to another principal.
    NotYetShared,
    // Hard guards
    /// The entry is older than the route's freshness limit.
    Stale {
        /// Age of the entry in seconds.
        age_secs: u64,
    },
    /// The query looks time-sensitive.
    TimeSensitive,
    /// The provider reports a different model revision than the entry's.
    ModelRevisionChanged,
    /// The stored answer is longer than the request's output limit.
    ExceedsOutputLimit {
        /// Length of the stored answer in tokens.
        cached_tokens: u32,
        /// The request's output-token limit.
        limit: u32,
    },
    /// The query contradicts the stored query in a way similarity misses.
    Contradiction(ContradictionKind),
    /// The entry failed the poisoning check.
    SuspectedPoison,
    // Gate
    /// The calibrated risk is above the route's threshold.
    RiskAboveThreshold {
        /// Calibrated risk of the best candidate.
        risk: f32,
        /// Threshold that bounds the false-hit rate.
        threshold: f32,
    },
    /// Serving has negative expected value under the cost model.
    NegativeExpectedValue,
    /// Verification was warranted but the verifier budget is spent.
    VerifierBudgetExhausted,
    /// The verifier rejected the stored answer.
    VerifierRejected,
}

impl ServeVeto {
    /// Stable snake_case label for metrics and headers.
    pub fn label(&self) -> &'static str {
        match self {
            ServeVeto::NotCacheable(_) => "not_cacheable",
            ServeVeto::Bypass => "bypass",
            ServeVeto::StoreRequested => "store_requested",
            ServeVeto::CircuitOpen => "circuit_open",
            ServeVeto::NoPartition => "no_partition",
            ServeVeto::NoCandidate => "no_candidate",
            ServeVeto::NotYetShared => "not_yet_shared",
            ServeVeto::Stale { .. } => "stale",
            ServeVeto::TimeSensitive => "time_sensitive",
            ServeVeto::ModelRevisionChanged => "model_revision_changed",
            ServeVeto::ExceedsOutputLimit { .. } => "exceeds_output_limit",
            ServeVeto::Contradiction(_) => "contradiction",
            ServeVeto::SuspectedPoison => "suspected_poison",
            ServeVeto::RiskAboveThreshold { .. } => "risk_above_threshold",
            ServeVeto::NegativeExpectedValue => "negative_expected_value",
            ServeVeto::VerifierBudgetExhausted => "verifier_budget_exhausted",
            ServeVeto::VerifierRejected => "verifier_rejected",
        }
    }
}

impl fmt::Display for ServeVeto {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ServeVeto::NotCacheable(reason) => write!(f, "not_cacheable:{}", reason.label()),
            ServeVeto::Contradiction(kind) => write!(f, "contradiction:{}", kind.label()),
            other => f.write_str(other.label()),
        }
    }
}

impl From<NotCacheableReason> for ServeVeto {
    fn from(reason: NotCacheableReason) -> Self {
        ServeVeto::NotCacheable(reason)
    }
}

/// Why a request can never be served from cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NotCacheableReason {
    /// The body is not valid JSON, or uses a non-finite or out-of-range number.
    InvalidJson,
    /// An object in the body repeats a key (also after Unicode normalization).
    DuplicateKey,
    /// The body is valid JSON but not an object.
    NotAnObject,
    /// There are no `messages` or `input` to answer.
    MissingInput,
    /// A message or input item has an unexpected shape.
    MalformedInput,
    /// The final turn is not a user message.
    LastTurnNotUser,
    /// The final user message has no text.
    EmptyQuery,
    /// The request asks for more than one completion.
    MultipleChoices,
    /// The request asks for logprobs, which a stored answer cannot supply.
    LogprobsRequested,
    /// The request asks for audio output.
    AudioOutput,
    /// The request uses Responses API background mode.
    BackgroundMode,
    /// The request refers to a server-side conversation object.
    ServerSideConversation,
    /// The request continues a response Semgate has not seen.
    UnknownState,
    /// The request references media by URL, whose content can change.
    MediaByUrl,
    /// The request forces a tool call.
    ForcedToolCall,
    /// The request exposes a tool the route has not marked read-only.
    UnapprovedTool,
}

impl NotCacheableReason {
    /// Stable snake_case label for metrics and headers.
    pub fn label(&self) -> &'static str {
        match self {
            NotCacheableReason::InvalidJson => "invalid_json",
            NotCacheableReason::DuplicateKey => "duplicate_key",
            NotCacheableReason::NotAnObject => "not_an_object",
            NotCacheableReason::MissingInput => "missing_input",
            NotCacheableReason::MalformedInput => "malformed_input",
            NotCacheableReason::LastTurnNotUser => "last_turn_not_user",
            NotCacheableReason::EmptyQuery => "empty_query",
            NotCacheableReason::MultipleChoices => "multiple_choices",
            NotCacheableReason::LogprobsRequested => "logprobs_requested",
            NotCacheableReason::AudioOutput => "audio_output",
            NotCacheableReason::BackgroundMode => "background_mode",
            NotCacheableReason::ServerSideConversation => "server_side_conversation",
            NotCacheableReason::UnknownState => "unknown_state",
            NotCacheableReason::MediaByUrl => "media_by_url",
            NotCacheableReason::ForcedToolCall => "forced_tool_call",
            NotCacheableReason::UnapprovedTool => "unapproved_tool",
        }
    }
}

impl fmt::Display for NotCacheableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl std::error::Error for NotCacheableReason {}

/// What the contradiction guard found between the new and stored queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ContradictionKind {
    /// The queries contain different numbers.
    Number,
    /// One query negates the other.
    Negation,
    /// The queries name different entities.
    Entity,
    /// The queries use different units.
    Unit,
    /// The queries are in different languages.
    Language,
}

impl ContradictionKind {
    /// Stable snake_case label for metrics and headers.
    pub fn label(&self) -> &'static str {
        match self {
            ContradictionKind::Number => "number",
            ContradictionKind::Negation => "negation",
            ContradictionKind::Entity => "entity",
            ContradictionKind::Unit => "unit",
            ContradictionKind::Language => "language",
        }
    }
}
