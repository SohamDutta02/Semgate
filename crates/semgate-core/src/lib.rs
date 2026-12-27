//! Core types and request fingerprinting for Semgate.
//!
//! Semgate decides, per request, whether a stored LLM response can be served
//! instead of calling the model. This crate holds the pieces that every later
//! stage depends on:
//!
//! - [`canonicalize`]: parse an OpenAI Chat Completions or Responses request
//!   strictly, split it into the user's final question (the *query*) and
//!   everything else (the *context*), and serialize the context canonically
//!   ([RFC 8785](https://www.rfc-editor.org/rfc/rfc8785)).
//! - [`ContextFingerprint`]: a SHA-256 digest of the tenant, access scope and
//!   canonical context. Only requests with byte-identical contexts share a
//!   fingerprint, and therefore a cache partition.
//! - [`Decision`] and [`ServeVeto`]: the gate's outcome and the enumerated
//!   reason for every request that is not served from cache.
//!
//! See `docs/DESIGN.md` in the repository for the full design.
//!
//! ```
//! use semgate_core::{Api, Auth, NoConversationState, RoutePolicy, fingerprint_request};
//!
//! let body = br#"{"model":"gpt-6.1-sol","messages":[
//!     {"role":"system","content":"You are a support bot."},
//!     {"role":"user","content":"How do I reset my password?"}]}"#;
//! let auth = Auth::new("acme", "support-agents");
//! let fp = fingerprint_request(Api::ChatCompletions, &auth, body, &RoutePolicy::default(), &NoConversationState)
//!     .expect("cacheable");
//! assert_eq!(fp.request.query, "How do I reset my password?");
//! println!("partition {}", fp.context);
//! ```

mod baseline;
mod decision;
pub mod embed;
pub mod eval;
mod fingerprint;
pub mod index;
pub mod jcs;
mod normalize;
mod request;
pub mod response;
pub mod sse;
mod state;
mod store;
mod strict;

pub use baseline::{BaselineDecision, FixedThreshold};
pub use decision::{ContradictionKind, Decision, EntryId, NotCacheableReason, ServeVeto};
pub use embed::{CachedEmbedder, EmbedError, Embedder, HashingEmbedder};
pub use fingerprint::{
    Auth, ContextFingerprint, ConversationState, Fingerprinted, QueryKey, fingerprint,
    fingerprint_request, query_key,
};
pub use index::{FlatIndex, IndexError, PartitionedIndex};
pub use request::{
    Api, CanonicalRequest, ConversationStateResolver, NoConversationState, RequestFlags,
    RoutePolicy, TemperatureBucket, canonicalize, canonicalize_value,
};
pub use state::{ConversationStates, conversation_state};
pub use store::{ExactStore, Lookup, StoreConfig, StoreStats, StoredResponse};
