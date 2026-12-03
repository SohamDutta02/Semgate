//! Semgate's OpenAI-compatible proxy (milestone M1: exact-match cache).
//!
//! The proxy accepts `POST /v1/chat/completions` and `POST /v1/responses`,
//! fingerprints each request with `semgate-core`, and serves a stored
//! response when an identical request (same tenant, scope, canonical context
//! and question) was answered before. Everything else is forwarded upstream,
//! and completed answers are stored. Every other route passes through.
//!
//! See `docs/DESIGN.md` §10 and the README for how to run it.

pub mod app;
pub mod auth;
pub mod config;
pub mod metrics;

pub use app::{AppState, Clock, router, system_clock};
pub use config::{Config, ConfigError};
