//! Configuration, read from a TOML file. See `semgate.example.toml`.

use std::net::SocketAddr;

use serde::Deserialize;

/// Complete proxy configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Listener settings.
    #[serde(default)]
    pub server: ServerConfig,
    /// Where requests that are not served from cache go.
    pub upstream: UpstreamConfig,
    /// Cache behaviour.
    #[serde(default)]
    pub cache: CacheConfig,
    /// How callers are identified.
    #[serde(default)]
    pub auth: AuthConfig,
}

/// Listener settings.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ServerConfig {
    /// Address to listen on.
    pub listen: SocketAddr,
    /// Largest request body accepted, in bytes.
    pub max_request_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            listen: SocketAddr::from(([127, 0, 0, 1], 8080)),
            max_request_bytes: 32 * 1024 * 1024,
        }
    }
}

/// The OpenAI-compatible server behind the proxy.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UpstreamConfig {
    /// Base URL, for example `https://api.openai.com` or
    /// `http://localhost:8000`. A trailing `/v1` is ignored, because request
    /// paths already start with `/v1`.
    pub base_url: String,
    /// API key the proxy uses upstream in `keys` auth mode. Prefer
    /// `api_key_env`.
    pub api_key: Option<String>,
    /// Environment variable holding the upstream API key.
    pub api_key_env: Option<String>,
    /// Timeout for a whole upstream request, in seconds.
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

fn default_timeout() -> u64 {
    600
}

/// Cache behaviour.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CacheConfig {
    /// Turn caching off entirely (the proxy only forwards).
    pub enabled: bool,
    /// Entries older than this many seconds are not served. 0 disables
    /// expiry.
    pub ttl_secs: u64,
    /// Maximum number of stored responses.
    pub max_entries: usize,
    /// Maximum total size of stored responses, in bytes.
    pub max_bytes: usize,
    /// Responses larger than this are never stored.
    pub max_response_bytes: usize,
    /// How many Responses API response IDs to remember for
    /// `previous_response_id`.
    pub conversation_states: usize,
    /// Tools that only read data, for every caller without its own list.
    pub read_only_tools: Vec<String>,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig {
            enabled: true,
            ttl_secs: 3600,
            max_entries: 100_000,
            max_bytes: 256 * 1024 * 1024,
            max_response_bytes: 1024 * 1024,
            conversation_states: 100_000,
            read_only_tools: Vec::new(),
        }
    }
}

/// How callers are identified.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthConfig {
    /// See [`AuthMode`].
    #[serde(default)]
    pub mode: AuthMode,
    /// Callers, for `keys` mode.
    #[serde(default)]
    pub clients: Vec<ClientConfig>,
}

/// How callers are identified.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AuthMode {
    /// Each distinct client API key is its own tenant, and the client's own
    /// `Authorization` header is forwarded upstream. Requests without a key
    /// share the tenant `anonymous`. Good for local use.
    #[default]
    Passthrough,
    /// Callers must present a key listed in `[[auth.clients]]`, which maps to
    /// a tenant and scope. The proxy calls upstream with its own key.
    Keys,
}

/// One caller in `keys` mode.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClientConfig {
    /// The caller's key. Prefer `key_env`.
    pub key: Option<String>,
    /// Environment variable holding the caller's key.
    pub key_env: Option<String>,
    /// Tenant the caller belongs to.
    pub tenant: String,
    /// Access scope within the tenant.
    #[serde(default = "default_scope")]
    pub scope: String,
    /// Read-only tools for this caller, replacing `cache.read_only_tools`.
    pub read_only_tools: Option<Vec<String>>,
}

fn default_scope() -> String {
    "default".to_owned()
}

/// A problem with the configuration.
#[derive(Debug)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    /// Parse a TOML document.
    pub fn from_toml(text: &str) -> Result<Config, ConfigError> {
        toml::from_str(text).map_err(|e| ConfigError(e.to_string()))
    }

    /// A configuration that forwards to `base_url` with every other setting
    /// at its default.
    pub fn for_upstream(base_url: &str) -> Config {
        Config {
            server: ServerConfig::default(),
            upstream: UpstreamConfig {
                base_url: base_url.to_owned(),
                api_key: None,
                api_key_env: None,
                timeout_secs: default_timeout(),
            },
            cache: CacheConfig::default(),
            auth: AuthConfig::default(),
        }
    }

    /// The upstream base URL without a trailing `/` or `/v1`.
    pub fn upstream_base(&self) -> String {
        let base = self.upstream.base_url.trim_end_matches('/');
        base.strip_suffix("/v1").unwrap_or(base).to_owned()
    }
}

/// Resolve a secret given inline or through an environment variable.
pub fn secret(
    inline: &Option<String>,
    env: &Option<String>,
) -> Result<Option<String>, ConfigError> {
    match (inline, env) {
        (Some(_), Some(_)) => Err(ConfigError(
            "set either an inline key or an environment variable, not both".to_owned(),
        )),
        (Some(value), None) => Ok(Some(value.clone())),
        (None, Some(var)) => std::env::var(var)
            .map(Some)
            .map_err(|_| ConfigError(format!("environment variable {var} is not set"))),
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_config_uses_defaults() {
        let config = Config::from_toml("[upstream]\nbase_url = \"https://api.openai.com/v1/\"\n")
            .expect("parses");
        assert_eq!(config.upstream_base(), "https://api.openai.com");
        assert_eq!(config.auth.mode, AuthMode::Passthrough);
        assert!(config.cache.enabled);
        assert_eq!(config.server.listen.port(), 8080);
    }

    #[test]
    fn example_config_is_valid_and_matches_defaults() {
        let example = Config::from_toml(include_str!("../../../semgate.example.toml"))
            .expect("semgate.example.toml parses");
        let defaults = Config::for_upstream("http://127.0.0.1:8001");
        assert_eq!(example.server.listen, defaults.server.listen);
        assert_eq!(
            example.server.max_request_bytes,
            defaults.server.max_request_bytes
        );
        assert_eq!(
            example.upstream.timeout_secs,
            defaults.upstream.timeout_secs
        );
        let (e, d) = (&example.cache, &defaults.cache);
        assert_eq!(
            (
                e.enabled,
                e.ttl_secs,
                e.max_entries,
                e.max_bytes,
                e.max_response_bytes,
                e.conversation_states
            ),
            (
                d.enabled,
                d.ttl_secs,
                d.max_entries,
                d.max_bytes,
                d.max_response_bytes,
                d.conversation_states
            )
        );
        assert_eq!(example.auth.mode, defaults.auth.mode);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let err = Config::from_toml("[upstream]\nbase_url = \"x\"\nbase_ulr = \"y\"\n");
        assert!(err.is_err());
    }

    #[test]
    fn keys_mode_parses_clients() {
        let config = Config::from_toml(
            r#"
            [upstream]
            base_url = "http://localhost:8000"
            [auth]
            mode = "keys"
            [[auth.clients]]
            key = "sk-local-acme"
            tenant = "acme"
            scope = "support"
            read_only_tools = ["lookup_order"]
            "#,
        )
        .expect("parses");
        assert_eq!(config.auth.mode, AuthMode::Keys);
        assert_eq!(config.auth.clients[0].tenant, "acme");
    }
}
