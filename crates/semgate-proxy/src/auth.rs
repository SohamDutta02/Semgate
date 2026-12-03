//! Identifying callers: which tenant and scope a request belongs to, and
//! which credentials to use upstream.

use std::collections::HashMap;

use axum::http::{HeaderMap, HeaderValue, header};
use semgate_core::{Auth, RoutePolicy};
use sha2::{Digest, Sha256};

use crate::config::{AuthMode, Config, ConfigError, secret};

/// Who a request comes from, and how to call upstream on its behalf.
#[derive(Debug, Clone)]
pub struct Principal {
    /// Tenant and scope used in the fingerprint.
    pub auth: Auth,
    /// The caller's read-only tools.
    pub policy: RoutePolicy,
    /// `Authorization` header to send upstream, if any.
    pub upstream_authorization: Option<HeaderValue>,
}

struct Client {
    auth: Auth,
    policy: RoutePolicy,
}

/// Authenticates requests according to the configured [`AuthMode`].
pub struct Authenticator {
    mode: AuthMode,
    /// SHA-256 of each client key, to its client. Hashing avoids keeping
    /// comparable plaintext keys in the lookup table.
    clients: HashMap<[u8; 32], Client>,
    default_policy: RoutePolicy,
    upstream_key: Option<HeaderValue>,
}

/// Why a request was not authenticated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthError {
    /// No `Authorization: Bearer` header in `keys` mode.
    Missing,
    /// The key is not configured.
    Unknown,
}

fn digest(key: &str) -> [u8; 32] {
    Sha256::digest(key.as_bytes()).into()
}

fn bearer(headers: &HeaderMap) -> Option<&str> {
    let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
    let (scheme, token) = value.split_once(' ')?;
    scheme
        .eq_ignore_ascii_case("bearer")
        .then(|| token.trim())
        .filter(|t| !t.is_empty())
}

fn bearer_header(key: &str) -> Result<HeaderValue, ConfigError> {
    HeaderValue::from_str(&format!("Bearer {key}"))
        .map_err(|_| ConfigError("API key contains characters not allowed in a header".to_owned()))
}

impl Authenticator {
    /// Build from configuration, resolving keys from the environment.
    pub fn new(config: &Config) -> Result<Authenticator, ConfigError> {
        let default_policy =
            RoutePolicy::with_read_only_tools(config.cache.read_only_tools.clone());
        let upstream_key = secret(&config.upstream.api_key, &config.upstream.api_key_env)?
            .map(|k| bearer_header(&k))
            .transpose()?;
        let mut clients = HashMap::new();
        for client in &config.auth.clients {
            let key = secret(&client.key, &client.key_env)?.ok_or_else(|| {
                ConfigError(format!("client for tenant {} has no key", client.tenant))
            })?;
            let policy = match &client.read_only_tools {
                Some(tools) => RoutePolicy::with_read_only_tools(tools.clone()),
                None => default_policy.clone(),
            };
            let previous = clients.insert(
                digest(&key),
                Client {
                    auth: Auth::new(client.tenant.clone(), client.scope.clone()),
                    policy,
                },
            );
            if previous.is_some() {
                return Err(ConfigError("two clients share the same key".to_owned()));
            }
        }
        if config.auth.mode == AuthMode::Keys && clients.is_empty() {
            return Err(ConfigError(
                "auth mode \"keys\" needs at least one [[auth.clients]] entry".to_owned(),
            ));
        }
        Ok(Authenticator {
            mode: config.auth.mode,
            clients,
            default_policy,
            upstream_key,
        })
    }

    /// Identify the caller of a request.
    pub fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, AuthError> {
        match self.mode {
            AuthMode::Passthrough => {
                let token = bearer(headers);
                let tenant = match token {
                    // The tenant is a digest of the key, never the key itself.
                    Some(token) => format!("key:{}", hex(&digest(token)[..16])),
                    None => "anonymous".to_owned(),
                };
                let upstream_authorization = match headers.get(header::AUTHORIZATION) {
                    Some(value) => Some(value.clone()),
                    None => self.upstream_key.clone(),
                };
                Ok(Principal {
                    auth: Auth::new(tenant, "default"),
                    policy: self.default_policy.clone(),
                    upstream_authorization,
                })
            }
            AuthMode::Keys => {
                let token = bearer(headers).ok_or(AuthError::Missing)?;
                let client = self.clients.get(&digest(token)).ok_or(AuthError::Unknown)?;
                Ok(Principal {
                    auth: client.auth.clone(),
                    policy: client.policy.clone(),
                    upstream_authorization: self.upstream_key.clone(),
                })
            }
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AuthConfig, ClientConfig};

    fn headers(token: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        if let Some(t) = token {
            h.insert(
                header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {t}")).expect("valid"),
            );
        }
        h
    }

    #[test]
    fn passthrough_separates_keys_and_forwards_them() {
        let auth = Authenticator::new(&Config::for_upstream("http://x")).expect("valid");
        let a = auth.authenticate(&headers(Some("sk-a"))).expect("ok");
        let b = auth.authenticate(&headers(Some("sk-b"))).expect("ok");
        let none = auth.authenticate(&headers(None)).expect("ok");
        assert_ne!(a.auth.tenant, b.auth.tenant);
        assert!(!a.auth.tenant.contains("sk-a"));
        assert_eq!(none.auth.tenant, "anonymous");
        assert_eq!(
            a.upstream_authorization.as_ref().map(|v| v.to_str().ok()),
            Some(Some("Bearer sk-a"))
        );
    }

    #[test]
    fn keys_mode_maps_keys_to_tenants() {
        let mut config = Config::for_upstream("http://x");
        config.upstream.api_key = Some("sk-upstream".to_owned());
        config.auth = AuthConfig {
            mode: AuthMode::Keys,
            clients: vec![ClientConfig {
                key: Some("sk-acme".to_owned()),
                key_env: None,
                tenant: "acme".to_owned(),
                scope: "support".to_owned(),
                read_only_tools: Some(vec!["lookup_order".to_owned()]),
            }],
        };
        let auth = Authenticator::new(&config).expect("valid");
        let p = auth.authenticate(&headers(Some("sk-acme"))).expect("ok");
        assert_eq!(
            (p.auth.tenant.as_str(), p.auth.scope.as_str()),
            ("acme", "support")
        );
        assert!(p.policy.read_only_tools.contains("lookup_order"));
        assert_eq!(
            p.upstream_authorization.as_ref().map(|v| v.to_str().ok()),
            Some(Some("Bearer sk-upstream"))
        );
        assert_eq!(
            auth.authenticate(&headers(Some("sk-other"))).err(),
            Some(AuthError::Unknown)
        );
        assert_eq!(
            auth.authenticate(&headers(None)).err(),
            Some(AuthError::Missing)
        );
    }
}
