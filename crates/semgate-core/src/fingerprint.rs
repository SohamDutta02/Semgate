//! Context fingerprints and query keys.

use std::fmt;

use sha2::{Digest, Sha256};

use crate::NotCacheableReason;
use crate::request::{Api, CanonicalRequest, ConversationStateResolver, RoutePolicy, canonicalize};

/// Domain tag for context fingerprints. Changing canonicalization rules means
/// bumping the version, so old keys can never collide with new ones.
const CONTEXT_DOMAIN: &[u8] = b"semgate/ctx/v1\0";
/// Domain tag for query keys.
const QUERY_DOMAIN: &[u8] = b"semgate/query/v1\0";

/// Who is asking, as established by the authentication layer. Never taken
/// from the request body.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Auth {
    /// The tenant the caller belongs to.
    pub tenant: String,
    /// The caller's access scope within the tenant (role, group or data-access
    /// scope). Requests with different scopes never share cache entries.
    pub scope: String,
}

impl Auth {
    /// Build an [`Auth`] from a tenant and scope.
    pub fn new(tenant: impl Into<String>, scope: impl Into<String>) -> Self {
        Auth {
            tenant: tenant.into(),
            scope: scope.into(),
        }
    }
}

/// SHA-256 digest selecting a cache partition: identical only for requests
/// with the same tenant, scope, API, conversation state and canonical context.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContextFingerprint(pub [u8; 32]);

/// SHA-256 digest of a normalized query, for exact-match lookups and for
/// caching embeddings.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QueryKey(pub [u8; 32]);

/// Opaque digest of everything an earlier response's conversation contains
/// (its context, query and output), used to continue Responses API
/// conversations by `previous_response_id`. Produced by the proxy (M1).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConversationState(pub [u8; 32]);

macro_rules! hex_display {
    ($t:ty) => {
        impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                for byte in self.0 {
                    write!(f, "{byte:02x}")?;
                }
                Ok(())
            }
        }

        impl fmt::Debug for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({self})", stringify!($t))
            }
        }
    };
}

hex_display!(ContextFingerprint);
hex_display!(QueryKey);
hex_display!(ConversationState);

/// Compute the context fingerprint of a canonical request.
///
/// Each field is length-prefixed, so no two different field combinations can
/// produce the same byte stream.
pub fn fingerprint(auth: &Auth, request: &CanonicalRequest) -> ContextFingerprint {
    let mut hasher = Sha256::new();
    hasher.update(CONTEXT_DOMAIN);
    field(&mut hasher, b"api", request.api.as_str().as_bytes());
    field(&mut hasher, b"tenant", auth.tenant.as_bytes());
    field(&mut hasher, b"scope", auth.scope.as_bytes());
    let state = request.state.as_ref().map_or(&[][..], |s| &s.0[..]);
    field(&mut hasher, b"state", state);
    field(&mut hasher, b"context", &request.context);
    ContextFingerprint(hasher.finalize().into())
}

/// Compute the key of a normalized query.
pub fn query_key(query: &str) -> QueryKey {
    let mut hasher = Sha256::new();
    hasher.update(QUERY_DOMAIN);
    hasher.update(query.as_bytes());
    QueryKey(hasher.finalize().into())
}

fn field(hasher: &mut Sha256, name: &[u8], value: &[u8]) {
    hasher.update((name.len() as u64).to_be_bytes());
    hasher.update(name);
    hasher.update((value.len() as u64).to_be_bytes());
    hasher.update(value);
}

/// A canonicalized request with its fingerprint and query key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fingerprinted {
    /// Selects the cache partition.
    pub context: ContextFingerprint,
    /// Identifies the exact query inside the partition.
    pub query_key: QueryKey,
    /// The canonical request both were computed from.
    pub request: CanonicalRequest,
}

/// Parse, canonicalize and fingerprint a raw request body.
pub fn fingerprint_request(
    api: Api,
    auth: &Auth,
    body: &[u8],
    policy: &RoutePolicy,
    states: &dyn ConversationStateResolver,
) -> Result<Fingerprinted, NotCacheableReason> {
    let request = canonicalize(api, body, policy, states)?;
    Ok(Fingerprinted {
        context: fingerprint(auth, &request),
        query_key: query_key(&request.query),
        request,
    })
}
