//! In-memory exact-match response store (milestone M1).
//!
//! Entries are keyed by `(ContextFingerprint, QueryKey)`: a hit requires a
//! byte-identical canonical context *and* an identical normalized question.
//! Semantic matching inside a partition arrives in M2.
//!
//! The store applies the guards that need nothing beyond exact matching:
//! freshness (`Stale`), model revision (`ModelRevisionChanged`) and output
//! limits (`ExceedsOutputLimit`). Capacity is bounded by entry count and
//! bytes, with least-recently-used eviction.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::Value;

use crate::{Api, CanonicalRequest, ContextFingerprint, EntryId, QueryKey, ServeVeto};

/// Limits for an [`ExactStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreConfig {
    /// Entries older than this many seconds are stale. `None` disables expiry.
    pub ttl_secs: Option<u64>,
    /// Maximum number of entries.
    pub max_entries: usize,
    /// Maximum total size of stored response bodies, in bytes.
    pub max_bytes: usize,
}

impl Default for StoreConfig {
    fn default() -> Self {
        StoreConfig {
            ttl_secs: Some(3600),
            max_entries: 100_000,
            max_bytes: 256 * 1024 * 1024,
        }
    }
}

/// A completed response that may be served again.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredResponse {
    /// The API the response belongs to.
    pub api: Api,
    /// The full, non-streaming response body.
    pub body: Value,
    /// The model that produced it.
    pub model: Option<String>,
    /// The provider's model revision (`system_fingerprint`), when reported.
    pub model_revision: Option<String>,
    /// Input tokens the original request consumed.
    pub input_tokens: u64,
    /// Output tokens the original response generated.
    pub output_tokens: u64,
}

/// Result of a lookup.
#[derive(Debug, Clone)]
pub enum Lookup {
    /// An entry can be served.
    Hit {
        /// The entry's identifier.
        entry: EntryId,
        /// The stored response.
        response: Arc<StoredResponse>,
    },
    /// Nothing can be served, and why.
    Miss(ServeVeto),
}

/// Counters describing the store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Entries currently stored.
    pub entries: usize,
    /// Partitions (distinct context fingerprints) currently stored.
    pub partitions: usize,
    /// Bytes currently accounted to stored bodies.
    pub bytes: usize,
    /// Entries evicted to stay within capacity.
    pub evicted_capacity: u64,
    /// Entries removed because they were stale.
    pub evicted_stale: u64,
    /// Entries removed because the model revision changed.
    pub evicted_revision: u64,
}

type Key = (ContextFingerprint, QueryKey);

struct Slot {
    id: EntryId,
    response: Arc<StoredResponse>,
    inserted_at: u64,
    tick: u64,
    size: usize,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<Key, Slot>,
    partitions: HashMap<ContextFingerprint, usize>,
    lru: BTreeMap<u64, Key>,
    revisions: HashMap<String, String>,
    tick: u64,
    next_id: u64,
    stats: StoreStats,
}

impl Inner {
    fn remove(&mut self, key: &Key) -> Option<Slot> {
        let slot = self.entries.remove(key)?;
        self.lru.remove(&slot.tick);
        self.stats.bytes -= slot.size;
        if let Some(count) = self.partitions.get_mut(&key.0) {
            *count -= 1;
            if *count == 0 {
                self.partitions.remove(&key.0);
            }
        }
        Some(slot)
    }

    fn touch(&mut self, key: &Key) {
        self.tick += 1;
        let tick = self.tick;
        if let Some(slot) = self.entries.get_mut(key) {
            self.lru.remove(&slot.tick);
            slot.tick = tick;
            self.lru.insert(tick, *key);
        }
    }
}

/// Fixed per-entry overhead added to the body size for capacity accounting.
const ENTRY_OVERHEAD: usize = 256;

/// Thread-safe in-memory store of servable responses.
pub struct ExactStore {
    config: StoreConfig,
    inner: Mutex<Inner>,
}

impl ExactStore {
    /// Create an empty store.
    pub fn new(config: StoreConfig) -> Self {
        ExactStore {
            config,
            inner: Mutex::new(Inner::default()),
        }
    }

    /// The store's limits.
    pub fn config(&self) -> StoreConfig {
        self.config
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A panic while holding the lock cannot leave the maps inconsistent in
        // a way that matters more than losing the cache, so recover.
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Look up an entry for `request`, applying the freshness, revision and
    /// output-limit guards. `now` is Unix time in seconds.
    pub fn lookup(
        &self,
        context: &ContextFingerprint,
        query: &QueryKey,
        request: &CanonicalRequest,
        now: u64,
    ) -> Lookup {
        let key = (*context, *query);
        let mut inner = self.lock();
        let Some(slot) = inner.entries.get(&key) else {
            let veto = if inner.partitions.contains_key(context) {
                ServeVeto::NoCandidate
            } else {
                ServeVeto::NoPartition
            };
            return Lookup::Miss(veto);
        };

        let age_secs = now.saturating_sub(slot.inserted_at);
        if self.config.ttl_secs.is_some_and(|ttl| age_secs > ttl) {
            inner.remove(&key);
            inner.stats.evicted_stale += 1;
            return Lookup::Miss(ServeVeto::Stale { age_secs });
        }

        let response = Arc::clone(&slot.response);
        if let (Some(model), Some(revision)) = (&response.model, &response.model_revision)
            && inner
                .revisions
                .get(model)
                .is_some_and(|latest| latest != revision)
        {
            inner.remove(&key);
            inner.stats.evicted_revision += 1;
            return Lookup::Miss(ServeVeto::ModelRevisionChanged);
        }

        if let Some(limit) = request.output_limit
            && response.output_tokens > limit
        {
            return Lookup::Miss(ServeVeto::ExceedsOutputLimit {
                cached_tokens: clamp_u32(response.output_tokens),
                limit: clamp_u32(limit),
            });
        }

        let entry = slot.id;
        inner.touch(&key);
        Lookup::Hit { entry, response }
    }

    /// Store `response` under `(context, query)`, replacing any existing
    /// entry. `size` is the size of the response body in bytes. Returns
    /// `None` if a single entry would exceed the store's capacity.
    pub fn insert(
        &self,
        context: ContextFingerprint,
        query: QueryKey,
        response: StoredResponse,
        size: usize,
        now: u64,
    ) -> Option<EntryId> {
        let size = size + ENTRY_OVERHEAD;
        if size > self.config.max_bytes || self.config.max_entries == 0 {
            return None;
        }
        let key = (context, query);
        let mut inner = self.lock();
        inner.remove(&key);

        while inner.entries.len() + 1 > self.config.max_entries
            || inner.stats.bytes + size > self.config.max_bytes
        {
            let Some((_, oldest)) = inner.lru.pop_first() else {
                break;
            };
            inner.remove(&oldest);
            inner.stats.evicted_capacity += 1;
        }

        inner.next_id += 1;
        inner.tick += 1;
        let id = EntryId(inner.next_id);
        let tick = inner.tick;
        inner.entries.insert(
            key,
            Slot {
                id,
                response: Arc::new(response),
                inserted_at: now,
                tick,
                size,
            },
        );
        inner.lru.insert(tick, key);
        *inner.partitions.entry(context).or_insert(0) += 1;
        inner.stats.bytes += size;
        Some(id)
    }

    /// Record the model revision the provider most recently reported for
    /// `model`. Entries produced under a different revision stop being served.
    pub fn observe_revision(&self, model: &str, revision: &str) {
        let mut inner = self.lock();
        if inner.revisions.get(model).map(String::as_str) != Some(revision) {
            inner
                .revisions
                .insert(model.to_owned(), revision.to_owned());
        }
    }

    /// Current counters.
    pub fn stats(&self) -> StoreStats {
        let inner = self.lock();
        StoreStats {
            entries: inner.entries.len(),
            partitions: inner.partitions.len(),
            ..inner.stats
        }
    }
}

fn clamp_u32(n: u64) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{RequestFlags, TemperatureBucket};

    fn fp(n: u8) -> ContextFingerprint {
        ContextFingerprint([n; 32])
    }

    fn qk(n: u8) -> QueryKey {
        QueryKey([n; 32])
    }

    fn request(output_limit: Option<u64>) -> CanonicalRequest {
        CanonicalRequest {
            api: Api::ChatCompletions,
            query: "q".to_owned(),
            context: Vec::new(),
            temperature: TemperatureBucket::Sampled,
            output_limit,
            state: None,
            flags: RequestFlags::default(),
        }
    }

    fn response(output_tokens: u64, revision: Option<&str>) -> StoredResponse {
        StoredResponse {
            api: Api::ChatCompletions,
            body: json!({"id": "x"}),
            model: Some("m".to_owned()),
            model_revision: revision.map(str::to_owned),
            input_tokens: 10,
            output_tokens,
        }
    }

    fn config(max_entries: usize, max_bytes: usize) -> StoreConfig {
        StoreConfig {
            ttl_secs: Some(60),
            max_entries,
            max_bytes,
        }
    }

    fn veto(lookup: Lookup) -> ServeVeto {
        match lookup {
            Lookup::Miss(veto) => veto,
            Lookup::Hit { .. } => panic!("expected a miss"),
        }
    }

    #[test]
    fn hit_requires_same_context_and_query() {
        let store = ExactStore::new(StoreConfig::default());
        store.insert(fp(1), qk(1), response(5, None), 100, 0);
        assert!(matches!(
            store.lookup(&fp(1), &qk(1), &request(None), 1),
            Lookup::Hit { .. }
        ));
        assert_eq!(
            veto(store.lookup(&fp(1), &qk(2), &request(None), 1)),
            ServeVeto::NoCandidate
        );
        assert_eq!(
            veto(store.lookup(&fp(2), &qk(1), &request(None), 1)),
            ServeVeto::NoPartition
        );
    }

    #[test]
    fn stale_entries_are_evicted() {
        let store = ExactStore::new(config(10, 1 << 20));
        store.insert(fp(1), qk(1), response(5, None), 100, 1000);
        assert!(matches!(
            store.lookup(&fp(1), &qk(1), &request(None), 1060),
            Lookup::Hit { .. }
        ));
        assert_eq!(
            veto(store.lookup(&fp(1), &qk(1), &request(None), 1061)),
            ServeVeto::Stale { age_secs: 61 }
        );
        assert_eq!(store.stats().entries, 0);
        assert_eq!(store.stats().evicted_stale, 1);
    }

    #[test]
    fn revision_change_evicts() {
        let store = ExactStore::new(StoreConfig::default());
        store.observe_revision("m", "fp_a");
        store.insert(fp(1), qk(1), response(5, Some("fp_a")), 100, 0);
        assert!(matches!(
            store.lookup(&fp(1), &qk(1), &request(None), 0),
            Lookup::Hit { .. }
        ));
        store.observe_revision("m", "fp_b");
        assert_eq!(
            veto(store.lookup(&fp(1), &qk(1), &request(None), 0)),
            ServeVeto::ModelRevisionChanged
        );
        assert_eq!(store.stats().evicted_revision, 1);
    }

    #[test]
    fn output_limit_vetoes_without_evicting() {
        let store = ExactStore::new(StoreConfig::default());
        store.insert(fp(1), qk(1), response(50, None), 100, 0);
        assert_eq!(
            veto(store.lookup(&fp(1), &qk(1), &request(Some(10)), 0)),
            ServeVeto::ExceedsOutputLimit {
                cached_tokens: 50,
                limit: 10
            }
        );
        assert!(matches!(
            store.lookup(&fp(1), &qk(1), &request(Some(50)), 0),
            Lookup::Hit { .. }
        ));
    }

    #[test]
    fn capacity_evicts_least_recently_used() {
        let store = ExactStore::new(config(2, 1 << 20));
        store.insert(fp(1), qk(1), response(1, None), 10, 0);
        store.insert(fp(1), qk(2), response(1, None), 10, 0);
        // Touch the first entry, so the second is now least recently used.
        assert!(matches!(
            store.lookup(&fp(1), &qk(1), &request(None), 0),
            Lookup::Hit { .. }
        ));
        store.insert(fp(2), qk(3), response(1, None), 10, 0);
        assert!(matches!(
            store.lookup(&fp(1), &qk(1), &request(None), 0),
            Lookup::Hit { .. }
        ));
        assert_eq!(
            veto(store.lookup(&fp(1), &qk(2), &request(None), 0)),
            ServeVeto::NoCandidate
        );
        let stats = store.stats();
        assert_eq!(
            (stats.entries, stats.partitions, stats.evicted_capacity),
            (2, 2, 1)
        );
    }

    #[test]
    fn byte_budget_is_enforced() {
        let budget = 3 * (100 + ENTRY_OVERHEAD);
        let store = ExactStore::new(config(100, budget));
        for i in 0..5 {
            store.insert(fp(1), qk(i), response(1, None), 100, 0);
        }
        let stats = store.stats();
        assert_eq!(stats.entries, 3);
        assert!(stats.bytes <= budget);
        assert!(
            store
                .insert(fp(1), qk(9), response(1, None), budget, 0)
                .is_none()
        );
    }

    #[test]
    fn replacing_an_entry_keeps_accounting_exact() {
        let store = ExactStore::new(StoreConfig::default());
        store.insert(fp(1), qk(1), response(1, None), 100, 0);
        store.insert(fp(1), qk(1), response(2, None), 300, 0);
        let stats = store.stats();
        assert_eq!((stats.entries, stats.partitions), (1, 1));
        assert_eq!(stats.bytes, 300 + ENTRY_OVERHEAD);
    }
}
