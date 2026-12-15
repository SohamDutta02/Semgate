//! Query embeddings (milestone M2 groundwork).
//!
//! [`Embedder`] is the interface the semantic lookup will use. The design
//! (DESIGN.md §9, §12.1) plans a small ONNX encoder on the CPU; until then,
//! [`HashingEmbedder`] gives a deterministic, dependency-free lexical
//! embedding for tests and as a baseline in the evaluation harness.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::{QueryKey, query_key};

/// Why a text could not be embedded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedError {
    /// The text has no tokens to embed.
    Empty,
    /// The embedding backend failed.
    Backend(String),
}

impl fmt::Display for EmbedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EmbedError::Empty => f.write_str("text has no tokens to embed"),
            EmbedError::Backend(message) => write!(f, "embedding backend failed: {message}"),
        }
    }
}

impl std::error::Error for EmbedError {}

/// Turns a query into a fixed-length, L2-normalized vector.
///
/// Implementations must be deterministic for a given [`model_id`]: the same
/// text always yields the same vector. Vectors from different models must
/// never be compared, so the store records the model ID with each vector.
///
/// [`model_id`]: Embedder::model_id
pub trait Embedder: Send + Sync {
    /// Identifier of the model and its configuration.
    fn model_id(&self) -> &str;
    /// Length of every vector this embedder returns.
    fn dimensions(&self) -> usize;
    /// Embed `text` into a unit-length vector of [`dimensions`] floats.
    ///
    /// [`dimensions`]: Embedder::dimensions
    fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError>;
}

/// Scale `v` to unit length in place. Returns `false`, leaving `v`
/// unchanged, when its length is zero or not finite.
pub fn normalize(v: &mut [f32]) -> bool {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return false;
    }
    v.iter_mut().for_each(|x| *x /= norm);
    true
}

/// Dot product of two equal-length vectors; the cosine similarity when both
/// are unit length.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A deterministic lexical embedder: signed feature hashing of lowercase word
/// unigrams and bigrams.
///
/// It needs no model, so tests and offline runs are reproducible everywhere.
/// It only captures word overlap, not meaning: "reset my password" and
/// "change my login secret" look unrelated to it. Use it as a baseline, not
/// as the production embedder.
#[derive(Debug, Clone)]
pub struct HashingEmbedder {
    dims: usize,
    model_id: String,
}

impl HashingEmbedder {
    /// Create an embedder producing `dims`-dimensional vectors (at least 1).
    pub fn new(dims: usize) -> Self {
        let dims = dims.max(1);
        HashingEmbedder {
            dims,
            model_id: format!("semgate-hashing-v1-{dims}"),
        }
    }

    fn add(&self, v: &mut [f32], feature: &str, weight: f32) {
        let h = fnv1a(feature.as_bytes());
        // The modulo result is below `dims`, so it fits in usize.
        let bucket = (h % self.dims as u64) as usize;
        let sign = if h >> 63 == 1 { -1.0 } else { 1.0 };
        v[bucket] += sign * weight;
    }
}

impl Embedder for HashingEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dimensions(&self) -> usize {
        self.dims
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let lower = text.to_lowercase();
        let tokens: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            return Err(EmbedError::Empty);
        }
        let mut v = vec![0.0; self.dims];
        for token in &tokens {
            self.add(&mut v, token, 1.0);
        }
        for pair in tokens.windows(2) {
            self.add(&mut v, &format!("{} {}", pair[0], pair[1]), 0.5);
        }
        if !normalize(&mut v) {
            // Every feature cancelled out; fall back to one fixed bucket so the
            // result is still unit length and deterministic.
            v[0] = 1.0;
        }
        Ok(v)
    }
}

/// An [`Embedder`] with a bounded cache keyed by [`QueryKey`] (the SHA-256 of
/// the normalized query), as DESIGN.md §9 describes: an exact repeat of a
/// question is embedded once. The least recently used vector is dropped when
/// the cache is full. Errors are not cached.
pub struct CachedEmbedder<E> {
    inner: E,
    capacity: usize,
    cache: Mutex<CacheInner>,
}

#[derive(Default)]
struct CacheInner {
    vectors: HashMap<QueryKey, (Arc<[f32]>, u64)>,
    order: BTreeMap<u64, QueryKey>,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl<E: Embedder> CachedEmbedder<E> {
    /// Wrap `inner`, keeping at most `capacity` vectors.
    pub fn new(inner: E, capacity: usize) -> Self {
        CachedEmbedder {
            inner,
            capacity,
            cache: Mutex::new(CacheInner::default()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, CacheInner> {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Embed `text`, reusing the cached vector for an identical query.
    pub fn embed_shared(&self, text: &str) -> Result<Arc<[f32]>, EmbedError> {
        let key = query_key(text);
        {
            let mut cache = self.lock();
            cache.tick += 1;
            let tick = cache.tick;
            if let Some((vector, old)) = cache.vectors.get_mut(&key) {
                let (vector, old) = (Arc::clone(vector), std::mem::replace(old, tick));
                cache.order.remove(&old);
                cache.order.insert(tick, key);
                cache.hits += 1;
                return Ok(vector);
            }
            cache.misses += 1;
        }
        // Embed without holding the lock: a model call can be slow.
        let vector: Arc<[f32]> = self.inner.embed(text)?.into();
        if self.capacity > 0 {
            let mut cache = self.lock();
            cache.tick += 1;
            let tick = cache.tick;
            if let Some((_, old)) = cache.vectors.insert(key, (Arc::clone(&vector), tick)) {
                cache.order.remove(&old);
            }
            cache.order.insert(tick, key);
            while cache.vectors.len() > self.capacity {
                let Some((_, oldest)) = cache.order.pop_first() else {
                    break;
                };
                cache.vectors.remove(&oldest);
            }
        }
        Ok(vector)
    }

    /// Cache hits and misses since creation.
    pub fn stats(&self) -> (u64, u64) {
        let cache = self.lock();
        (cache.hits, cache.misses)
    }
}

impl<E: Embedder> Embedder for CachedEmbedder<E> {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }

    fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        self.embed_shared(text).map(|v| v.to_vec())
    }
}

/// 64-bit FNV-1a: small, fast and stable across platforms and releases.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cos(e: &HashingEmbedder, a: &str, b: &str) -> f32 {
        dot(&e.embed(a).expect("embeds"), &e.embed(b).expect("embeds"))
    }

    #[test]
    fn vectors_are_deterministic_and_unit_length() {
        let e = HashingEmbedder::new(256);
        let a = e.embed("How do I reset my password?").expect("embeds");
        assert_eq!(a, e.embed("How do I reset my password?").expect("embeds"));
        assert_eq!(a.len(), 256);
        assert!((dot(&a, &a) - 1.0).abs() < 1e-5);
        assert_eq!(e.model_id(), "semgate-hashing-v1-256");
    }

    #[test]
    fn word_overlap_ranks_above_unrelated_text() {
        let e = HashingEmbedder::new(256);
        let q = "How do I reset my password?";
        let close = cos(&e, q, "how can i reset my password");
        let far = cos(&e, q, "What are your opening hours on Sunday?");
        assert!(close > 0.6, "close = {close}");
        assert!(close > far + 0.3, "close = {close}, far = {far}");
        // Case and punctuation do not matter.
        assert!((cos(&e, q, "how do i reset my password") - 1.0).abs() < 1e-5);
    }

    #[test]
    fn empty_text_is_an_error() {
        let e = HashingEmbedder::new(64);
        assert_eq!(e.embed("  ?! "), Err(EmbedError::Empty));
    }

    #[test]
    fn normalize_rejects_zero_vectors() {
        let mut zero = vec![0.0; 4];
        assert!(!normalize(&mut zero));
        let mut v = vec![3.0, 4.0];
        assert!(normalize(&mut v));
        assert_eq!(v, vec![0.6, 0.8]);
    }

    #[test]
    fn cache_reuses_vectors_and_evicts_least_recently_used() {
        let cached = CachedEmbedder::new(HashingEmbedder::new(32), 2);
        let a = cached.embed_shared("reset my password").expect("embeds");
        let again = cached.embed_shared("reset my password").expect("embeds");
        assert!(Arc::ptr_eq(&a, &again));
        cached.embed_shared("opening hours").expect("embeds");
        cached.embed_shared("reset my password").expect("embeds"); // touch
        cached.embed_shared("ship to canada").expect("embeds"); // evicts "opening hours"
        cached.embed_shared("reset my password").expect("embeds");
        assert_eq!(cached.stats(), (3, 3));
        cached.embed_shared("opening hours").expect("embeds");
        assert_eq!(cached.stats(), (3, 4));
        assert_eq!(cached.model_id(), "semgate-hashing-v1-32");
    }

    #[test]
    fn cache_does_not_store_errors() {
        let cached = CachedEmbedder::new(HashingEmbedder::new(8), 4);
        assert_eq!(
            cached.embed_shared("?!").map(|_| ()),
            Err(EmbedError::Empty)
        );
        assert_eq!(
            cached.embed_shared("?!").map(|_| ()),
            Err(EmbedError::Empty)
        );
        assert_eq!(cached.stats(), (0, 2));
    }
}
