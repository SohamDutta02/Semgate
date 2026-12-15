//! The fixed-threshold baseline (milestone M2).
//!
//! This is what most semantic caches do today: serve the nearest stored
//! entry when its cosine similarity clears one global threshold. Semgate
//! keeps it as the reference point the calibrated gate (M3) has to beat in
//! the evaluation harness. It is not meant to be the production gate.

use crate::{EntryId, ServeVeto};

/// Outcome of the baseline for one query.
#[derive(Debug, Clone, PartialEq)]
pub enum BaselineDecision {
    /// Serve this entry.
    Serve {
        /// The nearest entry.
        entry: EntryId,
        /// Its cosine similarity to the query.
        similarity: f32,
    },
    /// Call the model.
    Miss(ServeVeto),
}

/// Serve the nearest candidate when its similarity is at least `threshold`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedThreshold {
    /// Minimum cosine similarity to serve, in `[-1, 1]`.
    pub threshold: f32,
}

impl FixedThreshold {
    /// Create a baseline with the given similarity threshold.
    pub fn new(threshold: f32) -> Self {
        FixedThreshold { threshold }
    }

    /// Decide from candidates ordered best first, as
    /// [`FlatIndex::search`](crate::FlatIndex::search) returns them.
    ///
    /// Nothing at or above the threshold is a `NoCandidate` miss: the
    /// partition exists, but no entry clears the recall floor.
    pub fn decide(&self, candidates: &[(EntryId, f32)]) -> BaselineDecision {
        match candidates.first() {
            Some(&(entry, similarity)) if similarity >= self.threshold => {
                BaselineDecision::Serve { entry, similarity }
            }
            _ => BaselineDecision::Miss(ServeVeto::NoCandidate),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::{Embedder, HashingEmbedder};
    use crate::index::FlatIndex;

    #[test]
    fn serves_only_at_or_above_the_threshold() {
        let gate = FixedThreshold::new(0.9);
        assert_eq!(
            gate.decide(&[(EntryId(7), 0.95), (EntryId(3), 0.5)]),
            BaselineDecision::Serve {
                entry: EntryId(7),
                similarity: 0.95
            }
        );
        assert!(matches!(
            gate.decide(&[(EntryId(7), 0.9)]),
            BaselineDecision::Serve { .. }
        ));
        assert_eq!(
            gate.decide(&[(EntryId(7), 0.89)]),
            BaselineDecision::Miss(ServeVeto::NoCandidate)
        );
        assert_eq!(
            gate.decide(&[]),
            BaselineDecision::Miss(ServeVeto::NoCandidate)
        );
    }

    #[test]
    fn end_to_end_with_the_hashing_embedder() {
        let e = HashingEmbedder::new(256);
        let mut index = FlatIndex::new(e.dimensions());
        for (i, text) in [
            "How do I reset my password?",
            "What are your opening hours?",
        ]
        .iter()
        .enumerate()
        {
            index
                .insert(EntryId(i as u64), &e.embed(text).expect("embeds"))
                .expect("inserts");
        }
        let gate = FixedThreshold::new(0.8);
        let decide = |q: &str| {
            let v = e.embed(q).expect("embeds");
            gate.decide(&index.search(&v, 1).expect("searches"))
        };
        assert!(matches!(
            decide("how do i reset my password"),
            BaselineDecision::Serve {
                entry: EntryId(0),
                ..
            }
        ));
        assert_eq!(
            decide("Do you ship to Canada?"),
            BaselineDecision::Miss(ServeVeto::NoCandidate)
        );
    }
}
