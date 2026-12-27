//! Property: semantic lookup never crosses a context partition.
//!
//! However similar two queries are, and however loose the threshold, an
//! answer stored in one partition is never served in another.

use proptest::prelude::*;
use semgate_core::eval::{LabeledQuery, embed_all, replay};
use semgate_core::{EntryId, FixedThreshold, HashingEmbedder, PartitionedIndex};

const DIMS: usize = 128;

fn question() -> impl Strategy<Value = String> {
    prop::sample::select(vec![
        "How do I reset my password?",
        "how do i reset my password",
        "What are your opening hours?",
        "Do you ship to Canada?",
        "Can I return an opened item?",
    ])
    .prop_map(str::to_owned)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Every query in its own partition: nothing can be served, even at
    /// threshold 0 and even when the same question repeats.
    #[test]
    fn distinct_partitions_never_serve(texts in prop::collection::vec(question(), 1..40)) {
        let queries: Vec<LabeledQuery> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| LabeledQuery::new(t.as_str(), 0).in_partition(i as u64))
            .collect();
        let vectors = embed_all(&HashingEmbedder::new(DIMS), &queries).expect("embeds");
        let tally = replay(DIMS, &FixedThreshold::new(0.0), &queries, &vectors);
        prop_assert_eq!(tally.requests, queries.len() as u64);
        prop_assert_eq!(tally.served, 0);
    }

    /// Searching any partition returns only entries inserted under it.
    #[test]
    fn search_returns_only_own_partition(
        entries in prop::collection::vec((0u64..4, question()), 1..40),
        probe_partition in 0u64..5,
        probe in question(),
    ) {
        let e = HashingEmbedder::new(DIMS);
        let mut index: PartitionedIndex<u64> = PartitionedIndex::new(DIMS);
        let mut owner = Vec::new();
        for (i, (partition, text)) in entries.iter().enumerate() {
            let v = semgate_core::Embedder::embed(&e, text).expect("embeds");
            index.insert(*partition, EntryId(i as u64), &v).expect("inserts");
            owner.push(*partition);
        }
        let q = semgate_core::Embedder::embed(&e, &probe).expect("embeds");
        let hits = index.search(&probe_partition, &q, entries.len()).expect("searches");
        let expected = owner.iter().filter(|&&p| p == probe_partition).count();
        prop_assert_eq!(hits.len(), expected);
        for (id, _) in hits {
            prop_assert_eq!(owner[id.0 as usize], probe_partition);
        }
    }
}
