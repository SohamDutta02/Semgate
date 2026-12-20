//! The bundled synthetic replay set parses, and the baseline behaves as a
//! fixed threshold should on it.

use semgate_core::HashingEmbedder;
use semgate_core::eval::{LabeledQuery, embed_all, pick_threshold, sweep};
use serde_json::Value;

fn bundled() -> Vec<LabeledQuery> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/data/synthetic_paraphrases.jsonl"
    );
    let text = std::fs::read_to_string(path).expect("bundled file is readable");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let v: Value = serde_json::from_str(line).expect("each line is JSON");
            let text = v["text"].as_str().expect("text is a string");
            let class = v["class"].as_u64().expect("class is an integer");
            LabeledQuery::new(text, class)
        })
        .collect()
}

#[test]
fn bundled_set_has_paraphrases_and_near_misses() {
    let queries = bundled();
    assert!(queries.len() >= 10);
    let classes: std::collections::BTreeSet<u64> = queries.iter().map(|q| q.class).collect();
    // Some classes repeat (paraphrases to serve) and some don't (near-misses).
    assert!(classes.len() < queries.len());
    assert!(classes.len() > 2);
}

#[test]
fn raising_the_threshold_never_serves_more_or_errs_more() {
    let queries = bundled();
    let vectors = embed_all(&HashingEmbedder::new(512), &queries).expect("embeds");
    let points = sweep(
        512,
        &[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
        &queries,
        &vectors,
    );
    for pair in points.windows(2) {
        let (lo, hi) = (&pair[0].1, &pair[1].1);
        assert!(lo.served >= hi.served, "{points:?}");
        assert!(lo.false_hits >= hi.false_hits, "{points:?}");
    }
    // The loosest threshold serves a near-miss; the strictest serves none.
    assert!(points[0].1.false_hits > 0, "{points:?}");
    assert_eq!(points[points.len() - 1].1.false_hits, 0, "{points:?}");
}

#[test]
fn small_sample_cannot_show_a_tight_bound() {
    // DESIGN.md §12 and the replay example both say this; keep them honest.
    let queries = bundled();
    let vectors = embed_all(&HashingEmbedder::new(512), &queries).expect("embeds");
    let points = sweep(
        512,
        &[0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
        &queries,
        &vectors,
    );
    assert_eq!(pick_threshold(&points, 0.05, 1.645), None, "{points:?}");

    let strictest = points[points.len() - 1].1;
    assert_eq!(
        (strictest.served, strictest.false_hits),
        (3, 0),
        "{points:?}"
    );
    assert!((strictest.false_hit_upper(1.645) - 0.474).abs() < 0.001);

    let (_, loose) = pick_threshold(&points, 0.6, 1.645).expect("a loose target is met");
    assert!(loose.false_hit_upper(1.645) <= 0.6);
}
