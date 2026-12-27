//! Evaluation harness (milestone M2): replaying labeled queries through a
//! gate, counting what it served and how often it was wrong, with an upper
//! confidence bound on that error rate.

use crate::EntryId;
use crate::baseline::{BaselineDecision, FixedThreshold};
use crate::embed::{EmbedError, Embedder};
use crate::index::PartitionedIndex;

/// A query and the class of answers that are correct for it. A served answer
/// is correct when it was stored for a query of the same class, the
/// convention vCache's SemBenchmark datasets use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabeledQuery {
    /// The question text.
    pub text: String,
    /// Class of answers that are correct for it.
    pub class: u64,
    /// Context partition the query arrives in. Stands in for the context
    /// fingerprint: queries in different partitions never share answers.
    pub partition: u64,
}

impl LabeledQuery {
    /// Build a labeled query in partition 0.
    pub fn new(text: impl Into<String>, class: u64) -> Self {
        LabeledQuery {
            text: text.into(),
            class,
            partition: 0,
        }
    }

    /// The same query, arriving in `partition`.
    pub fn in_partition(mut self, partition: u64) -> Self {
        self.partition = partition;
        self
    }
}

/// A line of a labeled-query file that could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// 1-based line number.
    pub line: usize,
    /// What was wrong with it.
    pub reason: &'static str,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.reason)
    }
}

impl std::error::Error for ParseError {}

/// Parse JSONL with one `{"text": "...", "class": N}` object per line, the
/// shape of a SemBenchmark export reduced to the fields replay needs. An
/// optional `"partition": N` places the query in a context partition
/// (default 0). Blank lines are skipped; other fields are ignored.
pub fn parse_labeled_jsonl(input: &str) -> Result<Vec<LabeledQuery>, ParseError> {
    let mut queries = Vec::new();
    for (i, line) in input.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let err = |reason| ParseError {
            line: i + 1,
            reason,
        };
        let value: serde_json::Value =
            serde_json::from_str(line).map_err(|_| err("not valid JSON"))?;
        let text = value
            .get("text")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| err("\"text\" must be a string"))?;
        let class = value
            .get("class")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| err("\"class\" must be a non-negative integer"))?;
        let partition = match value.get("partition") {
            None => 0,
            Some(p) => p
                .as_u64()
                .ok_or_else(|| err("\"partition\" must be a non-negative integer"))?,
        };
        queries.push(LabeledQuery::new(text, class).in_partition(partition));
    }
    Ok(queries)
}

/// Embed every query once, so several gates can be replayed on the same
/// vectors.
pub fn embed_all<E: Embedder>(
    embedder: &E,
    queries: &[LabeledQuery],
) -> Result<Vec<Vec<f32>>, EmbedError> {
    queries.iter().map(|q| embedder.embed(&q.text)).collect()
}

/// Replay `queries` in order with the fixed-threshold baseline, each query
/// searching only its own partition. A served answer counts as correct when its stored class matches
/// the query's class; every miss is inserted, as a cache would after calling
/// the model. `vectors[i]` is the embedding of `queries[i]`.
pub fn replay(
    dims: usize,
    gate: &FixedThreshold,
    queries: &[LabeledQuery],
    vectors: &[Vec<f32>],
) -> Tally {
    let mut index: PartitionedIndex<u64> = PartitionedIndex::new(dims);
    let mut classes: Vec<u64> = Vec::new();
    let mut tally = Tally::default();
    for (query, vector) in queries.iter().zip(vectors) {
        let candidates = index
            .search(&query.partition, vector, 1)
            .unwrap_or_default();
        match gate.decide(&candidates) {
            BaselineDecision::Serve { entry, .. } => {
                let stored = usize::try_from(entry.0).ok().and_then(|i| classes.get(i));
                tally.serve(stored == Some(&query.class));
            }
            BaselineDecision::Miss(_) => {
                tally.miss();
                let id = EntryId(classes.len() as u64);
                if index.insert(query.partition, id, vector).is_ok() {
                    classes.push(query.class);
                }
            }
        }
    }
    tally
}

/// Outcomes of a run over labeled queries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tally {
    /// Queries seen.
    pub requests: u64,
    /// Queries answered from cache.
    pub served: u64,
    /// Served answers that were wrong for the query.
    pub false_hits: u64,
}

impl Tally {
    /// Record a query that was not served.
    pub fn miss(&mut self) {
        self.requests += 1;
    }

    /// Record a served query; `correct` says whether the answer was right.
    pub fn serve(&mut self, correct: bool) {
        self.requests += 1;
        self.served += 1;
        if !correct {
            self.false_hits += 1;
        }
    }

    /// Served answers that were right.
    pub fn safe_hits(&self) -> u64 {
        self.served - self.false_hits
    }

    /// Share of queries served from cache.
    pub fn hit_rate(&self) -> f64 {
        ratio(self.served, self.requests)
    }

    /// Share of queries served *correctly* from cache.
    pub fn safe_hit_rate(&self) -> f64 {
        ratio(self.safe_hits(), self.requests)
    }

    /// Share of served answers that were wrong (the α of DESIGN.md §2).
    pub fn false_hit_rate(&self) -> f64 {
        ratio(self.false_hits, self.served)
    }

    /// Wilson upper bound on the false-hit rate at normal quantile `z`
    /// (1.645 for 95% one-sided). With nothing served it is 1.
    pub fn false_hit_upper(&self, z: f64) -> f64 {
        wilson_upper(self.false_hits, self.served, z)
    }
}

fn ratio(num: u64, den: u64) -> f64 {
    if den == 0 {
        0.0
    } else {
        num as f64 / den as f64
    }
}

/// Upper end of the Wilson score interval for `successes` out of `trials`.
///
/// Unlike the plain `p ± z·se` interval it stays inside `[0, 1]` and does
/// not collapse to zero width when no errors were observed, which is exactly
/// the regime a cache with a small false-hit target lives in.
pub fn wilson_upper(successes: u64, trials: u64, z: f64) -> f64 {
    if trials == 0 {
        return 1.0;
    }
    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = z * z;
    let centre = p + z2 / (2.0 * n);
    let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((centre + spread) / (1.0 + z2 / n)).min(1.0)
}

/// Replay the same queries at each threshold. Shows the trade-off a fixed
/// threshold forces: every point that serves more also risks more.
pub fn sweep(
    dims: usize,
    thresholds: &[f32],
    queries: &[LabeledQuery],
    vectors: &[Vec<f32>],
) -> Vec<(f32, Tally)> {
    thresholds
        .iter()
        .map(|&t| (t, replay(dims, &FixedThreshold::new(t), queries, vectors)))
        .collect()
}

/// From sweep points, the one with the most safe hits among those whose
/// Wilson upper bound on the false-hit rate (at `z`) is at most `target`.
/// `None` when no threshold can show that bound on this data, which on small
/// samples is the honest answer: zero observed false hits out of 3 served
/// still leaves an upper bound near 50%.
pub fn pick_threshold(points: &[(f32, Tally)], target: f64, z: f64) -> Option<(f32, Tally)> {
    points
        .iter()
        .filter(|(_, t)| t.served > 0 && t.false_hit_upper(z) <= target)
        .max_by_key(|(_, t)| t.safe_hits())
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::HashingEmbedder;

    #[test]
    fn replay_counts_safe_and_false_hits() {
        let queries = vec![
            LabeledQuery::new("How do I reset my password?", 1),
            LabeledQuery::new("how do i reset my password", 1),
            LabeledQuery::new("What are your opening hours?", 2),
            // Shares most words with the password question, but needs a
            // different answer: a false hit for a loose threshold.
            LabeledQuery::new("How do I reset my username?", 3),
        ];
        let e = HashingEmbedder::new(512);
        let vectors = embed_all(&e, &queries).expect("embeds");

        let loose = replay(512, &FixedThreshold::new(0.5), &queries, &vectors);
        assert_eq!((loose.requests, loose.served, loose.false_hits), (4, 2, 1));

        let strict = replay(512, &FixedThreshold::new(0.95), &queries, &vectors);
        assert_eq!(
            (strict.requests, strict.served, strict.false_hits),
            (4, 1, 0)
        );
    }

    #[test]
    fn sweep_serves_less_as_the_threshold_rises() {
        let queries: Vec<LabeledQuery> = [
            ("How do I reset my password?", 1),
            ("how do i reset my password", 1),
            ("How do I reset my username?", 2),
            ("What are your opening hours?", 3),
            ("what are your opening hours today", 3),
        ]
        .iter()
        .map(|&(t, c)| LabeledQuery::new(t, c))
        .collect();
        let e = HashingEmbedder::new(512);
        let vectors = embed_all(&e, &queries).expect("embeds");
        let points = sweep(512, &[0.3, 0.6, 0.9, 0.999], &queries, &vectors);
        assert_eq!(points.len(), 4);
        for pair in points.windows(2) {
            assert!(pair[0].1.served >= pair[1].1.served, "{points:?}");
        }
        assert!(points.iter().all(|(_, t)| t.requests == 5));
    }

    #[test]
    fn pick_prefers_safe_hits_within_the_bound() {
        let t = |requests, served, false_hits| Tally {
            requests,
            served,
            false_hits,
        };
        let points = [
            (0.5, t(1000, 500, 50)), // upper bound above 10%
            (0.8, t(1000, 300, 2)),  // upper bound about 2%
            (0.9, t(1000, 200, 0)),  // upper bound about 1.3%
            (0.99, t(1000, 0, 0)),   // serves nothing
        ];
        let (threshold, tally) = pick_threshold(&points, 0.05, 1.645).expect("one fits");
        assert_eq!(threshold, 0.8);
        assert_eq!(tally.safe_hits(), 298);
        assert_eq!(
            pick_threshold(&points, 0.015, 1.645).map(|p| p.0),
            Some(0.9)
        );
        assert_eq!(pick_threshold(&points, 0.001, 1.645), None);
    }

    #[test]
    fn jsonl_parses_and_reports_the_bad_line() {
        let ok =
            "{\"text\": \"a\", \"class\": 1, \"extra\": true}\n\n{\"text\": \"b\", \"class\": 2}\n";
        assert_eq!(
            parse_labeled_jsonl(ok),
            Ok(vec![LabeledQuery::new("a", 1), LabeledQuery::new("b", 2)])
        );
        let cases = [
            ("{\"text\": \"a\", \"class\": 1}\nnope", 2, "not valid JSON"),
            ("{\"class\": 1}", 1, "\"text\" must be a string"),
            (
                "{\"text\": \"a\", \"class\": -1}",
                1,
                "\"class\" must be a non-negative integer",
            ),
            (
                "{\"text\": \"a\", \"class\": \"1\"}",
                1,
                "\"class\" must be a non-negative integer",
            ),
        ];
        for (input, line, reason) in cases {
            assert_eq!(
                parse_labeled_jsonl(input),
                Err(ParseError { line, reason }),
                "{input}"
            );
        }
        assert_eq!(
            ParseError {
                line: 3,
                reason: "not valid JSON"
            }
            .to_string(),
            "line 3: not valid JSON"
        );
    }

    #[test]
    fn replay_never_serves_across_partitions() {
        let q = "How do I reset my password?";
        let queries = vec![
            LabeledQuery::new(q, 1).in_partition(1),
            LabeledQuery::new(q, 1).in_partition(2),
            LabeledQuery::new(q, 1).in_partition(1),
        ];
        let e = HashingEmbedder::new(512);
        let vectors = embed_all(&e, &queries).expect("embeds");
        // Even at the loosest threshold, the identical question in partition 2
        // is a miss; only the repeat inside partition 1 is served.
        let tally = replay(512, &FixedThreshold::new(0.0), &queries, &vectors);
        assert_eq!((tally.requests, tally.served, tally.false_hits), (3, 1, 0));
    }

    #[test]
    fn jsonl_reads_an_optional_partition() {
        let input =
            "{\"text\": \"a\", \"class\": 1, \"partition\": 3}\n{\"text\": \"b\", \"class\": 2}";
        let parsed = parse_labeled_jsonl(input).expect("parses");
        assert_eq!((parsed[0].partition, parsed[1].partition), (3, 0));
        assert_eq!(
            parse_labeled_jsonl("{\"text\": \"a\", \"class\": 1, \"partition\": \"x\"}"),
            Err(ParseError {
                line: 1,
                reason: "\"partition\" must be a non-negative integer"
            })
        );
    }

    #[test]
    fn rates_follow_the_counts() {
        let mut t = Tally::default();
        t.miss();
        t.serve(true);
        t.serve(true);
        t.serve(false);
        assert_eq!(
            (t.requests, t.served, t.false_hits, t.safe_hits()),
            (4, 3, 1, 2)
        );
        assert!((t.hit_rate() - 0.75).abs() < 1e-12);
        assert!((t.safe_hit_rate() - 0.5).abs() < 1e-12);
        assert!((t.false_hit_rate() - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(Tally::default().false_hit_rate(), 0.0);
        assert_eq!(Tally::default().false_hit_upper(1.645), 1.0);
    }

    #[test]
    fn wilson_matches_hand_computed_values() {
        // 0 of 100 at z = 1.96: (z²/2n + z·√(z²/4n²)) / (1 + z²/n) ≈ 0.0370.
        assert!((wilson_upper(0, 100, 1.96) - 0.036_995).abs() < 1e-5);
        // 5 of 10 at z = 1.96 ≈ 0.7634.
        assert!((wilson_upper(5, 10, 1.96) - 0.763_41).abs() < 1e-4);
        // More evidence tightens the bound.
        assert!(wilson_upper(0, 1000, 1.645) < wilson_upper(0, 100, 1.645));
        assert!(wilson_upper(10, 10, 1.96) <= 1.0);
    }
}
