//! Evaluation harness (milestone M2): counting what a gate served and how
//! often it was wrong, with an upper confidence bound on that error rate.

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

#[cfg(test)]
mod tests {
    use super::*;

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
