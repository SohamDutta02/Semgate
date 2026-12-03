//! Prometheus metrics, served at `/metrics`.

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::{Histogram, exponential_buckets};
use prometheus_client::registry::Registry;
use semgate_core::StoreStats;

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct RequestLabels {
    api: String,
    decision: String,
    veto: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct InsertLabels {
    api: String,
    result: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct UpstreamLabels {
    api: String,
    status: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct DirectionLabels {
    direction: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ReasonLabels {
    reason: String,
}

/// All proxy metrics.
pub struct Metrics {
    registry: Registry,
    requests: Family<RequestLabels, Counter>,
    inserts: Family<InsertLabels, Counter>,
    upstream_seconds: Family<UpstreamLabels, Histogram>,
    decision_seconds: Histogram,
    saved_tokens: Family<DirectionLabels, Counter>,
    entries: Gauge,
    partitions: Gauge,
    bytes: Gauge,
    evicted: Family<ReasonLabels, Gauge>,
}

impl Default for Metrics {
    fn default() -> Self {
        Metrics::new()
    }
}

impl Metrics {
    /// Create and register every metric.
    pub fn new() -> Metrics {
        let mut registry = Registry::with_prefix("semgate");
        let requests = Family::<RequestLabels, Counter>::default();
        registry.register(
            "requests",
            "Cacheable-API requests by decision and veto reason",
            requests.clone(),
        );
        let inserts = Family::<InsertLabels, Counter>::default();
        registry.register(
            "cache_inserts",
            "Upstream responses considered for storage, by result",
            inserts.clone(),
        );
        let upstream_seconds = Family::<UpstreamLabels, Histogram>::new_with_constructor(|| {
            Histogram::new(exponential_buckets(0.01, 2.0, 14))
        });
        registry.register(
            "upstream_seconds",
            "Time until the upstream response headers arrive",
            upstream_seconds.clone(),
        );
        let decision_seconds = Histogram::new(exponential_buckets(0.000_01, 2.0, 16));
        registry.register(
            "decision_seconds",
            "Time to fingerprint a request and consult the cache",
            decision_seconds.clone(),
        );
        let saved_tokens = Family::<DirectionLabels, Counter>::default();
        registry.register(
            "saved_tokens",
            "Tokens not sent to the model because a stored response was served",
            saved_tokens.clone(),
        );
        let entries = Gauge::default();
        registry.register("cache_entries", "Stored responses", entries.clone());
        let partitions = Gauge::default();
        registry.register(
            "cache_partitions",
            "Distinct context fingerprints in the cache",
            partitions.clone(),
        );
        let bytes = Gauge::default();
        registry.register(
            "cache_bytes",
            "Bytes accounted to stored responses",
            bytes.clone(),
        );
        let evicted = Family::<ReasonLabels, Gauge>::default();
        registry.register(
            "cache_evicted_entries",
            "Entries removed since start, by reason (monotonic)",
            evicted.clone(),
        );
        Metrics {
            registry,
            requests,
            inserts,
            upstream_seconds,
            decision_seconds,
            saved_tokens,
            entries,
            partitions,
            bytes,
            evicted,
        }
    }

    /// Count a request to a cacheable API.
    pub fn request(&self, api: &str, decision: &str, veto: &str) {
        self.requests
            .get_or_create(&RequestLabels {
                api: api.to_owned(),
                decision: decision.to_owned(),
                veto: veto.to_owned(),
            })
            .inc();
    }

    /// Count an insert attempt.
    pub fn insert(&self, api: &str, result: &str) {
        self.inserts
            .get_or_create(&InsertLabels {
                api: api.to_owned(),
                result: result.to_owned(),
            })
            .inc();
    }

    /// Record how long upstream took to respond.
    pub fn upstream(&self, api: &str, status: &str, seconds: f64) {
        self.upstream_seconds
            .get_or_create(&UpstreamLabels {
                api: api.to_owned(),
                status: status.to_owned(),
            })
            .observe(seconds);
    }

    /// Record decision latency.
    pub fn decision(&self, seconds: f64) {
        self.decision_seconds.observe(seconds);
    }

    /// Count tokens saved by serving from cache.
    pub fn saved(&self, input: u64, output: u64) {
        for (direction, n) in [("input", input), ("output", output)] {
            self.saved_tokens
                .get_or_create(&DirectionLabels {
                    direction: direction.to_owned(),
                })
                .inc_by(n);
        }
    }

    /// Render all metrics in the OpenMetrics text format.
    pub fn render(&self, stats: StoreStats) -> String {
        let as_i64 = |n: u64| i64::try_from(n).unwrap_or(i64::MAX);
        self.entries.set(as_i64(stats.entries as u64));
        self.partitions.set(as_i64(stats.partitions as u64));
        self.bytes.set(as_i64(stats.bytes as u64));
        for (reason, n) in [
            ("capacity", stats.evicted_capacity),
            ("stale", stats.evicted_stale),
            ("model_revision", stats.evicted_revision),
        ] {
            self.evicted
                .get_or_create(&ReasonLabels {
                    reason: reason.to_owned(),
                })
                .set(as_i64(n));
        }
        let mut out = String::new();
        // Writing to a String cannot fail.
        let _ = encode(&mut out, &self.registry);
        out
    }
}
