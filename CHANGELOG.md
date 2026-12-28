# Changelog

All notable changes to Semgate. Versions follow the milestones in
[docs/DESIGN.md](docs/DESIGN.md) §13 until the first tagged release.

## Unreleased

### M2: semantic lookup (in progress)

- `Embedder` trait for query embeddings, and `HashingEmbedder`: a
  deterministic, dependency-free lexical baseline (signed feature hashing of
  word unigrams and bigrams) for tests and the evaluation harness.
- `FlatIndex`: exact top-k cosine search inside one partition, with vectors
  in one contiguous row-major buffer, O(dims) removal and deterministic
  tie-breaking by entry ID.
- `CachedEmbedder`: wraps any `Embedder` with a bounded LRU cache keyed by
  query hash, so an exact repeat of a question is embedded once.
- `FixedThreshold`: the embed-and-threshold baseline (serve the nearest entry
  when its similarity clears one threshold), the reference point the
  calibrated gate has to beat.
- `eval::Tally`: hit, safe-hit and false-hit rates for a run, with a Wilson
  upper bound on the false-hit rate.
- `eval::replay`: replays labeled queries in order through one partition with
  the baseline, scoring a hit as correct when the stored class matches
  (the SemBenchmark convention) and inserting every miss.
- `eval::sweep` and `cargo run -p semgate-core --example replay`: the
  baseline's hit-rate versus false-hit-rate trade-off across thresholds, on
  any `{"text", "class"}` JSONL file (a small synthetic set is bundled).
- `eval::pick_threshold`: the sweep point with the most safe hits whose Wilson
  upper bound on the false-hit rate is within a target, or none when the data
  cannot show that bound.
- The replay example takes `--target RATE` (default 0.05) and reports the
  threshold it would pick, or that the data is too small to show the bound.
- `eval::parse_labeled_jsonl`: reads `{"text", "class"}` JSONL into labeled
  queries, skipping blank lines and reporting the first bad line by number.
- `PartitionedIndex`: one `FlatIndex` per partition key (by default the
  context fingerprint). Every call takes a single key, so a search cannot
  reach entries from another context; empty partitions are dropped.
- Replay is partition-aware: `LabeledQuery` carries a partition (JSONL field
  `"partition"`, default 0) and each query searches only its own, so an
  identical question in another context is always a miss.
- Proxy config gains a `[semantic]` section (`enabled`, `embedder`, `dims`,
  `threshold`), validated at startup. Semantic lookup is not wired into the
  request path yet, so `enabled = true` is rejected instead of ignored.

### M1: exact-match proxy

- `semgate-proxy`: an OpenAI-compatible proxy for `/v1/chat/completions` and
  `/v1/responses` that serves exact repeats from cache and forwards every
  other route unchanged.
- In-memory store keyed by context fingerprint and query key, with
  freshness, model-revision and output-limit guards and LRU eviction.
- Streaming: misses are teed event by event and stored before the client's
  stream closes; hits on streaming requests are replayed as events.
- Responses API requests are served only with `store: false`;
  `previous_response_id` follow-ups are fingerprinted through a content
  digest of the earlier turn.
- `passthrough` and `keys` auth modes, `Cache-Control` and
  `x-semgate-cache` directives, decision and veto headers, Prometheus
  metrics at `/metrics`.
- A deterministic mock upstream, end-to-end tests, and `scripts/smoke.py`,
  which checks the flow with the official OpenAI Python SDK (`--strict`
  validates served bodies and replayed events against the SDK's types).

### M0: canonicalization and fingerprinting

- `semgate-core`: strict JSON parsing that rejects duplicate keys, the
  query/context split, NFC normalization, an in-repo RFC 8785 serializer,
  and domain-separated SHA-256 context fingerprints.
- `Decision`, `ServeVeto` and `NotCacheableReason` types with stable labels.
- RFC 8785 vectors, a cross-check against `serde_json_canonicalizer`,
  property tests, golden fingerprints and a fingerprinting benchmark.

### Project

- README with generated figures (`docs/figures/gen_figures.py --check` runs
  in CI), a status box, measured numbers and limits.
- Release profile with one codegen unit and thin LTO.
- CI on Linux and Windows, plus an OpenAI SDK smoke job.
