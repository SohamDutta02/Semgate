# Semgate design

Draft v0.3, December 2026. This replaces the September 2026 notes.

## 1. Problem

For each request, Semgate answers one question: can a stored response be returned instead of calling the model, and is the risk of that answer being wrong acceptable?

This is a different job from KV or prefix caching. A prefix cache reuses the computation for an identical prompt prefix, but the model still generates the output. Semgate reuses the output itself, so a hit skips prefill, decode and the network round trip to the model.

Three things changed between the first design notes (September 2026) and this draft:

1. **Providers now cache prefixes by default and charge for cache writes.** On OpenAI's GPT-5.6 and later models, cached reads cost 5–10% of the normal input rate depending on the model, 30-minute writes cost 1.25×, and 12-hour writes in the Responses API cost 2.5× ([docs](https://developers.openai.com/api/docs/guides/prompt-caching), [pricing](https://developers.openai.com/api/docs/pricing)). Saving input tokens is no longer a reason to run a semantic cache. Skipping generation still is.
2. **Self-hosted KV routing is now cluster-wide and session-aware.** llm-d 1.0 (October 2026) and NVIDIA Dynamo 1.6 route requests to the replicas that already hold their KV blocks and track sessions across turns. Semgate should run in front of these routers and use their signals, not compete with them.
3. **Research converged on calibrated, condition-aware reuse** (see §15). Plain similarity thresholds are now a commodity feature. What sets Semgate apart has to be its correctness guarantees and its explainability.

## 2. Goals and non-goals

### Goals

- **G1. Bounded wrong answers.** The operator sets a target false-hit rate α for each route, where α bounds the share of *served* responses that are unacceptable. Semgate keeps a live upper confidence bound on that rate below α, or stops serving on that route.
- **G2. Every decision is explainable.** Each request ends in Serve, Verify or Miss, with a risk score and, when not served, a `ServeVeto` reason. All of it is exported as metrics, logs and response headers.
- **G3. No cross-tenant or cross-context reuse, by construction.** This is enforced by the shape of the index, not by a filter applied after search.
- **G4. Low overhead.** A miss on a context Semgate has never seen costs one hash. Target decision overhead, excluding the embedding call, is under 1 ms p50 and under 5 ms p99.
- **G5. Drop-in.** Semgate supports the OpenAI Chat Completions and Responses APIs, streaming and non-streaming.

### Non-goals

- **KV cache management, routing or offloading.** llm-d, Dynamo, LMCache and SGLang HiCache already do this.
- **Replaying agent actions.** A response containing tool calls is cacheable only if the route marks those tools as read-only. By default it is not cacheable.
- **Being a vector database.**
- **Prompt compression or rewriting.**

## 3. Request model

### 3.1 Splitting a request into query and context

Semgate canonicalizes each request and splits it into two parts:

- **Query `q`**: the text of the final user message.
- **Context `c`**: everything else that can change what a correct answer looks like.

Only the query is compared semantically. The context must match exactly.

| Context field | In the hard key? | Notes |
|---|---|---|
| Tenant ID | Yes | Taken from authentication, never from the request body |
| Principal scope | Yes | The caller's role, group or data-access scope; granularity is configurable per route |
| Model ID, plus revision when the provider reports one | Yes | |
| Output-shaping parameters | Yes | Response format or JSON schema, stop sequences, reasoning effort, logit bias, and a temperature bucket: `deterministic` (temperature 0) or `sampled` (anything else, including unset) |
| System or developer instructions | Yes | |
| Tool schemas | Yes | Sorted by name before hashing |
| Prior turns, including tool calls and tool results | Yes (default) | Matched exactly; see §3.3 |
| Request time | No | Handled by the freshness guard (§4) |

Every other request field is handled by one of four rules. **Anything Semgate does not recognize stays in the key**, so a new API parameter can never be silently ignored.

| Rule | Fields | Why |
|---|---|---|
| Dropped | `user`, `metadata`, `stream`, `stream_options`, `store`, `service_tier`, `prompt_cache_key`, `prompt_cache_retention`, `safety_identifier` | They cannot change what a correct answer is. `stream` is irrelevant because Semgate can replay any cached response as a stream. |
| Collapsed into the temperature bucket | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed` | A cached sample is a valid answer for any sampled request. |
| Moved to a guard | `max_tokens`, `max_completion_tokens`, `max_output_tokens` | A cached answer is eligible only if its length fits under the new request's limit (`ExceedsOutputLimit`, §4). Hashing the limit would split partitions for no gain. |
| Makes the request not cacheable | See §3.5 | |

### 3.2 Canonicalization and fingerprinting

- Parse the JSON body strictly. A body with duplicate object keys is rejected, because Semgate and the backend might each read a different value for the same key, and an attacker could use that disagreement to get a response cached under the wrong context.
- Serialize it in canonical form ([RFC 8785](https://www.rfc-editor.org/rfc/rfc8785), JSON Canonicalization Scheme): object keys sorted by UTF-16 code units, and numbers formatted as ECMAScript would. Semgate carries its own serializer, tested against the RFC's vectors, so a dependency update cannot change fingerprints.
- Sort the tool list by name, since tool order does not change behavior.
- Normalize text content to Unicode NFC. Whitespace is left as-is, because it matters in code.
- Hash inline images and audio by their bytes. A request that only references media by URL is not cacheable by default, because the content behind a URL can change.
- Compute the fingerprint as `SHA-256("semgate/ctx/v1" ‖ length-prefixed fields)`. The domain tag and version prefix mean that any change to canonicalization invalidates old keys cleanly instead of colliding with them.

The fingerprint selects a **partition**. Each partition holds only entries whose contexts are byte-identical after canonicalization, so tenant isolation follows from the structure of the index.

### 3.3 Why match context exactly instead of embedding the history

Atalar et al. (2026) measured how well embedding similarity of request and history predicts whether reuse is acceptable in multi-turn conversations. On five workloads, the AUC was only 0.62–0.74. Exact matching is the safe default.

The cost is a lower hit rate. Multi-turn hits only happen when histories are identical, which is common in templated pipelines, support flows with fixed opening turns, evaluation harnesses, and agents that ask the same sub-question inside the same context. A learned check for context compatibility, along the lines of the reuse-risk model in Atalar et al., is a candidate opt-in relaxation for later. It will only ship behind the same calibration as the rest of the gate (§6), and only after measuring hit rate by turn index (§14).

### 3.4 Stateful Responses API requests

When a request uses `previous_response_id`, the client does not resend the history. Semgate keeps a bounded map from each response ID it has proxied to a **conversation state**: `H(context fingerprint, query key, output items)`, with item `id` fields removed so that two responses with the same content lead to the same state. The follow-up request's fingerprint includes that state in place of the response ID, which costs time proportional to the new turn only. If Semgate has never seen the referenced response ID, the request is `NotCacheable(UnknownState)`.

### 3.5 Cacheability (stage 0)

A request is not cacheable by default if any of these hold:

- It asks for `n > 1` completions or for logprobs.
- Its final turn is not a user message, or that message has no text.
- It references media by URL only.
- It forces a tool call, or exposes a tool the route has not marked read-only. Tools are allowed when `tool_choice` is `none`, since the model cannot call them.
- It asks for audio output.
- It uses Responses API background mode or a server-side `conversation`.
- It references an unknown `previous_response_id`.
- It carries a bypass header or `Cache-Control: no-store` (checked by the proxy, M1).

## 4. Decision pipeline

The stages are ordered so the expensive work happens as late as possible.

| Stage | Work | Typical cost | Can end with |
|---|---|---|---|
| 0 | Check cacheability and route policy | µs | `NotCacheable`, `Bypass`, `CircuitOpen` |
| 1 | Fingerprint the context and look up its partition | µs | `NoPartition` (no embedding computed) |
| 2 | Embed the query, with a cache keyed by the query hash | ms | |
| 3 | Retrieve the top-k candidates in the partition | sub-ms | `NoCandidate`, `NotYetShared` |
| 4 | Run the hard guards on each candidate | µs | `Stale`, `TimeSensitive`, `ModelRevisionChanged`, `ExceedsOutputLimit`, `Contradiction`, `SuspectedPoison` |
| 5 | Score the calibrated risk | µs | |
| 6 | Route the request with the cost model (§5) | µs | Serve, Verify, or Miss with `RiskAboveThreshold` / `NegativeExpectedValue` |

**Exact-match fast path.** If the normalized query bytes equal a stored query inside the same partition, the request is fully identical to a past request. It still goes through the stage 4 guards, but skips the risk model, much like an HTTP cache hit.

**Hard guards (stage 4).**

- **Freshness.** The entry's age is checked against the route's TTL. Queries that look time-sensitive ("today", "latest", dates, prices) get a shorter TTL or a veto.
- **Contradiction.** This is a cheap structural comparison between the new query and the cached one: different numbers, a flipped negation, different named entities, units or language. SafeCache found that its explicit contradiction check contributed the most to performance in ablations.
- **Poison check.** A deletion-gain test runs against key variants computed at insert time (§7).
- **Model revision.** If the provider reports a model fingerprint (for example `system_fingerprint`) and it differs from the entry's, the entry is vetoed and evicted.
- **Output limit.** If the cached answer is longer than the new request's `max_tokens` (or equivalent), serving it would return more than the client allowed.

**Risk model (stage 5).** The model outputs `r`, the calibrated probability that serving this candidate is unacceptable. Its features are:

- Top-1 cosine similarity, and the margin between the top-1 and top-2 candidates
- Query length ratio, content-word overlap, and overlap of entities and numbers
- Entry age
- The entry's verification history, kept as a Beta posterior over acceptable reuses
- A per-entry learned offset, similar to vCache's per-embedding thresholds
- Partition density

The model is a logistic regression or a small gradient-boosted tree, calibrated with isotonic regression. Coefficients or tree tables are exported so the Rust hot path scores a candidate in microseconds.

## 5. Cost model

For a request and candidate entry, define:

| Symbol | Meaning |
|---|---|
| `S` | Expected saving if the cached response is served: `p_out·Ô + p_in_eff·I + λ·L̂` |
| `Ô` | Expected output tokens (the cached response's own length) |
| `I` | Input tokens |
| `p_in_eff` | Effective input price given the prefix-cache state (warm prefix: roughly the cached-read price) |
| `L̂` | Expected latency saved; `λ` is the operator's value of latency |
| `C` | Cost of serving an unacceptable answer. Set per route as a tier (low, medium, high, never) that maps to a multiple of `S` |
| `V` | Cost of one verifier call |
| `t_pass`, `t_rej` | Verifier's rate of accepting good answers and of rejecting bad ones |

The expected value of each action, relative to a normal miss, is:

```
EV(serve)  = (1 − r)·S − r·C
EV(verify) = −V + (1 − r)·t_pass·S − r·(1 − t_rej)·C
EV(miss)   = 0
```

Semgate picks the action with the highest expected value, with one constraint: Serve is only allowed when `r ≤ τ_α`, the threshold that bounds the false-hit rate (§6). Without verification, that gives a simple rule:

```
serve  ⇔  r < S / (S + C)  and  r ≤ τ_α
```

The α bound always wins. The cost model can only make the gate more conservative, never less.

**Worked example.** Take GPT-6.1 Sol at standard rates ($2 input, $10 output, $0.10 cached input per 1M tokens) and a request with 3,000 input tokens on a warm prefix and a 400-token answer. The money saved by a hit is $0.0003 for input plus $0.0040 for output, so $0.0043, of which 93% comes from output. If the route sets `C = 100·S`, Semgate serves only when `r < 1/101 ≈ 0.0099`. Unless latency has a high value on that route, thresholds will sit around 1% risk.

**Where the warm-prefix signal comes from.**

- **Hosted APIs:** the provider's reported cached-token counts on recent requests with the same fingerprint.
- **Self-hosted:** prefill is costed in GPU-seconds from the token count and a measured prefill rate. If Dynamo 1.6's KV relay, which publishes cache locality and occupancy, or llm-d's prefix-cache index reports the prefix as resident, prefill cost drops to nearly zero and the miss gets cheaper.

## 6. Calibration and guarantees

**Labels.** Sampled pairs of (request, candidate) are labeled acceptable or unacceptable by an LLM judge, with human spot checks. Each route keeps its own labeled set.

**Fitting.** The risk model is fitted on a training split, then calibrated with isotonic regression (pool-adjacent-violators) on a separate calibration split, as SafeCache does.

**Choosing the threshold.** Candidate thresholds are tested from most conservative to most permissive, using fixed-sequence testing as in Learn then Test ([Angelopoulos et al., 2021](https://arxiv.org/abs/2110.01052)). At each threshold, Semgate computes a Clopper–Pearson upper bound on the false-hit rate among served pairs, and stops at the first threshold where that bound exceeds α. This gives a finite-sample guarantee at confidence 1 − δ, **but only when production traffic is exchangeable with the calibration data**. Real traffic drifts, so the online loop below is required, not optional.

**Online monitoring.**

- Semgate shadow-samples a fraction ρ (for example 1%) of Serve decisions. For each, it also calls the model and has the judge compare the two answers asynchronously.
- It keeps a Wilson upper confidence bound on the live false-hit rate over a sliding window for each route.
- If that bound exceeds α, the route's circuit opens (`CircuitOpen`) and nothing is served until the bound recovers or the route is recalibrated.
- The same judgments update each entry's Beta posterior.

**What gets reported.** Expected calibration error (ECE); P-CHR AUC and CRR from [Baral et al. (2026)](https://arxiv.org/abs/2606.19719) for comparing embedding models; and the curve of safe-hit rate against false-hit rate.

## 7. Insert path and poisoning defense

### Admission

- Only completed responses are stored: finish reason `stop`, no error, no content-filter flag, and under a size cap.
- **Private first, shared later.** A new entry is visible only to the principal whose request created it. It becomes visible to the rest of its partition (which already requires the same tenant and scope) only after the verifier has accepted it for requests from at least k = 2 distinct principals. This stops a single attacker from planting a shared entry. Single-user deployments can set k = 1.
- **Precomputed poison checks.** At insert time, Semgate embeds sliding-window deletions of the stored query, following the Deletion Gain method of [Zhang et al. (2026)](https://arxiv.org/abs/2609.35908), and computes that paper's Answer Check signal. At serve time the check is then just vector math. Inserts run asynchronously after the response has been returned, so this work stays off the critical path.

### Eviction

- Each tenant has a capacity limit. Entries are ranked GDSF-style: value is hits × average saving ÷ size, with aging.
- Vetoes can evict entries directly (§8).
- A context change, such as a new system prompt, produces a new fingerprint. The old partition then ages out on its own.
- A purge API removes entries by tenant, partition or entry.

## 8. `ServeVeto`

In the September notes, `ServeVeto` doubled as the eviction reason. It is now the reason for *not serving*. Each variant maps separately to an action on the entry.

```rust
/// Outcome of the gate for one request.
pub enum Decision {
    Serve { entry: EntryId, risk: f32 },
    Verify { entry: EntryId, risk: f32 },
    Miss { veto: ServeVeto },
}

/// Why Semgate did not serve a cached response.
#[non_exhaustive]
pub enum ServeVeto {
    // Before lookup
    NotCacheable(NotCacheableReason),
    Bypass,                 // the client or route policy asked to skip the cache
    StoreRequested,         // a Responses API request with `store` unset or true (§10.1)
    CircuitOpen,            // the live false-hit bound for this route exceeds α
    // Lookup
    NoPartition,            // no entry shares this context fingerprint
    NoCandidate,            // the partition exists, but nothing clears the recall floor
    NotYetShared,           // the best entry is still private to another principal
    // Hard guards
    Stale { age_secs: u64 },
    TimeSensitive,
    ModelRevisionChanged,
    ExceedsOutputLimit { cached_tokens: u32, limit: u32 },
    Contradiction(ContradictionKind),
    SuspectedPoison,
    // Gate
    RiskAboveThreshold { risk: f32, threshold: f32 },
    NegativeExpectedValue,
    VerifierBudgetExhausted,
    VerifierRejected,
}
```

| Veto | Action on the entry |
|---|---|
| `Stale`, `ModelRevisionChanged` | Evict |
| `SuspectedPoison` | Quarantine: evict, and log the key for review |
| `VerifierRejected` | Demote by raising the entry's learned offset; evict after 3 rejections |
| `Contradiction`, `ExceedsOutputLimit`, `RiskAboveThreshold`, `NegativeExpectedValue` | Keep. The new request differed; the entry may still be good. |
| All others | None |

Every veto is exported as a metric label and in the `x-semgate-veto` response header. That makes questions like "why is the hit rate low on this route?" answerable from a dashboard.

## 9. Hot path

- **Stack.** Rust, with `tokio` and `hyper` for the proxy and `tonic` for the `ext_proc` gRPC service.
- **Order of work.** Hashing (µs) → partition lookup in a sharded concurrent map → embedding (ms, the dominant cost, skipped when no partition exists) → scan → guards → risk scoring (µs).
- **Embeddings.** A small encoder runs in-process via ONNX Runtime, or Semgate calls a remote embedding service. Embeddings are cached by the SHA-256 of the normalized query.
- **Memory layout.** Each partition stores its vectors in one contiguous struct-of-arrays matrix, so SIMD dot products scan it quickly. Partitions above a few thousand entries switch to HNSW. The exact scan is implemented as `FlatIndex` in `semgate-core` (M2), and `PartitionedIndex` holds one per context fingerprint. Every search takes exactly one partition key, so the API has no way to search across contexts; property tests check that nothing is ever served across partitions. HNSW is not built yet.
- **Storage.** Entries live in memory, with snapshots to disk. For multi-replica deployments, partitions are sharded by fingerprint with consistent hashing, so each partition lives on exactly one replica.
- **Streaming replay.** Cached responses are stored as final content plus usage, and replayed as SSE chunks when the client asked to stream.
- **Response headers.** `x-semgate-decision` (serve, verify or miss), `x-semgate-veto` and `x-semgate-risk`.
- **Performance targets.** Fingerprinting a 32 KB canonical request well under 100 µs with SHA hardware extensions. Decision overhead, excluding embedding, under 1 ms p50 and 5 ms p99.
- **Measured** (`cargo bench -p semgate-core`, 30.8 KB chat request, 2-vCPU cloud Xeon with SHA extensions, release profile with one codegen unit and thin LTO, December 2026): hashing the canonical context takes 16.7 µs, the same as raw SHA-256 over those bytes (16.4 µs). The full pipeline (strict parse, canonicalization, NFC, RFC 8785 serialization and hashing) takes 82.4 µs. Without the single codegen unit, results moved by 15–20% with unrelated code changes.

## 10. Deployment modes

1. **Standalone proxy (M1).** An OpenAI-compatible server whose upstream is any OpenAI-compatible endpoint: OpenAI, vLLM, SGLang, or an llm-d gateway.
2. **Envoy `ext_proc` filter (M6).** On the request path, a Serve decision returns an `ImmediateResponse`. On a Miss, the request continues to the inference gateway's endpoint picker, and Semgate captures the response body on the response path to insert it. This composes with Envoy AI Gateway and the Gateway API Inference Extension, which use `ext_proc` themselves for model-aware routing.
3. **Integrations to explore.**
   - **vLLM Semantic Router** already has a semantic-cache stage. Semgate's calibrated gate and `ServeVeto` could be offered as a backend for it.
   - **NVIDIA Dynamo 1.6** has a request-classifier hook that could host the decision inside the router, and its KV relay can supply the warm-prefix signal for the cost model.
   - **llm-d's** prefix-cache index can supply the same warm-prefix signal.

### 10.1 The M1 proxy

`semgate-proxy` is the standalone mode. It serves exact repeats only; semantic matching arrives in M2.

- **Routes.** `POST /v1/chat/completions` and `POST /v1/responses` go through the cache. Every other route is forwarded unchanged. `/metrics` serves Prometheus metrics and `/healthz` a liveness check.
- **Callers.** In `passthrough` mode (the default) each distinct client API key is its own tenant, identified by a digest of the key, and the client's own key is forwarded upstream. In `keys` mode, callers must present a configured key that maps to a tenant and scope, and the proxy calls upstream with its own key.
- **Client directives.** `x-semgate-cache: bypass` or `Cache-Control: no-store` skips the cache entirely. `x-semgate-cache: refresh` or `Cache-Control: no-cache` skips serving but stores the new answer.
- **What is stored.** Only answers that finished normally: Chat Completions with one choice, `finish_reason: "stop"`, text content and no tool calls or refusal; Responses with `status: "completed"` and only message (text) and reasoning output items. Token usage must be present, so the output-limit guard always has a length to check. Answers larger than `max_response_bytes` are not stored.
- **What a hit returns.** The stored body, unchanged except for a fresh `id` and timestamp; for the Responses API, also `store: false` and the new request's echoed fields (`metadata`, `temperature` and so on). `usage` keeps the original counts. The tokens saved are reported in `x-semgate-saved-input-tokens` and `x-semgate-saved-output-tokens`, and `x-semgate-decision: serve` marks the hit.
- **The `store` rule.** A Responses API request with `store` unset or `true` is never served (`StoreRequested`). A cached answer would carry an ID the provider never stored, so a later `previous_response_id` call that missed the cache would fail at the provider. Such requests are still recorded, so the same request with `store: false` can be served.
- **Streaming.** On a streamed miss, the proxy forwards upstream events one by one as they complete, while assembling the full answer. For Chat Completions it asks upstream for a usage chunk (`stream_options.include_usage`) and drops that chunk again if the client did not ask for it. The answer is stored before the client's stream closes, so an immediate retry is already a hit. If the client disconnects, the upstream stream is dropped and nothing is stored. A hit on a streaming request is replayed as the event sequence the API would have sent: `chat.completion.chunk` deltas ending in `[DONE]`, or typed Responses events ending in `response.completed`.
- **Verification.** Integration tests run the proxy against an in-process mock upstream. `scripts/smoke.py` checks, with the official OpenAI Python SDK, that hits and replayed streams parse for both APIs; replayed events also pass the SDK's strict schema validation.

## 11. Threat model

| Threat | Mitigation |
|---|---|
| Cross-tenant leakage | Tenant and scope come from authentication and are part of the hard key, so partitions are disjoint. |
| Parser differential | Bodies with duplicate JSON keys are rejected (§3.2), so Semgate and the backend never disagree about which value a request carries. |
| Cache poisoning | Private-first admission with k-principal promotion, the precomputed deletion-gain check, and quarantine (§7). |
| Timing side channel | A hit returns faster, so inside a shared partition a principal could probe whether someone else asked a question. [Gu et al. (2025)](https://arxiv.org/abs/2502.07776) showed the same problem with provider prompt caches. Mitigations: per-principal partitions on sensitive routes, an optional latency floor on served responses, and k-principal promotion. |
| Stale or unsafe answers | Freshness TTLs, time-sensitivity detection, and the circuit breaker. |
| Stored prompts at rest | Encryption at rest, retention TTLs, and the purge API. |

## 12. Evaluation plan

**Baselines.** No cache; exact-match only; a fixed cosine threshold (GPTCache-style); vCache; ContextCache for multi-turn traffic; and SafeCache, if its code is released.

**Workloads.**

- **Single-turn:** vCache's SemBenchmark datasets on Hugging Face (LmArena, Classification and SearchQueries).
- **Multi-turn:** SocraTeach and Taskmaster-3, as used by Atalar et al. (2026).
- **Adversarial:** SafeCache's CacheAttack stress test, and the three poisoning attack classes from Zhang et al. (2026).
- **Cost:** replays priced with GPT-6.1 Sol rates, and against a self-hosted vLLM backend measured in GPU-seconds.

**Metrics.** Safe-hit rate; false-hit rate with a 95% upper bound; P-CHR AUC, CRR and ECE; dollars and GPU-seconds saved after subtracting embedding and verifier costs; decision latency at p50 and p99; verifier call rate.

**Ablations.** Embedded history instead of an exact fingerprint; two-way gate (no Verify tier); no cost model; no admission control; no contradiction guard.

**Offline harness (in `semgate_core::eval`).** Queries are replayed in arrival order, each embedded once and searched only within its own partition (an optional `partition` field in the JSONL, standing in for the context fingerprint). A served answer counts as correct when it was stored for a query of the same class, which is the convention SemBenchmark uses. Every miss is inserted, as a cache would after calling the model. `sweep` repeats the replay at several thresholds on the same vectors. `pick_threshold` keeps the point with the most safe hits among those whose one-sided Wilson upper bound on the false-hit rate is within the target, and returns nothing when the data cannot show that bound. That outcome is common on small samples: 0 false hits out of 3 served still leaves a 95% bound of about 47%. The same rule, applied per partition and with a calibrated risk score in place of raw similarity, is the threshold selection of M3.

### 12.1 Running without a GPU

Semgate's own work (hashing, vector search, guards, risk scoring) runs on a CPU. A GPU is only ever needed to run an LLM, and every milestone has a CPU-only substitute:

| Need | CPU-only substitute |
|---|---|
| Backend for proxy tests and CI (M1 onward) | [llm-d inference simulator](https://llm-d.ai/docs/architecture/Components/inference-sim), a drop-in stand-in for vLLM's HTTP API that returns simulated responses with realistic timing |
| Query embeddings (M2) | [`fastembed`](https://crates.io/crates/fastembed) (ONNX Runtime, quantized weights) with a small encoder such as all-MiniLM-L6-v2 |
| Single-turn evaluation (M2–M3) | Offline replay of vCache's SemBenchmark datasets, which ship prompts, responses, embeddings and class labels, so no LLM calls are needed |
| Warm-prefix signal and KV-aware routing (M4, M6) | [NVIDIA Dynamo mocker](https://docs.nvidia.com/dynamo/dev/user-guides/testing/mocker), which simulates block-based KV caching, prefix caching, prefill and decode timing, and publishes KV events |
| Judge labels for multi-turn evaluation (M3) | A cheap hosted API, or a small quantized judge on CPU (free but slow) |

Self-hosted savings measured against the simulators are simulated, not measured, and are reported that way. Hosted-API savings are computed from real prices. One real GPU measurement for the final write-up can come from a few rented GPU-hours. CI runs entirely on GitHub's CPU runners.

## 13. Milestones

| Milestone | Deliverable | Done when |
|---|---|---|
| M0 | Rust workspace (`semgate-core`, `semgate-proxy`), canonicalization and fingerprinting, CI on Linux and Windows | Property tests pass: the key is stable under field reordering and changes whenever any hard-key field changes |
| M1 | Exact-match cache behind the proxy, `ServeVeto` plumbing, Prometheus metrics, SSE replay | Exact repeats are served end to end against the llm-d simulator and a hosted OpenAI-compatible API |
| M2 | Embeddings, per-partition scan and HNSW, fixed-threshold baseline, evaluation harness | Baseline numbers on SemBenchmark |
| M3 | Risk model, isotonic calibration, fixed-sequence threshold selection, shadow sampling, circuit breaker | False-hit upper bound ≤ α on held-out data |
| M4 | Verify tier and cost model with provider pricing and the warm-prefix signal | Net savings reported after verifier cost |
| M5 | Admission control and poisoning defenses | Adversarial evaluation results |
| M6 | Envoy `ext_proc` mode | Demo in front of llm-d (simulated backends), with a results write-up |

## 14. Open questions

- **Which verifier?** A small cross-encoder trained on answer acceptability, or a small instruction-tuned model acting as judge. This is a trade-off between cost and recall.
- **Is exact history too strict for agent traffic,** where most turns differ? Measure hit rate by turn index before relaxing it.
- **How should operators express `C`, the cost of a wrong answer?** Tiers (low, medium, high, never) are easier to set than a dollar figure, but the mapping from tier to a multiple of `S` needs tuning.
- **Cross-model reuse.** Should a stronger model's cached answer be servable to a request for a weaker model? This would be an opt-in relaxation of the model key.

## 15. References

- Schroeder et al. *vCache: Verified Semantic Prompt Caching.* ICLR 2026. [arXiv 2502.03771](https://arxiv.org/abs/2502.03771)
- Pan et al. *Beyond Query Similarity: Safety-Conditioned Cache Routing for LLM Response Reuse* (SafeCache). 2026. [arXiv 2611.10418](https://arxiv.org/abs/2611.10418)
- Atalar, Beyene, Liu, Joe-Wong. *Multi-Turn Semantic Caching for Low-Cost LLM Serving.* 2026. [arXiv 2611.01077](https://arxiv.org/abs/2611.01077)
- Zhang et al. *Similarity Is Not Validity: Defending LLM Semantic Caches Against Poisoning.* 2026. [arXiv 2609.35908](https://arxiv.org/abs/2609.35908)
- Baral et al. *Closing the Calibration Gap in Semantic Caching.* 2026. [arXiv 2606.19719](https://arxiv.org/abs/2606.19719)
- Yan et al. *ContextCache: Context-Aware Semantic Cache for Multi-Turn Queries in Large Language Models.* VLDB 2025 demo. [arXiv 2506.22791](https://arxiv.org/abs/2506.22791)
- Gu et al. *Auditing Prompt Caching in Language Model APIs.* ICML 2025. [arXiv 2502.07776](https://arxiv.org/abs/2502.07776)
- Angelopoulos et al. *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control.* [arXiv 2110.01052](https://arxiv.org/abs/2110.01052)
- OpenAI. *Prompt caching guide.* [developers.openai.com](https://developers.openai.com/api/docs/guides/prompt-caching)
