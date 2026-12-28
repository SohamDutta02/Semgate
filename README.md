# Semgate

<p align="center">
  <img src="docs/figures/hero-overview.svg" alt="Semgate overview: exact context fingerprinting, enumerated miss reasons, an OpenAI-compatible proxy for Chat Completions and Responses, and a planned calibrated serve/verify/miss gate" width="100%"/>
</p>

Semgate is a response cache for LLM serving. For each request it decides whether a stored answer can be returned instead of calling the model, and every time it says no it records an enumerated reason (`ServeVeto`). It is written in Rust and runs as an OpenAI-compatible proxy in front of any OpenAI-compatible server: OpenAI, vLLM, SGLang or an llm-d gateway. Requests are keyed by a SHA-256 fingerprint of everything except the user's final question: tenant, access scope, model, system prompt, tools and every earlier turn, serialized with an in-repo [RFC 8785](https://www.rfc-editor.org/rfc/rfc8785) canonicalizer. Two requests share cache entries only if those bytes are identical, so cross-tenant and cross-context reuse cannot happen by construction. Fingerprinting a 30.8 KB request takes 82 µs end to end, of which hashing is 16.7 µs.

> **Status — read first:** Milestones M0 and M1 are shipped: canonicalization, fingerprinting, and a proxy that serves **exact** repeats. Semantic matching (serving a stored answer to a *similar* question), calibration, the verifier and the poisoning defenses are designed in [docs/DESIGN.md](docs/DESIGN.md) but not built, so **there are no hit-rate, false-hit-rate or cost-saving numbers yet**. The proxy has been tested against an in-process mock upstream and the official OpenAI Python SDK, not against a provider under production traffic. Benchmark timings come from one 2-vCPU cloud VM.

---

## Try It in a Minute

Nothing to install beyond Rust (and Python for the SDK check): no GPU, no Docker, no API key. The same commands work in PowerShell.

```sh
# terminal 1: a deterministic mock OpenAI-compatible upstream on 127.0.0.1:8001
cargo run --release -p semgate-proxy --example mock_upstream

# terminal 2: the proxy on 127.0.0.1:8080, in front of it
cargo run --release -p semgate-proxy -- --upstream http://127.0.0.1:8001

# terminal 3: each flow twice, through the official OpenAI SDK
pip install openai
python scripts/smoke.py
```

```text
PASS  chat              miss then serve
PASS  chat stream       miss then serve
PASS  responses         miss then serve
PASS  responses stream  miss then serve
all checks passed
```

The headers tell the story. With `curl` (bash), the same request twice, then one that cannot be cached:

```text
$ curl -si localhost:8080/v1/chat/completions -H "content-type: application/json" \
    -d '{"model":"mock-model","messages":[{"role":"user","content":"How do I reset my password?"}]}'
x-semgate-decision: miss
x-semgate-veto: no_partition

$ # same request again
x-semgate-decision: serve
x-semgate-saved-input-tokens: 9
x-semgate-saved-output-tokens: 16

$ # with "n": 2
x-semgate-decision: miss
x-semgate-veto: not_cacheable:multiple_choices
```

To put it in front of a real server, pass `--upstream https://api.openai.com` (or your vLLM, SGLang or llm-d address), or copy [`semgate.example.toml`](semgate.example.toml) for cache limits, read-only tools and `keys` auth mode, where each client key maps to a tenant and scope.

---

## What M1 Does

### 1. Bind the Context, Not Just the Question

<p align="center">
  <img src="docs/figures/fingerprint-anatomy.svg" alt="Anatomy of a fingerprint on tests/golden/chat_basic.json: each field is context, query, temperature bucket, output-limit guard or dropped; the hashed fields and the resulting context fingerprint and query key" width="100%"/>
</p>

Every top-level field of a request is handled by exactly one rule. It stays in the context, becomes the query, collapses into a temperature bucket (`deterministic` or `sampled`), moves to the output-limit guard, or is dropped (`user`, `metadata`, `stream`, `store` and similar). **Fields Semgate does not recognize stay in the key**, so a new API parameter can make the cache stricter than necessary but never silently ignored. Bodies with duplicate JSON keys are refused, because Semgate and the upstream might read different values from them. Equivalent spellings share a key: key order, whitespace, escapes, Unicode NFC and NFD, string content and text parts, Responses string and item input. This is checked by property tests over generated requests and pinned by [golden fingerprints](crates/semgate-core/tests/golden). The figure shows a real one.

### 2. Every Miss Explains Itself

<p align="center">
  <img src="docs/figures/veto-ledger.svg" alt="ServeVeto ledger: 17 veto reasons grouped by stage, 8 produced by shipping code today and the rest marked with the milestone that adds them" width="100%"/>
</p>

Each cacheable reply carries `x-semgate-decision` (`serve` or `miss`) and, on a miss, `x-semgate-veto`. The same labels feed `semgate_requests_total{api, decision, veto}` at `/metrics`. A low hit rate on a route can then be traced to a cause: unseen contexts (`no_partition`), new questions in a known context (`no_candidate`), stale entries, model revision changes, output limits, or requests that can never be cached (16 `not_cacheable` reasons, such as media by URL or a forced tool call). The ledger is generated from `decision.rs`. Which vetoes are marked live is read from the code that produces them.

### 3. A Drop-in Proxy That Keeps Streams Intact

<p align="center">
  <img src="docs/figures/request-flow.svg" alt="M1 request flow: authenticate, canonicalize, fingerprint, exact lookup, then serve on a hit or forward and store on a miss; the planned semantic gate is shown as a dashed band" width="100%"/>
</p>

- **Both APIs, streamed or not.** `/v1/chat/completions` and `/v1/responses` go through the cache. Every other route passes through unchanged.
- **Misses.** Upstream events are forwarded one by one as they complete, while the answer is assembled. The answer is stored *before* the client's stream closes, so an immediate retry is already a hit. For Chat Completions the proxy asks upstream for a usage chunk and drops it again if the client did not ask for one.
- **Hits.** The stored body is returned with a fresh `id` and timestamp and the original `usage`. A streaming request gets the stored answer replayed as the events the API would have sent. Replayed events pass the OpenAI SDK's strict schema validation.
- **What is stored.** Only answers that finished normally: one choice, `finish_reason: "stop"`, text content and token usage. Tool calls, refusals, truncated answers and larger-than-limit bodies are never stored.
- **Responses API state.** A Responses request is served only with `store: false`. A cached answer carries an ID the provider never stored, so a later `previous_response_id` call that missed the cache would fail at the provider. Follow-ups that use `previous_response_id` are fingerprinted through a content digest of the earlier turn.
- **Callers and opt-outs.** By default each client API key is its own tenant (`passthrough` mode). Clients can skip the cache per request with `Cache-Control: no-store` or `x-semgate-cache: bypass`, or skip serving but store the new answer with `refresh`.

Details: [DESIGN.md §10.1](docs/DESIGN.md#101-the-m1-proxy).

---

## How It Compares

The usual semantic cache embeds the prompt and serves a stored answer when cosine similarity clears a threshold. Semgate's goal is not a higher hit rate. It aims for hits that are bounded and explained.

| Dimension | Typical embed-and-threshold cache | Semgate today (M1) | Semgate design (M2–M4) |
|---|---|---|---|
| What decides a hit | Similarity of the prompt (often with history) against one threshold | Byte-identical canonical context **and** question | Calibrated risk per candidate, under a false-hit bound α |
| Earlier turns | Usually embedded together with the prompt | Hashed: must match exactly | Exact by default; learned relaxation only behind calibration |
| Tenant isolation | Typically a metadata filter on the vector search | Separate partitions by construction | Same |
| Why a request missed | Varies; often just hit or miss | Enumerated `ServeVeto` on every reply and metric | Same, plus the risk score |
| Unknown request fields | Often outside the key | Kept in the key | Same |
| **Where they win today** | Serve paraphrased questions now, on mature vector stores | **Exact repeats only**: a paraphrase misses | Not built yet |

---

## Measured Numbers

| Quantity | Value | Evidence |
|---|---|---|
| Fingerprint, full pipeline (strict parse, canonicalize, NFC, RFC 8785, SHA-256), 30.8 KB chat request | **82.4 µs** (356 MiB/s) | `cargo bench -p semgate-core`, release profile, 2-vCPU Xeon VM |
| Hashing alone, same request | **16.7 µs** (raw SHA-256 of the same bytes: 16.4 µs) | Same benchmark |
| RFC 8785 conformance | All 24 RFC number vectors plus the RFC's string and sorting vectors; 2,000 random documents byte-identical to `serde_json_canonicalizer` | `crates/semgate-core/tests/jcs.rs` |
| Fingerprint properties | 4 properties × 512 generated requests (spelling invariance, sensitivity to every context field) | `crates/semgate-core/tests/fingerprint.rs` |
| Golden fingerprints | 11 recorded requests, including 4 that must not be cacheable | `crates/semgate-core/tests/golden/` |
| Proxy end to end | 15 tests against an in-process mock upstream; 10 of 10 repeated runs stable | `crates/semgate-proxy/tests/proxy.rs` |
| OpenAI SDK compatibility | Chat and Responses, JSON and streamed: miss then serve with identical answers; served bodies and replayed events pass the SDK's strict schema validation | `scripts/smoke.py --strict` (CI job) |
| Whole suite | 95 tests on Linux and Windows | `cargo test --workspace`, GitHub Actions |

---

## Verification Stack & What the Checks Caught

<p align="center">
  <img src="docs/figures/evidence-stack.svg" alt="Seven verification layers from unit tests to CI, below an explicit boundary: semantic matching, calibration, verifier and poisoning defenses are not built and have no measurements" width="100%"/>
</p>

- **Stream-close race (M1).** On a streamed miss, the proxy first closed the client's stream and only then stored the answer, so a client retrying the instant its stream ended could miss the cache. Found in review after the tests passed. The answer is now stored before the stream closes.
- **Fixture drift (M1).** Validating replayed Responses events against the OpenAI SDK's own types (`openai` 3.63.0) showed that the mock upstream omitted the newer `usage.input_tokens_details.cache_write_tokens` field. The fixture now matches the current API.
- **Mutation spot-check (M0).** Disabling Unicode normalization makes three tests fail: two equivalence tests and the golden fingerprint for a request written in decomposed Unicode.
- **Benchmark drift (this README).** After M1, the full pipeline looked 15–20% slower although the hot path barely changed. Measured against the M0 commit, the cause was how the compiler split the crate into code-generation units, not the code. The release profile now uses one codegen unit and thin LTO; both commits measure 82–84 µs.

---

## Limits

- **Exact repeats only.** A paraphrased question misses (`no_candidate`) until M2.
- **Exact history.** A multi-turn request hits only if every earlier turn is byte-identical after canonicalization, so agent traffic will see few hits before M2+.
- **In-memory, per process.** The cache is lost on restart and not shared between replicas. The design shards partitions by fingerprint across replicas (DESIGN.md §9).
- **Global capacity.** Eviction is least-recently-used across all tenants. Per-tenant budgets come later (DESIGN.md §7).
- **Responses API.** Served only for `store: false` requests.
- **Not stored.** Tool calls, refusals, truncated answers, built-in tool output and multiple choices.
- **Timing side channel.** A hit returns faster than a miss, so within one tenant and scope a caller can infer that someone asked the same question (DESIGN.md §11).
- **Measurements.** One VM for benchmarks, no load test of the proxy yet, and no runs against a hosted provider recorded here.

---

## Roadmap

| Milestone | Scope |
|---|---|
| M0 ✅ | Rust workspace, request canonicalization and context fingerprinting, with property tests |
| M1 ✅ | OpenAI-compatible proxy with an exact-match cache, `ServeVeto` plumbing, metrics and streaming replay |
| M2 🚧 | In progress: `Embedder` trait, `HashingEmbedder`, `FlatIndex`, `PartitionedIndex` (search limited to one context, with property tests), the fixed-threshold baseline and a partition-aware offline replay with a threshold sweep have landed. Remaining: embeddings on the CPU, wiring semantic lookup into the proxy, and replaying vCache SemBenchmark |
| M3 | Calibrated risk model, threshold selection with a false-hit bound, shadow sampling and a circuit breaker |
| M4 | Verify tier, and a cost model that uses provider pricing and a warm-prefix signal |
| M5 | Admission control, poisoning defenses and adversarial evaluation |
| M6 | Envoy `ext_proc` mode, a demo in front of llm-d, and a results write-up |

---

## Building, Docs & Figures

```sh
cargo test --workspace          # unit, property, RFC 8785, golden and end-to-end tests
cargo bench -p semgate-core     # fingerprinting cost
cargo run -p semgate-core --example fingerprint -- chat request.json   # inspect one request's key
cargo run -p semgate-core --example replay      # baseline hit rate vs false-hit rate per threshold
```

- **[docs/DESIGN.md](docs/DESIGN.md)**: the full design, covering the request model (§3), decision pipeline (§4), cost model (§5), calibration and guarantees (§6), insert path and poisoning defense (§7), `ServeVeto` (§8), hot path (§9), deployment modes and the M1 proxy (§10), threat model (§11), evaluation plan and running without a GPU (§12), and milestones (§13).
- **Figures.** Every SVG here is generated by [`docs/figures/gen_figures.py`](docs/figures/gen_figures.py). Counts are read from the source: veto lists, which vetoes are live, test counts, golden cases and the example fingerprint. Measured timings live in [`docs/figures/data.json`](docs/figures/data.json) with their provenance. CI runs `gen_figures.py --check`, so a figure that disagrees with the code fails the build.
- **[`semgate.example.toml`](semgate.example.toml)**: every proxy setting with its default. **[`scripts/smoke.py`](scripts/smoke.py)**: the SDK check above, usable against any upstream.

| Crate | Contents |
|---|---|
| `semgate-core` | Strict parsing, canonicalization, RFC 8785 serialization, fingerprints, `Decision` and `ServeVeto`, the exact-match store, conversation states, response admission, stream assembly and replay |
| `semgate-proxy` | The OpenAI-compatible proxy (auth modes, cache directives, streaming tee, Prometheus metrics) and the mock upstream example |

## Related Work

- vCache: verified semantic prompt caching with per-embedding thresholds ([arXiv 2502.03771](https://arxiv.org/abs/2502.03771), ICLR 2026)
- SafeCache: safety-conditioned cache routing ([arXiv 2611.10418](https://arxiv.org/abs/2611.10418))
- Multi-turn semantic caching ([arXiv 2611.01077](https://arxiv.org/abs/2611.01077))
- Defending semantic caches against poisoning ([arXiv 2609.35908](https://arxiv.org/abs/2609.35908))
- Closing the calibration gap in semantic caching ([arXiv 2606.19719](https://arxiv.org/abs/2606.19719))
- ContextCache: context-aware semantic caching for multi-turn queries ([arXiv 2506.22791](https://arxiv.org/abs/2506.22791))
- GPTCache ([GitHub](https://github.com/zilliztech/GPTCache)) and vLLM Semantic Router ([GitHub](https://github.com/vllm-project/semantic-router))

## License

[MIT](LICENSE)
