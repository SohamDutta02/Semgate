# Semgate

**Verified response reuse for LLM serving.**

Semgate sits in front of an LLM endpoint. For each request it decides whether a stored response can be returned instead of calling the model. When the answer is no, it records exactly why.

> **Status: early development.** Milestones M0 and M1 are implemented: a working OpenAI-compatible proxy that serves *exact* repeats from cache. Semantic matching arrives in M2.
> The full design is in [`docs/DESIGN.md`](docs/DESIGN.md), and the milestone plan is at the end of it. Nothing in Semgate needs a GPU (see §12.1).

## Why this exists

Reusing *input* work is now a default feature of serving stacks:

- Hosted APIs discount repeated prompt prefixes automatically. On OpenAI's GPT-5.6 and later models, cached reads cost 5–10% of the normal input rate depending on the model, and 30-minute cache writes cost 1.25× ([OpenAI docs](https://developers.openai.com/api/docs/guides/prompt-caching)).
- Self-hosted stacks route requests by KV locality and session: llm-d 1.0, NVIDIA Dynamo 1.6, vLLM's KV offloading connectors and SGLang HiCache.

Prefix caching still generates every output token. Output tokens cost several times more than input tokens (GPT-6.1 Sol lists $2 input and $10 output per 1M tokens), and decoding dominates latency. A semantic cache skips both. That is only worth doing if wrong answers are rare, bounded and explainable.

Most LLM gateways already ship a semantic cache that embeds the prompt and serves a stored answer when cosine similarity clears a threshold. Recent work shows that similarity alone does not make a cached answer valid:

- In multi-turn chats, the similarity of the request and history predicts poorly whether reuse is acceptable (AUC 0.62–0.74) ([Atalar et al., 2026](https://arxiv.org/abs/2611.01077)).
- Safety-relevant conditions such as authorization, tool state, freshness and privacy scope have to be checked separately from retrieval ([SafeCache, 2026](https://arxiv.org/abs/2611.10418)).
- An attacker can poison a semantic cache with a near-paraphrase of a common question ([Zhang et al., 2026](https://arxiv.org/abs/2609.35908)).

Semgate is designed around these findings.

## The design at a glance

| Idea | What it means |
|---|---|
| **Exact context binding** | Everything except the user's latest question is canonicalized and hashed with SHA-256: tenant, access scope, model, decoding parameters, system prompt, tool schemas, tool results and prior turns. Semantic matching only runs inside a partition of identical contexts, so a cross-tenant or cross-context hit cannot happen. |
| **Calibrated three-way gate** | Each candidate gets a calibrated probability that reusing it would be unacceptable. The gate then returns **Serve**, **Verify** (a cheap check by a small model) or **Miss**. |
| **Cost-aware thresholds** | The serve threshold weighs the expected saving against the cost of a wrong answer, under a hard cap on the false-hit rate. When the backend's prefix cache is warm, a miss is cheap, so the bar for serving rises. |
| **`ServeVeto`** | Every decision not to serve carries an enumerated reason, such as stale, contradiction, suspected poison, risk above threshold or circuit open. Each reason maps to an action on the cache entry: keep, demote or evict. |
| **Rust hot path** | Semgate hashes the context first and only embeds the query if a matching partition exists. Small partitions are scanned with SIMD; large ones use HNSW. The target decision overhead, excluding the embedding call, is under 1 ms p50. |
| **Plugin, not gateway** | Semgate runs as an OpenAI-compatible proxy, or as an Envoy `ext_proc` filter in front of an inference gateway such as llm-d or the Gateway API Inference Extension. |

```mermaid
flowchart LR
    C[Client request] --> F[Fingerprint context<br/>SHA-256]
    F -->|no partition| M[Miss]
    F -->|partition exists| E[Embed query]
    E --> K[Top-k candidates]
    K --> G[Hard guards<br/>freshness · contradiction · poison]
    G --> R[Calibrated risk<br/>+ cost model]
    R -->|low risk| S[Serve cached response]
    R -->|uncertain| V[Verify with small model]
    R -->|high risk| M
    V -->|accept| S
    V -->|reject| M
    M --> B[LLM backend]
    B --> A[Admission and insert]
```

## Quick start

Requires a recent stable Rust toolchain (edition 2024). Works the same on Linux, macOS and Windows, with no GPU, Docker or API key.

```sh
# 1. A deterministic mock OpenAI-compatible upstream on 127.0.0.1:8001
cargo run -p semgate-proxy --example mock_upstream

# 2. The proxy on 127.0.0.1:8080, in front of it
cargo run -p semgate-proxy -- --upstream http://127.0.0.1:8001

# 3. Ask the same question twice
curl -si http://127.0.0.1:8080/v1/chat/completions -H "content-type: application/json" \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"How do I reset my password?"}]}'
```

The first reply carries `x-semgate-decision: miss` and `x-semgate-veto: no_partition`; the second carries `x-semgate-decision: serve` and the tokens it saved. Point any OpenAI SDK at `http://127.0.0.1:8080/v1` instead of curl, or point the proxy at a real upstream (the llm-d inference simulator, vLLM, SGLang or a hosted API). `scripts/smoke.py` checks the whole flow with the official OpenAI Python SDK.

For anything beyond the defaults, copy [`semgate.example.toml`](semgate.example.toml) and run `semgate-proxy --config semgate.toml`. It covers the cache limits, read-only tools, and `keys` auth mode, where each client key maps to a tenant and scope.

What the proxy does on a miss, a hit and a stream, and which answers it stores, is described in [DESIGN.md §10.1](docs/DESIGN.md#101-the-m1-proxy). Clients can opt out per request with `Cache-Control: no-store` or `x-semgate-cache: bypass`. Metrics are at `/metrics`.

## Building and testing

```sh
cargo test --workspace          # unit, property, RFC 8785 and golden tests
cargo bench -p semgate-core     # fingerprinting cost for a ~31 KB request
```

Fingerprint a request body from a file or standard input:

```sh
cargo run -p semgate-core --example fingerprint -- chat request.json --tenant acme --scope support
```

It prints the context fingerprint, the query key, the extracted question and the canonical context, or the reason the request is not cacheable.

| Crate | Contents |
|---|---|
| `semgate-core` | Strict parsing, request canonicalization, RFC 8785 serialization, context fingerprints, `Decision` and `ServeVeto` |
| `semgate-core` (M1 additions) | In-memory exact-match store with TTL, LRU and model-revision guards; conversation states for `previous_response_id`; response admission, stream assembly and replay |
| `semgate-proxy` | The OpenAI-compatible proxy: auth modes, cache directives, streaming tee, Prometheus metrics; plus a mock upstream example |

## Roadmap

| Milestone | Scope |
|---|---|
| M0 ✅ | Rust workspace, request canonicalization and context fingerprinting, with property tests |
| M1 ✅ | OpenAI-compatible proxy with an exact-match cache, `ServeVeto` plumbing, metrics and streaming replay |
| M2 | Embeddings, per-partition retrieval, a fixed-threshold baseline and an evaluation harness |
| M3 | Calibrated risk model, threshold selection with a false-hit bound, shadow sampling and a circuit breaker |
| M4 | Verify tier, and a cost model that uses provider pricing and a warm-prefix signal |
| M5 | Admission control, poisoning defenses and adversarial evaluation |
| M6 | Envoy `ext_proc` mode, a demo in front of llm-d, and a results write-up |

## Related work

- vCache: verified semantic prompt caching with per-embedding thresholds ([arXiv 2502.03771](https://arxiv.org/abs/2502.03771), ICLR 2026)
- SafeCache: safety-conditioned cache routing ([arXiv 2611.10418](https://arxiv.org/abs/2611.10418))
- Multi-turn semantic caching ([arXiv 2611.01077](https://arxiv.org/abs/2611.01077))
- Defending semantic caches against poisoning ([arXiv 2609.35908](https://arxiv.org/abs/2609.35908))
- Closing the calibration gap in semantic caching ([arXiv 2606.19719](https://arxiv.org/abs/2606.19719))
- ContextCache: context-aware semantic caching for multi-turn queries ([arXiv 2506.22791](https://arxiv.org/abs/2506.22791))
- GPTCache ([GitHub](https://github.com/zilliztech/GPTCache)) and vLLM Semantic Router ([GitHub](https://github.com/vllm-project/semantic-router))

## License

[MIT](LICENSE)
