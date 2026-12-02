//! Cost of fingerprinting a realistic ~32 KiB chat request.
//!
//! Run with `cargo bench -p semgate-core`. The design target (DESIGN.md §9) is
//! well under 100 µs for the hashing itself; the full pipeline also parses
//! and canonicalizes the body.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use semgate_core::{
    Api, Auth, NoConversationState, RoutePolicy, canonicalize, fingerprint, fingerprint_request,
};
use serde_json::json;
use sha2::{Digest, Sha256};

/// A support-bot conversation of roughly 32 KiB: a long system prompt,
/// a dozen turns and two tool definitions.
fn request_body() -> Vec<u8> {
    let paragraph = "Our refund policy allows returns within 30 days of delivery for unused items \
        in their original packaging. Digital goods are refundable within 14 days if not downloaded. \
        Shipping fees are non-refundable except when the item arrived damaged or was not as described. ";
    let system = paragraph.repeat(64);
    let mut messages = vec![json!({"role": "system", "content": system})];
    for turn in 0..12 {
        messages.push(
            json!({"role": "user", "content": format!("Question {turn}: {}", &paragraph[..200])}),
        );
        messages.push(json!({"role": "assistant", "content": format!("Answer {turn}: {}", paragraph.repeat(3))}));
    }
    messages.push(json!({"role": "user", "content": "Can I return an opened item?"}));
    let tool = |name: &str| {
        json!({"type": "function", "function": {"name": name, "description": paragraph,
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}})
    };
    let body = json!({
        "model": "gpt-6.1-sol",
        "messages": messages,
        "tools": [tool("lookup_order"), tool("search_docs")],
        "temperature": 0.7,
        "max_tokens": 512,
    });
    serde_json::to_vec(&body).expect("serializes")
}

fn bench(c: &mut Criterion) {
    let body = request_body();
    let auth = Auth::new("acme", "support");
    let policy = RoutePolicy::with_read_only_tools(["lookup_order", "search_docs"]);

    let mut group = c.benchmark_group("fingerprint");
    group.throughput(Throughput::Bytes(body.len() as u64));

    group.bench_function("full_pipeline_32k", |b| {
        b.iter(|| {
            fingerprint_request(
                Api::ChatCompletions,
                &auth,
                black_box(&body),
                &policy,
                &NoConversationState,
            )
            .expect("cacheable")
        })
    });

    let canonical = canonicalize(Api::ChatCompletions, &body, &policy, &NoConversationState)
        .expect("cacheable");
    group.bench_function("hash_only_32k", |b| {
        b.iter(|| fingerprint(&auth, black_box(&canonical)))
    });

    group.bench_function("sha256_baseline_32k", |b| {
        b.iter(|| Sha256::digest(black_box(&body)))
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
