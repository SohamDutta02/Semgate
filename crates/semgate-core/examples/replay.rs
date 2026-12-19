//! Sweep the fixed-threshold baseline over a labeled query file.
//!
//! ```text
//! cargo run -p semgate-core --example replay
//! cargo run -p semgate-core --example replay -- path/to/queries.jsonl
//! cargo run -p semgate-core --example replay -- --target 0.10
//! ```
//!
//! Each line is `{"text": "...", "class": N}`; a served answer is correct
//! when it was stored for a query of the same class. The bundled file is a
//! small synthetic set of support questions, including near-misses such as
//! "opened" vs "unopened" returns. It uses the lexical `HashingEmbedder`, so
//! the numbers show the shape of the trade-off, not production quality.

use std::process::ExitCode;

use semgate_core::HashingEmbedder;
use semgate_core::eval::{LabeledQuery, embed_all, pick_threshold, sweep};
use serde_json::Value;

const THRESHOLDS: [f32; 7] = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
/// One-sided 95% normal quantile.
const Z: f64 = 1.645;

fn main() -> ExitCode {
    let mut path = format!(
        "{}/examples/data/synthetic_paraphrases.jsonl",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut target = 0.05_f64;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--target" {
            match args.next().and_then(|v| v.parse::<f64>().ok()) {
                Some(t) if (0.0..=1.0).contains(&t) => target = t,
                _ => {
                    eprintln!("--target needs a rate between 0 and 1, such as 0.05");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            path = arg;
        }
    }
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut queries = Vec::new();
    for (n, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let parsed: Option<LabeledQuery> = serde_json::from_str::<Value>(line)
            .ok()
            .and_then(|v| Some(LabeledQuery::new(v["text"].as_str()?, v["class"].as_u64()?)));
        match parsed {
            Some(q) => queries.push(q),
            None => {
                eprintln!("{path}:{}: expected {{\"text\": ..., \"class\": N}}", n + 1);
                return ExitCode::FAILURE;
            }
        }
    }

    let dims = 512;
    let vectors = match embed_all(&HashingEmbedder::new(dims), &queries) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("embedding failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("{} queries from {path}", queries.len());
    println!("threshold  hit rate  safe hits  false-hit rate  95% upper bound");
    let points = sweep(dims, &THRESHOLDS, &queries, &vectors);
    for &(t, tally) in &points {
        println!(
            "{t:>9.2}  {:>8.1}%  {:>9}  {:>13.1}%  {:>14.1}%",
            100.0 * tally.hit_rate(),
            tally.safe_hits(),
            100.0 * tally.false_hit_rate(),
            100.0 * tally.false_hit_upper(Z),
        );
    }
    match pick_threshold(&points, target, Z) {
        Some((t, tally)) => println!(
            "pick: {t:.2} serves {} safe hits with a 95% false-hit bound of {:.1}% (target {:.1}%)",
            tally.safe_hits(),
            100.0 * tally.false_hit_upper(Z),
            100.0 * target,
        ),
        None => println!(
            "pick: none; no threshold shows a 95% false-hit bound within {:.1}% on {} queries, so more labeled data is needed",
            100.0 * target,
            queries.len(),
        ),
    }
    ExitCode::SUCCESS
}
