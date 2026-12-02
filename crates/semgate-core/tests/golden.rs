//! Golden fingerprints.
//!
//! Each `tests/golden/<case>.json` describes a request; `<case>.expected`
//! holds its fingerprint (or the reason it is not cacheable). Any change to
//! canonicalization that alters a fingerprint fails here, which forces a
//! deliberate decision: either fix the change, or bump the domain version in
//! `fingerprint.rs` and re-bless.
//!
//! Re-bless after an intended change:
//!
//! ```text
//! SEMGATE_BLESS=1 cargo test -p semgate-core --test golden       # bash
//! $env:SEMGATE_BLESS=1; cargo test -p semgate-core --test golden # PowerShell
//! ```

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use semgate_core::{Api, Auth, NoConversationState, RoutePolicy, fingerprint_request};
use serde_json::Value;

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

/// Render the outcome for one case file.
fn outcome(case: &Value) -> String {
    let api = match case["api"].as_str() {
        Some("chat") => Api::ChatCompletions,
        Some("responses") => Api::Responses,
        other => panic!("unknown api {other:?}"),
    };
    let auth = Auth::new(
        case["tenant"].as_str().unwrap_or("default"),
        case["scope"].as_str().unwrap_or("default"),
    );
    let tools = case["read_only_tools"]
        .as_array()
        .map(|t| {
            t.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    // `body_raw` keeps exact bytes (for example duplicate keys, which a parsed
    // `body` cannot represent).
    let body = match case.get("body_raw").and_then(Value::as_str) {
        Some(raw) => raw.as_bytes().to_vec(),
        None => serde_json::to_vec(&case["body"]).expect("body serializes"),
    };

    let policy = RoutePolicy::with_read_only_tools(tools);
    let mut out = String::new();
    match fingerprint_request(api, &auth, &body, &policy, &NoConversationState) {
        Ok(fp) => {
            writeln!(out, "context={}", fp.context).ok();
            writeln!(out, "query_key={}", fp.query_key).ok();
            writeln!(out, "query={}", Value::String(fp.request.query.clone())).ok();
            writeln!(out, "temperature={}", fp.request.temperature.as_str()).ok();
            match fp.request.output_limit {
                Some(limit) => writeln!(out, "output_limit={limit}").ok(),
                None => writeln!(out, "output_limit=none").ok(),
            };
        }
        Err(reason) => {
            writeln!(out, "not_cacheable={reason}").ok();
        }
    }
    out
}

#[test]
fn golden_fingerprints() {
    let bless = std::env::var_os("SEMGATE_BLESS").is_some();
    let mut cases: Vec<PathBuf> = fs::read_dir(golden_dir())
        .expect("golden directory exists")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    cases.sort();
    assert!(!cases.is_empty(), "no golden cases found");

    let mut failures = Vec::new();
    for path in &cases {
        let case: Value =
            serde_json::from_slice(&fs::read(path).expect("readable")).expect("case is JSON");
        let actual = outcome(&case);
        let expected_path = path.with_extension("expected");
        if bless {
            fs::write(&expected_path, &actual).expect("writable");
            continue;
        }
        let expected = fs::read_to_string(&expected_path).unwrap_or_default();
        // Compare line by line so CRLF checkouts on Windows still pass.
        if expected.lines().ne(actual.lines()) {
            failures.push(format!(
                "{}\n--- expected\n{expected}--- actual\n{actual}",
                path.display()
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "golden fingerprints changed (re-bless with SEMGATE_BLESS=1 only if intended):\n\n{}",
        failures.join("\n")
    );
}
