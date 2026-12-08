# Contributing to Semgate

Semgate builds and tests on Linux, macOS and Windows with a stable Rust
toolchain. No GPU, Docker or API key is needed.

## Before opening a pull request

Run what CI runs:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python docs/figures/gen_figures.py --check
```

To check the proxy end to end with the official OpenAI Python SDK, start the
mock upstream and the proxy, then run the smoke script:

```sh
cargo run --release -p semgate-proxy --example mock_upstream
cargo run --release -p semgate-proxy -- --upstream http://127.0.0.1:8001
pip install openai
python scripts/smoke.py --strict
```

## Golden fingerprints

`crates/semgate-core/tests/golden/` records the fingerprint of real requests.
If a change alters one, the golden test fails. That is deliberate: either the
change is a bug, or canonicalization changed on purpose. In the second case,
bump the domain version in `crates/semgate-core/src/fingerprint.rs` (for
example `semgate/ctx/v1` to `v2`) so old and new keys can never collide, then
re-bless:

```sh
SEMGATE_BLESS=1 cargo test -p semgate-core --test golden       # bash
$env:SEMGATE_BLESS=1; cargo test -p semgate-core --test golden # PowerShell
```

## Figures

The SVGs in `docs/figures/` are generated. Do not edit them by hand. Counts
come from the source, and measured timings come from
`docs/figures/data.json`, which records where each number was measured.
After changing either, regenerate:

```sh
python docs/figures/gen_figures.py
```

## Design changes

Behaviour that changes what is cached, served or vetoed should be reflected
in `docs/DESIGN.md`, and in `CHANGELOG.md` under *Unreleased*. A new
`ServeVeto` variant also needs an entry in `VETO_META` in
`docs/figures/gen_figures.py`; the generator fails until it has one.

## Pull requests

Keep one topic per pull request. Merge with **Create a merge commit**, so
commits keep their original authorship and dates on `main`.
