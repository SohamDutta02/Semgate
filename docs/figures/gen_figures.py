#!/usr/bin/env python3
"""Generate Semgate's README figures (docs/figures/*.svg).

Every count in the figures is read from the repository, not typed in:

- ServeVeto and NotCacheableReason variants and labels: crates/semgate-core/src/decision.rs
- which vetoes the code can produce today: uses of `ServeVeto::X` in non-test source
- test counts: #[test] / #[tokio::test] attributes and doc tests
- golden cases, RFC 8785 number vectors, property-test case counts: tests/
- the example request and its fingerprint: tests/golden/chat_basic.{json,expected}

Measured values (benchmark timings, SDK version) live in data.json with
their provenance.

Usage:
    python3 docs/figures/gen_figures.py           # regenerate the SVGs
    python3 docs/figures/gen_figures.py --check   # fail if a committed SVG is stale

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "figures"
CORE = ROOT / "crates" / "semgate-core"
PROXY = ROOT / "crates" / "semgate-proxy"

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------

SANS = "Inter, 'Helvetica Neue', Arial, 'Liberation Sans', sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, 'Liberation Mono', monospace"

INK = "#0F172A"
SUB = "#475569"
MUTED = "#64748B"
RULE = "#D6DCE5"
PAPER = "#F7F6F2"
CARD = "#FFFFFF"
HEAD = "#0B1220"

# name: (fill, stroke, text)
ACCENT = {
    "context": ("#ECFEFF", "#0E7490", "#164E63"),
    "veto": ("#FFFBEB", "#B45309", "#78350F"),
    "proxy": ("#EFF6FF", "#1D4ED8", "#1E3A8A"),
    "planned": ("#F5F3FF", "#6D28D9", "#4C1D95"),
    "ok": ("#F0FDF4", "#15803D", "#14532D"),
    "limit": ("#FEF2F2", "#B91C1C", "#7F1D1D"),
    "slate": ("#F1F5F9", "#475569", "#1E293B"),
}

# Width per character as a fraction of font size. Deliberately generous (wide
# fallback fonts such as DejaVu Sans), so text that fits here fits everywhere.
CHAR_W = {"sans": 0.58, "sans-bold": 0.62, "mono": 0.62}


def text_width(text: str, size: float, kind: str = "sans") -> float:
    return len(text) * size * CHAR_W[kind]


def fit(text: str, size: float, width: float, kind: str = "sans", where: str = "") -> str:
    if text_width(text, size, kind) > width:
        raise SystemExit(f"text overflows {width:.0f}px in {where}: {text!r}")
    return text


def wrap(text: str, size: float, width: float, kind: str = "sans") -> list[str]:
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if text_width(candidate, size, kind) <= width:
            line = candidate
        else:
            if not line:
                raise SystemExit(f"word too long for {width:.0f}px: {word!r}")
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def t(x, y, s, size=13, color=INK, weight=400, mono=False, anchor="start", spacing=None, opacity=None):
    family = MONO if mono else SANS
    extra = f' letter-spacing="{spacing}"' if spacing else ""
    extra += f' fill-opacity="{opacity}"' if opacity else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}" xml:space="preserve" '
        f'style="white-space:pre"{extra}>{escape(s)}</text>'
    )


def rect(x, y, w, h, fill, stroke="none", rx=6, sw=1.2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def line(x1, y1, x2, y2, color=RULE, sw=1.0, dash=None, arrow=False):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = ' marker-end="url(#arrow)"' if arrow else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}{m}/>'


def pill(x, y, label, accent, size=10.5, h=20, dashed=False, width=None):
    fill, stroke, color = ACCENT[accent]
    w = width or text_width(label, size, "mono") + 18
    return (
        rect(x, y, w, h, fill, stroke, rx=h / 2, sw=1, dash="3 2" if dashed else None)
        + t(x + w / 2, y + h / 2 + size * 0.36, label, size, color, 600, mono=True, anchor="middle")
    ), w


def svg(w: int, h: int, title: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{escape(title)}">\n<title>{escape(title)}</title>\n'
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{SUB}"/></marker></defs>\n'
        f'{rect(0.5, 0.5, w - 1, h - 1, PAPER, RULE, rx=10)}\n{body}\n</svg>\n'
    )


def heading(w, kicker, title, subtitle):
    out = t(32, 40, kicker, 11, MUTED, 600, mono=True, spacing="0.08em")
    out += t(32, 70, fit(title, 24, w - 64, "sans-bold", "heading"), 24, INK, 700)
    out += t(32, 94, fit(subtitle, 13.5, w - 64, "sans", "subheading"), 13.5, SUB)
    out += line(32, 112, w - 32, 112, RULE)
    return out


# ---------------------------------------------------------------------------
# Facts read from the repository
# ---------------------------------------------------------------------------


def strip_tests(src: str) -> str:
    """Drop `#[cfg(test)]` modules, so only shipping code is scanned."""
    i = src.find("#[cfg(test)]")
    return src if i < 0 else src[:i]


def enum_variants(src: str, name: str) -> list[str]:
    m = re.search(r"pub enum " + name + r" \{(.*?)\n\}", src, re.S)
    if not m:
        raise SystemExit(f"enum {name} not found")
    return re.findall(r"^    ([A-Z][A-Za-z]+)\s*[({,]", m.group(1), re.M)


def labels(src: str, enum: str) -> dict[str, str]:
    return dict(re.findall(enum + r'::([A-Za-z]+)(?: \{ \.\. \}|\(_\))? => "([a-z_]+)"', src))


def facts() -> dict:
    decision = (CORE / "src" / "decision.rs").read_text(encoding="utf-8")
    vetoes = enum_variants(decision, "ServeVeto")
    reasons = enum_variants(decision, "NotCacheableReason")
    veto_labels = labels(decision, "ServeVeto")
    reason_labels = labels(decision, "NotCacheableReason")

    shipping = ""
    for crate in (CORE, PROXY):
        for path in sorted((crate / "src").rglob("*.rs")):
            if path.name != "decision.rs":
                shipping += strip_tests(path.read_text(encoding="utf-8"))
    live = sorted(set(re.findall(r"ServeVeto::([A-Za-z]+)", shipping)) & set(vetoes))

    def count(pattern: str, paths) -> int:
        return sum(len(re.findall(pattern, p.read_text(encoding="utf-8"), re.M)) for p in paths)

    rs = [p for c in (CORE, PROXY) for p in c.rglob("*.rs") if "target" not in p.parts]
    src_rs = [p for c in (CORE, PROXY) for p in (c / "src").rglob("*.rs")]
    attr_tests = count(r"^\s*#\[(?:tokio::)?test\]", rs)
    unit_tests = count(r"^\s*#\[(?:tokio::)?test\]", src_rs)
    doc_tests = 0
    for p in src_rs:
        inside = False
        for ln in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*//[/!] ```(\w*)\s*$", ln)
            if m:
                if not inside and m.group(1) in ("", "rust"):
                    doc_tests += 1
                inside = not inside

    jcs_tests = (CORE / "tests" / "jcs.rs").read_text(encoding="utf-8")
    fp_tests = (CORE / "tests" / "fingerprint.rs").read_text(encoding="utf-8")
    proxy_tests = (PROXY / "tests" / "proxy.rs").read_text(encoding="utf-8")
    golden = CORE / "tests" / "golden"

    def expected(name: str) -> dict[str, str]:
        text = (golden / f"{name}.expected").read_text(encoding="utf-8")
        return dict(ln.split("=", 1) for ln in text.splitlines() if "=" in ln)

    return {
        "vetoes": vetoes,
        "reasons": reasons,
        "veto_labels": veto_labels,
        "reason_labels": reason_labels,
        "live": live,
        "tests_total": attr_tests + doc_tests,
        "tests_unit": unit_tests,
        "tests_e2e": len(re.findall(r"#\[tokio::test\]", proxy_tests)),
        "property_tests": len(re.findall(r"#\[test\]", fp_tests.split("proptest!", 1)[1])),
        "property_cases": int(re.search(r"with_cases\((\d+)\)", fp_tests).group(1)),
        "jcs_cross_cases": int(re.search(r"with_cases\((\d+)\)", jcs_tests).group(1)),
        "rfc_number_vectors": len(re.findall(r"^\s+\(0x[0-9a-f]+, \"", jcs_tests, re.M)),
        "golden_cases": len(list(golden.glob("*.json"))),
        "example_request": json.loads((golden / "chat_basic.json").read_text(encoding="utf-8")),
        "example": expected("chat_basic"),
        "example_twin": expected("chat_text_parts_same_as_basic"),
        "data": json.loads((OUT / "data.json").read_text(encoding="utf-8")),
    }


# Where each veto sits, what it does to the entry, and when it arrives if it
# is not live yet. Every ServeVeto variant must appear here.
VETO_META = {
    "NotCacheable": ("before", "—", None),
    "Bypass": ("before", "—", None),
    "StoreRequested": ("before", "—", None),
    "CircuitOpen": ("before", "—", "M3"),
    "NoPartition": ("lookup", "—", None),
    "NoCandidate": ("lookup", "—", None),
    "NotYetShared": ("lookup", "—", "M5"),
    "Stale": ("guard", "evict", None),
    "TimeSensitive": ("guard", "—", "M2"),
    "ModelRevisionChanged": ("guard", "evict", None),
    "ExceedsOutputLimit": ("guard", "keep", None),
    "Contradiction": ("guard", "keep", "M2"),
    "SuspectedPoison": ("guard", "quarantine", "M5"),
    "RiskAboveThreshold": ("gate", "keep", "M3"),
    "NegativeExpectedValue": ("gate", "keep", "M4"),
    "VerifierBudgetExhausted": ("gate", "—", "M4"),
    "VerifierRejected": ("gate", "demote", "M4"),
}


def check_veto_meta(f: dict) -> None:
    missing = set(f["vetoes"]) - set(VETO_META)
    extra = set(VETO_META) - set(f["vetoes"])
    if missing or extra:
        raise SystemExit(f"VETO_META out of date: missing {sorted(missing)}, extra {sorted(extra)}")
    for name in f["live"]:
        if VETO_META[name][2] is not None:
            raise SystemExit(f"{name} is produced by the code but VETO_META still says {VETO_META[name][2]}")
    for name, (_, _, milestone) in VETO_META.items():
        if milestone is None and name not in f["live"]:
            raise SystemExit(f"{name} is marked live but no shipping code produces it")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def hero(f: dict) -> str:
    W, H = 1200, 458
    b = f["data"]["bench"]
    out = rect(0.5, 0.5, W - 1, 136, HEAD, rx=10) + rect(0.5, 120, W - 1, 17, HEAD, rx=0)
    out += t(36, 42, "RUST · OPENAI-COMPATIBLE PROXY · CPU-ONLY · MIT", 11.5, "#67E8F9", 600, mono=True, spacing="0.08em")
    out += (
        f'<text x="36" y="82" font-family="{SANS}" font-size="34" font-weight="800" fill="#FFFFFF">SEMGATE'
        f'<tspan font-size="22" font-weight="400" fill="#CBD5E1" xml:space="preserve">  — verified response reuse for LLM serving</tspan></text>'
    )
    sub = (
        f"SHA-256 context partitions · {len(f['vetoes'])} enumerated miss reasons · "
        "exact-match cache shipped (M0–M1) · calibrated semantic gate next (M2–M4)"
    )
    out += t(36, 112, fit(sub, 12.5, W - 72, "mono", "hero sub"), 12.5, "#94A3B8", 500, mono=True)

    cards = [
        ("01 · BIND THE CONTEXT", "context", "Exact context fingerprint",
         "Everything except the final question is canonicalized (RFC 8785, NFC) and hashed. Tenants and contexts cannot collide by construction.",
         f"{b['hash_us']} µs hash · {b['full_pipeline_us']:.0f} µs / {b['request_kb']} KB", False),
        ("02 · EXPLAIN EVERY MISS", "veto", "Enumerated ServeVeto",
         "Every reply says serve or miss, and why, as a response header and a Prometheus label.",
         f"{len(f['vetoes'])} vetoes · {len(f['live'])} live in M1", False),
        ("03 · DROP-IN PROXY", "proxy", "Chat + Responses APIs",
         "Exact repeats are served; streams are teed on a miss and replayed on a hit. Checked with the OpenAI SDK.",
         "SDK strict-valid replay", False),
        ("04 · CALIBRATED GATE", "planned", "Serve / Verify / Miss",
         "Semantic matching under a bounded false-hit rate and a cost model. Designed in DESIGN.md, not built yet.",
         "planned · M2–M4", True),
    ]
    cw, gap, x0, y0, ch = 270, 16, 36, 158, 214
    for i, (kicker, acc, title, body, badge, planned) in enumerate(cards):
        fill, stroke, color = ACCENT[acc]
        x = x0 + i * (cw + gap)
        out += rect(x, y0, cw, ch, CARD, stroke, rx=8, sw=1.4, dash="5 3" if planned else None)
        out += rect(x + 1, y0 + 1, cw - 2, 32, fill, rx=7) + rect(x + 1, y0 + 26, cw - 2, 7, fill, rx=0)
        out += line(x, y0 + 33, x + cw, y0 + 33, stroke, 1)
        out += t(x + 14, y0 + 21, kicker, 11, color, 700, mono=True, spacing="0.06em")
        out += t(x + 14, y0 + 60, fit(title, 15.5, cw - 28, "sans-bold", "hero card"), 15.5, INK, 700)
        for j, ln in enumerate(wrap(body, 12.5, cw - 28)):
            out += t(x + 14, y0 + 84 + j * 18, ln, 12.5, SUB)
        p, _ = pill(x + 14, y0 + ch - 36, fit(badge, 10.5, cw - 46, "mono", "hero badge"), acc, dashed=planned, width=cw - 28)
        out += p

    cells = [
        ("TESTS", f"{f['tests_total']} passing · Linux + Windows CI"),
        ("CANONICAL JSON", f"{f['rfc_number_vectors']} RFC vectors · {f['jcs_cross_cases']:,} cross-checks"),
        ("TO TRY IT", "no GPU · no Docker · no API key"),
        ("STATUS", "exact match only · no hit-rate data"),
    ]
    y = 392
    out += rect(36, y, W - 72, 48, "#EEF2F7", RULE, rx=7)
    cw = (W - 72) / 4
    for i, (k, v) in enumerate(cells):
        x = 36 + i * cw
        if i:
            out += line(x, y + 9, x, y + 39, RULE)
        out += t(x + 16, y + 20, k, 10.5, MUTED, 700, mono=True, spacing="0.06em")
        out += t(x + 16, y + 38, fit(v, 11.5, cw - 28, "mono", "hero footer"), 11.5, INK, 600, mono=True)
    return svg(W, H, "Semgate overview", out)


def flow(f: dict) -> str:
    W, H = 1200, 576
    b = f["data"]["bench"]
    out = heading(W, "M1 DATA PATH", "How a request moves through the proxy",
                  "Solid stages ship today. The dashed band is where the semantic gate slots in (M2–M4); it is designed, not built.")

    stages = [
        ("Client", "proxy", ["/v1/chat/completions", "/v1/responses"]),
        ("Authenticate", "proxy", ["tenant + scope from", "the API key, never", "from the body"]),
        ("Canonicalize", "context", ["strict JSON parse", "split query/context", "NFC · RFC 8785 bytes"]),
        ("Fingerprint", "context", ["SHA-256 of tenant,", "scope, API, state", "and canonical JSON"]),
        ("Exact lookup", "veto", ["guards: stale,", "model revision,", "output limit"]),
    ]
    bw, bh, gap, x0, y0 = 196, 108, 34, 36, 140
    for i, (title, acc, lines_) in enumerate(stages):
        fill, stroke, color = ACCENT[acc]
        x = x0 + i * (bw + gap)
        out += rect(x, y0, bw, bh, fill, stroke, rx=8, sw=1.4)
        out += t(x + 14, y0 + 26, title, 15, color, 700)
        for j, ln in enumerate(lines_):
            out += t(x + 14, y0 + 50 + j * 17, fit(ln, 11.5, bw - 24, "mono", title), 11.5, SUB, 500, mono=True)
        if i < len(stages) - 1:
            out += line(x + bw + 2, y0 + bh / 2, x + bw + gap - 3, y0 + bh / 2, SUB, 1.4, arrow=True)

    # Benchmark bracket under canonicalize + fingerprint.
    bx1, bx2 = x0 + 2 * (bw + gap), x0 + 3 * (bw + gap) + bw
    out += line(bx1, y0 + bh + 12, bx2, y0 + bh + 12, ACCENT["context"][1], 1.2)
    out += line(bx1, y0 + bh + 6, bx1, y0 + bh + 12, ACCENT["context"][1], 1.2)
    out += line(bx2, y0 + bh + 6, bx2, y0 + bh + 12, ACCENT["context"][1], 1.2)
    out += t((bx1 + bx2) / 2, y0 + bh + 30, f"{b['full_pipeline_us']} µs for a {b['request_kb']} KB request (criterion, release profile)",
             11.5, ACCENT["context"][2], 600, mono=True, anchor="middle")

    # Hit and miss rows from the lookup box.
    lx = x0 + 4 * (bw + gap)
    rows = [
        ("HIT", "ok", y0 + 190, "Serve the stored body with a fresh id and timestamp and the original usage, as JSON or as a replayed event stream. Tokens saved go in x-semgate-saved-*-tokens headers."),
        ("MISS", "veto", y0 + 262, "Forward upstream and send the reason in x-semgate-veto. Tee the stream event by event, assemble and admit the answer, and store it before the client's stream closes."),
    ]
    for label, acc, y, text in rows:
        fill, stroke, color = ACCENT[acc]
        out += line(lx + bw / 2, y0 + bh, lx + bw / 2, y + 28, SUB, 1.2)
        out += line(lx + bw / 2, y + 28, lx - 8, y + 28, SUB, 1.2, arrow=True)
        rx, rw = 36, lx - 8 - 36
        out += rect(rx, y, rw, 56, fill, stroke, rx=8, sw=1.3)
        p, pw = pill(rx + 12, y + 18, label, acc, size=11, width=56)
        out += p
        for j, ln in enumerate(wrap(text, 12.5, rw - pw - 44)[:2]):
            out += t(rx + 26 + pw, y + 24 + j * 18, ln, 12.5, INK)

    # Planned band.
    py = y0 + 340
    fill, stroke, color = ACCENT["planned"]
    out += rect(36, py, W - 72, 70, fill, stroke, rx=8, sw=1.3, dash="6 4")
    p, pw = pill(52, py + 12, "PLANNED · M2–M4", "planned", dashed=True)
    out += p
    steps = ["embed query (CPU)", "nearest entries in the partition", "contradiction & poison guards", "calibrated risk", "serve / verify / miss"]
    x = 52
    yy = py + 52
    for i, s in enumerate(steps):
        out += t(x, yy, s, 12.5, color, 600, mono=True)
        x += text_width(s, 12.5, "mono") + 10
        if i < len(steps) - 1:
            out += line(x, yy - 4, x + 22, yy - 4, color, 1.2, arrow=True)
            x += 32
    if x > W - 52:
        raise SystemExit("planned band overflows")
    out += t(W - 52, py + 26, "slots in between Fingerprint and Exact lookup", 11.5, color, 500, anchor="end")
    return svg(W, H, "Semgate M1 request flow", out)


def anatomy(f: dict) -> str:
    W, H = 1200, 642
    req = f["example_request"]["body"]
    ex, twin = f["example"], f["example_twin"]
    out = heading(W, "CONTEXT FINGERPRINT", "Anatomy of a fingerprint, on a real golden request",
                  "tests/golden/chat_basic.json: every field is handled by exactly one rule. Fields Semgate does not recognize stay in the key.")

    rules = {
        "CONTEXT": "context", "QUERY": "proxy", "BUCKET": "planned", "GUARD": "veto", "DROPPED": "slate",
    }
    sys_msg, user_msg = req["messages"][0]["content"], req["messages"][1]["content"]
    code_size, code_w = 11.5, 446
    budget = int(code_w / (code_size * CHAR_W["mono"])) - len('    {"role": "system", "content": ""},')
    short = sys_msg if len(sys_msg) <= budget else sys_msg[: budget - 1] + "…"
    rows = [
        ("{", None, ""),
        (f'  "model": "{req["model"]}",', "CONTEXT", ""),
        ('  "messages": [', None, ""),
        (f'    {{"role": "system", "content": "{short}"}},', "CONTEXT", ""),
        (f'    {{"role": "user", "content": "{user_msg}"}}', "QUERY", ""),
        ("  ],", None, ""),
        (f'  "temperature": {req["temperature"]},', "BUCKET", "→ sampled"),
        (f'  "max_tokens": {req["max_tokens"]},', "GUARD", "output limit"),
        (f'  "user": "{req["user"]}",', "DROPPED", ""),
        (f'  "stream": {str(req["stream"]).lower()}', "DROPPED", "delivery flag"),
        ("}", None, ""),
    ]
    px, py, pw = 36, 132, 640
    out += rect(px, py, pw, 30 + len(rows) * 26, CARD, RULE, rx=8)
    out += t(px + 16, py + 22, "REQUEST BODY", 10.5, MUTED, 700, mono=True, spacing="0.06em")
    for i, (code, rule, note) in enumerate(rows):
        y = py + 50 + i * 26
        out += t(px + 16, y, fit(code, code_size, code_w, "mono", "anatomy code"), code_size, INK, 500, mono=True)
        if rule:
            p, w = pill(px + 470, y - 14, rule, rules[rule], size=10)
            out += p
            if note:
                out += t(px + 478 + w, y, fit(note, 11, pw - 486 - w, "mono", "anatomy note"), 11, SUB, 500, mono=True)

    # Right: hash layout.
    rx, rw = 700, W - 736
    out += rect(rx, py, rw, 318, CARD, RULE, rx=8)
    out += t(rx + 16, py + 22, "WHAT IS HASHED", 10.5, MUTED, 700, mono=True, spacing="0.06em")
    segs = [("semgate/ctx/v1\\0", "slate"), ("api", "proxy"), ("tenant", "context"), ("scope", "context"),
            ("state", "planned"), ("context (RFC 8785)", "context")]
    x, y = rx + 16, py + 40
    for name, acc in segs:
        w = text_width(name, 11, "mono") + 16
        if x + w > rx + rw - 16:
            x, y = rx + 16, y + 34
        fill, stroke, color = ACCENT[acc]
        out += rect(x, y, w, 26, fill, stroke, rx=4, sw=1)
        out += t(x + w / 2, y + 17, name, 11, color, 600, mono=True, anchor="middle")
        x += w + 6
    out += t(rx + 16, y + 48, "each field: u64 length ‖ name ‖ u64 length ‖ value", 11.5, SUB, 500, mono=True)
    out += t(rx + 16, y + 76, "SHA-256 → ContextFingerprint (selects the partition)", 12, INK, 600)
    out += t(rx + 16, y + 98, fit(ex["context"][:32] + "…", 12, rw - 32, "mono"), 12, ACCENT["context"][2], 600, mono=True)
    out += t(rx + 16, y + 128, 'SHA-256("semgate/query/v1\\0" ‖ query) → QueryKey', 12, INK, 600)
    out += t(rx + 16, y + 150, fit(ex["query_key"][:32] + "…", 12, rw - 32, "mono"), 12, ACCENT["proxy"][2], 600, mono=True)
    same = twin["context"] == ex["context"]
    twin_line = ("✓ same context as chat_text_parts_same_as_basic" if same
                 else "✗ differs from chat_text_parts_same_as_basic")
    out += t(rx + 16, y + 182, fit(twin_line, 11.5, rw - 32, "mono"), 11.5, ACCENT["ok" if same else "limit"][1], 600, mono=True)
    out += t(rx + 16, y + 200, fit("  (text-part content, temperature 1.0, no dropped fields)", 11, rw - 32, "mono"), 11, SUB, 500, mono=True)

    # Bottom: equivalences and sensitivities.
    by = py + 342
    cols = [
        ("ok", "SAME KEY", ["key order, whitespace, escapes", "NFC vs NFD text", "string vs text-part content",
                             "Responses string vs item input", "tool order", "dropped & sampling fields"]),
        ("limit", "NEW KEY", ["model · system prompt", "any earlier turn · inline media", "tools · response format",
                               "reasoning effort · logit bias", "unknown fields", "tenant · scope · API"]),
        ("veto", "NOT CACHEABLE", [f"{len(f['reasons'])} reasons, e.g.", "n > 1 · logprobs · audio out", "media by URL · forced tool call",
                                    "unapproved tool · duplicate keys", "unknown previous_response_id",
                                    "background mode · server-side conversation"]),
    ]
    quoted = {"multiple_choices", "logprobs_requested", "audio_output", "media_by_url", "forced_tool_call",
              "unapproved_tool", "duplicate_key", "unknown_state", "background_mode", "server_side_conversation"}
    if not quoted <= set(f["reason_labels"].values()):
        raise SystemExit(f"anatomy quotes reasons the code no longer has: {sorted(quoted - set(f['reason_labels'].values()))}")
    cw = (W - 72 - 2 * 16) / 3
    for i, (acc, title, items) in enumerate(cols):
        fill, stroke, color = ACCENT[acc]
        x = 36 + i * (cw + 16)
        out += rect(x, by, cw, 150, fill, stroke, rx=8, sw=1.2)
        out += t(x + 14, by + 22, title, 11, color, 700, mono=True, spacing="0.06em")
        for j, item in enumerate(items):
            out += t(x + 14, by + 45 + j * 18, "· " + fit(item, 12, cw - 40, "sans", title), 12, INK)
    return svg(W, H, "Anatomy of a Semgate context fingerprint", out)


def ledger(f: dict) -> str:
    check_veto_meta(f)
    W = 1200
    stages = [("before", "BEFORE LOOKUP"), ("lookup", "LOOKUP"), ("guard", "HARD GUARDS"), ("gate", "GATE")]
    by_stage = {k: [v for v in f["vetoes"] if VETO_META[v][0] == k] for k, _ in stages}
    rows = max(len(v) for v in by_stage.values())
    H = 214 + rows * 54 + 120
    out = heading(W, "SERVEVETO", "Every miss names its reason",
                  f"{len(f['vetoes'])} variants in crates/semgate-core/src/decision.rs. "
                  f"{len(f['live'])} are produced by shipping code today; the rest arrive with the milestone shown.")
    cw = (W - 72 - 3 * 14) / 4
    y0 = 132
    for i, (key, title) in enumerate(stages):
        x = 36 + i * (cw + 14)
        out += t(x + 2, y0 + 12, title, 11, MUTED, 700, mono=True, spacing="0.06em")
        out += line(x, y0 + 22, x + cw, y0 + 22, RULE)
        for j, name in enumerate(by_stage[key]):
            _, action, milestone = VETO_META[name]
            live = milestone is None
            acc = "ok" if live else "planned"
            fill, stroke, color = ACCENT[acc]
            y = y0 + 34 + j * 54
            out += rect(x, y, cw, 46, CARD if live else "#FBFAFF", stroke if live else RULE, rx=7, sw=1.2,
                        dash=None if live else "4 3")
            out += t(x + 12, y + 19, fit(f["veto_labels"][name], 11.5, cw - 90, "mono", "ledger"), 11.5, INK if live else SUB, 600, mono=True)
            out += t(x + 12, y + 36, f"entry: {action}", 11, MUTED, 500, mono=True)
            p, _ = pill(x + cw - 66, y + 13, "LIVE" if live else milestone, acc, size=10, width=54, dashed=not live)
            out += p

    fy = H - 112
    out += rect(36, fy, W - 72, 82, "#EEF2F7", RULE, rx=8)
    out += t(52, fy + 22, "ON EVERY CACHEABLE REPLY", 10.5, MUTED, 700, mono=True, spacing="0.06em")
    out += t(52, fy + 44, "x-semgate-decision: miss", 12.5, INK, 600, mono=True)
    out += t(52, fy + 64, "x-semgate-veto: not_cacheable:media_by_url", 12.5, ACCENT["veto"][2], 600, mono=True)
    out += t(560, fy + 22, "PROMETHEUS", 10.5, MUTED, 700, mono=True, spacing="0.06em")
    out += t(560, fy + 44, 'semgate_requests_total{api, decision, veto}', 12.5, INK, 600, mono=True)
    out += t(560, fy + 64, fit(f"not_cacheable carries one of {len(f['reasons'])} NotCacheableReason labels", 12, W - 620, "sans"), 12, SUB)
    return svg(W, H, "Semgate ServeVeto ledger", out)


def evidence(f: dict) -> str:
    W, H = 1200, 640
    d = f["data"]
    out = heading(W, "VERIFICATION", "What is verified today, and where the evidence stops",
                  "Each layer names what it checks and how many cases it runs. Nothing above the boundary has been built or measured.")
    by = 128
    fill, stroke, color = ACCENT["limit"]
    out += rect(36, by, W - 72, 62, fill, stroke, rx=8, sw=1.4, dash="6 4")
    out += t(W / 2, by + 26, "▲ NOT BUILT YET: semantic matching · calibration · verifier · poisoning defenses ▲", 13, color, 700, mono=True, anchor="middle")
    out += t(W / 2, by + 47, "No hit-rate, false-hit-rate or cost-saving numbers exist yet. Those arrive with M2–M4 and the SemBenchmark harness.",
             12.5, color, 500, anchor="middle")

    layers = [
        ("L7", "CI on every pull request", "GitHub Actions",
         "Linux + Windows: rustfmt, clippy -D warnings, all tests, benchmarks compile; SDK smoke job on Linux",
         "2 OS"),
        ("L6", "OpenAI SDK compatibility", f"openai {d['sdk']['version']}",
         "Official SDK parses hits and replayed streams for Chat and Responses; replayed events pass strict schema validation",
         "4 flows"),
        ("L5", "End-to-end proxy", "in-process mock upstream",
         f"Hits, misses, streams both ways, tenants, directives, TTL, output limit, model revision, store rule, chains; {d['e2e_repeat_runs']}/{d['e2e_repeat_runs']} repeat runs stable",
         f"{f['tests_e2e']} tests"),
        ("L4", "Golden fingerprints", "tests/golden",
         "Recorded fingerprints for real requests; any change fails until deliberately re-blessed",
         f"{f['golden_cases']} cases"),
        ("L3", "RFC 8785 conformance", "own serializer",
         f"All {f['rfc_number_vectors']} RFC number vectors plus string and sorting vectors; byte-for-byte cross-check against serde_json_canonicalizer",
         f"{f['jcs_cross_cases']:,} cases"),
        ("L2", "Fingerprint properties", "proptest",
         f"Invariant to key order, whitespace and escapes; sensitive to every context field; {f['property_cases']} generated requests per property",
         f"{f['property_tests']} props"),
        ("L1", "Unit tests", "store · SSE · replay · auth",
         "LRU and byte budget, TTL and revision eviction, SSE split at every byte boundary, stream assembly round-trips",
         f"{f['tests_unit']} tests"),
    ]
    accents = ["slate", "proxy", "proxy", "context", "context", "planned", "ok"]
    y = by + 80
    rh = 52
    for (tag, title, tool, desc, badge), acc in zip(layers, accents):
        fill, stroke, color = ACCENT[acc]
        out += rect(36, y, W - 72, rh - 6, CARD, RULE, rx=7)
        out += rect(36, y, 54, rh - 6, fill, stroke, rx=7, sw=1.3)
        out += t(63, y + 28, tag, 14, color, 800, mono=True, anchor="middle")
        out += t(104, y + 20, fit(title, 14, 250, "sans-bold"), 14, INK, 700)
        out += t(104, y + 37, fit(tool, 11, 250, "mono"), 11, color, 500, mono=True)
        out += line(366, y + 8, 366, y + rh - 14, RULE)
        for j, ln in enumerate(wrap(desc, 12, 640)[:2]):
            out += t(380, y + 19 + j * 16, ln, 12, SUB)
        p, _ = pill(W - 36 - 104, y + 13, badge, acc, size=10.5, width=92)
        out += p
        y += rh
    out += t(36, H - 18, f"{f['tests_total']} tests in total (cargo test --workspace). Benchmark: {d['bench']['machine']}.", 11, MUTED, 500, mono=True)
    return svg(W, H, "Semgate verification stack", out)


FIGURES = {
    "hero-overview.svg": hero,
    "request-flow.svg": flow,
    "fingerprint-anatomy.svg": anatomy,
    "veto-ledger.svg": ledger,
    "evidence-stack.svg": evidence,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or check Semgate's README figures.")
    ap.add_argument("--check", action="store_true", help="fail if a committed figure is out of date")
    args = ap.parse_args(argv)
    f = facts()
    stale = []
    for name, build in FIGURES.items():
        content = build(f)
        path = OUT / name
        if args.check:
            current = path.read_text(encoding="utf-8") if path.exists() else ""
            if current != content:
                stale.append(name)
        else:
            path.write_text(content, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print("stale figures (run python3 docs/figures/gen_figures.py): " + ", ".join(stale))
        return 1
    if args.check:
        print(f"{len(FIGURES)} figures up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
