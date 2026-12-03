#!/usr/bin/env python3
"""End-to-end smoke test for a running Semgate proxy, using the official
OpenAI Python SDK (`pip install openai`).

For each of Chat Completions and Responses, streaming and not, it sends the
same request twice and checks that the first is a miss, the second is served
from cache, the SDK parses both, and both carry the same answer.

    # terminal 1: an upstream (pick one)
    cargo run -p semgate-proxy --example mock_upstream          # no GPU, no key
    # or the llm-d inference simulator, or a hosted API
    # terminal 2: the proxy
    cargo run -p semgate-proxy -- --upstream http://127.0.0.1:8001
    # terminal 3
    python scripts/smoke.py --model mock-model

Works the same in PowerShell. Exit code 0 means every check passed.
"""

import argparse
import os
import sys
import uuid

from openai import OpenAI


def chat_text(client, model, question, stream):
    messages = [
        {"role": "system", "content": "You are a support bot. Answer in one sentence."},
        {"role": "user", "content": question},
    ]
    raw = client.chat.completions.with_raw_response.create(
        model=model, messages=messages, stream=stream, max_tokens=200
    )
    decision = raw.headers.get("x-semgate-decision")
    parsed = raw.parse()
    if stream:
        text = "".join(
            chunk.choices[0].delta.content or ""
            for chunk in parsed
            if chunk.choices
        )
    else:
        text = parsed.choices[0].message.content
    return decision, text


def responses_text(client, model, question, stream):
    raw = client.responses.with_raw_response.create(
        model=model,
        instructions="You are a support bot. Answer in one sentence.",
        input=question,
        store=False,
        stream=stream,
    )
    decision = raw.headers.get("x-semgate-decision")
    parsed = raw.parse()
    if stream:
        deltas, final = [], None
        for event in parsed:
            if event.type == "response.output_text.delta":
                deltas.append(event.delta)
            elif event.type == "response.completed":
                final = event.response
        if final is None:
            raise AssertionError("stream ended without response.completed")
        if "".join(deltas) != final.output_text:
            raise AssertionError("streamed deltas do not match the final text")
        text = final.output_text
    else:
        text = parsed.output_text
    return decision, text


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="mock-model")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "sk-local"))
    parser.add_argument("--skip-responses", action="store_true",
                        help="skip the Responses API (for upstreams without it)")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, max_retries=0)
    # A fresh nonce keeps reruns from hitting entries stored by earlier runs.
    nonce = uuid.uuid4().hex[:8]
    cases = [("chat", chat_text, False), ("chat stream", chat_text, True)]
    if not args.skip_responses:
        cases += [("responses", responses_text, False), ("responses stream", responses_text, True)]

    failures = 0
    for name, call, stream in cases:
        question = f"How do I reset my password? (smoke {nonce}, {name})"
        try:
            first_decision, first_text = call(client, args.model, question, stream)
            second_decision, second_text = call(client, args.model, question, stream)
            ok = (
                first_decision == "miss"
                and second_decision == "serve"
                and first_text
                and first_text == second_text
            )
            detail = f"{first_decision} then {second_decision}"
        except Exception as exc:  # report every case, then fail
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<17} {detail}")

    print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
