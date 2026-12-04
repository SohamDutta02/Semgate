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

With --strict, a third (served) request per flow is fetched raw and every
body and stream event is validated against the SDK's own pydantic types,
so a field the SDK requires but a replay omits fails the run.

Works the same in PowerShell. Exit code 0 means every check passed.
"""

import argparse
import json
import os
import sys
import urllib.request
import uuid

from openai import OpenAI

SYSTEM = "You are a support bot. Answer in one sentence."


def chat_text(client, model, question, stream):
    messages = [
        {"role": "system", "content": SYSTEM},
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
        instructions=SYSTEM,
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


def sse_data(text):
    """The `data` payloads of a server-sent event stream."""
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        lines = [ln[5:].lstrip() for ln in block.splitlines() if ln.startswith("data:")]
        if lines:
            out.append("\n".join(lines))
    return out


def strict_check(base_url, api_key, model, name, question, stream):
    """Fetch the served response raw and validate it with the SDK's types."""
    from pydantic import TypeAdapter
    from openai.types.chat import ChatCompletion, ChatCompletionChunk
    from openai.types.responses import Response, ResponseStreamEvent

    if name.startswith("chat"):
        path = "/chat/completions"
        body = {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": question}],
                "stream": stream, "max_tokens": 200}
    else:
        path = "/responses"
        body = {"model": model, "instructions": SYSTEM, "input": question, "store": False, "stream": stream}
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request) as reply:
        decision = reply.headers.get("x-semgate-decision")
        text = reply.read().decode()
    if decision != "serve":
        raise AssertionError(f"strict request was a {decision}, expected serve")
    if not stream:
        (ChatCompletion if name.startswith("chat") else Response).model_validate_json(text)
        return "1 body"
    events = [e for e in sse_data(text) if e != "[DONE]"]
    if name.startswith("chat"):
        for event in events:
            ChatCompletionChunk.model_validate_json(event)
    else:
        adapter = TypeAdapter(ResponseStreamEvent)
        for event in events:
            adapter.validate_json(event)
    return f"{len(events)} events"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="mock-model")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "sk-local"))
    parser.add_argument("--skip-responses", action="store_true",
                        help="skip the Responses API (for upstreams without it)")
    parser.add_argument("--strict", action="store_true",
                        help="also validate a served body or stream against the SDK's pydantic types")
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
            if ok and args.strict:
                checked = strict_check(args.base_url, args.api_key, args.model, name, question, stream)
                detail += f" · strict: {checked} valid"
        except Exception as exc:  # report every case, then fail
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:<17} {detail}")

    print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
