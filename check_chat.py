#!/usr/bin/env python3
"""Run exact answer checks against a local OpenAI-compatible chat server."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from weights import read_json


def check(port, model, cases, *, timeout=180):
    rows = []
    for group, prompt, expected in cases:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = (choice["message"].get("content") or "").strip()
        rows.append(
            {
                "group": group,
                "answer": answer,
                "exact": answer == expected,
                "finish": choice["finish_reason"],
                "input": result["usage"]["prompt_tokens"],
                "output": result["usage"]["completion_tokens"],
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen4")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--cases", type=Path, default=Path(__file__).parent / "examples/checks.json"
    )
    args = p.parse_args()
    print(
        json.dumps(
            check(args.port, args.model, read_json(args.cases)),
            indent=2,
            ensure_ascii=False,
        )
    )
