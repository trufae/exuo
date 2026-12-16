#!/usr/bin/env python3
"""Measure streaming latency at a fixed generation length on a local vLLM server."""

import argparse
import json
import time
from statistics import median
from urllib.request import Request, urlopen

from bench_gguf import PROMPTS


def request(port, model, prompt, tokens):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    req = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    times = []
    usage = None
    with urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            data = json.loads(line[6:])
            if data["choices"]:
                times.append(time.monotonic() - start)
            if data.get("usage"):
                usage = data["usage"]
    if not usage or usage["completion_tokens"] != tokens or len(times) != tokens:
        raise ValueError("need a streaming response with one event per token and usage")
    return {
        "first_ms": round(times[0] * 1000, 2),
        "total_ms": round(times[-1] * 1000, 2),
        "decode_tps": round((tokens - 1) / (times[-1] - times[0]), 3),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="qwen4")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.tokens < 2 or args.repeats < 1:
        p.error("need at least two tokens and one repeat")
    request(args.port, args.model, "Warm up", args.tokens)
    rows = [
        request(args.port, args.model, prompt, args.tokens)
        for prompt in PROMPTS * args.repeats
    ]
    print(
        json.dumps(
            {
                "tokens": args.tokens,
                "medians": {k: median(r[k] for r in rows) for k in rows[0]},
                "requests": rows,
            },
            indent=2,
        )
    )
