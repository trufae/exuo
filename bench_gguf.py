#!/usr/bin/env python3
"""Compare greedy completions and decode timings with a local llama-server."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from weights import read_json

PROMPTS = [
    "The capital of Spain is",
    "El libro está en",
    "def fibonacci(n):",
    "The backup ID is JETSON-42. The backup ID is",
    "def merge_sort(xs):\n",
]


def run(args, path):
    url = f"http://127.0.0.1:{args.port}/"
    command = [
        args.server,
        "-m",
        str(path),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "-c",
        "2048",
        "--parallel",
        "1",
        "--cache-ram",
        "0",
        "-ngl",
        str(args.gpu_layers),
    ]
    proc = subprocess.Popen(command)
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {proc.returncode}")
            try:
                with urlopen(url + "health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("llama-server did not become ready")
        rows = []
        for prompt in [PROMPTS[0]] + PROMPTS * args.repeats:
            body = json.dumps(
                {
                    "prompt": prompt,
                    "n_predict": 128,
                    "temperature": 0,
                    "seed": 19,
                    "cache_prompt": False,
                    "return_tokens": True,
                }
            ).encode()
            request = Request(
                url + "completion",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            start = time.monotonic()
            with urlopen(request, timeout=300) as response:
                data = json.load(response)
            data["wall_ms"] = 1000 * (time.monotonic() - start)
            if not data.get("tokens"):
                raise ValueError("this llama-server needs return_tokens support")
            rows.append(
                {k: data[k] for k in ("content", "tokens", "timings", "wall_ms")}
            )
        return rows[1:]  # omit one warm-up
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)


def stats(rows):
    tokens = sum(r["timings"]["predicted_n"] for r in rows)
    ms = sum(r["timings"]["predicted_ms"] for r in rows)
    return {
        "prompt_tokens": sum(r["timings"]["prompt_n"] for r in rows),
        "prompt_ms": round(sum(r["timings"]["prompt_ms"] for r in rows), 2),
        "median_prompt_ms": round(median(r["timings"]["prompt_ms"] for r in rows), 2),
        "wall_ms": round(sum(r["wall_ms"] for r in rows), 2),
        "predicted_tokens": tokens,
        "predicted_ms": round(ms, 2),
        "tokens_per_second": round(1000 * tokens / ms, 2),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("compact", type=Path, help="directory produced by shrink.py")
    p.add_argument("--server", default="llama-server")
    p.add_argument("--port", type=int, default=38176)
    p.add_argument("--gpu-layers", type=int, default=99)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--reverse", action="store_true", help="load compact model first")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("need at least one repeat")
    ids = read_json(args.compact / "decn.json")["new_to_old"]
    paths = [args.original, args.compact / "model.gguf"]
    if args.reverse:
        paths.reverse()
    results = [run(args, path) for path in paths]
    a, b = reversed(results) if args.reverse else results
    matches = [x["tokens"] == [ids[t] for t in y["tokens"]] for x, y in zip(a, b)]
    print(
        json.dumps(
            {
                "original": stats(a),
                "compact": stats(b),
                "requests": len(a),
                "identical_token_sequences": sum(matches),
                "identical_text": sum(
                    x["content"] == y["content"] for x, y in zip(a, b)
                ),
                "different_prompts": sorted(
                    {
                        PROMPTS[i % len(PROMPTS)]
                        for i, same in enumerate(matches)
                        if not same
                    }
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
