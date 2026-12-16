#!/usr/bin/env python3
"""Measure a local MLX-LM text model. Run once per checkpoint in fresh processes."""

import argparse
import json
import time
from pathlib import Path


def run(source, prompt, limit, repeats):
    import mlx.core as mx
    import mlx_lm

    mx.reset_peak_memory()
    start = time.monotonic()
    model, tokenizer = mlx_lm.load(str(source))
    mx.synchronize()
    result = {
        "device": str(mx.default_device()),
        "load_seconds": round(time.monotonic() - start, 3),
        "active_bytes_after_load": mx.get_active_memory(),
        "load_peak_bytes": mx.get_peak_memory(),
        "requests": [],
    }
    for _ in range(repeats):
        mx.reset_peak_memory()
        start = time.monotonic()
        pieces = []
        for response in mlx_lm.stream_generate(
            model, tokenizer, prompt=prompt, max_tokens=limit
        ):
            if not pieces:
                first = time.monotonic()
            pieces.append(response.text)
        end = time.monotonic()
        result["requests"].append(
            {
                "text": "".join(pieces),
                "prompt_tokens": response.prompt_tokens,
                "generated_tokens": response.generation_tokens,
                "first_ms": round((first - start) * 1000, 3),
                "wall_ms": round((end - start) * 1000, 3),
                "decode_tps": round((len(pieces) - 1) / (end - first), 3)
                if len(pieces) > 1
                else None,
                "peak_bytes": mx.get_peak_memory(),
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--prompt", default="The capital of Spain is")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.tokens < 1 or args.repeats < 1:
        p.error("tokens and repeats must be positive")
    print(
        json.dumps(
            run(args.source, args.prompt, args.tokens, args.repeats),
            indent=2,
            ensure_ascii=False,
        )
    )
