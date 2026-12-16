#!/usr/bin/env python3
"""Measure llama-server buffer allocations and concurrent coding checks on GGUF."""

import argparse
import hashlib
import json
import re
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from check_chat import check
from weights import read_json

CASES = Path(__file__).parent / "examples/coding.json"
BUFFER = re.compile(
    r"(\S+)\s+(model|KV|output|compute) buffer size\s*=\s*([0-9.]+) MiB"
)


def memory(log):
    sizes = {}
    for device, kind, value in BUFFER.findall(log):
        key = device + " " + kind
        sizes[key] = round(sizes.get(key, 0) + float(value), 2)
    if not all(
        any(name.endswith(" " + part) for name in sizes)
        for part in ("KV", "model", "compute")
    ):
        raise ValueError("could not identify llama-server buffer sizes at verbosity 4")
    return sizes


def retrieval_cases(slots, lines):
    """Make independent, deterministic Python modules with tags at different depths."""
    if lines < 1:
        raise ValueError("--code-lines must be positive")
    cases = []
    for i in range(slots):
        tag = hashlib.sha256(f"{lines}-{i}".encode()).hexdigest()[:10]
        module = [f"# Module {i}"]
        module.extend(
            f"def f{j}(x): return x + {(j * 17 + i) % 1000}" for j in range(lines)
        )
        module.insert(1 + lines * (2 * i + 1) // (2 * slots), f'BUILD_TAG = "{tag}"')
        prompt = (
            "Read this Python module.\n```python\n"
            + "\n".join(module)
            + "\n```\nWhat is the exact value of BUILD_TAG? "
            "Return only the string, no quotes or explanation."
        )
        cases.append(("retrieval", prompt, tag))
    return cases


def concurrent_checks(args, cases):
    def slots():
        with urlopen(
            f"http://127.0.0.1:{args.port}/slots", timeout=args.timeout
        ) as response:
            return json.load(response)

    info = slots()
    if len(info) != args.parallel or any(
        slot["n_ctx"] != args.context for slot in info
    ):
        raise ValueError("allocated context or slot count differs from request")
    barrier = threading.Barrier(args.parallel)

    def job(index):
        barrier.wait(timeout=60)
        return check(
            args.port, "coding", cases[index :: args.parallel], timeout=args.timeout
        )

    start = time.monotonic()
    peak = 0
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(job, i) for i in range(args.parallel)]
        while not all(task.done() for task in futures):
            peak = max(peak, sum(slot["is_processing"] for slot in slots()))
            time.sleep(0.02)
        rows = [None] * len(cases)
        for i, task in enumerate(futures):
            rows[i :: args.parallel] = task.result()
    if any(row["input"] + row["output"] > args.context for row in rows):
        raise ValueError("one or more requests exceeded the allocated context")
    return {
        "peak_busy_slots": peak,
        "wall_seconds": round(time.monotonic() - start, 3),
        "exact": sum(r["exact"] for r in rows),
        "input_tokens": sum(r["input"] for r in rows),
        "output_tokens": sum(r["output"] for r in rows),
        "rows": rows,
    }


def run(args):
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    cases = (
        read_json(args.cases)
        if args.code_lines is None
        else retrieval_cases(args.parallel, args.code_lines)
    )
    if not 1 <= args.parallel <= len(cases) or args.context < 1:
        raise ValueError("need a positive context and 1 to number-of-cases slots")
    cmd = [
        args.server,
        "-m",
        str(args.model),
        "--alias",
        "coding",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "-ngl",
        str(args.gpu_layers),
        "-fa",
        "on",
        "-np",
        str(args.parallel),
        "-c",
        str(args.context * args.parallel),
        "-ctk",
        args.cache,
        "-ctv",
        args.cache,
        "--no-kv-unified",
        "--reasoning",
        "off",
        "--ctx-checkpoints",
        "0",
        "--fit",
        "off",
        "--cache-ram",
        "0",
        "-lv",
        "4",
    ]
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    with tempfile.TemporaryFile() as logs:
        proc = subprocess.Popen(cmd, stdout=logs, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    logs.seek(0)
                    raise RuntimeError(logs.read().decode(errors="replace")[-2000:])
                try:
                    with urlopen(
                        f"http://127.0.0.1:{args.port}/health", timeout=2
                    ) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("llama-server did not become ready")
            result = concurrent_checks(args, cases)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        logs.seek(0)
        buffers = memory(logs.read().decode(errors="replace"))
    return {
        "model": args.model.name,
        "workload": args.cases.name if args.code_lines is None else "retrieval",
        "code_lines": args.code_lines,
        "slots": args.parallel,
        "context_per_slot": args.context,
        "cache": args.cache,
        "buffers_mib": buffers,
        "buffer_sum_mib": round(sum(buffers.values()), 2),
        "kv_mib": round(sum(v for k, v in buffers.items() if k.endswith(" KV")), 2),
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    workload = p.add_mutually_exclusive_group()
    workload.add_argument("--cases", type=Path, default=CASES)
    workload.add_argument(
        "--code-lines",
        type=int,
        help="retrieve a build tag from N generated functions per slot",
    )
    p.add_argument("--server", default="llama-server")
    p.add_argument("--port", type=int, default=38406)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--context", type=int, default=32768, help="tokens per slot")
    p.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="HTTP timeout in seconds for each chat or slot request",
    )
    p.add_argument("--cache", choices=("f16", "q8_0", "q4_0"), default="f16")
    p.add_argument("--gpu-layers", type=int, default=99)
    print(json.dumps(run(p.parse_args()), indent=2, ensure_ascii=False))
