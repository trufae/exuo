#!/usr/bin/env python3
"""Measure per-layer expert usage on UTF-8 documents with a local vLLM server."""

import argparse
import base64
import io
import json
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from tokenizers import Tokenizer

from weights import read_json, write_json

SCRIPTS = {
    "han": ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-"),
    "latin": ("LATIN ",),
    "cyrillic": ("CYRILLIC ",),
    "greek": ("GREEK ",),
    "arabic": ("ARABIC ",),
    "devanagari": ("DEVANAGARI ",),
    "hindi": ("DEVANAGARI ",),
    "hangul": ("HANGUL ",),
    "thai": ("THAI ",),
    "japanese": (
        "CJK UNIFIED IDEOGRAPH-",
        "CJK COMPATIBILITY IDEOGRAPH-",
        "HIRAGANA ",
        "KATAKANA ",
    ),
}


def histogram(routes, layers, experts, top_k):
    if (
        routes.ndim != 3
        or routes.shape[1:] != (layers, top_k)
        or not len(routes)
        or routes.dtype.kind not in "iu"
        or routes.min() < 0
        or routes.max() >= experts
    ):
        raise ValueError(f"invalid expert IDs or unexpected route shape {routes.shape}")
    if np.any(np.diff(np.sort(routes, axis=2), axis=2) == 0):
        raise ValueError("duplicate or unrecorded expert selections")
    return np.stack(
        [
            np.bincount(layer.ravel().astype(np.int64), minlength=experts)
            for layer in routes.transpose(1, 0, 2)
        ]
    )


def collect(port, model, ids):
    # Send the exact IDs we will associate with the router decisions. The last
    # prediction has not been processed by the model, so only prompt rows remain.
    body = {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0}
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        data = json.load(response)
    raw = data["choices"][0].get("routed_experts")
    if not raw:
        raise ValueError(
            "no routes returned, start vLLM with --enable-return-routed-experts"
        )
    routes = np.load(io.BytesIO(base64.b64decode(raw)), allow_pickle=False)
    if len(routes) != len(ids) or data["usage"]["prompt_tokens"] != len(ids):
        raise ValueError("route positions do not match prompt length")
    return routes


def matches(tokenizer, token_id, script, selected):
    if selected is not None and token_id not in selected:
        return False
    if not script:
        return True
    text = tokenizer.decode([token_id], skip_special_tokens=True)
    if script in ("arabic", "devanagari", "hindi", "hangul", "thai"):
        # Vowel signs can be separate tokens. Script names also prefix
        # punctuation such as the Arabic comma and Devanagari danda.
        text = (c for c in text if unicodedata.category(c)[0] in "LM")
    return any(unicodedata.name(c, "").startswith(SCRIPTS[script]) for c in text)


def profile(tokenizer, documents, fetch, text, script=None, selected=None):
    layers, experts, k = (
        text[key] for key in ("num_hidden_layers", "num_experts", "num_experts_per_tok")
    )
    counts = np.zeros((layers, experts), dtype=np.int64)
    # Keep one set of observed (token, expert) pairs per layer, across documents.
    seen = [set() for _ in range(layers)]
    positions = total = 0
    tokens = set()
    for doc in documents:
        ids = tokenizer.encode(doc, add_special_tokens=False).ids
        total += len(ids)
        keep = {i for i in set(ids) if matches(tokenizer, i, script, selected)}
        if not keep:
            continue
        tokens.update(keep)
        mask = np.array([i in keep for i in ids])
        routes = fetch(ids)[mask]
        counts += histogram(routes, layers, experts, k)
        positions += len(routes)
        base = np.asarray(ids, dtype=np.int64)[mask, None] * experts
        for items, layer in zip(seen, routes.transpose(1, 0, 2), strict=True):
            items.update(np.unique(base + layer).tolist())
    if not positions:
        raise ValueError("no positions match this filter")
    distinct = [
        np.bincount(
            np.fromiter(items, dtype=np.int64) % experts, minlength=experts
        ).tolist()
        for items in seen
    ]
    return {
        "positions": positions,
        "total_positions": total,
        "distinct_ids": len(tokens),
        "top_k": k,
        "script": script,
        "filtered_ids": selected is not None,
        "counts": counts.tolist(),
        "distinct": distinct,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("documents", type=Path, nargs="+")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--script",
        choices=SCRIPTS,
        help="filter decoded token pieces by script (hindi is an alias for devanagari)",
    )
    parser.add_argument(
        "--ids", type=Path, help="restrict to this JSON array of original IDs"
    )
    args = parser.parse_args()
    config = read_json(args.source / "config.json")
    path = args.source / "tokenizer.json"
    if not path.exists():
        path = args.source / "tokenizer-compat/tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    ids = read_json(args.ids) if args.ids else None
    if ids is not None and (
        not isinstance(ids, list)
        or not all(
            type(i) is int and i >= 0 and tok.id_to_token(i) is not None for i in ids
        )
    ):
        parser.error("--ids requires a list of source token IDs")
    result = profile(
        tok,
        (doc.read_text(encoding="utf-8") for doc in args.documents),
        lambda ids: collect(args.port, args.model, ids),
        config.get("text_config", config),
        args.script,
        set(ids) if ids is not None else None,
    )
    write_json(args.output, dict(model_type=config["model_type"], **result))
    print(
        result["positions"],
        "positions,",
        result["distinct_ids"],
        "unique IDs,",
        np.count_nonzero(result["counts"]),
        "experts used",
    )


if __name__ == "__main__":
    main()
