#!/usr/bin/env python3
"""Build a standalone expert co-selection graph from a local vLLM server."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from routes import collect, histogram, matches
from weights import read_json

ROOT = Path(__file__).parent
START = '<script id="observations" type="application/json">'


def encode_sample(label, doc, script, tokenizer, fetch, dimensions):
    ids = tokenizer.encode(doc, add_special_tokens=False).ids
    keep = [i for i, t in enumerate(ids) if matches(tokenizer, t, script, None)]
    if not keep:
        raise ValueError(f"no matching tokens for {label}")
    routes = fetch(ids)
    histogram(routes, *dimensions)
    if len(routes) != len(ids):
        raise ValueError("unexpected number of prompt positions")
    tokens = [ids[i] for i in keep]
    return {
        "name": label,
        "filter": script,
        "tokens": tokens,
        "pieces": {i: tokenizer.decode([i]) for i in sorted(set(tokens))},
        "routes": base64.b64encode(routes[keep].astype(np.uint8).tobytes()).decode(
            "ascii"
        ),
    }


def observations(path):
    """Read an existing offline trace without executing the page."""
    html = path.read_text(encoding="utf-8")
    _, marker, after = html.partition(START)
    if not marker:
        raise ValueError("expected an expert graph with embedded observations")
    return json.loads(after.split("</script>", 1)[0])


def render(data, output, view="2d"):
    # The published graph doubles as the template so a copied page works offline.
    template = {"2d": "expert-graph.html", "3d": "expert-graph-3d.html"}[view]
    html = (ROOT / "doc" / template).read_text(encoding="utf-8")
    before, after = html.split(START)
    _, end = after.split("</script>", 1)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    output.write_text(before + START + payload + "</script>" + end, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--view", choices=("2d", "3d"), default="2d")
    parser.add_argument(
        "--from-graph",
        action="store_true",
        help="reuse the trace in a previously exported HTML file, without a server",
    )
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--samples", type=Path, default=ROOT / "examples/routes/samples.json"
    )
    parser.add_argument(
        "--pruning-map",
        type=Path,
        help="experts.json from a separate pruning experiment",
    )
    args = parser.parse_args()
    if args.from_graph:
        if args.pruning_map:
            parser.error("--from-graph uses the original graph's pruning map")
        render(observations(args.source), args.output, args.view)
        return
    config = read_json(args.source / "config.json")
    text = config.get("text_config", config)
    layers, experts, k = (
        text[key] for key in ("num_hidden_layers", "num_experts", "num_experts_per_tok")
    )
    if not 1 <= k <= experts <= 256:
        parser.error(
            "this graph stores expert IDs in a byte and supports up to 256 experts per layer"
        )
    path = args.source / "tokenizer.json"
    if not path.is_file():
        path = args.source / "tokenizer-compat/tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    data = {
        "model": args.model,
        "layers": layers,
        "experts": experts,
        "k": k,
        "samples": [],
    }
    if args.pruning_map:
        plan = read_json(args.pruning_map)
        if (
            plan["layers"] != layers
            or plan["experts_per_layer"] != experts
            or plan["experts_per_token"] != k
        ):
            parser.error("pruning map is incompatible with this source")
        data["survivors"] = plan["new_to_old"]
    for label, filename, script in read_json(args.samples):
        doc = (args.samples.parent / filename).read_text(encoding="utf-8")
        sample = encode_sample(
            label,
            doc,
            script,
            tok,
            lambda ids: collect(args.port, args.model, ids),
            (layers, experts, k),
        )
        print(label, len(sample["tokens"]), flush=True)
        data["samples"].append(sample)
    if not data["samples"]:
        parser.error("supply at least one sample")
    render(data, args.output, args.view)


if __name__ == "__main__":
    main()
