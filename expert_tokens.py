#!/usr/bin/env python3
"""Inspect the token pieces routed to removed experts in offline Exuo graphs."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import numpy as np

from expert_graph import observations
from routes import histogram
from weights import read_json


def summarize(graphs, plan):
    dims = tuple(
        plan[key] for key in ("layers", "experts_per_layer", "experts_per_token")
    )
    layers, width, k = dims
    keep = plan["new_to_old"]
    if len(keep) != layers or not 1 <= k <= width <= 256:
        raise ValueError("invalid pruning map")
    removed = []
    for layer, ids in enumerate(keep):
        if (
            len(set(ids)) != len(ids)
            or len(ids) < k
            or min(ids) < 0
            or max(ids) >= width
        ):
            raise ValueError("invalid surviving experts")
        for expert in sorted(set(range(width)) - set(ids)):
            removed.append(dict(layer=layer, expert=expert, hits=[]))
    if not removed:
        raise ValueError("no removed experts")
    result = dict(model=graphs[0]["model"], k=k, rows=removed, samples=[])
    for graph in graphs:
        if graph["model"] != result["model"] or dims != (
            graph["layers"],
            graph["experts"],
            graph["k"],
        ):
            raise ValueError("incompatible model or graph dimensions")
        for sample in graph["samples"]:
            tokens = np.asarray(sample["tokens"])
            raw = base64.b64decode(sample["routes"], validate=True)
            routes = np.frombuffer(raw, np.uint8).reshape(len(tokens), layers, k)
            histogram(routes, *dims)
            # Store a per-sample dictionary. Different IDs can decode to the
            # same string, particularly individual bytes of UTF-8 characters.
            totals = Counter(tokens.tolist())
            index = {token: i for i, token in enumerate(totals)}
            pieces = [
                (token, sample["pieces"][str(token)], n) for token, n in totals.items()
            ]
            result["samples"].append(
                dict(
                    name=sample["name"],
                    filter=sample.get("filter"),
                    size=len(tokens),
                    pieces=pieces,
                )
            )
            for row in removed:
                match = (routes[:, row["layer"]] == row["expert"]).any(axis=1)
                counts = Counter(tokens[match].tolist())
                # A position is counted once per expert, independent of top-k rank.
                row["hits"].append(
                    [
                        int(match.sum()),
                        *([index[token], n] for token, n in counts.most_common()),
                    ]
                )
    if not result["samples"]:
        raise ValueError("empty graphs")
    return result


def render_report(data, output):
    template = (
        Path(__file__).with_name("expert_tokens.html").read_text(encoding="utf-8")
    )
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    output.write_text(template.replace("<!--data-->", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "plan", type=Path, help="experts.json with the original expert IDs"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("graphs", type=Path, nargs="+")
    args = parser.parse_args()
    render_report(
        summarize([observations(p) for p in args.graphs], read_json(args.plan)),
        args.output,
    )


if __name__ == "__main__":
    main()
