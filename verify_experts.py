#!/usr/bin/env python3
"""Verify every retained expert, router row and unchanged tensor against the source."""

import argparse
from pathlib import Path

import numpy as np

from experts import EXPERT, ROUTER
from safe_model import INDEX
from verify import safetensors
from weights import read_json


def verify(source, output):
    old = read_json(source / "config.json")["text_config"]
    new = read_json(output / "config.json")["text_config"]
    meta = read_json(output / "experts.json")
    ids = np.asarray(meta["new_to_old"])
    if (
        ids.shape != (old["num_hidden_layers"], new["num_experts"])
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= old["num_experts"]
        or not np.all(ids[:, 1:] > ids[:, :-1])
        or new["num_experts_per_tok"] != old["num_experts_per_tok"]
        or new["mtp_num_hidden_layers"] != 0
    ):
        raise ValueError("invalid expert map or configuration")
    index = read_json(output / INDEX)
    src_index = read_json(source / INDEX)["weight_map"]
    original = dict(safetensors(source))
    used = set()
    total = 0
    for name, (shape, dtype, raw) in safetensors(output):
        origin = name
        if match := EXPERT.fullmatch(name):
            layer, expert = int(match[1]), int(match[2])
            origin = (
                name[: match.start(2)] + str(ids[layer, expert]) + name[match.end(2) :]
            )
        if (
            origin in used
            or origin.startswith("mtp.")
            or src_index[origin] != index["weight_map"][name]
        ):
            raise ValueError(f"invalid tensor or index for {name}")
        used.add(origin)
        total += raw.size
        target_shape, kind, expected = original[origin]
        if match := ROUTER.fullmatch(name):
            rows = ids[int(match[1])]
            target_shape = [len(rows), *target_shape[1:]]
            expected = expected.reshape(old["num_experts"], -1)[rows].ravel()
        if dtype != kind or shape != target_shape or raw.size != expected.size:
            raise ValueError(f"layout mismatch for {name}")
        chunk = 8 << 20
        for start in range(0, raw.size, chunk):
            if not np.array_equal(
                raw[start : start + chunk], expected[start : start + chunk]
            ):
                raise ValueError(f"byte mismatch for {name}")
    survivors = [set(layer) for layer in ids.tolist()]
    for name in original.keys() - used:
        if name.startswith("mtp."):
            continue
        match = EXPERT.fullmatch(name)
        if not match or int(match[2]) in survivors[int(match[1])]:
            raise ValueError(f"missing retained tensor {name}")
    if (
        total != meta["compact_tensor_bytes"]
        or total != index["metadata"]["total_size"]
        or len(index["weight_map"]) != len(used)
    ):
        raise ValueError("output size or index mismatch")
    print(f"Checked {len(used)} tensors, {total} bytes and {ids.size} routed experts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.source, args.output)
