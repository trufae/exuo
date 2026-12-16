#!/usr/bin/env python3
"""Rank experts by the difference in selection rate between two prompt samples."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from weights import read_json


def counts_for(sample, model_type, layers, experts, k):
    counts = np.asarray(sample["counts"])
    n = sample["positions"]
    if (
        sample["model_type"] != model_type
        or sample["top_k"] != k
        or counts.shape != (layers, experts)
        or counts.dtype.kind not in "iu"
        or type(n) is not int
        or n <= 0
        or counts.min() < 0
        or counts.max() > n
        or np.any(counts.sum(1) != n * k)
    ):
        raise ValueError("invalid or incompatible route counts")
    return counts


def compare(first, second):
    shape = np.shape(first["counts"])
    params = first["model_type"], *shape, first["top_k"]
    a, b = [counts_for(sample, *params) for sample in (first, second)]
    delta = a / first["positions"] - b / second["positions"]
    for index in np.argsort(-delta.ravel(), kind="stable"):
        layer, expert = np.unravel_index(index, shape)
        yield (
            layer,
            expert,
            a[layer, expert],
            first["distinct"][layer][expert],
            b[layer, expert],
            second["distinct"][layer][expert],
            round(100 * delta[layer, expert], 3),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "layer",
            "expert",
            "first_positions",
            "first_unique_ids",
            "second_positions",
            "second_unique_ids",
            "difference_percentage_points",
        ]
    )
    writer.writerows(compare(read_json(args.first), read_json(args.second)))
