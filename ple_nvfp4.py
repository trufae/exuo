"""Repack Qwen4 PLE E4M3 weights into E2M1 with one E4M3 scale per 16 values."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
import re

import numpy as np


PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
SHARD = re.compile(re.escape(PREFIX) + r"\.shard_(\d+)\.weight")
GLOBAL = PREFIX + ".weight_scale"
LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def e4m3():
    codes = np.arange(127)
    return (
        (codes % 8 + 8 * (codes >= 8)) * np.exp2(np.maximum(codes // 8, 1) - 10)
    ).astype(np.float32)


@lru_cache(maxsize=1)
def codebook():
    # Keep the absolute block maximum as a raw FP8 scale byte. Moving the
    # divisor of six into the global FP32 scale avoids rounding each scale.
    values = e4m3()
    totals = values[:, None, None] * LEVELS
    errors = np.abs(6 * values[None, :, None] - totals)
    # Prefer the even code on exact ties.
    order = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.uint8)
    lut = order[np.argmin(errors[:, :, order], axis=2)]
    signed = np.zeros((128, 256), dtype=np.uint8)
    signed[:127, :127] = lut
    signed[:127, 128:255] = lut | 8
    return signed


def pack(raw):
    x = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 16)
    scales = (x & 127).max(axis=1)
    if np.any(scales == 127):
        raise ValueError("NaN in source PLE FP8 table")
    nibbles = codebook()[scales[:, None], x]
    packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
    return packed.reshape(-1), scales


def chunks(raw):
    # Work in bounded batches, including during independent verification.
    step = 2 << 20
    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(raw), step * workers):
            views = [
                raw[j : j + step]
                for j in range(i, min(i + step * workers, len(raw)), step)
            ]
            yield from pool.map(pack, views)


def global_scale(raw):
    (scale,) = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid PLE FP8 global scale")
    return np.array([scale / 6], dtype="<f4")


def layouts(name, spec):
    rows, cols = spec["shape"]
    if spec["dtype"] != "F8_E4M3" or cols != 128 or rows <= 0:
        raise ValueError("expected FP8 PLE rows of width 128")
    return [
        (name, dict(shape=[rows, cols // 2], dtype="U8"), rows * cols // 2),
        (
            name + "_scale",
            dict(shape=[rows, cols // 16], dtype="F8_E4M3"),
            rows * cols // 16,
        ),
    ]


def write(src, dest, length):
    data = src.read(length)
    if len(data) != length:
        raise ValueError("truncated PLE shard")
    scales = bytearray()
    for codes, block_scales in chunks(memoryview(data)):
        dest.write(codes)
        scales.extend(block_scales)
    dest.write(scales)


def update_config(config):
    quant = config.get("quantization_config", config.get("quantization"))
    if (
        not quant
        or quant["quantized_layers"].get(PREFIX, {}).get("quant_algo") != "FP8"
    ):
        raise ValueError("expected a single FP8 Qwen4 PLE table")
    quant["quantized_layers"][PREFIX] = dict(quant_algo="NVFP4", group_size=16)
    groups = quant.get("config_groups", {})
    for group in list(groups):
        if PREFIX in groups[group]["targets"]:
            groups[group]["targets"].remove(PREFIX)
            if not groups[group]["targets"]:
                del groups[group]
    if groups:
        (group,) = (
            g
            for g in groups.values()
            if g["weights"]["num_bits"] == 4 and g["weights"].get("group_size") == 16
        )
        group["targets"].append(PREFIX)
    if "text_config" in config:
        config["text_config"]["ple_embedding_dtype"] = "nvfp4"
