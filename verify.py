#!/usr/bin/env python3
"""Check every selected row against the original without dequantizing either file."""

import argparse
from pathlib import Path

import numpy as np

from weights import read_json


def safetensors(root):
    from safe_model import INDEX, header, tensors

    index = read_json(root / INDEX) if (root / INDEX).is_file() else None
    seen = {}
    total = 0
    for path in sorted(root.glob("*.safetensors")):
        data, base = header(path)
        view = np.memmap(path, mode="r", dtype=np.uint8)
        for name, spec in tensors(data):
            if name in seen:
                raise ValueError(f"duplicate tensor {name}")
            seen[name] = path.name
            a, b = spec["data_offsets"]
            total += b - a
            yield name, (spec["shape"], spec["dtype"], view[base + a : base + b])
    if index is not None and seen != index["weight_map"]:
        raise ValueError("shard index does not match the checkpoint")
    if (
        index is not None
        and index.get("metadata", {}).get("total_size", total) != total
    ):
        raise ValueError("shard index total_size mismatch")


def gguf_tensors(path, metadata):
    import gguf

    reader = gguf.GGUFReader(path)
    for key, field in reader.fields.items():
        if key in (
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.scores",
            "tokenizer.ggml.token_type",
        ) or key.endswith("_token_id"):
            metadata[key] = field.contents()
    for t in reader.tensors:
        yield (
            t.name,
            (t.shape[::-1].tolist(), t.tensor_type, t.data.view(np.uint8).reshape(-1)),
        )


def check_gguf_metadata(old, new, ids):
    if old.keys() != new.keys():
        raise ValueError("GGUF tokenizer metadata missing")
    for key, values in old.items():
        if key.endswith("_token_id"):
            i = new[key]
            if i in (-1, 0xFFFFFFFF):
                matches = i == values
            else:
                matches = 0 <= i < len(ids) and ids[i] == values
        else:
            matches = [values[i] for i in ids] == new[key]
        if not matches:
            raise ValueError(f"{key} remapping mismatch")


def check_fast_tokenizer(source, output, ids, texts):
    from tokenizers import Tokenizer

    original = source / "tokenizer.json"
    if not original.is_file():
        original = source / "tokenizer-compat/tokenizer.json"
    old = Tokenizer.from_file(str(original))
    new = Tokenizer.from_file(str(output / "tokenizer.json"))
    if new.get_vocab_size() != len(ids) or any(
        old.id_to_token(int(i)) != new.id_to_token(j) for j, i in enumerate(ids)
    ):
        raise ValueError("tokenizer rows do not follow the ID map")
    config = read_json(output / "config.json")
    text = config.get("text_config", config)
    if text["vocab_size"] != len(ids) or config.get("vocab_size", len(ids)) != len(ids):
        raise ValueError("inconsistent config vocab_size")
    if texts:
        for tokenizer in (old, new):
            tokenizer.no_truncation()
            tokenizer.no_padding()
        before = after = same = 0
        missing = set()
        for path in texts:
            sample = path.read_bytes().decode("utf-8")
            full = old.encode(sample, add_special_tokens=False).ids
            small = new.encode(sample, add_special_tokens=False).ids
            before += len(full)
            after += len(small)
            same += full == ids[small].tolist()
            missing.update(full)
        missing.difference_update(ids)
        print(
            f"Matched {same}/{len(texts)} files, {before} original tokens, {after} compact tokens"
        )
        if missing:
            print(
                f"Missing {len(missing)} distinct source IDs, first 20 {sorted(missing)[:20]}"
            )


def verify(source, output, full=False, texts=()):
    meta = read_json(output / "decn.json")
    ids = np.asarray(meta["new_to_old"])
    if (
        len(ids) != meta["kept_rows"]
        or not np.all(np.diff(ids) > 0)
        or ids[0] < 0
        or ids[-1] >= meta["original_rows"]
    ):
        raise ValueError("invalid new_to_old map")
    inverse = np.full(meta["original_rows"], -1)
    inverse[ids] = np.arange(len(ids))
    if not np.array_equal(inverse, meta["old_to_new"]):
        raise ValueError("inconsistent old_to_new map")
    if meta["format"] == "gguf":
        if texts:
            raise ValueError("--text requires a fast tokenizer directory")
        old_meta, new_meta = {}, {}
        a = dict(gguf_tensors(source, old_meta))
        b = dict(gguf_tensors(output / "model.gguf", new_meta))
        check_gguf_metadata(old_meta, new_meta, ids)
    else:
        check_fast_tokenizer(source, output, ids, texts)
        a, b = dict(safetensors(source)), dict(safetensors(output))
        if meta.get("omitted_multimodal_bytes"):
            from safe_model import media_tensor

            if read_json(source / "config.json").get("model_type") not in (
                "gemma4",
                "gemma4_unified",
            ):
                raise ValueError("unexpected multimodal omission")
            removed = sum(a.pop(name)[2].size for name in list(a) if media_tensor(name))
            if removed != meta["omitted_multimodal_bytes"]:
                raise ValueError("multimodal byte count mismatch")
    changed = meta["bytes_per_row"]
    if a.keys() != b.keys() or not changed.keys() <= a.keys():
        raise ValueError("tensor name mismatch")
    for name in a:
        shape, dtype, old = a[name]
        new_shape, new_dtype, new = b[name]
        if dtype != new_dtype:
            raise ValueError(f"{name}: dtype mismatch")
        if name in changed:
            if shape[0] != meta["original_rows"] or new_shape != [len(ids), *shape[1:]]:
                raise ValueError(f"{name}: shape mismatch")
            old = old.reshape(shape[0], -1)
            new = new.reshape(len(ids), -1)
            for i in range(0, len(ids), 1024):
                if not np.array_equal(old[ids[i : i + 1024]], new[i : i + 1024]):
                    raise ValueError(f"{name}: row mismatch in block starting at {i}")
        else:
            if shape != new_shape or old.size != new.size:
                raise ValueError(f"{name}: unexpected shape change")
            if full:
                chunk = 8 << 20
                for i in range(0, old.size, chunk):
                    if not np.array_equal(old[i : i + chunk], new[i : i + chunk]):
                        raise ValueError(f"{name}: data mismatch")
    print(
        f"Checked {len(a)} tensor layouts, {len(changed)} remapped tensors, "
        f"{len(ids)} rows each" + (" and all unchanged bytes" if full else "")
    )


def compare_logits(source, output, prompt):
    """Run one forward pass per model. Compare only shared logit coordinates."""
    import mlx.core as mx
    import mlx_lm

    def forward(path):
        model, tokenizer = mlx_lm.load(str(path))
        tokens = tokenizer.encode(prompt)
        logits = model(mx.array([tokens]))[0, -1].astype(mx.float32)
        return tokens, np.array(logits)

    ids = np.asarray(read_json(output / "decn.json")["new_to_old"])
    old_tokens, old_logits = forward(source)
    new_tokens, new_logits = forward(output)
    if not np.array_equal(old_tokens, ids[new_tokens]):
        raise ValueError(
            "prompt tokenization changed, logits are not directly comparable"
        )
    delta = np.abs(old_logits[ids] - new_logits)
    print(
        f"MLX max absolute retained logit difference {delta.max():.6g}, "
        f"mean {delta.mean():.6g}, same greedy winner "
        f"{old_logits.argmax() == ids[new_logits.argmax()]}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--text", type=Path, nargs="+", help="compare fast tokenizer IDs on UTF-8 files"
    )
    parser.add_argument(
        "--mlx-prompt", help="also compare final-position logits via mlx-lm"
    )
    parser.add_argument(
        "--full", action="store_true", help="also read and compare all untouched data"
    )
    args = parser.parse_args()
    verify(args.source, args.output, args.full, args.text)
    if args.mlx_prompt:
        compare_logits(args.source, args.output, args.mlx_prompt)
