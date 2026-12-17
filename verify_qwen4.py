"""Verify every retained target and DFlash2 row against the original tensors."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import ple_nvfp4 as ple
from qwen4_chars import character_ids
from experts import EXPERT, ROUTER
from qwen4_export import CODEBOOKS, OMIT, check_removed_ids, survivors
from verify import safetensors
from weights import read_json


def verify_ple(old, new):
    global_name = ple.GLOBAL + "_2"
    shape, dtype, scale = new.pop(global_name)
    old_shape, old_dtype, raw = old.pop(ple.GLOBAL)
    if (
        (shape, dtype) != ([1], "F32")
        or (old_shape, old_dtype) != (shape, dtype)
        or not np.array_equal(scale, ple.global_scale(raw).view(np.uint8))
    ):
        raise ValueError("invalid PLE global scale")
    total = scale.size
    for name in list(old):
        if not ple.SHARD.fullmatch(name):
            continue
        shape, dtype, raw = old.pop(name)
        layouts = ple.layouts(name, dict(shape=shape, dtype=dtype))
        for key, spec, length in layouts:
            actual_shape, actual_dtype, data = new[key]
            if (
                actual_shape != spec["shape"]
                or actual_dtype != spec["dtype"]
                or data.size != length
            ):
                raise ValueError(f"invalid packed layout for {key}")
        codes, scales = new.pop(name)[2], new.pop(name + "_scale")[2]
        offset = 0
        for packed, blocks in ple.chunks(raw):
            end = offset + len(blocks)
            if not np.array_equal(
                codes[8 * offset : 8 * end], packed
            ) or not np.array_equal(scales[offset:end], blocks):
                raise ValueError(f"incorrect PLE block in {name}")
            offset = end
        total += codes.size + scales.size
    return total


def compare(original, compact, vocab, experts=None, fp4=False):
    old = dict(safetensors(original))
    used = set()
    new = dict(safetensors(compact))
    total = verify_ple(old, new) if fp4 else 0
    count = len(new)
    for name, (shape, dtype, raw) in new.items():
        source = name
        rows = None
        if experts is not None and (match := EXPERT.fullmatch(name)):
            i, j = int(match[1]), int(match[2])
            source = name[: match.start(2)] + str(experts[i][j]) + name[match.end(2) :]
        elif experts is not None and (match := ROUTER.fullmatch(name)):
            rows = experts[int(match[1])]
        elif name in CODEBOOKS or name in (
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
        ):
            rows = vocab
        if source in used or source.startswith(OMIT):
            raise ValueError(f"duplicate or excluded {name}")
        used.add(source)
        dims, expected_type, data = old[source]
        wanted = dims if rows is None else [len(rows), *dims[1:]]
        if shape != wanted or dtype != expected_type:
            raise ValueError(f"unexpected tensor layout for {name}")
        total += raw.size
        if rows is None:
            if data.size != raw.size:
                raise ValueError(f"unexpected tensor length for {name}")
            for start in range(0, raw.size, 8 << 20):
                part = slice(start, start + (8 << 20))
                if not np.array_equal(data[part], raw[part]):
                    raise ValueError(f"mismatched bytes for {name}")
        else:
            before, after = data.reshape(dims[0], -1), raw.reshape(len(rows), -1)
            for start in range(0, len(rows), 1024):
                part = slice(start, start + 1024)
                if not np.array_equal(before[rows[part]], after[part]):
                    raise ValueError(f"mismatched rows for {name}")
    for name in old.keys() - used:
        if experts is not None:
            if name.startswith(OMIT):
                continue
            if (match := EXPERT.fullmatch(name)) and int(match[2]) not in experts[
                int(match[1])
            ]:
                continue
        raise ValueError(f"missing retained tensor {name}")
    print(
        f"Verified {count} unmodified/remapped tensors plus packed PLE, {total} bytes in {compact.name}"
        if fp4
        else f"Verified {len(used)} tensors, {total} bytes in {compact.name}",
        flush=True,
    )
    return total


def check_special_ids(source, target, vocab):
    """Check ID-valued fields independently of tokenizer metadata."""
    for filename in ("config.json", "generation_config.json"):
        if not (source / filename).is_file():
            continue
        old, new = (read_json(root / filename) for root in (source, target))
        for section in (None, "text_config"):
            before = old if section is None else old.get(section, {})
            after = new if section is None else new.get(section, {})
            for key, value in before.items():
                if not key.endswith(("_token_id", "_token_ids")) or value is None:
                    continue
                actual = after.get(key)
                if isinstance(value, int):
                    value, actual = [value], [actual]
                if (
                    not isinstance(actual, list)
                    or not all(
                        type(i) is int and 0 <= i < len(vocab) - 1 for i in actual
                    )
                    or [vocab[i] for i in actual] != value
                ):
                    raise ValueError(f"{filename} {key} mapping mismatch")


def verify(source, draft, trace, bundle):
    report = read_json(bundle / "exuo.json")
    target = bundle / "target"
    if (
        report["target_revision"] != source.name
        or report["draft_revision"] != draft.name
        or report["trace_sha256"] != sha256(trace.read_bytes()).hexdigest()
    ):
        raise ValueError("unexpected source or trace")
    text = read_json(source / "config.json")["text_config"]
    calibration = read_json(trace)
    ids, _ = survivors(
        calibration,
        text["num_hidden_layers"],
        text["num_experts"],
        text["num_experts_per_tok"],
        report.get("threshold_percent", 80),
    )
    if ids != read_json(target / "experts.json")["new_to_old"]:
        raise ValueError("expert selection differs from trace")
    before = Tokenizer.from_file(str(source / "tokenizer-compat/tokenizer.json"))
    after = Tokenizer.from_file(str(target / "tokenizer.json"))
    metadata = read_json(target / "decn.json")
    vocab = metadata["new_to_old"]
    if "removed_ids_sha256" in calibration:
        base = before.get_vocab(with_added_tokens=False)
        check_removed_ids(calibration, set(base.values()).difference(vocab))
    characters = report.get("keep_characters", "none")
    if characters != metadata.get("keep_characters", "none") or not set(
        character_ids(source, characters)
    ).issubset(vocab[:-1]):
        raise ValueError("inconsistent character selection")
    compact = read_json(target / "config.json")
    reduced = compact["text_config"]
    selector = read_json(bundle / "draft/config.json")
    if not (
        compact["language_model_only"]
        and reduced["mtp_num_hidden_layers"] == 0
        and reduced["num_experts_per_tok"] == text["num_experts_per_tok"]
        and reduced["exuo_experts_per_layer"]
        == list(map(len, ids))
        == report["expert_counts"]
        and reduced["vocab_size"]
        == selector["vocab_size"]
        == selector["draft_vocab_size"]
        == len(vocab)
        == report["compact_rows"]
        == metadata["kept_rows"]
        and metadata["requires_qwen4_ple_adapter"]
        and metadata["original_rows"] == text["vocab_size"]
    ):
        raise ValueError("inconsistent compact configuration")
    inverse = np.full(metadata["original_rows"], -1)
    inverse[vocab] = np.arange(len(vocab))
    if not np.array_equal(inverse, metadata["old_to_new"]):
        raise ValueError("invalid old_to_new map")
    mask = read_json(draft / "config.json")["dflash_config"]["mask_token_id"]
    new_mask = read_json(bundle / "draft/config.json")["dflash_config"]["mask_token_id"]
    if (
        vocab != sorted(set(vocab))
        or new_mask != after.get_vocab_size()
        or new_mask != report["mask_id"]
        or len(vocab) != new_mask + 1
        or vocab[new_mask] != mask
    ):
        raise ValueError("invalid reserved DFlash2 mask or ID map")
    check_special_ids(source, target, vocab)
    for token, i in after.get_vocab().items():
        if before.token_to_id(token) != vocab[i]:
            raise ValueError(f"tokenizer mismatch at {i}")
    compare(draft, bundle / "draft", vocab)
    fp4 = report.get("ple_dtype", "fp8") == "nvfp4"
    if fp4:
        quant = compact["quantization_config"]["quantized_layers"][ple.PREFIX]
        if quant.get("quant_algo") != "NVFP4" or quant.get("group_size") != 16:
            raise ValueError("invalid PLE quantization metadata")
    if fp4 != (reduced.get("ple_embedding_dtype") == "nvfp4"):
        raise ValueError("mismatched PLE configuration")
    if compare(source, target, vocab, ids, fp4) != report["compact_tensor_bytes"]:
        raise ValueError("unexpected target byte count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "draft", "trace", "bundle"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.source, args.draft, args.trace, args.bundle)
