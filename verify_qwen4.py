"""Verify every retained target and DFlash2 row against the original tensors."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from experts import EXPERT, ROUTER
from qwen4_export import CODEBOOKS, OMIT, survivors
from verify import safetensors
from weights import read_json


def compare(original, compact, vocab, experts=None):
    old = dict(safetensors(original))
    used = set()
    total = 0
    for name, (shape, dtype, raw) in safetensors(compact):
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
    print(f"Verified {len(used)} tensors, {total} bytes in {compact.name}", flush=True)
    return total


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
    ids, _ = survivors(
        read_json(trace),
        text["num_hidden_layers"],
        text["num_experts"],
        text["num_experts_per_tok"],
    )
    if ids != read_json(target / "experts.json")["new_to_old"]:
        raise ValueError("expert selection differs from trace")
    before = Tokenizer.from_file(str(source / "tokenizer-compat/tokenizer.json"))
    after = Tokenizer.from_file(str(target / "tokenizer.json"))
    metadata = read_json(target / "decn.json")
    vocab = metadata["new_to_old"]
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
        or len(vocab) != new_mask + 1
        or vocab[new_mask] != mask
    ):
        raise ValueError("invalid reserved DFlash2 mask or ID map")
    for token, i in after.get_vocab().items():
        if before.token_to_id(token) != vocab[i]:
            raise ValueError(f"tokenizer mismatch at {i}")
    compare(draft, bundle / "draft", vocab)
    if compare(source, target, vocab, ids) != report["compact_tensor_bytes"]:
        raise ValueError("unexpected target byte count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "draft", "trace", "bundle"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    verify(args.source, args.draft, args.trace, args.bundle)
