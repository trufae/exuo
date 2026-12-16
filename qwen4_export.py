"""Export a Latin Qwen4 NVFP4 target and matching DFlash2 draft in one pass."""

import argparse
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile

import numpy as np

from compare_routes import counts_for
from experts import ExpertPlan, EXPERT, ROUTER
from safe_model import INDEX, convert, header, tensors, write_shard
from weights import Plan, read_json, write_json

CODEBOOKS = {
    "candidate_selector." + side + "_codebook" for side in ("predecessor", "successor")
}
OMIT = ("mtp.", "model.visual.", "model.audio.", "model.audio_tower.")


def survivors(trace, layers, count, k):
    """Keep the original order, including unobserved experts and exact 80% ties."""
    if any(
        type(row["positions"]) is not int
        or type(row["matching"]) is not int
        or not 0 <= row["matching"] <= row["positions"]
        for row in trace["samples"]
    ):
        raise ValueError("invalid calibration positions")
    groups = []
    for key in ("excluded", "retained"):
        n = sum(
            s["matching"] if key == "excluded" else s["positions"] - s["matching"]
            for s in trace["samples"]
        )
        sample = dict(counts=trace[key], model_type="qwen4_moe", top_k=k, positions=n)
        groups.append(
            counts_for(sample, "qwen4_moe", layers, count, k).astype(np.int64)
        )
    excluded, retained = groups
    drop = excluded > 4 * retained
    ids = [np.flatnonzero(~row).tolist() for row in drop]
    if min(map(len, ids)) < k:
        raise ValueError("too few surviving experts for top-k")
    return ids, {
        "removed": int(drop.sum()),
        "removed_under_five_observations": int(
            (drop & (excluded + retained < 5)).sum()
        ),
        "displaced_retained": int(retained[drop].sum()),
        "retained_choices": int(retained.sum()),
        "displaced_excluded": int(excluded[drop].sum()),
        "excluded_choices": int(excluded.sum()),
    }


def remap(name, lookup):
    if name.startswith(OMIT):
        return None
    if match := EXPERT.fullmatch(name):
        new = lookup[int(match[1])].get(int(match[2]))
        return (
            None
            if new is None
            else name[: match.start(2)] + str(new) + name[match.end(2) :]
        )
    return name


class Rows:
    """The target head, draft codebooks and each router have different axes."""

    def __init__(self, selection, original_rows, ids, gates, words):
        self.vocab = Plan(selection, original_rows, "safetensors")
        self.vocab.changed = words
        self.gates = gates
        self.ids = ids
        self.changed = {**words, **gates}
        self.lengths = {name: self.vocab.size for name in words}
        self.lengths.update({name: len(self.keep(name)) for name in gates})

    def keep(self, name):
        return self.ids[int(ROUTER.fullmatch(name)[1])]

    def copy(self, src, dest, name, offset, nbytes):
        if name in self.gates:
            width = self.gates[name]
            src.seek(offset)
            data = src.read(nbytes)
            if len(data) != nbytes:
                raise ValueError("truncated router")
            for old in self.keep(name):
                dest.write(data[old * width : (old + 1) * width])
        else:
            self.vocab.copy(src, dest, name, offset, nbytes)


def write_draft(source, dest, config, selection, original_rows):
    path = source / "model.safetensors"
    info, _ = header(path)
    rank = config["dflash_config"]["selector_rank"]
    if {n for n, s in tensors(info) if original_rows in s["shape"]} != CODEBOOKS:
        raise ValueError("unexpected draft vocabulary tensors")
    for name in CODEBOOKS:
        if (
            info[name]["shape"] != [original_rows, rank]
            or info[name]["dtype"] != "BF16"
        ):
            raise ValueError(f"unsupported draft tensor {name}")
    rows = Rows(
        selection, original_rows, [], {}, {name: rank * 2 for name in CODEBOOKS}
    )
    for key in ("vocab_size", "draft_vocab_size"):
        if config[key] != original_rows:
            raise ValueError("incompatible DFlash2 vocabulary")
        config[key] = len(selection.ids)
    draft = config["dflash_config"]
    draft["mask_token_id"] = selection.remap(draft["mask_token_id"])
    dest.mkdir()
    write_json(dest / "config.json", config)
    write_shard(rows, path, dest / path.name, row_counts=rows.lengths)


def build(source, draft, trace, dest):
    inventory = ExpertPlan(source)
    if trace["revision"] != source.name:
        raise ValueError("route trace does not match target revision")
    ids, stats = survivors(trace, inventory.layers, inventory.count, inventory.k)
    lookup = [{old: new for new, old in enumerate(layer)} for layer in ids]
    target = dest / "target"
    target.mkdir()
    args = argparse.Namespace(
        source=source,
        qwen4_ple=True,
        keep_ids=[],
        keep_chars=set(),
        profile="latin",
        base_limit=None,
    )
    plan = convert(args, target, metadata_only=True)
    config = read_json(target / "config.json")
    draft_config = read_json(draft / "config.json")
    # This row is outside the tokenizer. Keep it as a reserved embedding and
    # never add the mask string to the tokenizer's user-visible vocabulary.
    mask = draft_config["dflash_config"]["mask_token_id"]
    if mask < plan.sel.original_tokens or mask >= plan.rows:
        raise ValueError("expected a DFlash2 mask in the original padding")
    selected = replace(plan.sel, ids=plan.sel.ids + [mask])
    size = len(selected.ids)
    text = config["text_config"]
    text.update(
        vocab_size=size,
        mtp_num_hidden_layers=0,
        exuo_experts_per_layer=list(map(len, ids)),
    )
    text.pop("mtp", None)
    if "vocab_size" in config:
        config["vocab_size"] = size
    config["language_model_only"] = True
    write_json(target / "config.json", config)
    write_json(
        target / "decn.json",
        dict(
            profile="latin",
            original_rows=plan.rows,
            kept_rows=size,
            requires_qwen4_ple_adapter=True,
            new_to_old=selected.ids,
            old_to_new=[selected.mapping.get(i, -1) for i in range(plan.rows)],
        ),
    )
    write_draft(draft, dest / "draft", draft_config, selected, plan.rows)

    rows = Rows(selected, plan.rows, ids, inventory.changed, plan.changed)
    renamed = {name: remap(name, lookup) for name in inventory.index}
    index = {
        new: inventory.index[name] for name, new in renamed.items() if new is not None
    }
    if len(index) != sum(n is not None for n in renamed.values()):
        raise ValueError("duplicate compact tensor")
    total = 0
    for path in inventory.shards:
        out = target / path.name
        print("Exporting", path.name, flush=True)
        write_shard(rows, path, out, renames=renamed, row_counts=rows.lengths)
        if out.exists():
            # Bound dirty pages on unified-memory machines before launching vLLM.
            with out.open("rb") as f:
                os.fsync(f.fileno())
            info, _ = header(out)
            total += sum(
                s["data_offsets"][1] - s["data_offsets"][0] for _, s in tensors(info)
            )
    write_json(target / INDEX, {"metadata": {"total_size": total}, "weight_map": index})
    write_json(
        target / "experts.json",
        dict(
            layers=inventory.layers,
            experts_per_layer=inventory.count,
            experts_per_token=inventory.k,
            new_to_old=ids,
            **stats,
        ),
    )
    return dict(
        target_revision=source.name,
        draft_revision=draft.name,
        original_rows=plan.rows,
        compact_rows=size,
        mask_id=selected.remap(mask),
        original_tensor_bytes=inventory.total,
        compact_tensor_bytes=total,
        expert_counts=list(map(len, ids)),
        **stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "draft", "trace", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare every retained tensor before publishing",
    )
    args = parser.parse_args()
    out = args.output
    if (
        out.exists()
        or out.is_symlink()
        or any(
            out.resolve().is_relative_to(p.resolve()) for p in (args.source, args.draft)
        )
    ):
        parser.error("output must be a new directory outside the source models")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".qwen4-") as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        report = build(args.source, args.draft, read_json(args.trace), stage)
        report["trace_sha256"] = sha256(args.trace.read_bytes()).hexdigest()
        write_json(stage / "exuo.json", report)
        if args.verify:
            from verify_qwen4 import verify

            verify(args.source, args.draft, args.trace, stage)
        stage.rename(out)
        print(report)


if __name__ == "__main__":
    main()
