#!/usr/bin/env python3
"""Inventory or physically prune routed experts in a Qwen4 NVFP4 target."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from compare_routes import counts_for
from safe_model import INDEX, header, tensors, write_shard
from weights import copy_range, read_json, write_json

PREFIX = r"model\.language_model\.layers\.(\d+)\.mlp\."
ROUTER = re.compile(PREFIX + r"gate\.weight")
EXPERT = re.compile(PREFIX + r"experts\.(\d+)\.(.+)")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def layout(hidden, intermediate):
    """Expected per-expert ModelOpt NVFP4 matrices with groups of 16."""
    result = {}
    for proj in PROJECTIONS:
        out, width = (
            (hidden, intermediate) if proj == "down_proj" else (intermediate, hidden)
        )
        result[proj + ".weight"] = ("U8", [out, width // 2])
        result[proj + ".weight_scale"] = ("F8_E4M3", [out, width // 16])
        for kind in ("input_scale", "weight_scale_2"):
            result[proj + "." + kind] = ("F32", [])
    return result


def selection(counts, keep):
    # Stable ties favor lower source IDs. Sort the survivors by original ID
    # to preserve router tie order and the physical order of expert groups.
    top = np.argsort(-counts.astype(np.int64), axis=1, kind="stable")[:, :keep]
    return np.sort(top, axis=1).tolist()


def coverage(counts, ids):
    selected = np.take_along_axis(counts, np.asarray(ids), axis=1).sum(axis=1)
    totals = counts.sum(axis=1)
    return {
        "displaced_choices": int((totals - selected).sum()),
        "total_choices": int(totals.sum()),
        "displaced_percent": round(100 * (1 - selected.sum() / totals.sum()), 5),
        "worst_layer_percent": round(100 * (1 - min(selected / totals)), 5),
    }


class ExpertPlan:
    def __init__(self, source, keep=None, sample=None, held=None):
        self.source = source
        self.config = read_json(source / "config.json")
        if (
            self.config.get("model_type") != "qwen4_moe"
            or (source / "decn.json").exists()
        ):
            raise ValueError("expected an original Qwen4 MoE NVFP4 checkpoint")
        if (source / "experts.json").exists():
            raise ValueError("start from the original expert IDs")
        text = self.config["text_config"]
        self.layers = text["num_hidden_layers"]
        self.count = text["num_experts"]
        self.k = text["num_experts_per_tok"]
        self.size = self.count if keep is None else keep
        if not 1 <= self.k <= self.size <= self.count:
            raise ValueError("need top-k <= keep <= expert count")
        if self.size < self.count and sample is None:
            raise ValueError("pruning requires --routes from the original model")
        self.hidden = text["hidden_size"]
        expected = layout(self.hidden, text["moe_intermediate_size"])
        params = ("qwen4_moe", self.layers, self.count, self.k)
        self.counts = counts_for(sample, *params) if sample is not None else None
        self.ids = (
            selection(self.counts, self.size)
            if self.counts is not None
            else [list(range(self.count)) for _ in range(self.layers)]
        )
        self.metrics = {}
        if sample is not None:
            self.metrics["calibration"] = coverage(self.counts, self.ids)
        if held is not None:
            self.metrics["held_out"] = coverage(counts_for(held, *params), self.ids)
        lookup = [{old: new for new, old in enumerate(ids)} for ids in self.ids]
        self.changed = {}
        self.gates = {}
        self.renames = {}
        self.shards = sorted(source.glob("*.safetensors"))
        self.index = {}
        self.total = self.mtp = self.saved = 0
        self.sizes = np.zeros((self.layers, self.count), dtype=np.int64)
        found = {}
        seen = {}
        for path in self.shards:
            info, _ = header(path)
            for name, spec in tensors(info):
                if name in found:
                    raise ValueError(f"duplicate tensor {name}")
                found[name] = path.name
                start, end = spec["data_offsets"]
                n = end - start
                self.total += n
                target = name
                shape = spec["shape"]
                if name.startswith("mtp."):
                    self.mtp += n
                    if self.size < self.count:
                        target = None
                elif match := ROUTER.fullmatch(name):
                    layer = int(match[1])
                    if (
                        layer >= self.layers
                        or layer in self.gates.values()
                        or shape != [self.count, self.hidden]
                        or spec["dtype"] != "BF16"
                    ):
                        raise ValueError(f"unsupported router {name}")
                    self.gates[name] = layer
                    self.changed[name] = n // self.count
                    self.saved += (self.count - self.size) * self.changed[name]
                elif match := EXPERT.fullmatch(name):
                    layer, old, key = int(match[1]), int(match[2]), match[3]
                    if (
                        layer >= self.layers
                        or old >= self.count
                        or expected.get(key) != (spec["dtype"], shape)
                    ):
                        raise ValueError(f"unsupported expert tensor {name}")
                    parts = seen.setdefault((layer, old), set())
                    if key in parts:
                        raise ValueError(f"duplicate expert tensor {name}")
                    parts.add(key)
                    self.sizes[layer, old] += n
                    new = lookup[layer].get(old)
                    target = (
                        None
                        if new is None
                        else name[: match.start(2)] + str(new) + name[match.end(2) :]
                    )
                elif (
                    ".experts." in name
                    or ".mlp.gate." in name
                    or (
                        ".mlp." in name
                        and self.count in shape
                        and ".shared_expert" not in name
                    )
                ):
                    raise ValueError(f"unrecognized expert layout {name}")
                if name != target:
                    self.renames[name] = target
                if target is None:
                    self.saved += n
                else:
                    if target in self.index:
                        raise ValueError(f"duplicate target {target}")
                    self.index[target] = path.name
        if (
            len(self.gates) != self.layers
            or len(seen) != self.layers * self.count
            or any(parts != expected.keys() for parts in seen.values())
        ):
            raise ValueError("missing router or incomplete expert group")
        if read_json(source / INDEX)["weight_map"] != found:
            raise ValueError("shard index does not match checkpoint")

    def report(self):
        return {
            "layers": self.layers,
            "experts_per_layer": self.count,
            "keep": self.size,
            "experts_per_token": self.k,
            "bytes_per_expert": int(self.sizes[0, 0]),
            "routed_expert_bytes": int(self.sizes.sum()),
            "original_tensor_bytes": self.total,
            "mtp_bytes": self.mtp,
            "dropped_mtp_bytes": self.mtp if self.size < self.count else 0,
            "saved_tensor_bytes": self.saved,
            "compact_tensor_bytes": self.total - self.saved,
            **self.metrics,
        }

    def copy(self, src, dest, name, offset, nbytes):
        if name in self.gates:
            width = self.changed[name]
            for old in self.ids[self.gates[name]]:
                copy_range(src, dest, offset + old * width, width)
        else:
            copy_range(src, dest, offset, nbytes)

    def export(self, output):
        if self.size == self.count:
            raise ValueError("supply --keep smaller than the original expert count")
        if (
            output.exists()
            or output.is_symlink()
            or output.resolve().is_relative_to(self.source.resolve())
        ):
            raise ValueError("output must be a new directory outside the source")
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".experts-") as tmp:
            stage = Path(tmp) / "checkpoint"
            stage.mkdir()
            config = self.config.copy()
            text = self.config["text_config"].copy()
            config["text_config"] = text
            text["num_experts"] = self.size
            # The auxiliary multi-token predictor has a separate router, with no
            # calibration data in target-only inference. Omit it as a whole.
            text["mtp_num_hidden_layers"] = 0
            text.pop("mtp", None)
            config["language_model_only"] = True
            write_json(stage / "config.json", config)
            compat = self.source / "tokenizer-compat"
            if not (compat / "tokenizer.json").is_file():
                raise ValueError("missing tokenizer-compat/tokenizer.json")
            (stage / "tokenizer-compat").mkdir()
            for path in compat.iterdir():
                if path.is_file() and path.suffix in (".json", ".jinja", ".txt"):
                    shutil.copyfile(path, stage / "tokenizer-compat" / path.name)
            for name in (
                "generation_config.json",
                "hf_quant_config.json",
                "LICENSE",
                "NOTICE",
            ):
                if (self.source / name).is_file():
                    shutil.copyfile(self.source / name, stage / name)
            for path in self.shards:
                write_shard(self, path, stage / path.name, renames=self.renames)
            write_json(
                stage / INDEX,
                {
                    "metadata": {"total_size": self.total - self.saved},
                    "weight_map": self.index,
                },
            )
            write_json(
                stage / "experts.json", {**self.report(), "new_to_old": self.ids}
            )
            stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "output", nargs="?", type=Path, help="new target-only directory (omits MTP)"
    )
    parser.add_argument("--routes", type=Path, help="calibration counts from routes.py")
    parser.add_argument(
        "--held-out", type=Path, help="separate sample to evaluate displaced choices"
    )
    parser.add_argument(
        "--keep", type=int, help="retain this many routed experts per layer"
    )
    parser.add_argument(
        "--list", action="store_true", help="include per-layer IDs, bytes and counts"
    )
    args = parser.parse_args()
    try:
        plan = ExpertPlan(
            args.source,
            args.keep,
            read_json(args.routes) if args.routes else None,
            read_json(args.held_out) if args.held_out else None,
        )
        result = plan.report()
        if args.list:
            result["new_to_old"] = plan.ids
            result["expert_bytes"] = plan.sizes.tolist()
            if plan.counts is not None:
                result["counts"] = plan.counts.tolist()
        if args.output:
            plan.export(args.output)
        print(json.dumps(result, indent=2))
    except (ValueError, KeyError, OSError, TypeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
