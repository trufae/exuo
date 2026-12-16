"""Small sharded NVFP4 target with a separate MTP shard."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from experts import ExpertPlan, layout
from safe_model import INDEX, header
from verify_experts import verify
from weights import read_json, write_json


def shard(path, data):
    raw = bytearray()
    info = {}
    widths = {"BF16": 2, "F8_E4M3": 1, "U8": 1, "F32": 4}
    for name, (dtype, shape, fill) in data.items():
        start = len(raw)
        raw.extend(bytes([fill]) * (math.prod(shape) * widths[dtype]))
        info[name] = {"shape": shape, "dtype": dtype, "data_offsets": [start, len(raw)]}
    buf = json.dumps(info).encode()
    buf += b" " * (-len(buf) % 8)
    path.write_bytes(len(buf).to_bytes(8, "little") + buf + raw)


class Prune(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src, self.out = root / "src", root / "out"
        compat = self.src / "tokenizer-compat"
        compat.mkdir(parents=True)
        write_json(compat / "tokenizer.json", {})
        text = {
            "num_hidden_layers": 2,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "hidden_size": 32,
            "moe_intermediate_size": 16,
            "mtp_num_hidden_layers": 1,
        }
        write_json(
            self.src / "config.json", {"model_type": "qwen4_moe", "text_config": text}
        )
        self.index = {}
        shards = [{}, {}, {"mtp.layers.0.dummy": ("BF16", [4], 9)}]
        for layer in range(2):
            prefix = f"model.language_model.layers.{layer}.mlp."
            shards[0][prefix + "gate.weight"] = ("BF16", [4, 32], 0)
            shards[1][prefix + "shared_expert.down_proj.weight"] = (
                "BF16",
                [32, 16],
                44,
            )
            for i in range(4):
                for key, (dtype, shape) in layout(32, 16).items():
                    name = f"{prefix}experts.{i}.{key}"
                    shards[i % 2][name] = (dtype, shape, i + layer * 4)
        for i, data in enumerate(shards):
            name = f"model-{i}.safetensors"
            self.index.update(dict.fromkeys(data, name))
            shard(self.src / name, data)
        write_json(self.src / INDEX, {"weight_map": self.index})
        path = self.src / "model-0.safetensors"
        info, base = header(path)
        with path.open("r+b") as f:
            for name, spec in info.items():
                if name.endswith(".gate.weight"):
                    f.seek(base + spec["data_offsets"][0])
                    for j in range(4):
                        f.write(bytes([j]) * 64)
        self.sample = {
            "model_type": "qwen4_moe",
            "top_k": 2,
            "positions": 10,
            "counts": [[0, 8, 2, 10], [9, 1, 7, 3]],
        }

    def test_remap_across_shards(self):
        plan = ExpertPlan(self.src, 2, self.sample, self.sample)
        self.assertEqual(plan.ids, [[1, 3], [0, 2]])
        self.assertEqual(plan.report()["held_out"]["displaced_percent"], 15)
        plan.export(self.out)
        self.assertFalse((self.out / "model-2.safetensors").exists())
        self.assertEqual(
            read_json(self.out / INDEX)["weight_map"][
                "model.language_model.layers.0.mlp.experts.0.up_proj.weight"
            ],
            "model-1.safetensors",
        )
        verify(self.src, self.out)
        with self.assertRaisesRegex(ValueError, "new directory"):
            plan.export(self.out)
        path = self.out / "model-0.safetensors"
        info, base = header(path)
        offset = info["model.language_model.layers.0.mlp.gate.weight"]["data_offsets"][
            0
        ]
        with path.open("r+b") as f:
            f.seek(base + offset)
            self.assertEqual(f.read(128), bytes([1]) * 64 + bytes([3]) * 64)
            f.seek(base + offset)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "byte mismatch"):
            verify(self.src, self.out)

    def test_bad_selection(self):
        self.assertEqual(ExpertPlan(self.src).report()["saved_tensor_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "top-k"):
            ExpertPlan(self.src, 1, self.sample)
        with self.assertRaisesRegex(ValueError, "requires --routes"):
            ExpertPlan(self.src, 3)
        self.sample["counts"][0][1] = 9
        with self.assertRaisesRegex(ValueError, "route counts"):
            ExpertPlan(self.src, 3, self.sample)
        self.assertFalse(self.out.exists())

    def test_missing_projection(self):
        (self.src / "model-1.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete expert group"):
            ExpertPlan(self.src, 3, self.sample)
