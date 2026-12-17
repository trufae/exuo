"""Non-uniform router sizes, byte fallback and a reserved draft mask."""

from hashlib import sha256
import unittest

import numpy as np
import ple_nvfp4 as ple

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from qwen4_chars import extra_ids
from qwen4_export import build, check_removed_ids, CODEBOOKS, held_out_stats, survivors
from safe_model import INDEX, header
import test_decn
import test_experts
from verify_qwen4 import verify
from weights import read_json, write_json


def sample():
    return dict(
        revision="src",
        samples=[dict(positions=20, matching=10)],
        excluded=[[10, 8, 2, 0], [10, 10, 0, 0]],
        retained=[[1, 2, 8, 9], [0, 0, 10, 10]],
    )


class Export(unittest.TestCase):
    def test_character_selection(self):
        symbols = ["中", "ع", "ि", "क", "字", "中文", "Ж", "한", "ป", "😀"]
        vocab = {test_decn.encoded(c): i for i, c in enumerate(symbols)}
        vocab[test_decn.encoded("中")[:2]] = 10
        self.assertEqual(extra_ids(vocab, "none"), [])
        self.assertEqual(extra_ids(vocab, "common"), [0, 1, 2, 3, 4, 10])
        self.assertEqual(extra_ids(vocab, "all"), [0, 1, 2, 3, 4, 6, 7, 8])
        with self.assertRaises(ValueError):
            extra_ids(vocab, "bad")

    def test_exact_calibration(self):
        trace = {"removed_ids_sha256": sha256(b"[1,10]").hexdigest()}
        check_removed_ids(trace, [10, 1])
        with self.assertRaisesRegex(ValueError, "removed token IDs"):
            check_removed_ids(trace, [10, 2])

    def test_held_out(self):
        ids, _ = survivors(sample(), 2, 4, 2)
        data = dict(
            counts=[[1, 0, 0, 1], [1, 1, 0, 0]],
            top_k=2,
            model_type="qwen4_moe",
            positions=1,
        )
        self.assertEqual(
            held_out_stats(data, ids, 4, 2),
            {
                "displaced_held_out": 3,
                "held_out_choices": 4,
                "worst_layer": 1,
                "worst_layer_displaced": 2,
            },
        )
        with self.assertRaisesRegex(ValueError, "route counts"):
            held_out_stats(data, ids, 4, 1)

    def test_strict_cutoff(self):
        # 8 of 10 is exactly 80% and stays. No forced per-layer quota.
        ids, report = survivors(sample(), 2, 4, 2)
        self.assertEqual(ids, [[1, 2, 3], [2, 3]])
        self.assertEqual(report["displaced_retained"], 1)
        self.assertEqual(report["removed"], 3)
        trace = sample()
        trace["excluded"][0][0] -= 1
        with self.assertRaisesRegex(ValueError, "route counts"):
            survivors(trace, 2, 4, 2)

    def test_unseen_experts_stay(self):
        trace = sample()
        trace["excluded"][0] = trace["retained"][0] = [10, 10, 0, 0]
        self.assertEqual(survivors(trace, 2, 4, 2)[0][0], list(range(4)))

    def test_threshold(self):
        for limit in (-1, 101, 80.5, True):
            with self.assertRaisesRegex(ValueError, "threshold"):
                survivors(sample(), 2, 4, 2, limit)
        self.assertEqual(survivors(sample(), 2, 4, 2, 79)[1]["removed"], 4)
        self.assertEqual(survivors(sample(), 2, 4, 2, 95)[1]["removed"], 2)
        self.assertEqual(survivors(sample(), 2, 4, 2, 100)[1]["removed"], 0)
        with self.assertRaisesRegex(ValueError, "too few"):
            survivors(sample(), 2, 4, 2, 0)

    def test_nvfp4_layout_and_rounding(self):
        # E4M3 bytes for 0, .5, 1, 1.5, 2, 3, 4 and 6.
        values = np.array([0, 48, 56, 60, 64, 68, 72, 76], dtype=np.uint8)
        block = np.concatenate((values, values | 128))
        packed, scales = ple.pack(block)
        self.assertEqual(scales.tolist(), [76])
        self.assertEqual(
            packed.tolist(), [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]
        )
        self.assertEqual(float(ple.global_scale(np.array([3], dtype="<f4"))[0]), 0.5)
        self.assertEqual(ple.e4m3()[1], 2**-9)
        self.assertEqual(ple.e4m3()[126], 448)
        self.assertFalse(ple.pack(bytes(16))[0].any())
        with self.assertRaisesRegex(ValueError, "NaN"):
            ple.pack(bytes([255] * 16))
        with self.assertRaisesRegex(ValueError, "scale"):
            ple.global_scale(bytes(4))

    def test_combined_export(self):
        self.combined()

    def test_requantized_export(self):
        self.combined(fp4=True, threshold=95)

    def test_character_export(self):
        self.combined(characters="common")

    def combined(self, fp4=False, threshold=80, characters="none"):
        fixture = test_experts.Prune()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        source, out = fixture.src, fixture.out
        vocab, pairs = test_decn.bpe()
        tok = Tokenizer(models.BPE(vocab, pairs))
        tok.decoder = decoders.ByteLevel()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.add_special_tokens(["<end>"])
        tok.save(str(source / "tokenizer-compat/tokenizer.json"))
        mask = tok.get_vocab_size()
        rows = mask + 2
        config = read_json(source / "config.json")
        config["text_config"].update(
            vocab_size=rows,
            ngram_vocab_size_base=10,
            eos_token_id=mask - 1,
            tie_word_embeddings=False,
        )
        if fp4:
            config["text_config"]["split_ngram_parts"] = 1
            config["quantization_config"] = {
                "quantized_layers": {ple.PREFIX: {"quant_algo": "FP8"}}
            }
        write_json(source / "config.json", config)
        index = read_json(source / INDEX)
        extra = {
            "lm_head.weight": ("BF16", [rows, 32], 0),
            "model.language_model.embed_tokens.weight": ("BF16", [rows, 32], 0),
            "model.visual.encoder.weight": ("BF16", [8, 8], 7),
        }
        table = ple.PREFIX + ".shard_0.weight"
        if fp4:
            extra[table] = ("F8_E4M3", [5, 128], 56)
            extra[ple.GLOBAL] = ("F32", [1], 60)
        name = "model-3.safetensors"
        index["weight_map"].update(dict.fromkeys(extra, name))
        write_json(source / INDEX, index)
        test_experts.shard(source / name, extra)
        draft = source.parent / "draft"
        draft.mkdir()
        write_json(
            draft / "config.json",
            dict(
                vocab_size=rows,
                draft_vocab_size=rows,
                dflash_config=dict(mask_token_id=mask, selector_rank=8),
            ),
        )
        test_experts.shard(
            draft / "model.safetensors", {n: ("BF16", [rows, 8], 1) for n in CODEBOOKS}
        )
        for path in (source / name, draft / "model.safetensors"):
            info, base = header(path)
            with path.open("r+b") as f:
                for spec in info.values():
                    if spec["shape"][0] == rows:
                        f.seek(base + spec["data_offsets"][0])
                        for i in range(rows):
                            f.write(bytes([i % 256]) * (spec["shape"][1] * 2))
        trace = source.parent / "trace.json"
        write_json(trace, sample())
        out.mkdir()
        report = build(source, draft, sample(), out, threshold, fp4, characters)
        self.assertEqual(report["keep_characters"], characters)
        if characters == "common":
            after = Tokenizer.from_file(str(out / "target/tokenizer.json"))
            self.assertEqual(len(after.encode("中").ids), 1)
        write_json(
            out / "exuo.json",
            dict(report, trace_sha256=sha256(trace.read_bytes()).hexdigest()),
        )
        self.assertEqual(report["expert_counts"], [4, 2] if fp4 else [3, 2])
        graph = read_json(out / "target/experts.json")
        self.assertEqual(graph["layers"], 2)
        self.assertEqual(graph["experts_per_layer"], 4)
        self.assertEqual(graph["experts_per_token"], 2)
        self.assertLess(report["mask_id"], mask)
        verify(source, draft, trace, out)
        if fp4:
            path = out / "target" / name
            info, start = header(path)
            self.assertEqual(info[table]["shape"], [5, 64])
            self.assertEqual(info[table + "_scale"]["shape"], [5, 8])
            with path.open("r+b") as f:
                f.seek(start + info[table + "_scale"]["data_offsets"][0])
                f.write(bytes([0]))
            with self.assertRaisesRegex(ValueError, "incorrect PLE block"):
                verify(source, draft, trace, out)
            return
        path = out / "draft/model.safetensors"
        with path.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\xff")
        with self.assertRaisesRegex(ValueError, "mismatched rows"):
            verify(source, draft, trace, out)
