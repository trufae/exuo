"""Non-uniform router sizes, byte fallback and a reserved draft mask."""

from hashlib import sha256
import unittest

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from qwen4_export import build, CODEBOOKS, survivors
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

    def test_combined_export(self):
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
        write_json(source / "config.json", config)
        index = read_json(source / INDEX)
        extra = {
            "lm_head.weight": ("BF16", [rows, 32], 0),
            "model.language_model.embed_tokens.weight": ("BF16", [rows, 32], 0),
            "model.visual.encoder.weight": ("BF16", [8, 8], 7),
        }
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
        report = build(source, draft, sample(), out)
        write_json(
            out / "exuo.json",
            dict(report, trace_sha256=sha256(trace.read_bytes()).hexdigest()),
        )
        self.assertEqual(report["expert_counts"], [3, 2])
        graph = read_json(out / "target/experts.json")
        self.assertEqual(graph["layers"], 2)
        self.assertEqual(graph["experts_per_layer"], 4)
        self.assertEqual(graph["experts_per_token"], 2)
        self.assertLess(report["mask_id"], mask)
        verify(source, draft, trace, out)
        path = out / "draft/model.safetensors"
        with path.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\xff")
        with self.assertRaisesRegex(ValueError, "mismatched rows"):
            verify(source, draft, trace, out)
