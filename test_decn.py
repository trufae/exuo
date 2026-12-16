"""Small offline checkpoint fixtures covering both file formats."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gguf
import numpy as np
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from shrink import run
from verify import verify
from vocabulary import BYTE, FALLBACK, select
from weights import read_json, write_json

SYMBOL = {b: s for s, b in BYTE.items()}


def encoded(text):
    return "".join(SYMBOL[b] for b in text.encode())


def bpe():
    vocab = {s: i for i, s in enumerate(BYTE)}
    merges = []
    for s in ("中", "JET", "é", "’", "Ж"):
        word = encoded(s)
        for i in range(1, len(word)):
            merges.append((word[:i], word[i]))
            vocab[word[: i + 1]] = len(vocab)
    return vocab, merges


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.out = self.root / "source", self.root / "small"
        self.src.mkdir()
        self.vocab, self.pairs = bpe()
        self.eos = len(self.vocab)
        self.rows = self.eos + 3  # added EOS and two padding rows
        self.args = SimpleNamespace(
            source=self.src,
            output=self.out,
            profile="latin",
            keep_ids=None,
            qwen4_ple=False,
        )

    def safe(self, *, extra=None, split=False, tied=False):
        tok = Tokenizer(models.BPE(self.vocab, self.pairs))
        tok.decoder = decoders.ByteLevel()
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.add_special_tokens(["<end>"])
        tok.enable_padding(pad_id=self.eos, pad_token="<end>")
        tok.post_processor = processors.TemplateProcessing(
            single="$A <end>", special_tokens=[("<end>", self.eos)]
        )
        tok.save(str(self.src / "tokenizer.json"))
        write_json(
            self.src / "config.json",
            {
                "model_type": "gemma4",
                "text_config": {
                    "vocab_size": self.rows,
                    "eos_token_id": self.eos,
                    "vocab_size_per_layer_input": self.rows,
                },
                "image_token_id": self.eos,
                "tie_word_embeddings": tied,
            },
        )
        write_json(
            self.src / "tokenizer_config.json",
            {"added_tokens_decoder": {str(self.eos): {"content": "<end>"}}},
        )
        write_json(
            self.src / "generation_config.json",
            {
                "eos_token_id": [self.eos],
                "bad_words_ids": [[self.eos, 0]],
                "forced_decoder_ids": [[42, self.eos]],
            },
        )
        (self.src / "chat_template.jinja").write_text("{{ eos_token }}")
        data = {"layer.norm": np.arange(16, dtype=np.float32)}
        for key in ["model.embed_tokens", "model.embed_tokens_per_layer"]:
            data[key + ".weight"] = np.arange(self.rows * 4, dtype=np.uint32).reshape(
                -1, 4
            )
            for suffix in [".scales", ".biases"]:
                data[key + suffix] = np.arange(self.rows * 2, dtype=np.float16).reshape(
                    -1, 2
                )
        if not tied:
            data["lm_head.weight"] = np.arange(self.rows * 6, dtype=np.float32).reshape(
                -1, 6
            )
            data["lm_head.bias"] = np.arange(self.rows, dtype=np.float32)
        data.update(extra or {})
        if split:
            index = {}
            for i, subset in enumerate(
                [list(data)[:1], list(data)[1:4], list(data)[4:]]
            ):
                name = f"model-{i}.safetensors"
                index.update(dict.fromkeys(subset, name))
                save_file({k: data[k] for k in subset}, self.src / name)
            write_json(self.src / "model.safetensors.index.json", {"weight_map": index})
        else:
            save_file(data, self.src / "model.safetensors", metadata={"format": "mlx"})

    def test_shards_special_ids_and_fallback(self):
        self.safe(split=True)
        self.args.output = None
        estimate = run(self.args)
        self.assertFalse(self.out.exists())
        self.args.output = self.out
        self.assertEqual(estimate, run(self.args))
        meta = read_json(self.out / "decn.json")
        mapping = meta["old_to_new"]
        self.assertEqual(mapping[self.vocab[encoded("中")]], -1)
        self.assertEqual(mapping[self.vocab[encoded("Ж")]], -1)
        self.assertGreaterEqual(mapping[self.vocab["JET"]], 0)
        self.assertEqual(meta["merge_dependencies"], 1)
        eos = mapping[self.eos]
        cfg = read_json(self.out / "config.json")
        self.assertEqual(cfg["vocab_size"], eos + 1)
        self.assertEqual(cfg["image_token_id"], eos)
        self.assertEqual(cfg["text_config"]["vocab_size_per_layer_input"], eos + 1)
        self.assertEqual(
            read_json(self.out / "generation_config.json"),
            {
                "eos_token_id": [eos],
                "bad_words_ids": [[eos, 0]],
                "forced_decoder_ids": [[42, eos]],
            },
        )
        self.assertIn(
            str(eos),
            read_json(self.out / "tokenizer_config.json")["added_tokens_decoder"],
        )
        tok = Tokenizer.from_file(str(self.out / "tokenizer.json"))
        self.assertEqual(tok.padding["pad_id"], eos)
        for text in ("JET", "aé’", "中Ж"):
            ids = tok.encode(text).ids
            self.assertEqual(ids[-1], eos)
            self.assertEqual(tok.decode(ids), text)
        self.assertEqual(
            tok.encode("中").ids[:-1], [self.vocab[c] for c in encoded("中")]
        )
        index = read_json(self.out / "model.safetensors.index.json")
        self.assertEqual(
            index["metadata"]["total_size"],
            estimate["original_tensor_bytes"] - estimate["saved_tensor_bytes"],
        )
        verify(self.src, self.out, True)

    def test_tied_and_extra_ids(self):
        self.safe(tied=True)
        keep = self.root / "keep.json"
        write_json(keep, [self.vocab[encoded("中")]])
        self.args.keep_ids = keep
        run(self.args)
        tok = Tokenizer.from_file(str(self.out / "tokenizer.json"))
        self.assertEqual(len(tok.encode("中").ids), 2)
        self.assertNotIn("lm_head.weight", load_file(self.out / "model.safetensors"))
        verify(self.src, self.out, True)
        with self.assertRaisesRegex(ValueError, "new directory"):
            run(self.args)

    def test_calibrated_id_limit(self):
        self.safe()
        self.args.base_limit = 256
        self.args.removed_ids_only = True
        self.args.output = None
        self.assertIn(self.vocab["JET"], run(self.args))
        corpus = self.root / "example.txt"
        corpus.write_text("JET中", encoding="utf-8")
        self.args.keep_text = [corpus]
        self.args.removed_ids_only = False
        self.args.output = self.out
        report = run(self.args)
        self.assertEqual(report["base_limit"], 256)
        self.assertEqual(report["observed_ids"], 2)
        mapping = read_json(self.out / "decn.json")["new_to_old"]
        for s in ("JET", encoded("中"), "JE"):
            self.assertIn(self.vocab[s], mapping)
        self.assertNotIn(self.vocab[encoded("Ж")], mapping)
        verify(self.src, self.out, True, [corpus])

    def test_keep_text_reads_past_inference_limit(self):
        self.safe()
        path = self.src / "tokenizer.json"
        tok = Tokenizer.from_file(str(path))
        tok.enable_truncation(max_length=2)
        tok.enable_padding(length=4, pad_id=self.eos, pad_token="<end>")
        tok.save(str(path))
        corpus = self.root / "example.txt"
        corpus.write_bytes("JET\r\n中".encode())
        self.args.keep_text = [corpus]
        self.assertEqual(run(self.args)["observed_ids"], 4)
        result = Tokenizer.from_file(str(self.out / "tokenizer.json"))
        self.assertIsNotNone(result.token_to_id(encoded("中")))
        self.assertEqual(result.truncation["max_length"], 2)
        self.assertEqual(result.padding["length"], 4)

    def test_removed_id_report_excludes_padding(self):
        self.safe()
        self.args.removed_ids_only = True
        with self.assertRaisesRegex(ValueError, "dry run"):
            run(self.args)
        self.args.output = None
        removed = run(self.args)
        self.assertIn(self.vocab[encoded("中")], removed)
        self.assertNotIn(self.vocab["JET"], removed)
        self.assertLess(max(removed), self.eos)
        self.assertFalse(self.out.exists())

    def test_extra_characters_and_scan_estimate(self):
        self.safe()
        self.args.profile = "ascii"
        files = [self.root / "es", self.root / "symbols"]
        for path, char in zip(files, ["é", "’"]):
            path.write_text(char, encoding="utf-8")
        self.args.keep_chars_files = files
        report = run(self.args)
        mapping = read_json(self.out / "decn.json")["old_to_new"]
        for s in ("é", "’", "JET"):
            self.assertGreaterEqual(mapping[self.vocab[encoded(s)]], 0)
        self.assertEqual(mapping[self.vocab[encoded("中")]], -1)
        self.assertEqual(
            report["saved_bytes_per_full_head_scan"], 28 * report["removed_rows"]
        )
        self.assertEqual(
            report["compact_tensor_bytes"] + report["saved_tensor_bytes"],
            report["original_tensor_bytes"],
        )
        verify(self.src, self.out, True)

    def test_mlx_text_only(self):
        media = np.ones((3, 4), dtype=np.float32)
        self.safe(
            extra={
                "model.audio_tower.layer.weight": media,
                "vision_tower.bias": media,
                "embed_vision.weight": media,
                "layer.embed_audio.weight": media,
            },
            split=True,
        )
        self.args.mlx_text_only = True
        report = run(self.args)
        self.assertEqual(report["omitted_multimodal_bytes"], 3 * media.nbytes)
        index = read_json(self.out / "model.safetensors.index.json")
        self.assertNotIn("vision_tower.bias", index["weight_map"])
        self.assertIn("layer.embed_audio.weight", index["weight_map"])
        self.assertEqual(
            index["metadata"]["total_size"], report["compact_tensor_bytes"]
        )
        verify(self.src, self.out, True)
        meta = read_json(self.out / "decn.json")
        meta["omitted_multimodal_bytes"] += 1
        write_json(self.out / "decn.json", meta)
        with self.assertRaisesRegex(ValueError, "multimodal byte count"):
            verify(self.src, self.out, True)

    def test_remove_media_markers(self):
        from safe_model import MEDIA_TOKENS

        for marker in MEDIA_TOKENS.values():
            self.vocab[marker] = len(self.vocab)
        self.eos = len(self.vocab)
        self.rows = self.eos + 3
        self.safe()
        config = read_json(self.src / "config.json")
        config["image_token_id"] = self.vocab["<|image|>"]
        write_json(self.src / "config.json", config)
        tok = read_json(self.src / "tokenizer.json")
        for marker in MEDIA_TOKENS.values():
            tok["added_tokens"].append(
                {**tok["added_tokens"][0], "content": marker, "id": self.vocab[marker]}
            )
        write_json(self.src / "tokenizer.json", tok)
        self.args.drop_media_tokens = True
        with self.assertRaisesRegex(ValueError, "requires --mlx-text-only"):
            run(self.args)
        self.args.mlx_text_only = True
        keep = self.root / "keep.json"
        write_json(keep, [self.vocab["<|image|>"]])
        self.args.keep_ids = keep
        with self.assertRaisesRegex(ValueError, "excluded media token"):
            run(self.args)
        self.args.keep_ids = None
        run(self.args)
        verify(self.src, self.out, True)
        tok = Tokenizer.from_file(str(self.out / "tokenizer.json"))
        for marker in MEDIA_TOKENS.values():
            self.assertIsNone(tok.token_to_id(marker))
        self.assertIsNotNone(tok.token_to_id("<end>"))
        self.assertNotIn("image_token_id", read_json(self.out / "config.json"))

    def test_text_only_wrong_architecture(self):
        self.safe()
        config = read_json(self.src / "config.json")
        config["model_type"] = "other"
        write_json(self.src / "config.json", config)
        self.args.mlx_text_only = True
        with self.assertRaisesRegex(ValueError, "Gemma 4"):
            run(self.args)

    def test_unknown_axis(self):
        self.safe(extra={"mystery": np.zeros((7, self.rows), dtype=np.float16)})
        with self.assertRaisesRegex(ValueError, "unknown vocabulary axis"):
            run(self.args)
        self.assertFalse(self.out.exists())

    def test_packed_output_rejected(self):
        self.safe(
            tied=True, extra={"lm_head.qweight": np.zeros((2, 8), dtype=np.uint32)}
        )
        with self.assertRaisesRegex(ValueError, "unsupported packed"):
            run(self.args)
        self.assertFalse(self.out.exists())

    def test_unigram(self):
        words = ["<unk>", *sorted(FALLBACK), "日", "a", "ñ"]
        tok = Tokenizer(
            models.Unigram(
                [(word, -1.0) for word in words], unk_id=0, byte_fallback=True
            )
        )
        tok.decoder = decoders.ByteFallback()
        tok.save(str(self.src / "tokenizer.json"))
        write_json(
            self.src / "config.json",
            {"vocab_size": len(words), "tie_word_embeddings": True},
        )
        save_file(
            {
                "model.embed_tokens.weight": np.arange(
                    len(words) * 2, dtype=np.float32
                ).reshape(-1, 2)
            },
            self.src / "model.safetensors",
        )
        run(self.args)
        verify(self.src, self.out, True)
        new = Tokenizer.from_file(str(self.out / "tokenizer.json"))
        self.assertIsNone(new.token_to_id("日"))
        self.assertEqual(new.decode(new.encode("a日ñ").ids), "a日ñ")

    def test_corrupt_rows_detected(self):
        self.safe()
        run(self.args)
        path = self.out / "model.safetensors"
        data = load_file(path)
        data["lm_head.weight"][0, 0] = 123
        save_file(data, path)
        with self.assertRaisesRegex(ValueError, "row mismatch"):
            verify(self.src, self.out)

    def test_bad_output_index(self):
        self.safe(split=True)
        run(self.args)
        path = self.out / "model.safetensors.index.json"
        index = read_json(path)
        index["metadata"]["total_size"] += 1
        write_json(path, index)
        with self.assertRaisesRegex(ValueError, "total_size"):
            verify(self.src, self.out)
        index["weight_map"]["lm_head.weight"] = "missing.safetensors"
        write_json(path, index)
        with self.assertRaisesRegex(ValueError, "shard index"):
            verify(self.src, self.out)

    def test_hashed_model_requires_adapter(self):
        self.safe()
        cfg = read_json(self.src / "config.json")
        cfg["model_type"] = "qwen4_moe"
        cfg["text_config"]["ngram_vocab_size_base"] = 1000
        write_json(self.src / "config.json", cfg)
        with self.assertRaisesRegex(ValueError, "qwen4-ple"):
            run(self.args)
        self.args.qwen4_ple = True
        expert_map = {"new_to_old": [[1, 3], [0, 2]]}
        write_json(self.src / "experts.json", expert_map)
        run(self.args)
        self.assertEqual(read_json(self.out / "source_experts.json"), expert_map)
        verify(self.src, self.out, True)

    def test_fallback_profile(self):
        tokens = [*sorted(FALLBACK), "▁", "▁olá", "ệ", "▁東京"]
        vocab = {s: i for i, s in enumerate(tokens)}
        self.assertEqual(len(select(vocab, [], set(), False, "ascii").ids), 257)
        self.assertEqual(len(select(vocab, [], set(), False, "thor").ids), 258)
        self.assertEqual(len(select(vocab, [], set(), False, "latin").ids), 259)

    def test_gguf_quantized(self):
        self.args.source = self.src / "toy.gguf"
        w = gguf.GGUFWriter(self.args.source, "llama")
        w.add_custom_alignment(64)
        w.add_tokenizer_model("gpt2")
        w.add_token_list([*self.vocab, "<end>"])
        w.add_token_scores([float(i) for i in range(self.eos + 1)])
        w.add_token_types([1] * self.eos + [3])
        w.add_token_merges([" ".join(p) for p in self.pairs])
        w.add_eos_token_id(self.eos)
        w.add_vocab_size(self.eos + 1)
        weights = np.arange((self.eos + 1) * 32, dtype=np.float32).reshape(-1, 32)
        q = gguf.GGMLQuantizationType.Q8_0
        w.add_tensor("token_embd.weight", gguf.quants.quantize(weights, q), raw_dtype=q)
        w.add_tensor("output.weight", weights)
        w.add_tensor("output.bias", weights[:, 0].copy())
        w.add_tensor("output_norm.weight", weights[0])
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        self.args.keep_text = [self.root / "code.txt"]
        self.args.keep_text[0].write_text("JET", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "matching --tokenizer"):
            run(self.args)
        self.args.tokenizer = self.root / "tokenizer.json"
        tok = Tokenizer(models.BPE(self.vocab, self.pairs))
        tok.save(str(self.args.tokenizer))
        with self.assertRaisesRegex(ValueError, "do not match GGUF"):
            run(self.args)
        tok.add_special_tokens(["<end>"])
        tok.save(str(self.args.tokenizer))
        run(self.args)
        verify(self.args.source, self.out, True)
        out = gguf.GGUFReader(self.out / "model.gguf")
        ids = read_json(self.out / "decn.json")["new_to_old"]
        self.assertEqual(out.alignment, 64)
        self.assertEqual(
            out.fields["tokenizer.ggml.eos_token_id"].contents(), len(ids) - 1
        )
        self.assertEqual(out.fields["tokenizer.ggml.scores"].contents(), ids)
        self.assertEqual(out.fields["llama.vocab_size"].contents(), len(ids))
        self.assertNotIn(encoded("中"), out.fields["tokenizer.ggml.tokens"].contents())
        self.assertEqual(out.tensors[0].tensor_type, q)
        self.assertEqual(out.tensors[0].shape.tolist(), [32, len(ids)])


if __name__ == "__main__":
    unittest.main()
