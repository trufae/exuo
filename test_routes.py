import unittest

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from compare_routes import compare
from routes import histogram, matches, profile


class Routes(unittest.TestCase):
    def test_script_letters_and_marks(self):
        arabic = ["العربية", "xب", "\u0651"]
        devanagari = ["हिन्दी", "xक", "\u093f"]
        korean = ["한", "가", "ᄀ"]
        thai = ["ต", "ั", "ไทย"]
        other = ["๑", "๛", "،", "؟", "١", "\u061c", "।", "१", "Hindi", "�"]
        pieces = arabic + devanagari + korean + thai + other
        tok = Tokenizer(models.WordLevel({s: i for i, s in enumerate(pieces)}))
        for script, expected in (
            ("hangul", korean),
            ("thai", thai),
            ("arabic", arabic),
            ("devanagari", devanagari),
            ("hindi", devanagari),
        ):
            with self.subTest(script=script):
                self.assertEqual(
                    [s for i, s in enumerate(pieces) if matches(tok, i, script, None)],
                    expected,
                )

    def test_script_and_exact_ids_preserve_context(self):
        tok = Tokenizer(models.WordLevel({"中": 0, "文": 1, "abc": 2}))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        text = {"num_hidden_layers": 1, "num_experts": 3, "num_experts_per_tok": 2}

        def fetch(ids):
            self.assertEqual(ids, [0, 2, 1, 0])
            return np.array([[[0, 1]], [[2, 1]], [[1, 2]], [[0, 2]]])

        a = profile(tok, ["中 abc 文 中"] * 2, fetch, text, "han", {0, 2})
        b = profile(tok, ["中 abc 文 中"], fetch, text, "latin")
        self.assertEqual(a["counts"], [[4, 2, 2]])
        self.assertEqual(a["distinct"], [[1, 1, 1]])
        self.assertEqual(b["counts"], [[0, 1, 1]])
        a["model_type"] = b["model_type"] = "toy"
        self.assertEqual(next(compare(a, b)), (0, 0, 4, 1, 0, 0, 100))
        b["positions"] = 2
        with self.assertRaises(ValueError):
            list(compare(a, b))

    def test_reject_bad_routes(self):
        for bad in ([[[0, 0]]], [[[-1, 0]]], [[[0, 3]]], [[1, 2]], [[[1.0, 2.0]]]):
            with self.assertRaises(ValueError):
                histogram(np.array(bad), 1, 3, 2)
