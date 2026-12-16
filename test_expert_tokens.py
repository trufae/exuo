"""Measure selection per position, even for repeated and byte tokens."""

import base64
import json
from pathlib import Path
import tempfile
import unittest

from expert_tokens import render_report, summarize
from routes import matches


class TokenReport(unittest.TestCase):
    def setUp(self):
        self.plan = dict(
            layers=1, experts_per_layer=3, experts_per_token=2, new_to_old=[[0, 2]]
        )
        self.graph = dict(
            model="original",
            layers=1,
            experts=3,
            k=2,
            samples=[
                dict(
                    name="</script>",
                    tokens=[9, 9, 8, 2],
                    pieces={"9": "木", "8": "木", "2": "<tag>"},
                    routes=base64.b64encode(bytes([0, 1, 0, 2, 1, 2, 2, 1])).decode(),
                )
            ],
        )

    def test_positions(self):
        data = summarize([self.graph], self.plan)
        self.assertEqual(data["samples"][0]["pieces"][0], (9, "木", 2))
        self.assertEqual(
            data["rows"], [dict(layer=0, expert=1, hits=[[3, [0, 1], [1, 1], [2, 1]]])]
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.html"
            render_report(data, out)
            html = out.read_text()
        payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", payload)
        self.assertEqual(json.loads(payload)["samples"][0]["name"], "</script>")

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            summarize([self.graph, dict(self.graph, model="other")], self.plan)
        with self.assertRaisesRegex(ValueError, "surviving"):
            summarize([self.graph], dict(self.plan, new_to_old=[[0, 0]]))
        self.graph["samples"][0]["routes"] = base64.b64encode(bytes(8)).decode()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize([self.graph], self.plan)

    def test_japanese(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return "語をカa。"[ids[0]]

        self.assertEqual(
            [matches(Tokenizer(), i, "japanese", None) for i in range(5)],
            [True, True, True, False, False],
        )
