"""Check the per-position graph data and the published examples."""

import base64
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from expert_graph import ROOT, START, encode_sample, observations, render
from routes import histogram


def payload(path):
    return json.loads(
        path.read_text(encoding="utf-8").split(START)[1].split("</script>")[0]
    )


class Graph(unittest.TestCase):
    def test_positions_and_standalone_page(self):
        tok = Tokenizer(models.WordLevel({"中": 0, "test": 1}))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        routes = np.array([[[0, 1]], [[2, 1]], [[2, 0]]])
        sample = encode_sample(
            "</script>", "中 test 中", "han", tok, lambda ids: routes, (1, 3, 2)
        )
        self.assertEqual(sample["tokens"], [0, 0])
        self.assertEqual(base64.b64decode(sample["routes"]), bytes([0, 1, 2, 0]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "page.html"
            render({"samples": [sample]}, out)
            result = payload(out)["samples"][0]
            self.assertEqual(result["name"], "</script>")
            self.assertEqual(result["routes"], sample["routes"])

    def test_published_graph(self):
        data = payload(ROOT / "doc/expert-graph.html")
        self.assertEqual(observations(ROOT / "doc/expert-graph-3d.html"), data)
        dims = (data["layers"], data["experts"], data["k"])
        self.assertEqual(dims, (40, 256, 8))
        total = both = 0
        for sample in data["samples"]:
            positions = len(sample["tokens"])
            routes = np.frombuffer(
                base64.b64decode(sample["routes"]), dtype=np.uint8
            ).reshape(positions, 40, 8)
            counts = histogram(routes, *dims)
            if sample["name"] == "Chinese":
                self.assertEqual(counts[26, 193], 232)
            total += positions
            both += np.count_nonzero(
                (routes[:, 26] == 193).any(1) & (routes[:, 34] == 62).any(1)
            )
        self.assertEqual(total, 3394)
        self.assertEqual(both, 211)
        self.assertNotIn(193, data["survivors"][26])

    def test_convert_graph_offline(self):
        data = {"model": "a</script>b", "samples": [{"name": "中文"}]}
        with tempfile.TemporaryDirectory() as tmp:
            two = Path(tmp) / "two.html"
            three = Path(tmp) / "three.html"
            render(data, two)
            render(observations(two), three, "3d")
            page = three.read_text(encoding="utf-8")
            self.assertEqual(payload(three), data)
            self.assertNotIn(data["model"], page)
            self.assertIn('id="canvas"', page)
            self.assertNotIn("<script src=", page)
            three.write_text("<html></html>", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "embedded observations"):
                observations(three)
