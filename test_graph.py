"""Check the per-position graph data and the published examples."""

import base64
import json
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from itertools import combinations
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
    def test_arabic_and_hindi_samples(self):
        root = ROOT / "examples/routes"
        manifest = json.loads((root / "samples.json").read_text(encoding="utf-8"))
        docs = {name: (path, script) for name, path, script in manifest}
        for name, expected in (("Arabic", "arabic"), ("Hindi", "devanagari")):
            with self.subTest(sample=name):
                path, script = docs[name]
                self.assertEqual(script, expected)
                doc = (root / path).read_text(encoding="utf-8")
                self.assertEqual(len(doc.strip().split("\n\n")), 6)
                vocab = {s: i for i, s in enumerate(sorted(set(doc.split())))}
                tok = Tokenizer(models.WordLevel(vocab))
                tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
                sample = encode_sample(
                    name,
                    doc,
                    script,
                    tok,
                    lambda ids: np.zeros((len(ids), 1, 1), dtype=np.uint8),
                    (1, 1, 1),
                )
                self.assertEqual(sample["tokens"], [vocab[s] for s in doc.split()])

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

    @unittest.skipUnless(shutil.which("node"), "requires Node.js for viewer math")
    def test_3d_relationships(self):
        page = (ROOT / "doc/expert-graph-3d.html").read_text(encoding="utf-8")
        math = page.split('<script id="pair-math">')[1].split("</script>")[0]
        rows = [[1, 0, 3, 5, 6, 8], [0, 2, 4, 3, 8, 7], [2, 0, 5, 3, 6, 8]]
        script = """
        const L=3, E=3, K=2, stride=L*K, groupCount=3;
        const rows=JSON.parse(process.argv[1]).flat();
        function run(scope,min=1,phi=-1){
          const r=calculate({rows,n:9,groups:[],scope,min,phi});
          return Array.from(r.edges);
        }
        console.log(JSON.stringify([run('all'),run('same'),run('near'),run('all',2,0.5)]));
        """
        results = json.loads(
            subprocess.check_output(["node", "-e", math + script, json.dumps(rows)])
        )
        expected = Counter(
            pair for row in rows for pair in combinations(sorted(row), 2)
        )
        for mode, edges in zip(("all", "same", "near", "strong"), results, strict=True):
            actual = {(a, b): c for a, b, c in zip(*[iter(edges)] * 3, strict=True)}
            if mode == "strong":
                # Experts 5 and 6 have the same two hits. Constant columns
                # have undefined correlations and must drop out.
                self.assertEqual(actual, {(5, 6): 2})
            else:
                distance = {"same": 0, "near": 1}.get(mode)
                self.assertEqual(
                    actual,
                    {
                        (a, b): c
                        for (a, b), c in expected.items()
                        if distance is None or b // 3 - a // 3 == distance
                    },
                )

        # All 32,640 pairs pass the 32,000-link bundling threshold.
        dense = """
        const L=1, E=256, K=256, stride=256, groupCount=1;
        const r=calculate({rows:Array.from({length:256},(_,i)=>i),n:256,
          groups:new Uint32Array(256),scope:'all',min:1,phi:-1});
        console.log(JSON.stringify([r.pairs,r.bundled,...r.edges]));
        """
        self.assertEqual(
            json.loads(subprocess.check_output(["node", "-e", math + dense])),
            [32640, True, 0, 0, 32640],
        )
