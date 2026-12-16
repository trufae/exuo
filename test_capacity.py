import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bench_capacity import concurrent_checks, memory, retrieval_cases


class CapacityTests(unittest.TestCase):
    def test_buffers(self):
        log = """
        load_tensors: CPU_Mapped model buffer size = 123.40 MiB
        load_tensors: CUDA0 model buffer size = 45.67 MiB
        llama_kv_cache: CUDA0 KV buffer size = 100.00 MiB
        llama_kv_cache: CUDA0 KV buffer size = 15.62 MiB
        llama_context: CUDA_Host compute buffer size = 18.00 MiB
        llama_context: CUDA0 compute buffer size = 48.12 MiB
        llama_context: CUDA_Host output buffer size = 4.00 MiB
        """
        buffers = memory(log)
        self.assertEqual(buffers["CUDA0 KV"], 115.62)
        self.assertEqual(buffers["CPU_Mapped model"], 123.40)
        self.assertEqual(buffers["CUDA_Host output"], 4.0)
        self.assertAlmostEqual(sum(buffers.values()), 354.81)
        with self.assertRaisesRegex(ValueError, "buffer sizes"):
            memory(log.replace(" KV ", " unknown "))

    def test_retrieval(self):
        cases = retrieval_cases(4, 20)
        self.assertEqual(cases, retrieval_cases(4, 20))
        self.assertEqual(len({row[2] for row in cases}), 4)
        for _, prompt, expected in cases:
            self.assertIn(f'BUILD_TAG = "{expected}"', prompt)
            self.assertEqual(prompt.count("def f"), 20)
        with self.assertRaises(ValueError):
            retrieval_cases(1, 0)

    @patch("bench_capacity.urlopen")
    @patch("bench_capacity.check")
    def test_slots(self, check, urlopen):
        args = SimpleNamespace(parallel=2, context=1024, port=0, timeout=600)
        slots = [{"n_ctx": 1024, "is_processing": True}] * 2
        urlopen.return_value.__enter__.return_value.read.return_value = b"[]"
        with self.assertRaisesRegex(ValueError, "slot count"):
            concurrent_checks(args, [0, 1, 2])
        check.side_effect = lambda port, model, cases, timeout: [
            {"exact": i < 2, "input": 5, "output": 2, "index": i} for i in cases
        ]
        with patch("bench_capacity.json.load", return_value=slots):
            result = concurrent_checks(args, [0, 1, 2])
        self.assertEqual([r["index"] for r in result["rows"]], [0, 1, 2])
        self.assertEqual(result["input_tokens"], 15)
        self.assertEqual(result["output_tokens"], 6)
        self.assertEqual(result["exact"], 2)
        self.assertEqual(check.call_args.kwargs["timeout"], 600)
