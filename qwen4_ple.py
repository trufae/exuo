#!/usr/bin/env python3
"""Generate a private Qwen4 PLE override for the Thor vLLM image on stdout."""

import sys

INIT = """        self.eos_token_id = int(config.eos_token_id)
        self.unigram_vocab_size = int(config.vocab_size)"""
COMPACT_INIT = """        import json
        with open("/model/decn.json", encoding="utf-8") as f:
            decn = json.load(f)
        original_ids = decn["new_to_old"]
        if not (decn["requires_qwen4_ple_adapter"]
                and len(original_ids) == config.vocab_size
                and original_ids == sorted(set(original_ids))
                and 0 <= original_ids[0] <= original_ids[-1] < decn["original_rows"]):
            raise ValueError("invalid decn ID map")
        self.register_buffer("decn_original_ids", torch.tensor(original_ids, dtype=torch.int64),
                             persistent=False)
        self.eos_token_id = original_ids[int(config.eos_token_id)]
        self.unigram_vocab_size = decn["original_rows"]"""
COMPUTE = """        input_ids = input_ids.reshape(-1)
        num_reqs = query_start_loc.numel() - 1"""
COMPACT_COMPUTE = """        # Both history and current IDs must address the same original hash buckets.
        input_ids = self.decn_original_ids[input_ids.reshape(-1)]
        ngram_context = self.decn_original_ids[ngram_context]
        num_reqs = query_start_loc.numel() - 1"""


def patch(source):
    for before, after in ((INIT, COMPACT_INIT), (COMPUTE, COMPACT_COMPUTE)):
        if source.count(before) != 1:
            raise ValueError(
                "unexpected Qwen4 implementation, need vllmqwen-mjolnir:qwen4-pr92"
            )
        source = source.replace(before, after)
    compile(source, "ngram_embedding.py", "exec")
    return source


if __name__ == "__main__":
    sys.stdout.write(patch(sys.stdin.read()))
