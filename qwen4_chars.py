"""Optional single-character coverage for the paired ByteLevel Qwen4 export."""

import unicodedata

from vocabulary import BYTE
from weights import read_json

MODES = ("none", "common", "all")


def extra_ids(vocab, mode):
    """Keep character merges, never multi-character words, in source ID order."""
    if mode not in MODES:
        raise ValueError("unknown character selection")
    if mode == "none":
        return []
    keep = set()
    han = []
    for token, idx in vocab.items():
        if not 2 <= len(token) <= 4:
            continue
        try:
            text = bytes(BYTE[c] for c in token).decode()
        except UnicodeDecodeError:
            continue
        if len(text) != 1 or unicodedata.category(text)[0] not in "LM":
            continue
        name = unicodedata.name(text, "")
        if mode == "all" or name.startswith(("ARABIC ", "DEVANAGARI ")):
            keep.add(idx)
        elif name.startswith(
            ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-")
        ):
            han.append(idx)
            # A learned prefix also shortens unseen characters to two pieces.
            if token[:2] in vocab:
                keep.add(vocab[token[:2]])
    keep.update(sorted(han)[:1024])
    return sorted(keep)


def character_ids(source, mode):
    if mode == "none":
        return []
    tok = read_json(source / "tokenizer-compat/tokenizer.json")
    return extra_ids(tok["model"]["vocab"], mode)
