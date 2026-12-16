"""One ordered vocabulary selection for the tokenizer, metadata and weights."""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

# GPT-2 reversibly maps all 256 bytes onto printable Unicode characters.
_printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
BYTE = {chr(i): i for i in _printable}
BYTE.update(
    {chr(256 + j): b for j, b in enumerate(sorted(set(range(256)) - set(_printable)))}
)
FALLBACK = {f"<0x{i:02X}>" for i in range(256)}


def allowed(char, profile):
    n = ord(char)
    if n < 128:
        return True
    if profile == "ascii":
        return False
    if n <= 0x024F or 0x2000 <= n <= 0x206F:
        return True
    return profile == "latin" and (
        "LATIN" in unicodedata.name(char, "") or 0x0300 <= n <= 0x036F
    )


@dataclass
class Selection:
    ids: list[int]
    merges: list
    dependencies: int
    original_tokens: int
    missing_bytes: list[int]
    removed_ids: list[int]

    def __post_init__(self):
        self.mapping = {old: new for new, old in enumerate(self.ids)}

    def remap(self, value):
        if type(value) is int:
            if value in (-1, -100, 0xFFFFFFFF):
                return value
            if value not in self.mapping:
                raise ValueError(f"unmapped token ID {value}")
            return self.mapping[value]
        if isinstance(value, list):
            return [self.remap(x) for x in value]
        if value is not None:
            raise ValueError(f"unknown token ID format: {str(value)[:80]}")
        return None


def select(
    vocab,
    merges,
    protected,
    byte_level,
    profile,
    keep_chars=(),
    excluded=(),
    base_limit=None,
):
    """Select whole tokens and recursively keep every merge path to them."""
    if len(set(vocab.values())) != len(vocab) or not vocab:
        raise ValueError("empty vocabulary or duplicate IDs")
    if any(type(i) is not int or i < 0 for i in vocab.values()):
        raise ValueError("invalid vocabulary ID")
    kept = set(protected)
    if not kept.issubset(vocab.values()):
        raise ValueError(
            f"unknown protected IDs: {sorted(kept.difference(vocab.values()))[:8]}"
        )
    missing = []
    if byte_level:
        # Some BPEs (e.g. SmolLM2) never learned every byte. Preserve
        # their actual alphabet, including control bytes and UTF-8 fragments.
        missing = sorted(BYTE[s] for s in BYTE.keys() - vocab.keys())
        if any(32 <= i < 127 for i in missing):
            raise ValueError("missing printable ASCII in GPT-2 byte alphabet")
        kept.update(vocab[s] for s in BYTE.keys() & vocab.keys())
    else:
        if not FALLBACK <= vocab.keys():
            raise ValueError("expected all 256 <0xXX> fallback tokens")
        kept.update(vocab[s] for s in FALLBACK)

    for s, i in vocab.items():
        if i in kept or i in excluded:
            continue
        if byte_level:
            try:
                raw = bytes(BYTE[c] for c in s)
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue  # Some UTF-8 fragments will be needed by retained merges.
            except KeyError as e:
                raise ValueError(f"non-byte token {s!r} in ByteLevel vocabulary") from e
        else:
            text = s.replace("▁", " ")
        if (
            base_limit is not None
            and i >= base_limit
            and len(text) > 1
            and any(c.isalpha() for c in text)
        ):
            continue
        if all(allowed(c, profile) or c in keep_chars for c in text):
            kept.add(i)

    parents = defaultdict(list)
    results = []
    for pair in merges:
        parts = pair.split(" ") if isinstance(pair, str) else pair
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"invalid BPE pair {pair!r}")
        a, b = parts
        try:
            result = vocab[a + b]
            parents[result].extend((vocab[a], vocab[b]))
        except KeyError as e:
            raise ValueError(f"BPE pair references missing token {e}") from e
        results.append(result)
    initial = len(kept)
    todo = list(kept)
    while todo:
        for i in parents.get(todo.pop(), ()):
            if i not in kept:
                kept.add(i)
                todo.append(i)
    if kept.intersection(excluded):
        raise ValueError(
            "excluded media token required by configuration, keep IDs or merges"
        )
    filtered = [p for p, i in zip(merges, results) if i in kept]
    removed = sorted(i for i in vocab.values() if i not in kept)
    return Selection(
        sorted(kept), filtered, len(kept) - initial, len(vocab), missing, removed
    )


def token_ids(obj, convert):
    """Visit ID fields in model, generation, tokenizer and processor configs."""
    for k, v in obj.items():
        if k == "added_tokens_decoder":
            obj[k] = {str(convert(int(i))): entry for i, entry in v.items()}
        elif k == "forced_decoder_ids" and v:
            obj[k] = [[position, convert(i)] for position, i in v]
        elif k == "sequence_bias" and v:
            raise ValueError("sequence_bias requires manual remapping")
        elif re.search(r"(^|_)token_(ids?|index)$", k) or k in {
            "suppress_tokens",
            "begin_suppress_tokens",
            "bad_words_ids",
            "force_words_ids",
            "decoder_start_token_id",
            "stop_token_ids",
        }:
            obj[k] = convert(v)
        elif isinstance(v, dict):
            token_ids(v, convert)


def post_ids(post, convert):
    if not post:
        return
    kind = post["type"]
    if kind == "TemplateProcessing":
        for v in post["special_tokens"].values():
            v["ids"] = convert(v["ids"])
    elif kind in ("BertProcessing", "RobertaProcessing"):
        for key in ("cls", "sep"):
            post[key][1] = convert(post[key][1])
    elif kind == "Sequence":
        for item in post["processors"]:
            post_ids(item, convert)
    elif kind != "ByteLevel":
        raise ValueError(f"unsupported post-processor {kind}")


def compact_tokenizer(tok, configs, args, excluded=()):
    model = tok["model"]
    kind = model["type"]
    if kind == "BPE":
        if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
            raise ValueError("BPE affixes are unsupported")
        base = model["vocab"]
        decoder = tok.get("decoder") or {}
        byte_level = decoder.get("type") == "ByteLevel" or any(
            x["type"] == "ByteLevel" for x in decoder.get("decoders", [])
        )
        if not byte_level and not model.get("byte_fallback"):
            raise ValueError("need a ByteLevel decoder or byte fallback")
    elif kind == "Unigram" and model.get("byte_fallback"):
        base = {s: i for i, (s, _) in enumerate(model["vocab"])}
        byte_level = False
    else:
        raise ValueError(
            "expected ByteLevel BPE or byte-fallback BPE/Unigram tokenizer.json"
        )
    if set(base.values()) != set(range(len(base))):
        raise ValueError("base vocabulary must be dense")
    vocab = dict(base)
    protected = set(args.keep_ids)
    for entry in tok["added_tokens"]:
        i = entry["id"]
        if vocab.setdefault(entry["content"], i) != i:
            raise ValueError("conflicting added token")
        protected.add(i)
    if model.get("unk_token") is not None:
        protected.add(base[model["unk_token"]])

    def visit(convert):
        for config in configs.values():
            token_ids(config, convert)
        post_ids(tok.get("post_processor"), convert)
        if tok.get("padding"):
            tok["padding"]["pad_id"] = convert(tok["padding"]["pad_id"])
        if model.get("unk_id") is not None:
            model["unk_id"] = convert(model["unk_id"])

    def protect(value):
        if isinstance(value, list):
            for i in value:
                protect(i)
        elif type(value) is int and 0 <= value < 0xFFFFFFFF:
            protected.add(value)
        return value

    visit(protect)
    selection = select(
        vocab,
        model.get("merges", []),
        protected,
        byte_level,
        args.profile,
        args.keep_chars,
        excluded,
        args.base_limit,
    )
    visit(selection.remap)
    for entry in tok["added_tokens"]:
        entry["id"] = selection.remap(entry["id"])
    if kind == "BPE":
        model["vocab"] = {
            s: selection.mapping[i] for s, i in base.items() if i in selection.mapping
        }
        model["merges"] = selection.merges
    else:
        model["vocab"] = [model["vocab"][i] for i in selection.ids if i < len(base)]
    return selection
