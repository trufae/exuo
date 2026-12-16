"""Hugging Face and MLX-LM safetensors checkpoints with a fast tokenizer."""

import json
import shutil

from safetensors import safe_open
from tokenizers import Tokenizer

from vocabulary import compact_tokenizer
from weights import Plan, read_json, write_json

INDEX = "model.safetensors.index.json"

# MLX-LM's Gemma 4 text loader discards these modules in Model.sanitize.
MEDIA_MODULES = {
    "audio_tower",
    "vision_tower",
    "multi_modal_projector",
    "embed_audio",
    "embed_vision",
    "vision_embedder",
}


def media_tensor(name):
    return name.removeprefix("model.").partition(".")[0] in MEDIA_MODULES


MEDIA_TOKENS = {
    "image": "<|image|>",
    "audio": "<|audio|>",
    "video": "<|video|>",
    "boi": "<|image>",
    "eoi": "<image|>",
    "boa": "<|audio>",
    "eoa": "<audio|>",
}


def remove_media_markers(tok, configs):
    """Only remove known Gemma markers with matching IDs in the base vocabulary."""
    config = configs["config.json"]
    vocab = tok["model"]["vocab"]
    if tok["model"]["type"] != "BPE" or not all(
        s in vocab for s in MEDIA_TOKENS.values()
    ):
        raise ValueError("expected Gemma 4 BPE media markers")
    ids = {vocab[s] for s in MEDIA_TOKENS.values()}
    for role, token in MEDIA_TOKENS.items():
        for node in (config, config["text_config"]):
            for suffix in ("_token_id", "_token_index"):
                if node.pop(role + suffix, vocab[token]) != vocab[token]:
                    raise ValueError(f"inconsistent media ID for {token}")
    config.pop("vision_soft_tokens_per_image", None)
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        settings = configs.get(name, {})
        settings.pop("processor_class", None)
        for node in (settings, settings.get("model_specific_special_tokens", {})):
            for role, token in MEDIA_TOKENS.items():
                if node.pop(role + "_token", token) != token:
                    raise ValueError(f"unexpected media marker for {role}")
        for key in ("extra_special_tokens", "additional_special_tokens"):
            if key in settings:
                settings[key] = [
                    s for s in settings[key] if s not in MEDIA_TOKENS.values()
                ]
        for i in ids:
            settings.get("added_tokens_decoder", {}).pop(str(i), None)
    tok["added_tokens"] = [
        t for t in tok["added_tokens"] if t["content"] not in MEDIA_TOKENS.values()
    ]
    return ids


def header(path):
    # Have the reference reader validate offsets, dtypes and physical length.
    with safe_open(path, framework="numpy"), path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        data = json.loads(f.read(length))
    return data, 8 + length


def tensors(info):
    return sorted(
        ((k, v) for k, v in info.items() if k != "__metadata__"),
        key=lambda item: item[1]["data_offsets"],
    )


def write_shard(plan, source, out, *, renames=None, row_counts=None, expand=None):
    info, base = header(source)
    renames = renames or {}
    if plan.changed.keys().isdisjoint(info) and renames.keys().isdisjoint(info):
        shutil.copyfile(source, out)
        return
    result = {k: v for k, v in info.items() if k == "__metadata__"}
    offset = 0
    ranges = []
    for name, spec in tensors(info):
        target = renames.get(name, name)
        if target is None:
            continue
        if target in result:
            raise ValueError(f"duplicate output tensor {target}")
        start, stop = spec["data_offsets"]
        ranges.append((name, base + start, stop - start))
        length = stop - start
        if name in plan.changed:
            rows = row_counts[name] if row_counts is not None else plan.size
            spec["shape"][0] = rows
            length = plan.changed[name] * rows
        layout = expand(target, spec) if expand else None
        for key, entry, size in layout or [(target, spec, length)]:
            if key in result:
                raise ValueError(f"duplicate output tensor {key}")
            result[key] = entry
            entry["data_offsets"] = [offset, offset + size]
            offset += size
    if not ranges:
        return
    raw = json.dumps(result, separators=(",", ":"), ensure_ascii=False).encode()
    raw += b" " * (-len(raw) % 8)
    with source.open("rb") as src, out.open("xb") as dest:
        dest.write(len(raw).to_bytes(8, "little"))
        dest.write(raw)
        for name, start, length in ranges:
            plan.copy(src, dest, name, start, length)
    with safe_open(out, framework="numpy"):
        pass


def convert(args, out, *, metadata_only=False):
    root = args.source
    config = read_json(root / "config.json")
    text = config.get("text_config", config)
    text_only = getattr(args, "mlx_text_only", False)
    if text_only:
        if (
            config.get("model_type") not in ("gemma4", "gemma4_unified")
            or text is config
        ):
            raise ValueError("--mlx-text-only requires a Gemma 4 MLX directory")
        config["language_model_only"] = True
        config.pop("audio_config", None)
        config.pop("vision_config", None)
    rows = text["vocab_size"]
    ple = bool(text.get("ngram_vocab_size_base") or text.get("ple_layer_ids"))
    if ple and config.get("model_type") != "qwen4_moe":
        raise ValueError("unsupported hashed embeddings")
    if ple and out and not args.qwen4_ple:
        raise ValueError(
            "Qwen4 hashes original IDs. Use --qwen4-ple with the supplied vLLM adapter"
        )
    if (root / "decn.json").exists():
        raise ValueError("use the original checkpoint as input")
    tokenizer = (
        root if (root / "tokenizer.json").exists() else root / "tokenizer-compat"
    )
    if not (tokenizer / "tokenizer.json").exists():
        raise ValueError(
            "missing tokenizer.json in model or tokenizer-compat directory"
        )
    configs = {"config.json": config}
    names = ["generation_config.json", "hf_quant_config.json", "quantize_config.json"]
    if not ple and not text_only:
        names += [
            "processor_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        ]
    for name in names + ["tokenizer_config.json", "special_tokens_map.json"]:
        path = (
            tokenizer
            if name in ("tokenizer_config.json", "special_tokens_map.json")
            else root
        ) / name
        if path.is_file():
            configs[name] = read_json(path)
    if any(c.get("auto_map") for c in configs.values()):
        raise ValueError("custom auto_map code requires a model-specific adapter")
    tok = read_json(tokenizer / "tokenizer.json")
    excluded = (
        remove_media_markers(tok, configs)
        if getattr(args, "drop_media_tokens", False)
        else set()
    )
    sel = compact_tokenizer(tok, configs, args, excluded)
    plan = Plan(sel, rows, "safetensors")
    plan.ple = ple
    for node in (config, text) if text is not config else (text,):
        for k in ("vocab_size", "vocab_size_per_layer_input"):
            if node.get(k):
                if node[k] != rows:
                    raise ValueError(f"{k} differs from text vocabulary size")
                node[k] = plan.size
    # MLX-LM's Gemma 4 wrapper overwrites the nested value with its own
    # top-level default (262144) if this field is absent from the source.
    if config.get("model_type") in ("gemma4", "gemma4_unified"):
        config["vocab_size"] = plan.size
    if ple:
        config["language_model_only"] = True

    # AddedToken entries can overlap base IDs. Check the actual Rust loader.
    fast = Tokenizer.from_str(json.dumps(tok, ensure_ascii=False))
    expected = tok["model"]["vocab"]
    if isinstance(expected, list):
        expected = {s: i for i, (s, _) in enumerate(expected)}
    expected = {**expected, **{a["content"]: a["id"] for a in tok["added_tokens"]}}
    if fast.get_vocab() != expected or len(expected) != plan.size:
        raise ValueError("tokenizer assigned inconsistent IDs")

    index = read_json(root / INDEX) if (root / INDEX).is_file() else None
    shards = sorted(root.glob("*.safetensors"))
    if not shards or (len(shards) > 1 and not index):
        raise ValueError(
            "expected one safetensors file or a model.safetensors.index.json"
        )
    found = {}
    omitted = {}
    for shard in shards:
        info, _ = header(shard)
        for name, spec in tensors(info):
            if name in found:
                raise ValueError(f"duplicate tensor {name}")
            if "ngram_embedding" in name and not ple:
                raise ValueError("unsupported hashed embeddings")
            found[name] = shard.name
            start, end = spec["data_offsets"]
            if text_only and media_tensor(name):
                omitted[name] = None
                plan.total += end - start
                plan.saved += end - start
                plan.omitted_bytes += end - start
                continue
            plan.tensor(name, spec["shape"], end - start)
    if index and found != index["weight_map"]:
        raise ValueError("shard index does not match the checkpoint")
    if any(n.endswith("embed_tokens_per_layer.weight") for n in found):
        text["vocab_size_per_layer_input"] = plan.size
    tied = text.get("tie_word_embeddings", config.get("tie_word_embeddings"))
    plan.check(untied=tied is False)
    if not out:
        return plan

    for name, doc in configs.items():
        write_json(out / name, doc)
    if ple and (root / "experts.json").is_file():
        # Keep the original layer-local expert IDs alongside the vocabulary
        # map. The byte counts in this file refer to the prior pruning step.
        shutil.copyfile(root / "experts.json", out / "source_experts.json")
    write_json(out / "tokenizer.json", tok)
    if (tokenizer / "added_tokens.json").is_file():
        added = read_json(tokenizer / "added_tokens.json")
        if excluded:
            for marker in MEDIA_TOKENS.values():
                added.pop(marker, None)
        if any(expected.get(s) != sel.remap(i) for s, i in added.items()):
            raise ValueError("added_tokens.json disagrees with tokenizer.json")
        write_json(out / "added_tokens.json", {s: expected[s] for s in added})
    if (tokenizer / "vocab.json").exists() and tok["model"]["type"] == "BPE":
        write_json(out / "vocab.json", tok["model"]["vocab"])
        if (tokenizer / "merges.txt").exists():
            with (out / "merges.txt").open("w", encoding="utf-8") as f:
                f.write("#version: 0.2\n")
                for pair in sel.merges:
                    f.write((pair if isinstance(pair, str) else " ".join(pair)) + "\n")
    for path in [
        *tokenizer.glob("*.jinja"),
        *root.glob("LICENSE*"),
        *root.glob("NOTICE*"),
    ]:
        if path.is_file():
            shutil.copyfile(path, out / path.name)
    if (tokenizer / "chat_templates").is_dir():
        (out / "chat_templates").mkdir()
        for path in (tokenizer / "chat_templates").glob("*.jinja"):
            shutil.copyfile(path, out / "chat_templates" / path.name)
    if metadata_only:
        # A combined export writes its own shards and matching index.
        return plan
    if index:
        for name in omitted:
            del index["weight_map"][name]
        index.setdefault("metadata", {})["total_size"] = plan.total - plan.saved
        write_json(out / INDEX, index)
    for shard in shards:
        write_shard(plan, shard, out / shard.name, renames=omitted)
    return plan
