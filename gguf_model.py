"""Rewrite GGUF metadata and copy complete rows, including GGML quantization blocks."""

import gguf

from vocabulary import select
from weights import Plan

T = gguf.Keys.Tokenizer
G = gguf.Keys.General


def convert(args, out):
    r = gguf.GGUFReader(args.source)
    fields = r.fields
    if r.endianess != gguf.GGUFEndian.LITTLE or any(
        k.startswith("split.") for k in fields
    ):
        raise ValueError("expected a single little-endian GGUF")
    arch = fields[G.ARCHITECTURE].contents()
    if "qwen4" in arch or any("ngram" in t.name for t in r.tensors):
        raise ValueError("hashed GGUF embeddings require a runtime adapter")
    kind = fields[T.MODEL].contents()
    if kind not in ("gpt2", "llama", "gemma4", "t5") or T.HF_JSON in fields:
        raise ValueError(
            f"unsupported GGUF tokenizer {kind} or duplicate embedded HF tokenizer"
        )
    tokens = fields[T.LIST].contents()
    vocab = {s: i for i, s in enumerate(tokens)}
    if len(vocab) != len(tokens):
        raise ValueError("duplicate GGUF tokens")
    if args.calibration_vocab is not None and args.calibration_vocab != vocab:
        raise ValueError("calibration tokenizer IDs do not match GGUF tokens")
    protected = set(args.keep_ids)
    id_fields = {k: v.contents() for k, v in fields.items() if k.endswith("_token_id")}
    protected.update(i for i in id_fields.values() if i not in (-1, 0xFFFFFFFF))
    if T.TOKEN_TYPE in fields:
        protected.update(
            i for i, typ in enumerate(fields[T.TOKEN_TYPE].contents()) if typ != 1
        )
    if "tokenizer.ggml.added_tokens" in fields:
        protected.update(
            vocab[s] for s in fields["tokenizer.ggml.added_tokens"].contents()
        )
    merges = fields[T.MERGES].contents() if T.MERGES in fields else []
    sel = select(
        vocab,
        merges,
        protected,
        kind == "gpt2",
        args.profile,
        args.keep_chars,
        base_limit=args.base_limit,
    )
    if kind in ("gemma4", "gpt2") and not sel.merges:
        raise ValueError("no BPE merges left")
    plan = Plan(sel, len(tokens), "gguf")
    updates = {k: sel.remap(i) for k, i in id_fields.items()}
    for key in (T.LIST, T.SCORES, T.TOKEN_TYPE):
        if key in fields:
            values = fields[key].contents()
            if len(values) != plan.rows:
                raise ValueError(f"length mismatch in {key}")
            updates[key] = [values[i] for i in sel.ids]
    if T.MERGES in fields:
        updates[T.MERGES] = sel.merges
    for key in (arch + ".vocab_size", arch + ".vocab_size_per_layer_input"):
        if key in fields:
            if fields[key].contents() != plan.rows:
                raise ValueError(f"length mismatch in {key}")
            updates[key] = plan.size

    writer = gguf.GGUFWriter(out / "model.gguf" if out else None, arch)
    for k, field in fields.items():
        if k.startswith("GGUF.") or k == G.ARCHITECTURE:
            continue
        if k == G.ALIGNMENT:
            writer.add_custom_alignment(int(r.alignment))
            continue
        value = updates[k] if k in updates else field.contents()
        if len(field.types) > 2 or value == []:
            raise ValueError(f"unsupported metadata in {k}")
        if k not in updates and isinstance(value, list) and len(value) == plan.rows:
            raise ValueError(f"unknown vocabulary metadata {k}")
        writer.add_key_value(k, value, *field.types)
    for t in r.tensors:
        # GGUFReader exposes the logical dimensions innermost first, but
        # add_tensor_info wants the numpy byte shape for packed uint8 data.
        n = plan.tensor(t.name, t.shape[::-1].tolist(), t.n_bytes)
        shape = list(t.data.shape)
        if t.name in plan.changed:
            shape[0] = plan.size
        writer.add_tensor_info(t.name, shape, t.data.dtype, n, raw_dtype=t.tensor_type)
    plan.check()
    if not out:
        return plan

    path = out / "model.gguf"
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
    finally:
        writer.close()
    with args.source.open("rb") as src, path.open("ab") as dest:
        dest.write(b"\0" * (-dest.tell() % int(r.alignment)))
        for t in r.tensors:
            plan.copy(src, dest, t.name, t.data_offset, t.n_bytes)
            dest.write(b"\0" * (-dest.tell() % int(r.alignment)))
    return plan
