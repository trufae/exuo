#!/usr/bin/env python3
"""Compact a local model. Omit OUTPUT for a read-only estimate."""

import argparse
import json
import tempfile
from pathlib import Path

from weights import read_json, write_json


def run(args):
    args = argparse.Namespace(**vars(args))
    args.base_limit = getattr(args, "base_limit", None)
    if args.base_limit is not None and args.base_limit < 1:
        raise ValueError("--base-limit must be positive")
    if getattr(args, "drop_media_tokens", False) and not getattr(
        args, "mlx_text_only", False
    ):
        raise ValueError("--drop-media-tokens requires --mlx-text-only")
    if args.source.is_dir():
        from safe_model import convert
    elif args.source.suffix.lower() == ".gguf" and args.source.is_file():
        if getattr(args, "mlx_text_only", False):
            raise ValueError("--mlx-text-only requires a Gemma 4 MLX directory")
        from gguf_model import convert
    else:
        raise ValueError("expected a local safetensors directory or a .gguf file")
    args.keep_ids = read_json(args.keep_ids) if args.keep_ids else []
    args.keep_chars = set()
    for path in getattr(args, "keep_chars_files", ()) or ():
        with path.open(encoding="utf-8") as f:
            for block in iter(lambda: f.read(65536), ""):
                args.keep_chars.update(block)
    if not isinstance(args.keep_ids, list) or any(
        type(i) is not int for i in args.keep_ids
    ):
        raise ValueError(
            "--keep-ids expects a JSON array of original integer token IDs"
        )
    args.calibration_vocab = None
    files = getattr(args, "keep_text", None)
    if files:
        from tokenizers import Tokenizer

        if args.source.is_dir():
            path = args.source / "tokenizer.json"
            if not path.is_file():
                path = args.source / "tokenizer-compat/tokenizer.json"
        else:
            path = getattr(args, "tokenizer", None)
            if not path:
                raise ValueError(
                    "GGUF --keep-text requires a matching --tokenizer FILE"
                )
        tok = Tokenizer.from_file(str(path))
        # Inspect the entire file even when the tokenizer stores inference limits.
        tok.no_truncation()
        tok.no_padding()
        if args.source.is_file():
            args.calibration_vocab = tok.get_vocab()
        observed = set()
        for path in files:
            observed.update(
                tok.encode(
                    path.read_bytes().decode("utf-8"), add_special_tokens=False
                ).ids
            )
        args.keep_ids.extend(sorted(observed))
    if getattr(args, "tokenizer", None) and (not files or args.source.is_dir()):
        raise ValueError("--tokenizer is for GGUF --keep-text only")

    def build(out):
        plan = convert(args, out)
        if getattr(args, "removed_ids_only", False):
            return plan.sel.removed_ids
        summary = dict(profile=args.profile, **plan.report())
        if args.base_limit is not None:
            summary["base_limit"] = args.base_limit
        if files:
            summary["observed_ids"] = len(observed)
        if out:
            write_json(
                out / "decn.json",
                dict(
                    **summary,
                    new_to_old=plan.sel.ids,
                    old_to_new=[plan.sel.mapping.get(i, -1) for i in range(plan.rows)],
                ),
            )
        return summary

    dest = args.output
    if not dest:
        return build(None)
    if getattr(args, "removed_ids_only", False):
        raise ValueError("--removed-ids-only requires a dry run without OUTPUT")
    if dest.exists() or dest.is_symlink():
        raise ValueError("output must be a new directory")
    if args.source.is_dir() and dest.resolve().is_relative_to(args.source.resolve()):
        raise ValueError("output must be outside the source directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".decn-") as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        summary = build(stage)
        stage.rename(dest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="HF / MLX safetensors directory or GGUF file"
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="new directory for the compact model and ID maps",
    )
    parser.add_argument(
        "--profile",
        choices=["latin", "thor", "ascii"],
        default="latin",
        help="keep Latin letters (default), original Thor ranges or only ASCII merges",
    )
    parser.add_argument(
        "--keep-ids", type=Path, help="also retain IDs in this JSON array"
    )
    parser.add_argument(
        "--base-limit",
        type=int,
        help="experimental: exclude multi-character words at or above this original ID unless protected",
    )
    parser.add_argument(
        "--keep-text",
        type=Path,
        nargs="+",
        help="protect exact token IDs seen in these UTF-8 files",
    )
    parser.add_argument(
        "--tokenizer", type=Path, help="matching tokenizer.json for GGUF --keep-text"
    )
    parser.add_argument(
        "--keep-chars",
        type=Path,
        dest="keep_chars_files",
        action="append",
        help="extend the profile with every character in this UTF-8 file (repeatable)",
    )
    parser.add_argument(
        "--qwen4-ple", action="store_true", help="export for the Qwen4 vLLM adapter"
    )
    parser.add_argument(
        "--mlx-text-only",
        action="store_true",
        help="omit unused Gemma 4 vision and audio weights for MLX-LM text inference",
    )
    parser.add_argument(
        "--drop-media-tokens",
        action="store_true",
        help="also remove Gemma 4 image, video and audio markers and their rows",
    )
    parser.add_argument(
        "--removed-ids-only",
        action="store_true",
        help="dry run with a JSON array of excluded tokenizer IDs for routes.py --ids",
    )
    args = parser.parse_args()
    try:
        summary = run(args)
    except (ValueError, KeyError, OSError, TypeError) as e:
        parser.error(str(e))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
