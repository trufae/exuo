"""Plan vocabulary rows once and copy the original packed bytes in bounded chunks."""

import json
import re
from itertools import groupby
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


# Only row-addressable weights with a known meaning are eligible. An arbitrary
# matching dimension (or a scale shared across several rows) is ambiguous.
ROW = re.compile(
    r"(?:^|\.)(embed_tokens|embed_tokens_per_layer|word_embeddings|tok_embeddings|"
    r"wte|embed_in|shared|token_embd|per_layer_token_embd|lm_head|embed_out|output|"
    r"output_projection)\.(weight|bias|scales|biases|weight_scale|weight_scale_inv)$"
)


class Plan:
    def __init__(self, selection, rows, fmt):
        if (
            not isinstance(rows, int)
            or rows <= selection.ids[-1]
            or rows < selection.original_tokens
        ):
            raise ValueError(f"tokenizer does not fit {rows} embedding rows")
        self.sel = selection
        self.rows = rows
        self.size = len(selection.ids)
        self.changed = {}
        self.omitted_bytes = 0
        self.total = 0
        self.saved = 0
        self.format = fmt
        self.ple = False
        self.runs = []
        for _, group in groupby(enumerate(selection.ids), lambda x: x[1] - x[0]):
            ids = [i for _, i in group]
            self.runs.append((ids[0], len(ids)))

    def tensor(self, name, shape, nbytes):
        self.total += nbytes
        role = ROW.search(name)
        if role and role[2] == "weight" and len(shape) != 2:
            raise ValueError(f"unsupported weight layout {name} {shape}")
        if (
            role
            and role[2] in ("weight_scale", "weight_scale_inv")
            and shape in ([], [1])
        ):
            return nbytes
        if not role:
            if re.search(
                r"(^|\.)(lm_head|embed_tokens|embed_tokens_per_layer)\.(qweight|qzeros|g_idx|weight_packed|weight_shape)$",
                name,
            ):
                raise ValueError(f"unsupported packed vocabulary tensor {name}")
            if self.rows in shape or self.sel.original_tokens in shape:
                raise ValueError(f"unknown vocabulary axis in {name} {shape}")
            return nbytes
        if not shape or shape[0] != self.rows or nbytes % self.rows:
            raise ValueError(f"unsupported vocabulary layout {name} {shape}")
        width = nbytes // self.rows
        self.changed[name] = width
        self.saved += (self.rows - self.size) * width
        return self.size * width

    def check(self, *, untied=False):
        names = {ROW.search(n)[1] for n in self.changed if n.endswith(".weight")}
        if not names.intersection(
            {
                "embed_tokens",
                "word_embeddings",
                "tok_embeddings",
                "wte",
                "embed_in",
                "shared",
                "token_embd",
            }
        ):
            raise ValueError("could not identify the input embedding")
        if untied and not names.intersection(
            {"lm_head", "embed_out", "output", "output_projection"}
        ):
            raise ValueError("could not identify the untied output head")
        if self.size == self.rows and not self.omitted_bytes:
            raise ValueError("selection removes no rows")

    def report(self):
        heads = {"lm_head", "embed_out", "output", "output_projection"}
        if not any(ROW.search(name)[1] in heads for name in self.changed):
            heads = {
                "embed_tokens",
                "word_embeddings",
                "tok_embeddings",
                "wte",
                "embed_in",
                "shared",
                "token_embd",
            }
        head_width = sum(
            width
            for name, width in self.changed.items()
            if ROW.search(name)[1] in heads
        )
        return {
            "format": self.format,
            "original_rows": self.rows,
            "tokenizer_entries": self.sel.original_tokens,
            "merge_dependencies": self.sel.dependencies,
            "kept_rows": self.size,
            "missing_source_bytes": self.sel.missing_bytes,
            "removed_rows": self.rows - self.size,
            "removed_percent": round(100 * (1 - self.size / self.rows), 3),
            "original_tensor_bytes": self.total,
            "saved_tensor_bytes": self.saved,
            "omitted_multimodal_bytes": self.omitted_bytes,
            "compact_tensor_bytes": self.total - self.saved,
            "saved_tensor_percent": round(100 * self.saved / self.total, 3),
            "saved_bytes_per_full_head_scan": head_width * (self.rows - self.size),
            "saved_mib": round(self.saved / 2**20, 2),
            "bytes_per_row": self.changed,
            "requires_qwen4_ple_adapter": self.ple,
        }

    def copy(self, src, dest, name, offset, nbytes):
        if name in self.changed:
            width = self.changed[name]
            for i, count in self.runs:
                copy_range(src, dest, offset + i * width, count * width)
        else:
            copy_range(src, dest, offset, nbytes)


def copy_range(src, dest, start, size):
    src.seek(start)
    while size:
        chunk = src.read(min(size, 8 << 20))
        if not chunk:
            raise ValueError("truncated source tensor")
        dest.write(chunk)
        size -= len(chunk)
