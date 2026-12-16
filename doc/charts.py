"""Rebuild the two GitHub README charts from committed benchmark reports."""

import json
from html import escape
from pathlib import Path

DOC = Path(__file__).resolve().parent
RESULTS = DOC.parent / "results"
INK = "#152846"
MUTED = "#49617d"
TEAL = "#007d79"
VIOLET = "#7751bb"
BLUE = "#3270b5"
GRID = "#d9e3ed"


def report(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def rect(x, y, w, h, color, radius=0):
    return (
        f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" '
        f'rx="{radius}" fill="{color}"/>'
    )


def label(x, y, text, size=18, color=INK, bold=False, anchor="start"):
    return (
        f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">'
        f"{escape(str(text))}</text>"
    )


def save(name, height, title, parts):
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
            f'viewBox="0 0 1000 {height}" font-family="Arial, Helvetica, sans-serif">'
        ),
        f"<title>{escape(title)}</title>",
        rect(0, 0, 1000, height, "#f3f6f9", 18),
        *parts,
        "</svg>",
    ]
    (DOC / f"{name}.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")


def capacity():
    names = [
        "base-4-f16",
        "gemma.gguf-es-4-f16",
        "gemma.gguf-es-4-q8_0",
        "gemma.gguf-es-8-q8_0",
        "gemma.gguf-es-4-ctx65536-q8_0",
    ]
    rows = [report(f"capacity/{name}") for name in names]
    baseline = rows[0]["buffer_sum_mib"]
    title = "Memory allocated by llama.cpp"
    parts = [
        label(30, 45, title, 28, bold=True),
        label(
            970, 43, "Gemma 4 E2B  ·  Q4_K_M  ·  NVIDIA Thor", 18, MUTED, anchor="end"
        ),
        label(30, 91, "Slots × context", 17, MUTED, True),
        label(206, 91, "KV type", 17, MUTED, True),
        label(838, 91, "MiB", 17, MUTED, True, "end"),
        label(970, 91, "Change", 17, MUTED, True, "end"),
    ]
    for x, color, name in [
        (310, BLUE, "Model"),
        (420, VIOLET, "KV cache"),
        (546, TEAL, "Compute + output"),
    ]:
        parts.extend(
            [rect(x, 78, 14, 14, color, 3), label(x + 21, 91, name, 17, MUTED)]
        )
    for i, row in enumerate(rows):
        y = 132 + 50 * i
        size = row["buffer_sum_mib"]
        slots = f"{row['slots']} × {row['context_per_slot'] // 1024}K"
        if i == 0:
            slots += "  original"
        change = (
            f"{(size / baseline - 1) * 100:.2f}%".replace("-", "−") if i else "baseline"
        )
        parts.extend(
            [
                label(30, y, slots, 19, bold=True),
                label(206, y, row["cache"].upper(), 18, MUTED),
                label(838, y, f"{size:,.0f}", 20, INK, True, "end"),
                label(970, y, change, 19, TEAL if i else MUTED, bool(i), "end"),
                rect(310, y - 18, 445, 22, "#e1e9f1"),
            ]
        )
        model = sum(v for k, v in row["buffers_mib"].items() if k.endswith(" model"))
        kv = row["kv_mib"]
        x = 310
        for value, color in [(model, BLUE), (kv, VIOLET), (size - model - kv, TEAL)]:
            width = 445 * value / baseline
            parts.append(rect(x, y - 18, width, 22, color))
            x += width
    parts.append(
        label(
            30,
            385,
            "Rows 2–5 use the compact vocabulary. Changes compare logged buffers with the first row.",
            18,
            MUTED,
        )
    )
    save("capacity", 412, title, parts)


def performance():
    runs = [report(f"speed/{name}") for name in ("d-repeat", "d-second")]
    title = "Short-prompt performance"
    parts = [
        label(30, 44, title, 28, bold=True),
        label(
            970,
            42,
            "Gemma 4 E2B  ·  15 matching completions per run",
            18,
            MUTED,
            anchor="end",
        ),
        rect(499, 76, 2, 205, GRID),
    ]
    for x, field, heading, ticks, scale in [
        (
            30,
            "tokens_per_second",
            "Decode speed  ·  tokens/s",
            [86, 88, 90, 92, 94, 96],
            1,
        ),
        (
            528,
            "wall_ms",
            "Total wall time  ·  seconds",
            [9, 9.2, 9.4, 9.6, 9.8, 10],
            1000,
        ),
    ]:
        parts.append(label(x, 95, heading, 21, bold=True))
        for j, tick in enumerate(ticks):
            pos = x + 24 + j * 61
            parts.extend(
                [
                    rect(pos, 120, 1, 126, GRID),
                    label(pos, 270, f"{tick:g}", 17, MUTED, anchor="middle"),
                ]
            )
        for i, run in enumerate(runs):
            y = 156 + i * 74
            values = [run[model][field] / scale for model in ("original", "compact")]
            positions = [
                x + 24 + 305 * (v - ticks[0]) / (ticks[-1] - ticks[0]) for v in values
            ]
            a, b = positions
            parts.append(rect(min(a, b), y - 2, abs(b - a), 4, "#9abac4"))
            for pos, value, color in zip(positions, values, [MUTED, TEAL]):
                parts.extend(
                    [
                        f'<circle cx="{pos:.2f}" cy="{y}" r="7" fill="{color}"/>',
                        label(pos, y - 15, f"{value:.2f}", 18, color, True, "middle"),
                    ]
                )
            change = 100 * (values[1] / values[0] - 1)
            parts.append(
                label(
                    x + 440,
                    y + 1,
                    f"{change:+.1f}%".replace("-", "−"),
                    22,
                    TEAL,
                    True,
                    "end",
                )
            )
    for x, color, text in [(30, MUTED, "Original"), (158, TEAL, "Compact")]:
        parts.extend(
            [rect(x, 302, 14, 14, color, 7), label(x + 22, 315, text, 18, color, True)]
        )
    parts.append(
        label(
            970,
            315,
            "Top row loaded the original first. Bottom row reversed the order.",
            18,
            MUTED,
            anchor="end",
        )
    )
    save("performance", 340, title, parts)


if __name__ == "__main__":
    capacity()
    performance()
