# How many coding requests fit at once?

For Gemma 4 E2B IT Q4_K_M on Thor, start with the
[ASCII + Spanish and code profile](vocabulary.md). Keep F16 cache if
there is room. At roughly the original four-slot buffer budget it ran
**eight 32K slots** or **four 64K slots**. With Q8 cache both arrangements
used fewer reported buffer bytes than the original four 32K slots with
F16. The workload matters. Test exact tool calls, patches, unfamiliar
identifiers and long files before choosing a cutoff.

The converter removes vocabulary rows. It leaves the attention layers
and KV dimensions intact. That frees a fixed amount per loaded model.
Changing KV precision saves memory that grows with context and concurrent
requests. Neither operation trains a coding specialist or extends the
model's supported positions. Fine-tuning or subtracting a direction
from dense weights would leave their storage shapes unchanged.

If your repository contains multilingual comments, identifiers or paths,
check [how compact Qwen4 tokenizes source code](languages.md#what-changes-in-source-code).
The Gemma capacity results below depend on the prompt lengths in these tests.

## Concurrent coding checks

I used llama.cpp `70b54e1` with CUDA, flash attention, separate slot caches,
thinking off, temperature zero and a 64-token answer limit. Every run
reached the requested number of busy slots. 32K means 32,768 tokens per
slot. The [16 short checks](../examples/coding.json) cover Python,
JavaScript, SQL, Rust, C, JSON, regex, identifiers, Spanish and symbols.
They are separate from the [earlier chat suite](quality.md).

| Vocabulary | Slots × context | KV type | KV MiB | All buffers MiB | Exact / 16 |
|---|---:|---|---:|---:|---:|
| [Original](../results/capacity/base-4-f16.json) | 4 × 32K | F16 | 816 | 4,186.77 | 14 |
| [Original](../results/capacity/base-4-q8_0.json) | 4 × 32K | Q8_0 | 433.51 | 3,998.84 | 13 |
| [Original](../results/capacity/base-8-ctx32768-q8_0.json) | 8 × 32K | Q8_0 | 867.01 | 4,692.34 | 13 |
| [Original](../results/capacity/base-4-ctx65536-q8_0.json) | 4 × 64K | Q8_0 | 841.51 | 4,726.84 | 13 |
| [ASCII + example](../results/capacity/gemma.gguf-es-4-f16.json) | 4 × 32K | F16 | 816 | 3,387.23 | 13 |
| [ASCII + example](../results/capacity/gemma.gguf-es-4-q8_0.json) | 4 × 32K | Q8_0 | 433.51 | 3,199.30 | 13 |
| [ASCII + example](../results/capacity/gemma.gguf-es-8-ctx32768-f16.json) | 8 × 32K | F16 | 1,632 | 4,205.61 | 14 |
| [ASCII + example](../results/capacity/gemma.gguf-es-8-q8_0.json) | 8 × 32K | Q8_0 | 867.01 | 3,891.18 | 13 |
| [ASCII + example](../results/capacity/gemma.gguf-es-4-ctx65536-f16.json) | 4 × 64K | F16 | 1,584 | 4,219.23 | 14 |
| [ASCII + example](../results/capacity/gemma.gguf-es-4-ctx65536-q8_0.json) | 4 × 64K | Q8_0 | 841.51 | 3,927.30 | 13 |
| [Limit 131072](../results/capacity/code-131072-8-ctx32768-f16.json) | 8 × 32K | F16 | 1,632 | 3,805.21 | 12 |
| [Limit 65536](../results/capacity/code-65536-12-ctx32768-q8_0.json) | 12 × 32K | Q8_0 | 1,300.51 | 3,910.48 | 13 |
| [Limit 65536](../results/capacity/code-65536-16-q8_0.json) | 16 × 32K | Q8_0 | 1,734.01 | 4,599.92 | 12 |

These are **logged allocations** for mapped CPU and CUDA weights, KV,
output and compute buffers. They can include overlapping storage. They
exclude allocator overhead, unreported workspaces and other processes.
They cannot predict peak physical RAM, GPU residency or a device's exact
fit. The mapped model buffer accounts for most of the savings on this
machine. A host with separate GPU memory may see much smaller GPU savings.
At four 32K slots, switching to Q8 cut KV by 382.49 MiB but increased
compute buffers by 194.56 MiB. The total fell by 187.93 MiB.

Short prompts demonstrate concurrency and reserved capacity. They do
not fill the caches. Scores count exact strings after stripping surrounding
whitespace. The C bit-shift answer varied across configurations and even
the original missed the Python sum and JSON format. Batching, floating
point effects and cache precision can all change outputs. Each row is
one run. Several runs overlapped other tests, so wall times in the
[raw reports](../results/capacity/) should not be used to rank speed.

## Retrieval from long inputs

I put a different ten-character build tag into each generated Python
module. Each slot got one module, with its tag placed at a different
depth. The prompt asks for just the tag. Four slots place the tags at
roughly 12.5%, 37.5%, 62.5% and 87.5% of the function list. The input
counts below include chat framing. This checks retrieval amid repetitive
code. It leaves questions about cross-file reasoning, debugging and
correctly editing a large repository open.

| Model and cache | Busy slots × capacity | Total prompt tokens | Exact tags | All buffers MiB |
|---|---:|---:|---:|---:|
| [Original F16](../results/capacity/lookup-base-4-1700-f16.json) | 4 × 32K | 110,654 | 4/4 | 4,186.77 |
| [ASCII + example Q8](../results/capacity/lookup-gemma.gguf-es-4-1700-q8_0.json) | 4 × 32K | 110,654 | 4/4 | 3,199.30 |
| [ASCII + example Q8](../results/capacity/lookup-gemma.gguf-es-8-1700-q8_0.json) | 8 × 32K | 221,308 | 8/8 | 3,891.18 |
| [ASCII + example Q8](../results/capacity/lookup-gemma.gguf-es-4-3200-q8_0.json) | 4 × 64K | 211,977 | 4/4 | 3,927.30 |

## Smaller coding vocabularies

I protected 1,493 distinct token IDs from eight Python files using
`--keep-text` and tried three original-ID cutoffs on top of the ASCII +
example profile. At or above `--base-limit N` the converter skips eligible
multi-character pieces containing letters. Protected IDs, required merge
inputs, fallback bytes and special tokens survive. This heuristic does
not measure token frequency or identify code semantically. The cutoff is
neither a target row count nor a guarantee that a word remains easy to
generate.

| Profile | Rows | Saved tensor MiB | Saved % | Held-out tokens | Identical files / 7 | Exact / 16 at 4 × 32K F16 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 262,144 | 0 | 0 | 6,557 | 7 | 14 |
| ASCII + example, no calibration | 156,074 | 710.52 | 24.10 | 6,557 | 7 | 13 |
| [Limit 131072](../results/capacity/code-131072.json) | 103,061 | 1,065.63 | 36.15 | 6,562 | 5 | 13 |
| [Limit 65536](../results/capacity/code-65536.json) | 67,063 | 1,306.77 | 44.33 | 6,607 | 0 | 12 |
| [Limit 32768](../results/capacity/code-32768.json) | 43,253 | 1,466.27 | 49.74 | 6,645 | 0 | 10 |

I verified all retained tensor bytes for all three GGUF and MLX exports.
The [token counts](../results/capacity/tokenization.json) use the MLX fast
tokenizers with identical row maps to their GGUF counterparts. All three
calibrated variants preserved the 20,385 calibration tokens exactly after
ID translation. The uncalibrated profile added 39 tokens on one file.
Even the 131072 cutoff produced `AVGERAGE` for SQL `AVG`. The smallest
also missed `HAVING` and a Spanish identifier. Calibration covered Python
source, with no guarantee for SQL, other languages or generated responses.
Keep examples of expected outputs and library names in the calibration
set. Evaluate on separate tasks.

## Reproduce

Use the [paired GGUF and MLX models](../README.md#measurements-on-thor).
Set `gguf` to the GGUF file and `mlx` to the MLX directory. Run in Bash
with `llama-server` on PATH. The benchmark binds to loopback, starts a
new server, checks slot sizes via `/slots` and shuts the server down.
Use `--cases` with a JSON array of group, prompt and answer triples for
a different test set. Use `--gpu-layers` to change the offload policy.

```sh
work=$(mktemp -d)
python shrink.py "$gguf" "$work/es" --profile ascii --keep-chars examples/es-code.txt
python verify.py "$gguf" "$work/es" --full
python bench_capacity.py "$gguf" --parallel 4 --context 32768 --cache f16
python bench_capacity.py "$work/es/model.gguf" --parallel 8 --context 32768 --cache q8_0
python bench_capacity.py "$work/es/model.gguf" --parallel 4 --context 65536 --cache q8_0

# Test actual long prompts. Increase the HTTP timeout for slower machines.
python bench_capacity.py "$gguf" --parallel 4 --code-lines 1700 --timeout 600
python bench_capacity.py "$work/es/model.gguf" --parallel 4 --code-lines 1700 --cache q8_0 --timeout 600
python bench_capacity.py "$work/es/model.gguf" --parallel 8 --code-lines 1700 --cache q8_0 --timeout 600
python bench_capacity.py "$work/es/model.gguf" --parallel 4 --context 65536 --code-lines 3200 --cache q8_0 --timeout 600

mkdir "$work/code" "$work/heldout"
for f in vocabulary shrink safe_model weights gguf_model verify experts test_decn; do
    git show "3b37905:$f.py" > "$work/code/$f.py"
done
for f in routes expert_graph check_chat bench_mlx bench_stream bench_gguf compare_routes; do
    git show "3b37905:$f.py" > "$work/heldout/$f.py"
done

n=131072
options=(--profile ascii --keep-chars examples/es-code.txt --base-limit "$n")
python shrink.py "$gguf" "$work/code-$n" "${options[@]}" \
    --tokenizer "$mlx/tokenizer.json" --keep-text "$work"/code/*.py
python verify.py "$gguf" "$work/code-$n" --full
python bench_capacity.py "$work/code-$n/model.gguf" --parallel 4 --cache f16
python shrink.py "$mlx" "$work/mlx-$n" "${options[@]}" \
    --mlx-text-only --keep-text "$work"/code/*.py
python verify.py "$mlx" "$work/mlx-$n" --full --text "$work"/code/*.py
python verify.py "$mlx" "$work/mlx-$n" --text "$work"/heldout/*.py
```

For GGUF calibration the converter checks that the fast tokenizer's
entire vocabulary maps to the same IDs. Matching IDs alone cannot
guarantee identical normalization, pre-tokenization or merge rules.
Use the tokenizer for the exact checkpoint. Check costs with real
requests including their chat templates.
