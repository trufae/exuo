# Choosing a smaller vocabulary for English, Spanish and code

With `--profile ascii --keep-chars examples/es-code.txt`, a token qualifies
when every character is ASCII or in the supplied set. The example includes
Spanish accents, punctuation, common operators and a few emoji. Edit it or
pass several files. Including whole documents also protects other words
made of the same characters. Use `--keep-ids` for narrower exceptions.
All profiles still preserve special tokens, available fallback bytes and
required merge paths. The original model stays intact.

From the project root, use the Gemma 4 E2B checkpoints linked in the
[benchmark table](../README.md#measurements-on-thor). The first command
only estimates savings.

```sh
python shrink.py "$source" --profile ascii --keep-chars examples/es-code.txt
python shrink.py "$source" "$out" --profile ascii --keep-chars examples/es-code.txt
python verify.py "$source" "$out" --full
```

| Gemma 4 E2B | Remaining rows | Tensor MiB saved | Tensor % saved | MiB saved per full output scan |
|---|---:|---:|---:|---:|
| GGUF Q4_K_M Latin | 164,091 | 656.82 | 22.28 | 80.79 |
| GGUF Q4_K_M ASCII + example | 156,074 | 710.52 | 24.10 | 87.40 |
| MLX 4-bit Latin | 164,091 | 552.09 | 16.31 | 80.79 |
| MLX 4-bit ASCII + example | 156,074 | 597.23 | 17.64 | 87.40 |

Removing a row deletes its stored vectors and row-specific quantization
data. Gemma has 262,144 rows initially. For each removed row the GGUF
saves 864 bytes in the tied input/output matrix and 6,160 in the per-layer
table. The latter is indexed by token. The output projection scans the
former to score all candidates. The report's `saved_bytes_per_full_head_scan`
models a single unpadded dense scan assuming a tied head if no separate
head is present. Caching, batching, padding and kernel choice all affect
actual memory traffic. The report excludes tokenizer and ID map files.

## Short-prompt speed

On Thor, llama.cpp `70b54e1` with the ASCII + example GGUF produced 810
tokens per arm with 15/15 identical mapped sequences and identical text
in all three comparisons. `bench_gguf.py` now records prompt processing and client
wall time. It excludes model load and one warm-up.

| Run | Original tok/s | Compact tok/s | Prompt ms, original / compact | Total wall seconds, original / compact |
|---|---:|---:|---:|---:|
| [Original first](../results/speed/d-first.json) | 69.51 | 94.67 | 752 / 600 | 12.44 / 9.19 |
| [Compact first](../results/speed/d-second.json) | 87.52 | 94.16 | 612 / 589 | 9.90 / 9.22 |
| [Original first, repeated](../results/speed/d-repeat.json) | 89.58 | 95.30 | 623 / 583 | 9.70 / 9.11 |

The first run overlapped the tail of a separate chat test and included
a 45 tok/s original decode. The two runs without that overlap showed
6.4–7.6% faster decode and 6.0–6.8% less wall time. These five short prompts cannot
establish a prefill benefit on long contexts. Prompt milliseconds measure
server processing. To measure time to first streamed token on vLLM,
`python bench_stream.py` reports the first event, last event and intervening
rate over 48 tokens, ignoring EOS. It checks for one event per token.

## Gemma 4 text-only MLX export

```sh
python shrink.py "$source" "$out" --profile ascii --keep-chars examples/es-code.txt --mlx-text-only
python verify.py "$source" "$out" --full --text examples/routes/en.txt examples/routes/es.txt \
    --mlx-prompt '¡El pingüino de Córdoba ganó 25€! ✅'
```

This opt-in path removes the Gemma 4 vision and audio towers and their
projectors, skips the processor configs and keeps the text model. The
[4-bit export](../results/gemma4-mlx-text.json) removed 902.53 MiB of
media weights plus 597.23 MiB of vocabulary weights. Tensor bytes fell
from 3,550,352,326 to 1,977,744,102 (44.29%). MLX-LM 0.32.2's text
loader already discards the towers during loading. Expect the extra
902.53 MiB benefit on disk, with little effect on steady-state text
inference memory. Use the original with multimodal inputs.

The English and Spanish passages used 330 and 380 tokens respectively
on both the original and the smaller vocabulary. The Chinese sample
expanded from 332 to 1,509 tokens. An unchanged context limit therefore
holds much less Chinese text. All three tokenizers round-tripped the
short strings `苹果`, `北京欢迎你`, `Спасибо` and `Καλημέρα`.

### Removing the marker tokens as well

Add `--drop-media-tokens` alongside `--mlx-text-only` to remove the seven
recognized Gemma 4 image, audio and video markers, including their input
and output rows. This [variant](../results/gemma4-mlx-no-markers.json)
has 156,067 rows and saves another **41,328 bytes**. The media modules
account for almost all the multimodal savings. By default the markers
survive. Both modes are for text requests only. The original Jinja
template's media branches can still emit literal placeholder strings.
Avoid passing image, audio or video content through these branches.

I verified every retained byte in both exports. English and Spanish kept
all 710 original tokens after ID translation. MLX-LM 0.32.2 on MLX CPU
0.32.5 matched the original retained next-token logits exactly on one
prompt per export (`¡El pingüino de Córdoba ganó 25€! ✅` with markers,
`25€ ✅` without). Transformers loaded the latter tokenizer with 156,067
IDs, rendered a text chat template and encoded `<|image|>` as four ordinary
pieces. These checks cover Linux CPU inference. Apple Silicon performance
remains unmeasured.

### Measuring MLX allocations on the deployment machine

Run each variant in a new process with MLX-LM installed.

```sh
python bench_mlx.py "$source" --prompt '1+1=' --tokens 3 --repeats 1
python bench_mlx.py "$out" --prompt '1+1=' --tokens 3 --repeats 1
```

On Linux ARM with MLX CPU, active allocations immediately after loading
the [original](../results/speed/mlx-bench.json) were 2,603,981,502 bytes.
The [text-only model without markers](../results/speed/mlx-nomedia-bench.json)
used 1,977,702,894 bytes. That is a 597.27 MiB reduction (24.05%). It
matches the vocabulary weight savings. MLX-LM had already discarded
the original media towers. These are MLX allocator counters, excluding
other process memory. Both models generated the same three tokens on
this raw completion prompt. One cold request during another model's
startup is inadequate for a throughput claim. Use longer representative
prompts, more generated tokens and repeated runs for timing on a Mac.
