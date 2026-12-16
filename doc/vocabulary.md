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
