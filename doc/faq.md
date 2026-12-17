# Ten deployment questions

## 1. Will it work on a Mac with MLX?

The converter uses Python on CPU. It preserves packed MLX rows and supports
[MLX-LM](https://github.com/ml-explore/mlx-lm), which runs on Apple silicon.
I verified Gemma 4 E2B 4-bit on Linux with MLX CPU. The Mac GPU path remains
untested here. See the [MLX checks](vocabulary.md#gemma-4-text-only-mlx-export).

## 2. What actually gets smaller?

The converter deletes selected input vectors, output weights, row-specific
scales, biases and per-layer vocabulary rows. Remaining weights keep their
original representation. The example GGUF fell from 3,106,738,272 bytes
to 2,358,863,685 bytes including the ID maps. The text-only MLX directory
with media markers removed fell from 3,583,086,498 to 1,990,549,039 bytes.
The MLX source included the model, fast tokenizer, template, index and
configuration files. MLX active allocations after loading dropped 24.05%
from 2.60 to 1.98 billion bytes. Disk savings differ from live RAM savings, especially
for modules that a loader already ignores.

Editing a direction in a matrix or fine-tuning a model at the same shapes
leaves the number of stored elements unchanged. Structured deletion
changes those shapes. This project performs no training.

## 3. Is inference faster?

[Two short comparisons](vocabulary.md#short-prompt-speed) showed 6.4–7.6%
faster GGUF decode on Thor, with 6.0–6.8% less end-to-end time for identical
completions. The prompts were short. There is no established long-context
prefill or first-token benefit. The [Qwen4 pruning test](experts.md) saved
memory, with little change to per-token speed.

## 4. How much quality is lost?

On [16 English, Spanish, Python and formatting checks](quality.md), the
example vocabulary matched all original responses, including the same
four errors. The Latin default changed one. The expert experiment lost
two exact answers. These results cannot establish a general percentage
loss or predict creative writing quality. Even identical retained logits
can lead to different sampled answers after renormalization.

## 5. Can it read and write Chinese?

With a complete byte alphabet, the tokenizer can still encode Chinese
exactly. For instance, [compact Qwen4](languages.md#what-happens-to-chinese-input)
encodes `你好` as six UTF-8 bytes. In [two runs](quality.md#chinese-on-qwen4)
it copied `北京欢迎你` but missed both translations and the arithmetic
question. The original scored 3/4 and the compact pair scored 1/4.
In the separate [Gemma tests](quality.md), Chinese exact matches fell
from 4/4 to 1/4. Use the original for multilingual work.

## 6. What happens to context length?

Trimming vocabulary leaves the configured token limit and KV dimensions
unchanged. The Chinese passage expanded from 332 to 1,509 tokens on
Gemma (4.5×) and from 288 to 1,493 on [Qwen4](languages.md#how-much-context-does-that-cost)
(5.18×). English and Spanish kept the same token counts in the matched
samples. A longer sequence can increase latency and cache use.

Smaller weight tables can leave space for more simultaneous requests.
In [the coding tests](coding.md), the compact Gemma GGUF and Q8 cache
allocated eight 32K slots with fewer total reported buffer bytes than
the original with four 32K slots and F16 cache.

## 7. Is code or tool calling affected?

All ASCII merges survive by default. The example profile preserved all
tested code and formatting responses. The default profile failed one
symbol-heavy copy. The suite includes minified JSON and an identifier.
Real tool calls still require testing with the application's schemas,
argument escaping, templates and stop conditions.

[Non-Latin text in source files](languages.md#what-changes-in-source-code)
also consumes tokens. On Qwen4 the path `docs/指南.md` grew from four
tokens to nine. Check that the generated tool call uses the exact path.

## 8. Can I keep just the alphabets and identifiers I need?

Use `--profile ascii --keep-chars examples/es-code.txt` as a starting
point. Add character files for other scripts or pass `--keep-ids` for
specific source tokens. The choice is based on characters. It cannot
separate all languages sharing a script. Check original IDs and token
counts with `verify.py --text` for fast tokenizer directories.
Use `--keep-text` to retain tokens observed in representative source
files and `--base-limit` to experiment with a smaller coding vocabulary.

The [paired Qwen4 exporter](languages.md#which-tokens-disappeared) fixes
the vocabulary profile to Latin. Changing its expert cutoff cannot restore
removed token IDs.

## 9. Which models benefit most?

The useful ratio is removable vocabulary bytes divided by all tensor
bytes. Gemma's large per-layer token table makes its default GGUF
reduction 22.28%. Qwen4's Thor profile saves 1.89% because the routed
experts and a 20,480,458,756-byte hashed embedding table dominate.
Qwen4 indexes that table by sequences. Deleting a vocabulary row does
not identify an exclusive hash bucket. The supplied PLE adapter restores
original IDs before hashing.

## 10. Which runtimes and adapters are compatible?

I tested llama.cpp CUDA, MLX-LM CPU and the pinned Qwen4 vLLM launcher.
[Ollama](https://docs.ollama.com/import) 0.40.21 imported the example
Gemma GGUF using a Modelfile with one FROM line. With CPU inference,
temperature zero and thinking off, the [smoke test](../results/ollama.json)
returned Lisbon for the capital of Portugal. [LM Studio](https://lmstudio.ai/docs/app/advanced/import-model)
has a GGUF import path, but this export has not been tested there.

Use the matching tokenizer. Regenerate prompt caches and remap hard-coded
token biases. LoRA adapters touching resized embeddings, output heads or
renumbered experts need corresponding changes. Adapters only targeting
unchanged layers may still work. Check their outputs before reuse. The
Qwen4 vocabulary export requires the [PLE adapter](../README.md#qwen4-on-thor).
