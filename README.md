# exuo — shrink a language model's vocabulary

`exuo` makes a separate checkpoint for workloads dominated by Latin-script text
and code. It removes selected tokens **and their input and output rows**, including
per-token auxiliary embeddings and quantization data. The default keeps every
ASCII merge, so rare identifiers like `JET` survive.

On NVIDIA Thor, the [English, Spanish and code profile](doc/vocabulary.md)
cut Gemma 4 E2B GGUF tensor bytes by **24.10%** (710.52 MiB) and improved
short-prompt decode speed by **6.4–7.6%**. With Q8 KV cache, it served
**twice as many concurrent requests** within the original buffer budget.

[CLI guide and Qwen4 commands](CLI.md) · [Quick start](#quick-start) · [Language coverage](#language-coverage) · [Coding benchmarks](doc/coding.md) · [3D expert network](#expert-routing) · [FAQ](doc/faq.md) · [All measurements](#measurements-on-thor)

## Memory and context capacity

[![Gemma 4 buffer allocations fell 19.10% with the compact vocabulary and 23.59% with Q8 cache at four 32K slots.](doc/capacity.svg)](doc/coding.md)

The original reserved four 32K slots with F16 cache. At that same capacity,
the smaller vocabulary saved **19.10%** of total buffers. Switching both
keys and values to Q8 reduced the KV portion by **46.87%**. A larger
compute buffer brought the combined saving to **23.59%**. These figures
sum llama.cpp's reported allocations. Peak physical RAM can differ.

We also tested [retrieval from long Python files](doc/coding.md#retrieval-from-long-inputs)
with a different build tag in each request.

| Concurrent requests | Input per request | Correct tags | Buffer reduction vs. original |
|---|---:|---:|---:|
| Original · 4 × 32K | ~27,660 tokens | 4/4 | Baseline |
| Compact + Q8 · **8 × 32K** | ~27,660 tokens | **8/8** | **7.06%** |
| Compact + Q8 · **4 × 64K** | ~53,000 tokens | **4/4** | **6.20%** |

## Decode speed and answer quality

[![Two Gemma 4 runs showed 6.4% and 7.6% faster decode and 6.0% and 6.8% less wall time.](doc/performance.svg)](doc/vocabulary.md#short-prompt-speed)

The [two short-prompt runs](doc/vocabulary.md#short-prompt-speed) isolated
the vocabulary change. Each used five prompts three times, with identical
generated text and mapped tokens in all 15 comparisons. The speed tests
excluded model loading and warm-up.

On the [separate coding checks](doc/coding.md#smaller-coding-vocabularies)
at four 32K slots with F16 cache, the original scored **14/16** and the
compact model **13/16**. The most aggressive cutoff saved **49.74%** of
tensor bytes and scored **10/16**. [Chinese translation also suffered](doc/quality.md)
even though the model could still copy Chinese text.

## Language coverage

The Latin profile filters tokens by character. It keeps ASCII, Latin
letters, common punctuation and fallback bytes. **Qwen4 can still
encode Chinese.** The word `你好` went from one token to six.
The [Chinese passage](examples/routes/zh.txt) grew from **288 to 1,493
tokens** (5.18×) and decoded exactly. In [two compact Qwen4 runs](doc/quality.md#chinese-on-qwen4),
the model copied `北京欢迎你` but missed both translations and a math
question written in Chinese.

The [paired Qwen4 export](doc/languages.md) removed 105,336 tokenizer
entries across many scripts. The [expert pruning calibration](doc/languages.md#why-does-expert-pruning-target-only-four-language-samples)
targets Chinese, Greek, Russian and Japanese. The Latin profile also
removed Arabic and Devanagari tokens even though neither script was
targeted for expert pruning. See the [counts by script](doc/languages.md#which-tokens-disappeared)
and [examples from source code](doc/languages.md#what-changes-in-source-code).

## Expert routing

[Explore in VR on Meta Quest](vr/README.md) with hand tracking or controllers.
Pinch to select experts, lift or lower a hand to step through layers and
use both hands to turn or resize the network. The atlas also runs on desktop.

[Download the 3D network](doc/expert-graph-3d.html?raw=true) · [Download the 2D graph](doc/expert-graph.html?raw=true) · [How to explore](doc/graph.md)

Open either HTML file locally. Both use the same Qwen4 trace and work
offline. The **3D network** shows all **10,240 routed experts** across
40 layers. Drag to orbit, zoom into a group, or switch to **Layers**
to see where each expert sits in the model.

[![The 3D Qwen4 network with seven sample groups, a selected expert and its closest peers.](doc/graph-3d-preview.jpg)](doc/expert-graph-3d.html?raw=true)

**All pairs** bundles the 22,376,453 pairs selected together at least
once. **Strong** shows 23,419 individual links with at least three
shared positions and a correlation of 0.50 or higher. Click an expert
and choose **Isolate** to see its matching links.

Use the [removed expert report](doc/experts.md#inspect-token-pieces-for-removed-experts)
to see per-token counts for a pruning map across multiple samples.

The **2D graph** centers on one expert and its top eight peers.

[![Qwen4 expert graph showing layer 26 expert 193, frequently co-selected experts and selection rates by language.](doc/graph-preview.png)](doc/graph.md)

Select a language, Python or math to see which experts appear together. Layer 26
expert 193 appeared at 232 of 242 sampled Chinese positions and none of
639 English and Spanish positions. [Routing counts](doc/routing.md)
describe these inputs. They cannot reveal the training mix.

New graph captures also include [Arabic and Hindi](doc/routing.md#arabic-and-hindi).
The Latin export used about six times as many tokens for those passages.
See the [copy and translation checks](doc/quality.md#arabic-and-hindi).

## Other memory savings

| Experiment | Memory or storage change | Performance and quality |
|---|---|---|
| [Qwen4 NVFP4 · remove 1,280 experts](doc/experts.md#physical-pruning-trial) | **5.23% less** model load memory, 39.77 → 37.69 GiB | Decode rose 1.7% in one trial, too small to establish a gain. Exact answers fell from 14/16 to 12/16. |
| [Qwen4 NVFP4 · trim vocabulary](#qwen4-on-thor) | **2.06% less** model load memory, 39.77 → 38.95 GiB | Thinking off stayed at 10/16 on the historical suite. Speed remains unverified. |
| [Gemma 4 MLX · text only and compact vocabulary](doc/vocabulary.md#gemma-4-text-only-mlx-export) | **44.30% fewer** tensor bytes, **24.05% less** active memory after loading | Retained logits matched on a test prompt. Tested on Linux CPU. Mac GPU performance remains unmeasured. |

Rebuild the two benchmark charts from the [saved reports](results/) with
`python doc/charts.py`. The [graph guide](doc/graph.md) explains how to
capture another expert trace.

## Quick start

Run from the repository root with Python 3.10+ and local model files. Conversion
runs on CPU. Keep the original and allow enough disk space for a second checkpoint.

```sh
python3 -m venv /tmp/exuo-env
. /tmp/exuo-env/bin/activate
python -m pip install -r requirements.txt

# With no output path, estimate savings and list affected tensors.
python shrink.py /models/gemma-4-E2B-it-Q4_K_M.gguf

# A GGUF input produces a new directory containing model.gguf and exuo.json.
python shrink.py /models/gemma-4-E2B-it-Q4_K_M.gguf /models/gemma-small
python verify.py /models/gemma-4-E2B-it-Q4_K_M.gguf /models/gemma-small --full

# Reproduce the compact vocabulary in the charts above.
python shrink.py /models/gemma-4-E2B-it-Q4_K_M.gguf /models/gemma-code \
    --profile ascii --keep-chars examples/es-code.txt

# For Hugging Face or MLX-LM, pass the directory containing config.json.
python shrink.py /models/gemma-4-e2b-it-4bit /models/gemma-mlx-small
python verify.py /models/gemma-4-e2b-it-4bit /models/gemma-mlx-small --full
```

The output must be a new directory outside the source. The tool stages files
beside the destination and renames the directory after a successful conversion.
Point your runtime at the **new** model and tokenizer together. For GGUF, load
`/models/gemma-small/model.gguf`. Qwen4 needs the [PLE adapter](#qwen4-on-thor).

| Option | Selection |
| --- | --- |
| `--profile latin` (default) | Thor ranges plus characters with LATIN in their Unicode name and combining marks U+0300–036F |
| `--profile thor` | Original compact heuristic, U+0000–024F and U+2000–206F |
| `--profile ascii` | ASCII text and code, with byte fallback for accented characters |
| `--keep-chars FILE` | Extend any profile with characters from a UTF-8 file. Repeat for more files. |
| `--keep-ids keep.json` | Also retain a JSON array of original IDs, for example tokens from a domain-specific evaluation set |
| `--keep-text FILE ...` | Protect original tokens observed in UTF-8 code, documentation or other examples. |
| `--tokenizer FILE` | Required for GGUF with `--keep-text`. Supply a matching fast tokenizer.json. |
| `--base-limit N` | Experimental. Skip unprotected multi-character pieces containing letters at original ID N and above. This can remove ASCII merges. |
| `--removed-ids-only` | Print just the removed original token IDs without exporting a checkpoint. |
| `--mlx-text-only` | Omit Gemma 4 vision and audio modules for MLX-LM text inference. |
| `--drop-media-tokens` | With the previous flag, remove Gemma 4's seven media markers as well. |

These are character heuristics. By default all profiles preserve added tokens, recognized
special IDs, fallback bytes and required merge inputs. Other scripts remain
representable through bytes when the source has a complete byte alphabet.
A test string with Chinese, Greek and an emoji expanded from 7 to 28 tokens
on both Qwen4 and Gemma 4. Extra tokens can consume the savings through longer
prefills, more decode steps and more KV cache. Check the languages, punctuation,
tool arguments and exact formatting your application needs.

## What changes

1. **Read the tokenizer.** For GPT-2-style BPE, reverse the printable byte
   encoding before interpreting UTF-8. For SentencePiece-style tokens, treat
   `▁` as a space and keep all 256 `<0xXX>` tokens. Preserve source byte tokens
   even when their IDs start after special tokens. The report lists any
   `missing_source_bytes` in a ByteLevel model.
2. **Preserve merge paths.** Walk back from each retained token through every BPE
   pair that can construct it. Intermediate pieces may be invalid UTF-8 by
   themselves. Keep those rows and filter merges in their original rank order.
   This adds six rows to the Qwen4 Thor shortlist.
3. **Renumber once.** Keep surviving IDs in ascending order and assign dense
   IDs starting at zero. Update the vocabulary, added tokens, padding,
   post-processing, common model and generation token IDs, GGUF scores and
   types, and vocabulary sizes. Drop unused padding at the end of the weight
   tables. `exuo.json` contains both maps. `new_to_old[j]` names the source row
   of compact row `j`. An `old_to_new` value of `-1` means the row was removed.
4. **Copy complete rows.** Apply that map to each recognized input table,
   output projection, output bias, per-layer token table and row-wise scales
   or biases. A tied embedding stored once stays tied. Keep quantized rows
   byte-for-byte, coalesce consecutive rows and stream the other tensors.
   Preserve shard names and update the safetensors index and offsets.
   No training or requantization is involved.

For a dense output head the saved weight bytes per full scan are
`removed_rows × bytes_per_head_row`. The sampler can also work with narrower
logits. Input embeddings usually fetch one row per token, so most of their
benefit is capacity. Attention, feed-forward layers, experts, shared hash
tables and KV dimensions do not shrink. Kernel padding, batching, caching and
the fraction of decode spent on the head determine the actual speedup.

For the same input IDs translated through the map, the retained logits should
be close to their original values. Removed candidates change the probability
normalization. A missing winner, different input segmentation or numerical
rounding can change subsequent output. Invalidate stored token IDs, prompt
caches, draft shortlists, token biases, grammars and vocabulary-dependent
adapters or remap them before reuse.

## Supported inputs

| Container | Handled layouts |
| --- | --- |
| Single little-endian [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | Embedded GPT-2 BPE, Gemma 4 BPE and byte-fallback llama/T5-style vocabularies. Dense and row-block quantized tensors, including separate `output.weight` and tied heads. |
| [Safetensors](https://github.com/huggingface/safetensors#format) | Single file or shards with `model.safetensors.index.json`, `config.json` and a fast `tokenizer.json` with ByteLevel BPE or byte-fallback BPE/Unigram. |
| [MLX-LM](https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/layers/quantized.py) | The same directory layout, including packed `.weight`, `.scales` and `.biases` with one row per token. [Gemma 4](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) can use both `embed_tokens` and `embed_tokens_per_layer`. |

Support depends on tensor layout and tokenizer, even within a model family.
See [weights.py](weights.py) for the name and shape checks. The converter
rejects unrecognized vocabulary-sized axes, transposed heads, incompatible
scale layouts, split GGUF, embedded duplicate HF tokenizers in GGUF and
custom `auto_map` loaders. A standalone SentencePiece `.model`, PyTorch
pickle, ONNX graph or an engine with hard-coded IDs needs a separate converter.
Use a compatible checkpoint before packing into a runtime-specific format.

The safetensors export includes the fast tokenizer, supported JSON sidecars,
Jinja templates and available license notices. It omits remote Python code,
training state and legacy tokenizer binaries. Use the fast tokenizer. Audit
custom configuration keys, hard-coded template IDs and external processors
yourself. Validation here covers text inference. Multimodal inputs and
separate speculative drafts have no general compatibility guarantee.

## Qwen4 on Thor

For the paired DFlash2 coding server, see the [launcher guide](CLI.md).
The sibling `../vllmqwen/run-qwen4-good.sh` uses the full target by
default. It averaged 68.0 seconds for 32 coding completions and 64
questions. The fastest stripped profile on this mix was
`--exuo --ple-nvfp4` at 71.4 seconds. For faster short coding completions, try
`--exuo-fast`. To keep eight active experts with an aligned gate,
use `--exuo --router aligned`. Plain `--exuo` selects the padded router.
[Single-character options](doc/languages.md#keeping-more-single-characters)
can reduce byte fallback for mixed-language files. The standalone
vocabulary-only measurements below use a different serving path.

For a compact target **and** DFlash2 draft with different numbers of experts
per layer, see the [combined Qwen4 export](doc/experts.md#export-a-text-only-qwen4-target-and-matching-dflash2-draft).
It needs a compatible runtime for the pruned routers and PLE.

The earlier Thor experiments used two runtime optimizations before this offline export.

| Revision | Rows used out of 248,320 | Effect |
| --- | ---: | --- |
| `fe0a0fa` | 98,304 | DFlash2 proposed from 60.4% fewer rows. The target still had every token. |
| `a288c6c` | 140,360 | Eligible batches shared a compact FP8 screen. The tokenizer, BF16 weights and original IDs stayed intact. |
| `exuo --profile thor` | 140,366 | Both 2,048-wide BF16 tables shrink on disk. All requests use compact IDs. |

**The 60% figure includes 42,056 omitted ASCII merges.** Restricting the
target to 98,304 rows broke all four SKU tool checks because `JET` (ID 184368)
was missing. The larger screen restored those merges. The **0.20%** figure
measured relative L2 error in a paged BF16 draft-attention kernel against an
FP32 reference. In separate answer checks,
the full-target Latin profile scored 11/16, 14/16 and 16/16 with thinking
off, high and low. Compact scored 6/16, 14/16 and 14/16. Those tests establish
no general percentage loss in quality.

Qwen4's PLE layer
hashes token sequences. Renumbering tokens would silently change which learned
vectors it reads. The supplied adapter translates current and history IDs back
on the device just before hashing, and restores the original EOS and vocabulary
size for that calculation. The shared hash table stays intact. The launcher
requires a locally installed Thor image named below, mounts a temporary override, uses the
`tokenizer-compat` vocabulary, and runs a single text-only target in eager mode
without DFlash2. **Use this adapter with the exported Qwen4 model.** A stock
loader can return plausible but incorrect answers.

```sh
q="$HOME/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
python shrink.py "$q" /models/qwen4-small --profile thor --qwen4-ple
python verify.py "$q" /models/qwen4-small --full
./serve-qwen4.sh /models/qwen4-small

# To run the original as a control, stop the first server and run this instead.
./serve-qwen4.sh --original "$q"
```

Both commands need Docker, NVIDIA Thor and `vllmqwen-mjolnir:qwen4-pr92`.
They bind to localhost on `PORT` (default 8000). The launcher requests a
4 GiB KV cache for its 8K context. Set `QWEN4_KV_CACHE_BYTES` to change it.
This avoids vLLM's automatic sizing check, which can fail when Thor releases
cached memory between runs. From a second terminal run
`python check_chat.py` against each for the new [24-case suite](doc/quality.md).
The older 16-case runner belongs to the external Thor tuning repository.

## Measurements on Thor

Measured on December 16, 2026. [Space figures](results/tensors.json) count tensor payload, excluding
headers, tokenizers and the two ID maps. A small reduction can be outweighed
by metadata overhead.

| Source | Rows before → after | Tensor MiB saved | Payload reduction |
| --- | ---: | ---: | ---: |
| [Gemma 4 E2B IT Q4_K_M GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/0314792d7f1f7e229411f620751375812bb9faf2) | 262,144 → 164,091 | 656.82 | 22.28% |
| [Gemma 4 E2B IT MLX 4-bit](https://huggingface.co/mlx-community/gemma-4-e2b-it-4bit/tree/238767527555cb75a05732a84dff5d6ba0dd6809) | 262,144 → 164,091 | 552.09 | 16.31% |
| Qwen4 NVFP4, Thor profile above | 248,320 → 140,366 | 843.39 | 1.89% |
| [SmolLM2 135M Instruct safetensors](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 49,152 → 48,621 | 0.58 | 0.23% |
| [SmolLM2 135M Instruct Q4_K_M GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 49,152 → 48,621 | 0.31 | 0.31% |
| [stories15M Q4_0 GGUF](https://huggingface.co/ggml-org/models/tree/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas) | 32,000 → 27,440 | 2.04 | 11.63% |

Gemma 4 retained the same IDs in both formats. The GGUF has a tied Q4_K
embedding/head (864 bytes/row) and a Q5_K per-layer table (6,160 bytes/row).
Most saved space is in the second table. Only the first is used as the output
projection. The MLX export slices all six packed weight, scale and bias tensors.
On MLX-LM 0.32.2 with MLX CPU 0.32.5 the largest absolute difference across
retained next-token logits was zero on `¿Qué significa JETSON-42?` for both
Gemma 4 and SmolLM2. This checks one forward pass per checkpoint.

### Qwen4 offline export

| Eager vLLM, no draft | Model load memory | Thinking off | Low effort |
| --- | ---: | ---: | ---: |
| [Original](results/qwen4-original.json) | 39.77 GiB | 10/16 | 16/16 |
| [Compact checkpoint](results/qwen4-compact.json) | 38.95 GiB | 10/16 | 14/16 |

These are exact final answers on the same 16 historical cases
at temperature zero. With thinking off, the compact model fixed case 4 and
missed case 14. On low effort it returned `ofile` for `"profiling"[2:6]`
and added backticks around `a-c-m-o`. The two misses matter for exact output.
This sample is too small to estimate general quality loss.

The compact run used automatic KV sizing (36.73 GiB available). The original
run used a fixed 4 GiB after automatic sizing failed on restart. Both used an
8K context and one request at a time. The memory column is vLLM's model load
figure before KV allocation. Compare answer scores only. These eager runs
do not establish a Qwen4 speedup. Separately, a CPU check with the checkpoint
hash multipliers and synthetic bucket sizes matched all 16 n-gram indices
at 1,485 positions across batches of 1, 2, 4 and 8.

### GGUF decode and chat

These runs used the default Latin profile, which saved **22.28%** of
tensor bytes and raised decode speed by **6.6–7.0%**. The
[charts above](#decode-speed-and-answer-quality) use the separate
ASCII profile with `examples/es-code.txt`.

```sh
python bench_gguf.py /models/gemma-4-E2B-it-Q4_K_M.gguf /models/gemma-small
python bench_gguf.py /models/gemma-4-E2B-it-Q4_K_M.gguf /models/gemma-small --reverse
```

Use a recent `llama-server` on PATH or specify `--server /path/to/llama-server`.
The script launches one local server at a time, skips one warm-up and compares
five greedy prompts three times each, up to 128 tokens per response. It sums
server-reported predicted tokens and decode milliseconds, excluding prompt
processing and startup. It checks generated IDs through the map and decoded text.

| llama.cpp `70b54e1`, CUDA on Thor | Original tok/s | Compact tok/s | Matching sequences |
| --- | ---: | ---: | ---: |
| Original loaded first | 91.42 | 97.80 | 15/15 |
| Compact loaded first | 91.49 | 97.49 | 15/15 |

Each arm generated 810 tokens per run. These [short runs](results/gemma4-decode.json)
overlapped disk I/O from the Qwen4 export. In a separate chat run, both the
[original](results/gemma4-original.json) and [compact](results/gemma4-compact.json) Gemma 4 files scored
**9/16** with identical failures on the repository's English, Spanish and
Python cases. To reproduce, start each model with `llama-server -m FILE -ngl 99
-c 2048 --parallel 1 --alias gemma4 --reasoning off --cache-ram 0` and use the external Thor runner. For the new suite, run
`python check_chat.py --model gemma4 --port 8080`.
The stories15M CPU smoke test also matched all five completions with separate
quantized input and output weights. Use held-out tasks from your actual workload
before switching.

### Verify your export

`verify.py` checks both ID maps, token strings, all tensor names, types and
shapes and every retained row against source bytes. Add `--full` to read all
other weights too. With fast tokenizer directories you can compare real files
and inspect which original IDs would be useful to retain.

```sh
python verify.py "$q" /models/qwen4-small --text README.md *.py examples/routes/es.txt
```

At revision `2cc379d` all 23 files matched after translating IDs, with 46,687
tokens on Qwen4, 51,473 on Gemma 4 and 51,341 on SmolLM2. Each file was
encoded separately with automatic special-token insertion disabled.

With `mlx-lm` installed, `--mlx-prompt '¿Qué significa JETSON-42?'` also loads
both models in sequence and compares last-position logits. Use a prompt whose
tokenization should be preserved. Run all offline regression tests with
`python -m unittest`.
