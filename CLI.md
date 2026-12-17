# Exuo command-line guide

Exuo writes a separate model directory. The source weights stay intact.
The Qwen4 examples below assume Bash on the Thor and sibling checkouts
at `~/exuo` and `~/vllmqwen`. The general vocabulary tools at the end
also work without the Thor server. Some older filenames and metadata
use the name `decn`.

## Start Qwen4 on this machine

The launcher needs Docker, the local Mjolnir PR #92 image and recipe,
NVIDIA runtime, and `uv`. It can download missing pinned snapshots
on the first build. Starting a server replaces the named Qwen4 service.
With no arguments, `./run-qwen4-good.sh` uses the full model with the
Latin DFlash2 draft. This had the shortest average time for the mix
of 32 coding completions and 64 questions on Thor. Among the text-only
exports, `--exuo --ple-nvfp4` finished this mix fastest. For a cached
100K prefix with eight experts, try `--exuo --router aligned`.
It decoded fixed-length code faster on average. Plain `--exuo` uses
the padded router. See `../vllmqwen/kernels/qwen4/exuo/TRIALS.md` for
the measurements. Both use a 32 GiB KV cache at the default 512K
context. For the original model, setting `GPU_MEMORY_UTILIZATION` alone
restores automatic sizing.

For one client, the default averaged 54.4 seconds for 16 fixed-length
coding completions and 64 serial questions. For short code generation,
`--exuo-fast` averaged 145.0 decode tokens/s. With a warm 102,400-token
prefix, `--exuo --router aligned` led at 130.0 decode tokens/s.

Use **one** of the following commands at a time.

```bash
cd ~/vllmqwen
./run-qwen4-good.sh --exuo-plan --threshold 80
./run-qwen4-good.sh --exuo-build --threshold 80
./run-qwen4-good.sh --exuo --threshold 80
```

The first command estimates pruning using a saved trace. It needs no
GPU or model weights. The second builds and verifies the target and
draft if absent. The third reuses them, or builds them on demand, then
serves on **0.0.0.0:8000** with four slots and a 524,288-token window.
The default endpoint has no authentication. To keep it on this machine
and skip the privileged page-cache drop, prefix a serve command like this.

```bash
QWEN4_HOST=127.0.0.1 QWEN4_RECLAIM=0 ./run-qwen4-good.sh --exuo
```

Other useful combinations from `~/vllmqwen` are below. Stop the foreground
server with Ctrl-C before running a different profile.

```bash
# Less pruning. This creates a separate checkpoint if missing.
./run-qwen4-good.sh --exuo --threshold 90

# Short coding throughput preset, uses the same FP8 PLE bundle.
./run-qwen4-good.sh --exuo-fast

# Pad the gate projection on the existing 80% checkpoint.
./run-qwen4-good.sh --exuo --router aligned

# Reduce active expert computations on the existing 80% checkpoint.
./run-qwen4-good.sh --exuo --experts-per-token 6

# Smaller checkpoint. Requantize the large hashed embedding table.
./run-qwen4-good.sh --exuo --ple-nvfp4

# Combine the smaller checkpoint, six active experts and the aligned router.
./run-qwen4-good.sh --exuo --ple-nvfp4 --experts-per-token 6 --router aligned

# Choose 4, 6 or 8 experts for small batches on the existing checkpoint.
./run-qwen4-good.sh --exuo --adaptive-experts 82

# Return to the original model and its full target vocabulary.
./run-qwen4-good.sh --original
```

### What each switch costs

`--exuo-fast` is shorthand for `--exuo --router aligned --stream-tiles
--adaptive-experts 82 --verify-cost 4`. The shortcut accepts no other
options. Use the expanded command to change a setting. It trades
consistent routing for faster fixed-length coding in these trials.

| Option | What changes | New checkpoint? |
|---|---|---|
| `--calibration FILE` | Change the observation counts used for pruning. The launcher checks the trace digest. | Yes |
| `--keep-characters common` or `all` | Preserve [more single characters](doc/languages.md#keeping-more-single-characters). The default is `none`. | Yes |
| `--threshold P` | Remove experts where more than P percent of that expert's observed selections came from the excluded group. Integer 0–100, default 80. | Yes, per cutoff |
| `--ple-nvfp4` | Pack 128-wide hashed embedding rows as 4-bit values with a block scale. May affect any language. | Yes, per cutoff |
| `--experts-per-token K` | Execute K routed experts per token per layer, 4–8. Eight is the trained setting. Lower values change answers. | No |
| `--full-edge-layers N` | With a lower K, keep eight active in the first and last N layers. Default 0, maximum 19. | No |
| `--adaptive-experts P` | For batches of up to 32 rows, use the smallest of 4, 6 and 8 covering at least P% of the top-eight mass. Rescale survivors. Requires K=8, no edge override and P=50–99. | No |
| `--verify-percent P` | Keep leading DFlash proposals whose cumulative survival is at least P%. Default 3, range 0–100. | No |
| `--verify-cost P` | Instead, compare all eight prefix lengths by expected tokens per step time. Assumes each extra live row costs P% of the first row, 1–99. | No |
| `--ple-int3` | Repack FP8 PLE on the GPU at startup. Lossy, experimental, incompatible with `--ple-nvfp4`. | No |
| `--stream-tiles` | Select FP8 projection tiles from measurements with rotating weights at 8 and 16 rows. Requires `QWEN4_THOR_LONG=1`. | No |
| `--router compact` | Use each layer's real width and the original compact router. Useful as a control. | No |
| `--router padded` | Append negative infinity to the logits for small batches to use the 256-wide fused selector. | No |
| `--router aligned` | Also pad the gate projection. This can change rounding and which experts are selected. | No |

The cutoff pools **selections**, not documents. For an expert with 8
matching and 2 other hits, 80 keeps it and 79 removes it. Unobserved
experts stay. Setting 100 disables expert removal and still trims the
vocabulary and drops vision and MTP. A threshold that leaves too few
experts for the original top eight is rejected. The supplied calibration
counts Han in Chinese, Greek in Greek, Cyrillic in Russian and Han or
kana in Japanese. Token pieces are classified after processing the full
document. A different sample mix can shift many experts across a cutoff.

| Cutoff | Removed of 10,240 | Share of retained-group choices displaced |
|---|---:|---:|
| 70 | 590 | 1.368% |
| 80 | 311 | 0.555% |
| 85 | 208 | 0.269% |
| 90 | 112 | 0.071% |
| 100 | 0 | 0% |

These are exposure counts from the bundled trace. Measure answer
quality on your own tasks before choosing a cutoff. Byte fallback keeps
other scripts representable and can increase the token count.

Changing the cutoff alone preserves the selected vocabulary.
See [which scripts lose tokens](doc/languages.md#which-tokens-disappeared)
and [how to compare the original and compact tokenizers](doc/languages.md#reproduce-the-counts)
without running a server.

The original target plus draft weighs 47.67 GB of safetensors. At the
80% cutoff, the FP8 PLE pair is 43.53 GB and the NVFP4 PLE pair is
34.57 GB. Keep 45 GiB free for a new build, in addition to the originals.
Check space first. Each combination of cutoff and table format gets its
own directory. The active expert count and router can be changed without
duplicating weights.

```bash
df -h "$HOME"
du -sh "$HOME"/.cache/vllmqwen/qwen4-exuo*
```

The default is `~/.cache/vllmqwen/qwen4-exuo`. A nondefault cutoff
adds `-p90` for 90, for example. A custom trace adds `-trace-<digest>`
before that suffix. Extra character modes append `-common` or `-all`.
NVFP4 PLE adds `-ple4` last.
Override `EXUO_ROOT` to locate Exuo, `HF_CACHE` for Hugging Face snapshots
or `QWEN4_EXUO_DIR` to point at one explicit bundle. The launcher checks
that the selected cutoff, PLE type, trace, and model revisions agree.
If a bundle fails validation, choose a fresh path and rebuild. The
launcher does not overwrite your old bundle.

### Check the live server in another terminal

```bash
cd ~/vllmqwen
curl -fsS http://127.0.0.1:8000/health
./run-qwen4-good.sh --audit
./run-qwen4-good.sh --bench-code
./run-qwen4-good.sh --quality
./run-qwen4-good.sh --bench-long
python3 -B kernels/qwen4/tuning/check_answers.py --modes default --cases ../exuo/examples/coding.json
```

Time only an idle server. The coding benchmark uses one and four
simultaneous clients. Compare single-client median decode and aggregate
wall throughput separately. The long benchmark includes fresh, repeated
and edited prompts. Repeat each comparison because draft acceptance
varies with the generated answer.

For the 96-request comparison, use the commands in
`kernels/qwen4/exuo/TRIALS.md` from the vllmqwen root. Each output
directory contains `code.json`, `context.json`, `coding.json`, `qa.json`
and `extra.json`. The last file covers the
[32 engineering questions](examples/engineering.json) with thinking off.
Compare directories with `python3 -B kernels/qwen4/exuo/compare_code.py
--workload DIR1 DIR2`. Rank repeated launches by their average
`mixed_s` and check `exact` and `clipped` for answer failures.

To compare two servers at the same long context, prepare a public Python
reference once. The server receives the entire file for tokenization.
Use a local endpoint. These commands assume the Thor's Python 3.12
standard library and the updated launcher checkout.

```bash
cd ~/vllmqwen
results=$(mktemp -d)
echo "$results"
cat /usr/lib/python3.12/{enum,dataclasses,statistics,functools,typing,inspect,argparse,ast,pathlib}.py > "$results/library.py"
x=kernels/qwen4/exuo
python3 -B "$x/bench_code.py" --prefix-file "$results/library.py" --prefix-tokens 102400 --out "$results/original.json"

# Switch the server in its own terminal, then use the same shell here.
python3 -B "$x/bench_code.py" --prefix-file "$results/library.py" --prefix-tokens 102400 --out "$results/exuo.json"
python3 -B "$x/compare_code.py" "$results/original.json" "$results/exuo.json"
```

The test warms the prefix before timing. Compare `decode_tok/s` for one
client and `wall_tok/s` for four. Check `cached/request` for prefix hits
and `accepted/draft` for how much work the draft model saved. Prefix
hashes and output budgets must match. See
`~/vllmqwen/kernels/qwen4/exuo/OPTIMIZATION.md` for results and limitations.

## Use Exuo directly

From the Exuo checkout, set up an isolated environment once. The
following commands use the cached RadixArk snapshots and the trace
supplied with the Thor launcher.

```bash
cd ~/exuo
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
hub="${HF_CACHE:-$HOME/.cache/huggingface}/hub"
q="$hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
draft="$hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
trace=../vllmqwen/kernels/qwen4/exuo/routes.json
python qwen4_export.py --plan "$trace" --threshold 85
python experts.py "$q"
```

For a new paired export at 85%, first select an unused directory.
Remove `--ple-nvfp4` to keep the original FP8 table. The verifier
discovers the format and cutoff from `exuo.json`.

```bash
out="$HOME/.cache/vllmqwen/qwen4-exuo-p85-ple4"
python qwen4_export.py --verify --threshold 85 --ple-nvfp4 "$q" "$draft" "$trace" "$out"
# Run the full check again at any later time.
python verify_qwen4.py "$q" "$draft" "$trace" "$out"
QWEN4_EXUO_DIR="$out" ../vllmqwen/run-qwen4-good.sh --exuo --threshold 85 --ple-nvfp4
```

The paired format needs the Thor launcher. The target-only
`serve-qwen4.sh` cannot apply the per-layer expert mapping or run
DFlash2. The bundle contains `target/`, `draft/`, `exuo.json`,
`target/decn.json` (token ID mapping) and `target/experts.json`
(original expert IDs in compact order).

### Audit the remapped IDs and embedding sample

For the optional Thor audit, run this from the Exuo checkout in the same
environment. The script compares the original and compact 98,304 draft
candidate IDs, checks control tokens, and tests the actual text encoding.
It also decodes a window from each PLE shard and reports the cosine
similarity and relative error of the concatenated values.

```bash
PYTHONPATH="$PWD" python ../vllmqwen/kernels/qwen4/exuo/check_mapping.py "$q" "$out" --sample-ple --text bench_gguf.py vocabulary.py examples/routes/en.txt examples/routes/es.txt
```

A different token count with a successful text round trip can happen when
the tokenizer uses fallback bytes. For example, the `▁` symbol in
`vocabulary.py` took one additional token. The full verifier checks the
stored weights. This numerical sample supplements it.

## Inspect routing on a new sample

Serve the **original** target on a private port first. Stop the regular
inference server to free GPU memory. Use the same `q` as above.

```bash
GPU_MEMORY_UTILIZATION=0.25 PORT=39881 ./serve-qwen4.sh --original "$q" --enable-return-routed-experts
```

In a second terminal, repeat the environment and path assignments from
the previous section. Single-document histograms and paired export
traces have different formats. `routes.py` creates histograms for
comparison. `calibrate.py` creates the two count matrices for
`qwen4_export.py`. Use a new file to preserve the original trace.

```bash
work=$(mktemp -d)
echo "$work"
python routes.py "$q" "$work/code.json" bench_gguf.py vocabulary.py --port 39881
python routes.py "$q" "$work/greek.json" examples/routes/el.txt --script greek --port 39881
python routes.py "$q" "$work/arabic.json" examples/routes/ar.txt --script arabic --port 39881
python routes.py "$q" "$work/hindi.json" examples/routes/hi.txt --script devanagari --port 39881
python compare_routes.py "$work/greek.json" "$work/code.json" > "$work/comparison.csv"
head "$work/comparison.csv"
PYTHONPATH="$PWD" python ../vllmqwen/kernels/qwen4/exuo/calibrate.py "$q" "$work/new.json" --port 39881 --graph "$work/routes.html"
python qwen4_export.py --plan "$work/new.json" --threshold 80
python expert_tokens.py "$out/target/experts.json" "$work/removed.html" "$work/routes.html"
```

Open `removed.html` in a browser. Its token pieces come from the
documents you provided. Keep reports containing private prompts local.
Use the `out` path of an actual paired export. The launcher pins the
bundled trace by digest, so a separate experiment's trace cannot silently
replace it.

The [Arabic and Hindi filters](doc/routing.md#arabic-and-hindi) measure
script use. The bundled calibration still uses four script groups.
For separate copy and translation checks on a running chat server, use
`python check_chat.py --cases examples/checks-ar-hi.json`.

### Compare character coverage and calibrate by token ID

From Exuo, use the pinned original snapshot `$q` and the Python
environment above. The preview reads the checkpoint metadata, verifies
the draft shortlist and writes token counts and the three removed-ID
lists without exporting weights. The Japanese document lives in the
sibling checkout.

```bash
work=$(mktemp -d)
x=../vllmqwen/kernels/qwen4/exuo
t=../vllmqwen/kernels/qwen4/tuning
PYTHONPATH="$PWD:$t" python "$x/preview_chars.py" "$q" "$work" \
  examples/routes/*.txt "$x/ja.txt" bench_gguf.py serve-qwen4.sh
```

With the private original route server on port 39881, capture all 14
documents. The extra four are Arabic, Hindi, Korean and Thai. Each
original token ID is classified by membership in the removal list,
including incomplete UTF-8 fragments. Capture the held-out counts on
separate engineering questions. This measures how many original choices
would be displaced before rerouting. It cannot predict answer accuracy.

```bash
PYTHONPATH="$PWD" python "$x/calibrate.py" "$q" "$work/latin.json" \
  --removed-ids "$work/none-removed.json" --extra-samples examples/routes/extended.json \
  --graph "$work/full.html" --port 39881
python routes.py "$q" "$work/held-out.json" examples/engineering.json --port 39881
```

Stop the private server. A full graph can be split again offline if
the model revision, document order and original token sequences match.
An exact-ID trace must match the vocabulary used for export. The bundled
four-script trace can be used with any character setting.

```bash
PYTHONPATH="$PWD" python "$x/calibrate.py" "$q" "$work/common.json" \
  --removed-ids "$work/common-removed.json" --extra-samples examples/routes/extended.json \
  --from-graph "$work/full.html"
python qwen4_export.py --plan "$work/common.json" --threshold 80 --held-out "$work/held-out.json"
../vllmqwen/run-qwen4-good.sh --exuo-build --calibration "$work/common.json" --keep-characters common
```

Use the same options with `--exuo` to serve that bundle. Preserve the
trace file alongside your results. The route server has a fixed 4 GiB
KV cache. The utilization fraction in the example controls the memory
check during startup on Thor.

The sibling checkout contains the [calibration procedure](doc/routing.md#exact-id-calibration-on-thor)
results under `kernels/qwen4/exuo/results/trials/routes/`. To inspect
one without a GPU, run

```bash
r=../vllmqwen/kernels/qwen4/exuo/results/trials/routes
python qwen4_export.py --plan "$r/latin.json" --threshold 92 --held-out "$r/held-out.json"
```

## Other models and vocabulary-only exports

An omitted output path requests a read-only estimate. Set `model` to a
supported local safetensors directory or a GGUF file, then choose a
new output directory. Begin with the estimate and check the tokenizer
on representative files.

```bash
python shrink.py "$model" --profile latin
python shrink.py "$model" "$small" --profile latin
python verify.py "$model" "$small" --full
python shrink.py --help
python verify.py --help
python -m unittest
```

Use `--keep-text file1 file2` to protect tokens in specific documents.
GGUF needs its matching `--tokenizer` for this option. For the Qwen4
target alone, pass `--qwen4-ple` to `shrink.py`. For the complete Thor
setup, use the paired export above.
