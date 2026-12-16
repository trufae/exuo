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

# Reduce active expert computations on the existing 80% checkpoint.
./run-qwen4-good.sh --exuo --experts-per-token 6

# Smaller checkpoint. Requantize the large hashed embedding table.
./run-qwen4-good.sh --exuo --ple-nvfp4

# Combine the smaller checkpoint, six active experts and the aligned router.
./run-qwen4-good.sh --exuo --ple-nvfp4 --experts-per-token 6 --router aligned

# Return to the original model and its full target vocabulary.
./run-qwen4-good.sh
```

### What each switch costs

| Option | What changes | New checkpoint? |
|---|---|---|
| `--threshold P` | Remove experts where more than P percent of that expert's observed selections came from the four designated script groups. Integer 0–100, default 80. | Yes, per cutoff |
| `--ple-nvfp4` | Pack 128-wide hashed embedding rows as 4-bit values with a block scale. May affect any language. | Yes, per cutoff |
| `--experts-per-token K` | Execute K routed experts per token per layer, 4–8. Eight is the trained setting. Lower values change answers. | No |
| `--full-edge-layers N` | With a lower K, keep eight active in the first and last N layers. Default 0, maximum 19. | No |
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
adds `-p90` for 90, for example. Compressed PLE adds `-ple4` last.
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
PORT=39881 ./serve-qwen4.sh --original "$q" --enable-return-routed-experts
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
