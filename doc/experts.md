# Removing Qwen4 experts without training

Use the original Qwen4-35B-A3B NVFP4 snapshot from the
[README](../README.md#qwen4-on-thor). `experts.py` recognizes its separate
ModelOpt gate, up and down projections and their quantization data. The
target has 40 layers with 256 routed experts each and a separate shared
expert per layer. Each routed expert uses 1,769,496 bytes, or about
1.69 MiB. Together they use 16.88 GiB. One expert ID only has meaning
within its layer.

```sh
python experts.py "$q"
python experts.py "$q" --list > inventory.json
python experts.py "$q" --routes results/routes/calibration.json --keep 224 \
    --held-out results/routes/held-out.json
# Supplying a new directory writes a target-only checkpoint, without MTP.
python experts.py "$q" "$out" --routes results/routes/calibration.json --keep 224 \
    --held-out results/routes/held-out.json
python verify_experts.py "$q" "$out"
# --original selects the original tokenizer and hashed IDs.
./serve-qwen4.sh --original "$out" --enable-return-routed-experts
```

The [route collector](routing.md) measures which experts the original
router selects per prompt token. Choose representative documents and
collect an independent second sample. Use the same checkpoint for both.
The model type and route dimensions are checked, but those cannot
distinguish different fine-tunes with the same architecture.

The exporter selects the most frequently used experts **per layer**.
It preserves the original order of survivors, copies their quantized
weights and scales unchanged, and removes matching rows from the BF16
router. It updates the config and index and saves the original expert
IDs in `experts.json`. The unmodified router scores the remaining
candidates with its retained rows and still selects eight experts.
If a winner is missing, another expert can enter the top eight. Future
hidden states and decisions can then change. There is no learned
replacement or weight averaging. Token IDs and shared experts stay intact.

The target-only export omits the separate multi-token predictor (MTP).
It has a different router that the target never used in our calibration.
That saves 1,717,249,536 bytes on disk independently of pruning, with
no expected runtime benefit in the text-only launcher which skips MTP.
Speculative decoding with that predictor is unavailable in this export.
Keep the original. To also trim vocabulary, run `shrink.py` on the
expert export with `--qwen4-ple`, then use the compact launcher path.
The vocabulary export preserves `source_experts.json` for reference.
Its byte counts describe the intermediate expert checkpoint.
Verify both steps separately and re-evaluate combined behavior. A dry
run of the ASCII + Spanish example on the 224-expert checkpoint estimated
another 896.34 MiB of tensor savings. I did not run inference with both
interventions combined.

## How many original routing decisions would be affected?

| Kept per layer | Calibration | Held out | Han positions | Latin positions |
|---:|---:|---:|---:|---:|
| 248 | 0.016% | 0.056% | 4.69% | 0.04% |
| 240 | 0.087% | 0.195% | 9.15% | 0.22% |
| 224 | 0.419% | 0.640% | 16.01% | 1.05% |
| 192 | 1.953% | 2.333% | 27.56% | 4.89% |
| 128 | 9.752% | 9.570% | 48.34% | 23.62% |

These are fractions of individual original top-eight **slots** occupied
by removed experts. A single token has 320 such slots across the model.
The measure ignores router weights, changes downstream and the importance
of rare decisions. It cannot predict answer accuracy. The matched Latin
passages were included in calibration. The Han passages were separate.

To recreate the [calibration](../results/routes/calibration.json) (10,133
positions) and [held-out](../results/routes/held-out.json) (5,669 positions)
counts against the original server, run from the project root in Bash.

```sh
git show 5f42e6f:shrink.py > /tmp/exuo-shrink.txt
git show 5f42e6f:README.md > /tmp/exuo-readme.txt
git show e672a01:bench_gguf.py > /tmp/exuo-bench.txt
git show e672a01:test_decn.py > /tmp/exuo-test.txt
git show e672a01:safe_model.py > /tmp/exuo-safe.txt
python routes.py "$q" calibration.json /tmp/exuo-{shrink,readme,bench,test}.txt examples/routes/{en,es}.txt
git show e672a01:verify.py > /tmp/exuo-verify.txt
git show e672a01:gguf_model.py > /tmp/exuo-gguf.txt
python routes.py "$q" held-out.json /tmp/exuo-{verify,safe,gguf}.txt examples/checks.json
```

Each document is a single unframed prompt. These are small, code-heavy
samples. The held-out sample includes the text of the chat checks. Its
counts are used only for evaluation. Calibration never reads those counts.

## Reducing the number of active experts

For a separate experiment I kept all weights and the original vocabulary
and changed the number of routed experts per token from eight to six.

```sh
./serve-qwen4.sh --original "$q" --enable-return-routed-experts \
  --hf-overrides '{"text_config":{"num_experts_per_tok":6}}'
# In another terminal
python check_chat.py
python bench_stream.py
```

This changes 320 selected groups per token to 240 across the 40 layers.
A single read of each selected expert would fall from 540.01 to 405.01 MiB
per token. Real memory transactions depend on caching and batching.
Both configurations loaded 39.77 GiB in vLLM because they retain every
expert. The shared path still runs.

On Thor in eager mode with one request at a time and route capture enabled,
median decode went from [7.745 tok/s](../results/speed/q-orig-speed.json)
to [7.812 tok/s](../results/speed/q-k6-speed.json). Median first-event
latency went from 301 to 298 ms. There were ten timed 48-token requests
per model, with the six-expert trial overlapping checkpoint I/O. There is
no convincing speed gain here. On the [target questions](quality.md) exact
matches fell from 14/16 to [12/16](../results/chat/q-k6.json). One answer
added an explanation, another returned 25 for a Python sum of 30. I would
keep eight active experts for this workload.

## Physical pruning trial

I exported the 224-expert plan above from the original full-vocabulary
snapshot. This removed 1,280 routed experts and their matching router
rows. The [ID map and report](../results/routes/qwen4-224.json) account
for 2.114 GiB of expert and router data plus 1.599 GiB of separate MTP
weights. `verify_experts.py` checked 108,876 tensors and all 42,873,747,452
retained bytes, including 8,960 routed experts.

| Qwen4, eager vLLM | Model load GiB | First event ms | Decode tok/s | Exact target | Exact other scripts |
|---|---:|---:|---:|---:|---:|
| Original 256, active 8 | 39.77 | 301 | 7.745 | 14/16 | 7/8 |
| Pruned to 224, active 8 | 37.69 | 293 | 7.880 | 12/16 | 8/8 |
| Original 256, active 6 | 39.77 | 298 | 7.812 | 12/16 | 7/8 |

The [224-expert timings](../results/speed/q-224-speed.json) used the same
4 GiB KV allocation, route capture and test protocol as the original.
The observed 1.7% decode difference is too small to separate from run
variability here. The 2.08 GiB reduction in model load excludes KV cache.
Only 0.64% of original held-out routing slots were affected, yet the
[answers](../results/chat/q-224.json) changed. The leap-year answer added
an explanation, the Python sum exceeded the token limit, and a Chinese
arithmetic answer improved to match exactly. Total generated tokens
on the 16 target questions rose from 84 to 195. At similar decode speeds
that can make complete responses substantially slower.

For this checkpoint, I would retain all experts unless the memory saving
is necessary and a larger evaluation on the intended tasks passes. The
little-used experts matter even on Latin text. The 224-expert model still
reads and writes Chinese in this sample because the original vocabulary
is intact. Expert use alone is a poor proxy for language ability.

## Export a text-only Qwen4 target and matching DFlash2 draft

`qwen4_export.py` combines Latin vocabulary reduction, per-layer expert
selection and removal of the visual tower and auxiliary MTP predictor.
It accepts the original RadixArk Qwen4-35B-A3B NVFP4 target, its BF16
DFlash2 draft, and a trace captured on that target. The output is a new
directory. Originals stay intact.

```sh
python qwen4_export.py --verify "$q" "$draft" routes.json "$out"
python verify_qwen4.py "$q" "$draft" routes.json "$out"
```

See the [command-line guide](../CLI.md) for a complete session. Preview
the selection with `python qwen4_export.py --plan routes.json --threshold 85`.
Pass the same cutoff when exporting. The optional `--ple-nvfp4` flag packs
the original 20.48 GB FP8 n-gram table into 11.52 GB of E2M1 values and
E4M3 scales. Each 16-value block uses its original absolute maximum as
an FP8 scale. Dividing the global FP32 scale by six makes the largest
E2M1 magnitude, six, represent that maximum. Two values share each byte
with the even index in the low nibble. Requantization changes values.
The verifier recomputes and compares packed bytes and scales for every
block in addition to checking all unchanged tensors and selected rows.

The first command verifies before publishing. The second repeats the same
check on an existing export. It compares all retained tensor bytes,
including both draft codebooks, the mask embedding, router rows, expert
weights and scales. The exporter writes each target shard once and syncs
it to bound pending writes on unified-memory machines.

The trace is a JSON object with the following fields.

| Field | Meaning |
|---|---|
| `revision` | Target snapshot directory name |
| `samples` | List of documents with integer `positions` and `matching` counts |
| `excluded` | Layer × original expert matrix of hits at matching token positions |
| `retained` | Same matrix at every other position |

Capture routes with the full prompt context on an **original** target.
Each row must sum to the group's position count times the number of
experts per token. For a given layer and expert, remove it when
`excluded > 4 * retained`. This is a strict share above 80% of that
expert's selections. Exact ties and unused experts stay. Each document
contributes its raw number of positions. For a different integer cutoff
P between 0 and 100 the test is
`100 * excluded > P * (excluded + retained)`. A 100% cutoff preserves
all experts. Changing sample proportions
changes the selection. Inspect the low-observation count in `exuo.json`
and check held-out tasks before relying on the result.

The standard vocabulary export and the combined export have different
loaders. The combined format needs **both** a PLE ID adapter and a
per-layer MoE width adapter. Its `target/config.json` keeps the original
global expert count for compatibility. Construct each routed block with
`text_config.exuo_experts_per_layer[layer]` and keep top-k unchanged.
`target/experts.json` maps compact expert IDs back to source IDs.
`target/decn.json` records the compact-to-original vocabulary map for PLE.
The extra final row is DFlash2's reserved mask. It has no user-facing
tokenizer entry. Both output codebooks use the same compact IDs. A stock
loader or the target-only `serve-qwen4.sh` cannot serve this format.
Use the paired Thor launcher in the **vllmqwen** checkout,
`./run-qwen4-good.sh --exuo`, and point `QWEN4_EXUO_DIR` at the bundle.
That launcher validates its own pinned trace and revisions.

## Inspect token pieces for removed experts

Use a graph captured on the **original model**. The report compares its
zero-based expert IDs against the survivors in the pruning map. Pass
additional graphs from the same model to check different material.

```sh
python expert_graph.py "$q" routes.html --port 8000
python expert_tokens.py "$out/target/experts.json" report.html routes.html
```

Open `report.html` locally. Pick a sample to sort by selection rate,
then choose a layer and expert. Each piece displays how often it was
routed to that expert out of all occurrences of its token ID in that
sample. The search matches literal decoded pieces, including spaces.
Hover to see IDs. Some byte fragments look identical when decoded alone.
The report embeds pieces from the source prompts, so treat it like the
input data.

Token-level counts tell you what the router selected in context.
They do not measure contributions to logits, semantic understanding or
the effect of removing the expert. Use independent prompts to check
whether patterns persist. For example, an expert selected at almost every
position in Greek prose might also be selected for operators in equations.
Measure task accuracy separately with the exported model.
