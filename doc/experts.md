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
