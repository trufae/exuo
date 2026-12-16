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
Verify both steps separately and re-evaluate combined behavior.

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
python routes.py "$q" held-out.json verify.py /tmp/exuo-safe.txt gguf_model.py examples/checks.json
```

Each document is a single unframed prompt. These are small, code-heavy
samples. The held-out sample includes the text of the chat checks. Its
counts are used only for evaluation. Calibration never reads those counts.
