#!/usr/bin/env bash
# Text-only smoke/serving path for the compact NVFP4 target, without DFlash.
set -euo pipefail
original=0
if [[ ${1:-} == --original ]]; then
    original=1
    shift
fi
if [[ $# -lt 1 || ! -f $1/config.json ]]; then
    echo "Usage: $0 [--original] MODEL_DIR [extra vllm serve args...]" >&2
    exit 2
fi
model=$(realpath -e -- "$1")
shift
here=$(dirname -- "$(realpath -e -- "$0")")
image=${SERVER_IMAGE:-vllmqwen-mjolnir:qwen4-pr92}
module=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/ngram_embedding.py
target=/model
tokenizer=/model
mounts=(-v "$model:/model:ro")
if (( original )); then
    if [[ -e $model/decn.json || ! -f $model/tokenizer-compat/tokenizer.json ]]; then
        echo "Expected the original Qwen4 snapshot with tokenizer-compat" >&2
        exit 2
    fi
    # HF snapshot symlinks resolve into the adjacent blobs directory.
    if [[ $model == */snapshots/* && -d $model/../../blobs ]]; then
        mounts=(-v "$(realpath "$model/../.."):/original:ro")
        target="/original/snapshots/${model##*/}"
    fi
    tokenizer="$target/tokenizer-compat"
else
    if [[ ! -f $model/decn.json ]]; then
        echo "Expected a decn export with --qwen4-ple" >&2
        exit 2
    fi
    tmp=$(mktemp -d)
    trap 'rm -f -- "$tmp/ngram_embedding.py"; rmdir -- "$tmp"' EXIT
    docker run --rm --pull=never --runtime=runc --entrypoint cat "$image" "$module" |
        python3 "$here/qwen4_ple.py" > "$tmp/ngram_embedding.py"
    mounts+=(-v "$tmp/ngram_embedding.py:$module:ro")
fi
docker run --rm --pull=never --runtime=nvidia --name "${CONTAINER_NAME:-decn-qwen4}" --ipc=host --network=host \
    -e "NVIDIA_REQUIRE_CUDA=cuda>=13.0" -e HF_HUB_OFFLINE=1 -e CUTE_DSL_ARCH=sm_110a \
    -e VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel -e VLLM_MOE_SKIP_PADDING=1 \
    -e QWEN4EXP_SIDE_FP8=1 -e QWEN4EXP_SIDE_FP8_SKIP=self_attn.indexer.index_qk_proj \
    -e QWEN4EXP_HC_FP8=1 -e VLLM_TRITON_USE_TD=1 \
    "${mounts[@]}" --entrypoint vllm "$image" serve "$target" --tokenizer "$tokenizer" --language-model-only \
    --served-model-name qwen4 --host 127.0.0.1 --port "${PORT:-8000}" \
    --max-model-len "${MAX_MODEL_LEN:-8192}" --max-num-seqs 1 --max-num-batched-tokens 4096 \
    --engram-config '{"cpu_offload":false}' --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.50}" \
    --kv-cache-memory-bytes "${QWEN4_KV_CACHE_BYTES:-4294967296}" \
    --dtype bfloat16 --kv-cache-dtype fp8_e4m3 --mamba-cache-dtype bfloat16 \
    --mamba-ssm-cache-dtype bfloat16 --enforce-eager --disable-flashinfer-autotune \
    --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 "$@"
