#!/usr/bin/env bash
# Serve Qwen4-35B-A3B with vLLM on Jetson AGX Thor. The API listens on localhost only.
#
# usage: MODEL_PATH=/path/to/checkpoint serve/serve.sh <optimized|baseline> [extra vLLM arguments]
#   optimized  NVFP4 experts + FP8 dense checkpoint, MTP, FlashAttention-4 vision, 128K context
#   baseline   official BF16 checkpoint, vLLM defaults, 8K context
set -euo pipefail

PROFILE=${1:?usage: serve.sh <optimized|baseline> [extra vLLM arguments]}
shift
: "${MODEL_PATH:?set MODEL_PATH to the checkpoint directory}"
IMAGE=${IMAGE:-vllm-qwen4-thor:cu132}
CONTAINER=${CONTAINER:-qwen4-thor}
PORT=${PORT:-8000}
CACHE_DIR=${CACHE_DIR:-$HOME/.cache/qwen4-thor}
NGRAM_ON_NVME=${NGRAM_ON_NVME:-1}
MTP_TOKENS=${MTP_TOKENS:-2}
read -ra DOCKER_CMD <<<"${DOCKER:-docker}"

case "$PROFILE" in
  optimized)
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
    GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.72}
    ARGS=(--moe-backend humming
          --mm-encoder-attn-backend FLASH_ATTN
          --attention-config '{"flash_attn_version":4}')
    if ((MTP_TOKENS > 0)); then
      ARGS+=(--speculative-config
             "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS,\"index_share_for_mtp_iteration\":true}")
    fi
    ;;
  baseline)
    MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
    GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.85}
    ARGS=(--mm-encoder-attn-backend TORCH_SDPA)
    ;;
  *)
    echo "unknown profile: $PROFILE" >&2
    exit 2
    ;;
esac
if [[ "$NGRAM_ON_NVME" == 1 ]]; then
  ARGS+=(--engram-config '{"disk_offload":true}')
fi

mkdir -p "$CACHE_DIR"
# NVIDIA_DISABLE_REQUIRE skips the container runtime's "cuda>=13.2" check, which rejects driver 580.
"${DOCKER_CMD[@]}" run -d --name "$CONTAINER" --runtime nvidia --gpus all --ipc=host \
  -p "127.0.0.1:$PORT:8000" \
  -v "$(realpath "$MODEL_PATH"):/model" \
  -v "$CACHE_DIR:/root/.cache" \
  -e NVIDIA_DISABLE_REQUIRE=true \
  -e VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e HF_HUB_OFFLINE=1 \
  "$IMAGE" /model --served-model-name qwen4 --trust-remote-code --reasoning-parser qwen4 \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  "${ARGS[@]}" "$@"
echo "Started $CONTAINER ($PROFILE). Follow startup with: ${DOCKER_CMD[*]} logs -f $CONTAINER"
