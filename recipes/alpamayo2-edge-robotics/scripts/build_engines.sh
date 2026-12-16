#!/usr/bin/env bash
# ONNX -> TensorRT engines, inside the container. The first run also builds Edge-LLM and its plugin.
#   scripts/build_engines.sh fp16      # ViT, LLM and action expert
#   scripts/build_engines.sh fp8       # FP8 ViT and LLM, plus engines/fp8llm: FP8 LLM, FP16 ViT and action expert
set -euo pipefail
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
precision=${1:?fp16 | fp8}
[[ -f $A2ER_BOARD/venv/bin/python || -L $A2ER_BOARD/venv/bin/python ]] || { echo "run scripts/start_container.sh first" >&2; exit 1; }

export WORK=$A2ER_BOARD TENSORRT_ROOT=/opt/trtroot CUDA_HOME=/usr/local/cuda
export EDGELLM_EMBEDDED_TARGET=jetson-thor ENGINES_ROOT=$A2ER_WORK/engines
export PATH=$WORK/venv/bin:$WORK/bin:/usr/local/cuda/bin:/opt/tensorrt/bin:$PATH
export LD_LIBRARY_PATH=/opt/trtroot/lib
export CUDA_CACHE_PATH=$WORK/cache/cuda TMPDIR=$WORK/cache/tmp
export EDGELLM_PLUGIN_PATH=$WORK/edgellm/build/libNvInfer_edgellm_plugin.so

python "$A2ER_EDGELLM/thor/build.py" "$A2ER_WORK/onnx/$precision" 1
case $precision in
fp16)
    python "$A2ER_EDGELLM/thor/build_action.py" "$A2ER_WORK/onnx/fp16/action" "$ENGINES_ROOT/fp16/action"
    ;;
fp8)
    mkdir -p "$ENGINES_ROOT/fp8llm"
    ln -sfn ../fp16/action "$ENGINES_ROOT/fp8/action"
    ln -sfn ../fp16/action "$ENGINES_ROOT/fp8llm/action"
    ln -sfn ../fp16/visual "$ENGINES_ROOT/fp8llm/visual"
    ln -sfn ../fp8/llm "$ENGINES_ROOT/fp8llm/llm"
    ;;
esac
