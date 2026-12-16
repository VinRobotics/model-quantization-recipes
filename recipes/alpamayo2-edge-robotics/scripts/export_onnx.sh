#!/usr/bin/env bash
# Checkpoint -> ONNX, outside the container.
#   scripts/export_onnx.sh fp16
#   scripts/export_onnx.sh fp8 CALIB_DIR      # CALIB_DIR from quantize/build_calib.py; needs the fp16 step first
set -euo pipefail
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
host=$A2ER_HOST_ENV/bin
shim=$A2ER_EDGELLM/host/shim.py
mkdir -p "$A2ER_WORK/onnx"

case ${1:-} in
fp16)
    "$host/python" "$shim" "$A2ER_MODEL" "$A2ER_WORK/shim"
    "$host/python" "$RECIPE_DIR/quantize/export_action.py" "$A2ER_WORK/shim" "$A2ER_WORK/onnx/fp16/action" 10 3584
    "$host/tensorrt-edgellm-export" "$A2ER_WORK/shim" "$A2ER_WORK/onnx/fp16" --task reasoning --target-sm 110
    ;;
fp8)
    calib=${2:?usage: export_onnx.sh fp8 CALIB_DIR}
    "$host/python" "$shim" "$A2ER_MODEL" "$A2ER_WORK/shim-hf" --hf
    # Triton bundles a ptxas that does not know sm_110
    TRITON_PTXAS_PATH=${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas} \
        "$A2ER_QUANT_ENV/bin/python" "$RECIPE_DIR/quantize/quantize_fp8.py" \
        "$A2ER_WORK/shim-hf" "$A2ER_WORK/quant-fp8" "$calib"
    # The patch embedding and the first two ViT layers stay FP16
    "$host/python" "$shim" "$A2ER_WORK/quant-fp8" "$A2ER_WORK/shim-fp8" --expert "$A2ER_WORK/shim" --fp16-modules \
        "$A2ER_WORK/shim:visual.embeddings.patch_embedding,visual.encoder.layers.0.,visual.encoder.layers.1."
    "$host/tensorrt-edgellm-export" "$A2ER_WORK/shim-fp8" "$A2ER_WORK/onnx/fp8" --task reasoning --target-sm 110
    ln -sfn ../fp16/action "$A2ER_WORK/onnx/fp8/action"
    ;;
*)
    echo "usage: export_onnx.sh fp16 | fp8 CALIB_DIR" >&2
    exit 2
    ;;
esac
