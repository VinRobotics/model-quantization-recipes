#!/usr/bin/env bash
# Closed-loop evaluation on one Jetson AGX Thor; the simulator and the policy server share the GPU. Seed 0.
#
#   eval/run_eval.sh r2r   CONFIG N_EPISODES OUT_DIR [PORT_BASE]   # N_EPISODES: a number or all
#   eval/run_eval.sh g1    CONFIG LIMIT      OUT_DIR [PORT_BASE]   # LIMIT: episodes of the R2R part
#   eval/run_eval.sh calib OUT_DIR           [PORT_BASE]           # 6 R2R episodes with frames, for build_calib.py
#
# CONFIG: pytorch, pytorch_optimized (both FlashAttention2), pytorch_sdpa, pytorch_optimized_sdpa,
#         or trt_<engines>, e.g. trt_fp16, trt_fp8llm, trt_fp8 (needs the container).
# Runs in parallel need a PORT_BASE each.
set -euo pipefail
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
: "${HABITAT_PYTHON:?set HABITAT_PYTHON to the Python of the simulator environment}"
: "${VLNCE_DATA_ROOT:?set VLNCE_DATA_ROOT to the directory with datasets/ and scene_datasets/}"
export HABITAT_PYTHON VLNCE_DATA_ROOT
export VLNCE_POLICY_CHECKPOINT=$A2ER_MODEL VLNCE_POLICY_SEED_BASE=0

mode=${1:?r2r | g1 | calib}
if [[ $mode == calib ]]; then
    config=pytorch_optimized n=6 out=${2:?OUT_DIR} port=${3:-18500}
else
    config=${2:?CONFIG} n=${3:?N_EPISODES} out=${4:?OUT_DIR} port=${5:-18500}
fi
export VLNCE_PORT_BASE=$port VLNCE_SERVER_PYTHON=$A2ER_PYTHON VLNCE_ATTN_IMPL=flash_attention_2
[[ $config == *_sdpa ]] && VLNCE_ATTN_IMPL=sdpa
case $config in
pytorch | pytorch_sdpa) ;;
pytorch_optimized | pytorch_optimized_sdpa) export VLNCE_FAST=$RECIPE_DIR/runtime ;;
trt_*)
    export VLNCE_TRT=$A2ER_WORK/engines/${config#trt_}
    export VLNCE_SERVER_PYTHON=$RECIPE_DIR/scripts/container_python.sh
    [[ -d $VLNCE_TRT ]] || { echo "no engines in $VLNCE_TRT" >&2; exit 2; }
    ;;
*)
    echo "unknown CONFIG: $config" >&2
    exit 2
    ;;
esac
mkdir -p "$out"
out=$(cd "$out" && pwd)

case $mode in
r2r | calib)
    cd "$A2ER_ROBOTICS/evaluation/VLN-CE"
    args=(--task r2r --num-episodes "$n" --share-gpu)
    [[ $mode == calib ]] && args+=(--save-frames)
    VLNCE_OUTPUT_ROOT=$out exec bash scripts/launch_eval.sh "${args[@]}"
    ;;
g1)
    cd "$A2ER_ROBOTICS"
    GPUS=2 G1_SHARE_GPU=1 exec bash evaluation/VLN-CE/scripts/eval_g1.sh "$A2ER_MODEL" \
        --tasks r2r --limit "$n" --out "$out"
    ;;
*)
    echo "unknown mode: $mode" >&2
    exit 2
    ;;
esac
