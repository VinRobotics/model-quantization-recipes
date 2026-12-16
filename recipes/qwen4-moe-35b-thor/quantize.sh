#!/usr/bin/env bash
# Download the NVFP4 checkpoint (unless MODEL_PATH exists) and convert its dense layers to FP8.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SOURCE_REPO=${SOURCE_REPO:-vrfai/Qwen4-35B-A3B-NVFP4}
SOURCE_REVISION=${SOURCE_REVISION:-5b652453bbe7e32cae6fb5b091b8cc757917ba78}
MODEL_PATH=${MODEL_PATH:-./outputs/Qwen4-35B-A3B-NVFP4}
OUTPUT_PATH=${OUTPUT_PATH:-./outputs/Qwen4-35B-A3B-NVFP4-FP8dense}

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  hf download "$SOURCE_REPO" --revision "$SOURCE_REVISION" --local-dir "$MODEL_PATH"
fi
python quantize.py --model_path "$MODEL_PATH" --output_path "$OUTPUT_PATH"
