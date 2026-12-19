#!/usr/bin/env bash
# Score the running server on GSM8K (1,319 questions) and MMMU validation (900 questions) with lmms-eval.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

BASE_URL=${BASE_URL:-http://127.0.0.1:8000/v1}
OUTPUT_DIR=${OUTPUT_DIR:-../outputs/eval}
export OPENAI_API_KEY=EMPTY

for task in gsm8k_ans mmmu_val_ans; do
  lmms-eval eval --include_path . --model openai \
    --model_args "model=qwen4,base_url=$BASE_URL,api_key=EMPTY,timeout=1200,num_concurrent=16,enable_thinking_kwarg=False,httpx_trust_env=False" \
    --tasks "$task" --gen_kwargs max_new_tokens=4096 \
    --output_path "$OUTPUT_DIR" --log_samples
done
