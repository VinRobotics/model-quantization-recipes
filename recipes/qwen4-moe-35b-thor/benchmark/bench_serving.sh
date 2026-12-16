#!/usr/bin/env bash
# Throughput at 1, 4 and 16 concurrent requests: random prompts, 2048 input and 128 output tokens.
set -euo pipefail

CONTAINER=${CONTAINER:-qwen4-thor}
read -ra DOCKER_CMD <<<"${DOCKER:-docker}"

bench() { # bench <concurrency> <number of prompts>
  "${DOCKER_CMD[@]}" exec "$CONTAINER" vllm bench serve --backend openai --base-url http://127.0.0.1:8000 \
    --model qwen4 --tokenizer /model --trust-remote-code \
    --dataset-name random --random-input-len 2048 --random-output-len 128 --ignore-eos \
    --max-concurrency "$1" --num-prompts "$2"
}

bench 1 4 >/dev/null # warm-up
for run in "1 8" "4 16" "16 64"; do
  read -r concurrency prompts <<<"$run"
  echo "== concurrency $concurrency"
  bench "$concurrency" "$prompts" | grep -E 'Output token throughput|Median TTFT|Median TPOT|Acceptance length'
done
