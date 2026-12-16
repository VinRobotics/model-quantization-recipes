# qwen4-moe-35b-thor

Mixed NVFP4 / FP8 quantization and vLLM deployment of **Qwen4-35B-A3B**, a vision-language MoE model with
3B active parameters, on **NVIDIA Jetson AGX Thor**.

With vLLM defaults, the official BF16 checkpoint needs 105.8 GiB for its weights and does not fit on the
128 GB board. This recipe serves the model with 23.6 GiB of weights in memory and a 128K context.

| | BF16, n-gram table on NVMe | This recipe |
|---|---:|---:|
| Weights in memory | 66.3 GiB | **23.6 GiB** |
| Decode, text prompts, one request | 35.3 tok/s | **74.2 tok/s** |
| Decode, 4-camera driving prompt | 34.5 tok/s | **56.5 tok/s** |
| Board power during the 4-camera answer | 68 W | **62 W** |
| GSM8K | 95.83 | 96.06 |
| MMMU (val) | 74.56 | 74.11 |

Measurement conditions are listed under [Results](#results).

## Status

- Owner: VinRobotics AI Team
- Migration state: complete

## Scope

- Model: `Qwen/Qwen4-35B-A3B`
- Quantization method: NVFP4 routed experts (from
  [`vrfai/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/vrfai/Qwen4-35B-A3B-NVFP4)) and FP8 dense decoder layers
- Runtime target: vLLM, `compressed-tensors` checkpoint format
- Hardware tested: Jetson AGX Thor Developer Kit, 128 GB

## Repository structure

```text
qwen4-moe-35b-thor/
├── quantize.py              # NVFP4 checkpoint -> NVFP4 experts + FP8 dense layers
├── quantize.sh              # downloads the source checkpoint and runs quantize.py
├── docker/Dockerfile.thor   # vLLM image for JetPack 7.1
├── serve/serve.sh           # optimized and baseline server profiles
├── benchmark/
│   ├── bench_text.py        # single-request decode speed
│   ├── bench_multicam.py    # 4-camera prompt: decode speed and board power
│   ├── bench_serving.sh     # throughput at 1, 4 and 16 concurrent requests
│   ├── needle.py            # long-context retrieval check
│   └── client.py            # shared streaming client
├── eval/                    # lmms-eval tasks for GSM8K and MMMU
├── results/results.json     # measurements behind the tables in this file
├── requirements.txt
└── requirements-torch.txt
```

## Method

| Technique | Effect |
|---|---|
| N-gram embedding table read from NVMe | Removes the table from memory (38.2 GiB in BF16, 19.1 GiB in FP8). The stored values stay the same |
| NVFP4 routed experts | Expert weights shrink from 60.0 to 17.3 GiB |
| FP8 dense layers | Dense decoder weights shrink from 2.7 to 1.4 GiB |
| Multi-token prediction (MTP), 2 draft tokens | Speculative decoding with the model's own MTP head |
| Humming MoE kernels, FlashAttention-4 vision encoder | Kernels available for Thor's `sm_110` GPU |

Decoding one request on Thor is limited mainly by memory bandwidth (about 273 GB/s), so reducing the bytes read
per token increases speed as well as saving memory.

### Precision by component

| Component | Precision |
|---|---|
| Routed MoE experts | NVFP4 (unchanged from the source checkpoint) |
| N-gram embedding table | FP8 (unchanged from the source checkpoint) |
| `linear_attn.{in_proj_qkv, in_proj_z, out_proj}` | FP8 |
| `self_attn.{q,k,v,o}_proj` | FP8 |
| `mlp.shared_expert.{gate,up,down}_proj` | FP8 |
| `linear_attn.{in_proj_a, in_proj_b, conv1d}`, `self_attn.indexer`, router, embeddings, `lm_head`, vision encoder, MTP | BF16 |

The FP8 layers use symmetric per-channel weight scales and dynamic per-token activation scales, so the conversion
needs no calibration data. It converts 250 tensors with a mean relative weight error of 2.6%.

## Tested environment

| Component | Version |
|---|---|
| Board | Jetson AGX Thor Developer Kit, 128 GB unified memory, MAXN power mode |
| JetPack / L4T | 7.1 / R38.4 |
| Driver | 580 (CUDA 13.0) |
| Container | `vllm/vllm-openai:qwen4-arm64-cu132`, pinned by digest in `docker/Dockerfile.thor` |
| Evaluation | lmms-eval 0.7.4 |

## Environment variables

| Variable | Used by | Default | Meaning |
|---|---|---|---|
| `MODEL_PATH` | `quantize.sh` | `./outputs/Qwen4-35B-A3B-NVFP4` | Source checkpoint, downloaded if missing |
| `OUTPUT_PATH` | `quantize.sh` | `./outputs/Qwen4-35B-A3B-NVFP4-FP8dense` | Converted checkpoint |
| `MODEL_PATH` | `serve.sh` | required | Checkpoint to serve |
| `IMAGE` | `serve.sh` | `vllm-qwen4-thor:cu132` | Container image |
| `CONTAINER` | `serve.sh`, `bench_serving.sh` | `qwen4-thor` | Container name |
| `DOCKER` | `serve.sh`, `bench_serving.sh` | `docker` | Docker command, for example `sudo docker` |
| `PORT` | `serve.sh` | `8000` | Port on `127.0.0.1` |
| `CACHE_DIR` | `serve.sh` | `~/.cache/qwen4-thor` | Compiled-kernel cache |
| `MAX_MODEL_LEN` | `serve.sh` | `131072` (baseline: `8192`) | Context length |
| `GPU_MEMORY_UTILIZATION` | `serve.sh` | `0.72` (baseline: `0.85`) | vLLM memory fraction, KV cache included |
| `NGRAM_ON_NVME` | `serve.sh` | `1` | `0` keeps the n-gram table in memory |
| `MTP_TOKENS` | `serve.sh` | `2` | Draft tokens; `0` disables speculative decoding |
| `BASE_URL` | Python benchmarks, `run_eval.sh` | `http://127.0.0.1:8000/v1` | Server address |

## Quick start

Run the commands from this directory. The source checkpoint is a 47 GB download, and the conversion uses about
8 GB more when both directories are on the same file system.

```bash
# 1. Quantize (CPU only)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-torch.txt -r requirements.txt
bash quantize.sh

# 2. Build the container image
docker build -f docker/Dockerfile.thor -t vllm-qwen4-thor:cu132 docker

# 3. Serve
MODEL_PATH=./outputs/Qwen4-35B-A3B-NVFP4-FP8dense serve/serve.sh optimized
docker logs -f qwen4-thor
```

The server exposes an OpenAI-compatible API under the model name `qwen4`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

To serve the BF16 baseline, download `Qwen/Qwen4-35B-A3B` and run one server at a time:

```bash
docker rm -f qwen4-thor
MODEL_PATH=/path/to/Qwen4-35B-A3B serve/serve.sh baseline
```

The baseline differs from vLLM defaults in two settings, both needed on Thor: the n-gram table is read from NVMe,
and the vision encoder uses PyTorch SDPA attention.

## Validation

```bash
python benchmark/bench_text.py --output outputs/text.json
python benchmark/bench_multicam.py front_wide.jpg front_tele.jpg cross_left.jpg cross_right.jpg
bash benchmark/bench_serving.sh
python benchmark/needle.py --tokens 100000

# In a separate environment
pip install -r eval/requirements.txt
bash eval/run_eval.sh
```

Expected outputs: `quantize.py` reports 250 converted tensors, `needle.py` exits with status 0, and the
accuracy scores are within about one point of the tables below.

## Results

### Single request

| Prompt | BF16 | This recipe | Speedup |
|---|---:|---:|---:|
| Text, mean of 4 prompts | 35.3 tok/s | 74.2 tok/s | 2.1x |
| 4-camera driving scenes, pooled over 3 scenes | 34.5 tok/s | 56.5 tok/s | 1.6x |

- Text: greedy decoding, thinking off, up to 400 output tokens. The table shows the second measured pass; the first
  gave 30.6 and 65.8 tok/s. One prompt was measured in another language and is included here in English translation.
- 4-camera: 1,890 prompt tokens, sampling parameters from the Qwen model card, seed 0. Averaged over the answers,
  board power was 68 W and 62 W, or about 1.96 J and 1.10 J per output token.
- The two configurations were measured in separate sessions on the same board, one server at a time.
- The driving frames come from NVIDIA PhysicalAI-Autonomous-Vehicles and are not redistributed here.

### Concurrent requests

`vllm bench serve` with random prompts, 2,048 input and 128 output tokens:

| N-gram table | Weights in memory | 1 request | 4 requests | 16 requests |
|---|---:|---:|---:|---:|
| NVMe (default) | 23.6 GiB | 44.7 tok/s | 97.6 tok/s | 139.5 tok/s |
| Memory (`NGRAM_ON_NVME=0`) | about 43 GiB | 55.8 tok/s | 92.8 tok/s | 153.7 tok/s |

MTP accepts fewer draft tokens on random prompts than on real text. The default settings target a single agent;
for batch workloads, compare them with `MTP_TOKENS=0`.

### Accuracy

lmms-eval, greedy decoding, thinking off, up to 4,096 output tokens, with a final "Answer: X" line:

| Checkpoint | GSM8K (1,319) | MMMU val (900) |
|---|---:|---:|
| BF16, reported in the [source model card](https://huggingface.co/vrfai/Qwen4-35B-A3B-NVFP4) (H100) | 95.83 | 74.56 |
| This recipe, measured on Thor | 96.06 | 74.11 |

Both differences are within the sampling error of the benchmarks.

The scores were measured with the n-gram table in memory. Reading it from NVMe changes where the table is stored, not
its values: mean perplexity on three short texts was 3.53 with NVMe and 3.52 with the table in memory. GSM8K and MMMU
were not repeated with NVMe.

### Long context

A number hidden at 15% and at 85% of a 113,499-token prompt was returned correctly in both cases.

## Operational notes

- The 23.6 GiB figure covers weights only. vLLM also reserves memory for the KV cache, up to
  `GPU_MEMORY_UTILIZATION`.
- Startup depends on the memory that is free when the server launches. On a freshly booted board, the optimized
  profile can stop with "0 KV cache blocks"; no setting has been validated for that case yet.
- Stop the running server before starting another one, and check `free -g` in between. Memory held by a server
  that fails during startup may only be released by a reboot.

## License

The code in this repository is under BSD-3-Clause. Qwen4-35B-A3B and the NVFP4 source checkpoint are under
Apache-2.0.
