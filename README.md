# model-quantization-recipes

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![Package Manager](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)
![Quantization](https://img.shields.io/badge/Quantization-FP8%20%7C%20NVFP4%20%7C%20AWQ-0F766E)
![License](https://img.shields.io/badge/License-BSD--3--Clause-2563EB)

Practical quantization recipes for large language models and speech models, from model preparation through deployment-oriented validation.

`model-quantization-recipes` collects reproducible workflows for FP8, NVFP4, AWQ, and TensorRT-based inference. Each recipe is designed as a self-contained engineering reference with its own dependencies, runbook, validation notes, and expected outputs so teams can evaluate and adapt quantization flows with less setup overhead.

## Highlights

- Recipe-oriented structure for repeatable quantization work across LLM and ASR models
- Dedicated optional dependency groups installed with `uv sync --extra <recipe-name>`
- Support for NVIDIA ModelOpt, llmcompressor, Hugging Face export flows, vLLM serving, and TensorRT-oriented deployment paths
- Hardware-aware examples spanning data-center GPUs and edge deployment scenarios
- Documented benchmark results for the Qwen3-ASR optimization workflow

## Overview

The repository currently includes:

| Recipe | Primary scope | Install |
|--------|---------------|---------|
| `recipes/gemma4/` | Generic Gemma4 quantization with NVIDIA ModelOpt and Hugging Face export | `uv sync --extra gemma4` |
| `recipes/qwen3-asr/` | ASR quantization and inference optimization for vLLM, TensorRT-Edge-LLM, and quantization-aware distillation (QAD) | `uv sync --extra qwen3-asr` |
| `recipes/qwen36-27b/` | Universal causal LLM quantization with llmcompressor | `uv sync --extra qwen36-27b` |
| `recipes/qwen38-27b/` | FP8 and NVFP4 quantization for Qwen3.8-27B, a hybrid Gated-DeltaNet vision-language model, with llmcompressor | `uv sync --extra qwen38-27b` |
| `recipes/qwen36-moe-35b-nvfp4/` | INT8, FP8, and NVFP4 quantization for hybrid MoE models | `uv sync --extra qwen36-moe-35b-nvfp4` |
| `recipes/qwen4-moe-35b-thor/` | Mixed NVFP4 / FP8 quantization and vLLM deployment of Qwen4-35B-A3B on NVIDIA Jetson AGX Thor | `uv sync --extra qwen4-moe-35b-thor` |
| `recipes/cosmos-reason2/` | NVFP4 quantization for Cosmos Reason2 (2B, 8B) with llmcompressor and Hugging Face export | `uv sync --extra cosmos-reason2` |
| `recipes/internvla-n1-dualvln/` | FP8 quantization and TensorRT-Edge-LLM deployment for InternVLA-N1-DualVLN, a dual-system vision-language navigation model, on NVIDIA Jetson Thor | `uv sync --extra internvla-n1-dualvln` |
| `recipes/alpamayo2-edge-robotics/` | FP16 and FP8 TensorRT-Edge-LLM deployment, optimized PyTorch inference, and closed-loop evaluation of Alpamayo 2 Edge for Robotics on NVIDIA Jetson AGX Thor | `uv sync --extra alpamayo2-edge-robotics` |

## Architecture

![Architecture](chart.png)

Representative model architecture from the Qwen3-ASR recipe:

![Qwen3-ASR model architecture](recipes/qwen3-asr/assets/modelArchitectures.png)

Representative TensorRT workflow from the Qwen3-ASR recipe:

![TensorRT workflow](recipes/qwen3-asr/assets/workFlowTensorRTLLM.png)

## Installation

Install only the dependencies required for the recipe you plan to run:

```bash
uv sync --extra gemma4
uv sync --extra qwen3-asr
uv sync --extra qwen36-27b
uv sync --extra qwen38-27b
uv sync --extra qwen36-moe-35b-nvfp4
uv sync --extra qwen4-moe-35b-thor
uv sync --extra cosmos-reason2
uv sync --extra internvla-n1-dualvln
uv sync --extra alpamayo2-edge-robotics
```

## Quick Start

Example: run the Gemma4 quantization flow.

```bash
uv sync --extra gemma4
cd recipes/gemma4
MODEL_PATH=/path/to/gemma4-checkpoint QUANTIZATION=fp8 bash quantize.sh
```

For recipe-specific setup, environment variables, and runtime guidance, use the corresponding recipe README.

## Usage

### Gemma4

```bash
cd recipes/gemma4
python quantize_gemma4.py \
  --model_path /path/to/gemma4-model \
  --output_path /path/to/output \
  --quantization nvfp4 \
  --model_dtype bfloat16
```

### Qwen36 27B

```bash
cd recipes/qwen36-27b
python quantize.py \
  --model_path ./my-model \
  --output_path ./my-model-FP8 \
  --scheme FP8 \
  --max_memory_per_gpu 76
```

### Qwen38 27B

```bash
uv sync --extra qwen38-27b
cd recipes/qwen38-27b

export MODEL_PATH=/path/to/Qwen3.8-27B
bash run_all.sh            # fp8, nvfp4, fp8-dynamic — sequentially
STRATEGY=fp8 bash run_quantize.sh   # or one strategy at a time
```

Published checkpoints: [`vrfai/Qwen3.8-27B-FP8`](https://huggingface.co/vrfai/Qwen3.8-27B-FP8),
[`vrfai/Qwen3.8-27B-FP8-dynamic`](https://huggingface.co/vrfai/Qwen3.8-27B-FP8-dynamic),
[`vrfai/Qwen3.8-27B-NVFP4`](https://huggingface.co/vrfai/Qwen3.8-27B-NVFP4).

### Qwen36 MoE 35B NVFP4

```bash
cd recipes/qwen36-moe-35b-nvfp4
python3 quantize.py \
  --model_path ./model \
  --output_path ./model-fp8 \
  --quant_dtype fp8
```

### Qwen4 MoE 35B on Jetson AGX Thor

```bash
cd recipes/qwen4-moe-35b-thor
pip install -r requirements-torch.txt -r requirements.txt
bash quantize.sh
docker build -f docker/Dockerfile.thor -t vllm-qwen4-thor:cu132 docker
MODEL_PATH=./outputs/Qwen4-35B-A3B-NVFP4-FP8dense serve/serve.sh optimized
```

### Qwen3-ASR

```bash
uv sync --extra qwen3-asr
make -C recipes/qwen3-asr setup-submodules
```

The Qwen3-ASR recipe provides three deployment paths:

- `vllm/` for online HTTP serving on RTX-class systems
- `trt-edgellm/` for on-device edge inference on Jetson Orin Nano
- `llm-qad/` for quantization-aware distillation to recover accuracy post-PTQ

### Cosmos Reason2

```bash
cd recipes/cosmos-reason2

# Quantize 2B model
MODEL_PATH=/path/to/Cosmos-Reason2-2B OUTPUT_PATH=/path/to/output ./quantize.sh

# Quantize 8B model
MODEL_PATH=/path/to/Cosmos-Reason2-8B OUTPUT_PATH=/path/to/output ./quantize.sh
```

### InternVLA-N1 DualVLN

```bash
cd recipes/internvla-n1-dualvln

export INTERNVLA_CKPT=/path/to/InternVLA-N1-DualVLN
make repackage          # strip System 1 -> stock Qwen2.5-VL System 2 checkpoint
make quantize-fp8       # FP8 W8A8, LLM backbone only
make export-build       # ONNX export + TensorRT-Edge-LLM engines
make verify-latents     # acceptance gate: System2 -> System1 bridge fidelity
```

The recipe is split by dependency boundary:

- `quantize/` turns the checkpoint into a quantized stock Qwen2.5-VL — needs no InternNav
- `trt-edgellm/` builds and verifies the engines; only System 1 export and the agent-level
  checks require `INTERNNAV_PATH`

Acceptance is measured on `z_latents` cosine (the System 2 → System 1 bridge), not on text
fluency — a checkpoint can caption correctly and still navigate wrongly.

### Alpamayo 2 Edge for Robotics

```bash
cd recipes/alpamayo2-edge-robotics

source env.sh
scripts/fetch_sources.sh        # pinned NVIDIA sources, checkpoint, sample frames
scripts/start_container.sh      # TensorRT 11.3
scripts/export_onnx.sh fp16
$DOCKER exec -e A2ER_WORK "$A2ER_CONTAINER" "$RECIPE_DIR/scripts/build_engines.sh" fp16
```

The Python environments, the FP8 engines and the closed-loop evaluation are described in the
recipe's README.

## Benchmark and Results

Representative results from `recipes/qwen3-asr/`:

### vLLM on RTX 5090

| Model | WER | RTF | Throughput | Weights |
|-------|-----|-----|------------|---------|
| BF16 | 7.34% | 0.0190 | 15.42 req/s | 3.87 GB |
| FP8 | 7.60% | 0.0152 | 19.37 req/s | 2.55 GB |
| NVFP4 | 10.73% | 0.0186 | 15.77 req/s | 1.99 GB |

### TensorRT-Edge-LLM on Jetson Orin Nano 8 GB

| Format | WER | RTF | Throughput | RAM |
|--------|-----|-----|------------|-----|
| INT8 SmoothQuant | 9.07% | 0.2190 | 1.29 samples/s | 4.2 GB |
| INT4 AWQ | 8.69% | 0.1641 | 1.72 samples/s | 3.3 GB |

For the edge results, Jetson measurements use unified memory while RTX measurements report model weights in VRAM, so memory figures are not directly comparable.

## Project Structure

```text
.
├── pyproject.toml
├── CONTRIBUTING.md
├── recipes/
│   ├── _template/
│   ├── alpamayo2-edge-robotics/
│   ├── cosmos-reason2/
│   ├── gemma4/
│   ├── internvla-n1-dualvln/
│   ├── qwen3-asr/
│   ├── qwen36-27b/
│   ├── qwen36-moe-35b-nvfp4/
│   ├── qwen38-27b/
│   └── qwen4-moe-35b-thor/
└── README.md
```

Each recipe should remain self-contained:

- `README.md`: purpose, hardware, dependencies, runbook, and expected outputs
- `scripts/` or top-level runner scripts: reproducible entrypoints
- `artifacts/` or `runtime/`: example assets when needed
- Root `pyproject.toml`: optional dependency groups for recipe-specific installation

## Adding a Recipe

Use `recipes/_template/README.md` as the baseline for new recipe documentation. Each recipe should document its purpose, dependencies, tested environment, execution steps, and expected outputs.

## Roadmap

- Expand recipe coverage across additional model families and deployment targets
- Continue standardizing validation metadata and reproducible setup instructions
- Add more benchmark summaries as additional recipes mature

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution requirements, documentation expectations, and review guidance.

## Contributors

- [Quang Nguyen](https://github.com/quangnd-vr)
- [Hung Ho](https://github.com/hungho77)
- [An Thai Le](https://github.com/anindex)

## License

BSD-3-Clause

## References

- [Qwen3-ASR Technical Report](https://arxiv.org/abs/2601.21337)
- [Qwen3-ASR Model](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
- [NVIDIA ModelOpt Documentation](https://nvidia.github.io/TensorRT-Model-Optimizer/)
- [TensorRT-Edge-LLM Documentation](https://nvidia.github.io/TensorRT-Edge-LLM/0.6.0/developer_guide/getting-started/installation.html)
- [vLLM Documentation](https://docs.vllm.ai)