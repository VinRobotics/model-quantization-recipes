# Model Quantization Recipes

Quantize language, vision, speech, and robot navigation models for NVIDIA GPUs. Start with a published checkpoint or follow a recipe to calibrate your own weights, export a checkpoint, and evaluate it on your target hardware.

[Recipes](#choose-a-recipe) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Contributing](CONTRIBUTING.md)

[![Checkpoint export, vision and speech, Jetson Thor deployment, and FoldQuantVLA policies](docs/assets/overview.svg)](#choose-a-recipe)

## Choose a recipe

Select a model for setup instructions or open a published checkpoint on Hugging Face.

| Model | Toolkit | Quantization formats | Published checkpoints |
| :--- | :--- | :--- | :--- |
| [Gemma 4](recipes/gemma4/) | ModelOpt | FP8, MXFP8, NVFP4, INT4 AWQ, INT8 SmoothQuant | [E4B FP8](https://huggingface.co/vrfai/gemma-4-E4B-it-fp8) · [31B FP8](https://huggingface.co/vrfai/gemma-4-31B-it-fp8) |
| [Qwen3.6-27B](recipes/qwen36-27b/) | llmcompressor | FP8, NVFP4, INT8, INT4 | [FP8](https://huggingface.co/vrfai/Qwen3.6-27B-FP8) · [NVFP4](https://huggingface.co/vrfai/Qwen3.6-27B-NVFP4) |
| [Qwen3.6-35B-A3B](recipes/qwen36-moe-35b-nvfp4/) | ModelOpt | FP8, NVFP4, INT8 | [NVFP4](https://huggingface.co/vrfai/Qwen3.6-35B-A3B-NVFP4) |
| [Cosmos Reason2](recipes/cosmos-reason2/) | llmcompressor | NVFP4 | [2B NVFP4](https://huggingface.co/vrfai/Cosmos-Reason2-2B-NVFP4) · [8B NVFP4](https://huggingface.co/vrfai/Cosmos-Reason2-8B-NVFP4) |
| [Qwen3.8-27B](recipes/qwen38-27b/) | llmcompressor | Static FP8, dynamic FP8, NVFP4 | [FP8](https://huggingface.co/vrfai/Qwen3.8-27B-FP8) · [Dynamic FP8](https://huggingface.co/vrfai/Qwen3.8-27B-FP8-dynamic) · [NVFP4](https://huggingface.co/vrfai/Qwen3.8-27B-NVFP4) |
| [Qwen3-ASR 1.7B](recipes/qwen3-asr/) | ModelOpt | FP8, NVFP4, INT8 SmoothQuant, INT4 AWQ | [All four formats](recipes/qwen3-asr/README.md#pretrained-checkpoints-vllm) |

### Vision-language-action policies

Start with [published FoldQuantVLA checkpoints](https://huggingface.co/collections/vrfai/foldquantvla) to skip calibration. The [recipe](recipes/foldquant-vla/) shows how to inspect the actual schemes before downloading weights. Both policies support three calibration presets. W4A4 o/d8 keeps the decoder’s `o_proj` and `down_proj` at INT8.

| Policy | Language decoder | Action module | Calibration presets |
| :--- | :--- | :--- | :--- |
| [GR00T N1.7](recipes/foldquant-vla/README.md#groot-n17) | Qwen3-VL | DiT | W8A8 · W4A4 · W4A4 o/d8 |
| [π0.5](recipes/foldquant-vla/README.md#π05) | PaliGemma | Gemma expert | W8A8 · W4A4 · W4A4 o/d8 |

### Jetson Thor deployment

| Model | Runtime | What the recipe covers |
| :--- | :--- | :--- |
| [Qwen4-35B-A3B](recipes/qwen4-moe-35b-thor/) | vLLM | Combine NVFP4 experts with FP8 dense layers and benchmark text and multi-camera prompts. |
| [InternVLA-N1-DualVLN](recipes/internvla-n1-dualvln/) | TensorRT-Edge-LLM | Build navigation calibration data for FP8 or NVFP4 and verify closed-loop navigation. |
| [Alpamayo 2 Edge for Robotics](recipes/alpamayo2-edge-robotics/) | PyTorch, TensorRT-Edge-LLM | Compare optimized PyTorch with FP16 and FP8 engines on a sequence of camera frames. |

## Quick start

**Use existing weights.** Pick a checkpoint above and check that your runtime supports its format. The [Gemma 4 guide](recipes/gemma4/README.md#using-published-checkpoints) includes loading examples for Transformers and vLLM.

**Quantize your own weights.** Check the recipe’s GPU memory requirements, prepare a local checkpoint, and activate a separate Python 3.10–3.12 environment for each recipe.

> [!IMPORTANT]
> The root dependency groups pin incompatible versions of Transformers, so `uv sync --extra` can fail even for a single recipe. Review the dependency pins in the recipe’s own `requirements.txt` before installing. For Gemma 4, ModelOpt 0.39 requires PyTorch 2.6 or later, and its `all` extra requires Datasets 3.0 or later while the recipe pins 2.19.0.

For example, to export a Gemma 4 FP8 checkpoint, run the following from the repository root on a configured GPU host. Replace the model path with your local checkpoint directory.

```bash
cd recipes/gemma4
MODEL_PATH=/path/to/gemma-4 \
OUTPUT_PATH=./gemma-4-fp8 \
QUANTIZATION=fp8 \
bash quantize.sh
```

The script uses 512 calibration samples by default. Inspect `gemma-4-fp8/quantize_decisions.txt` to see which layers were quantized.

## Benchmarks

Each row compares configurations within one recipe. Follow the model links for hardware, datasets, and evaluation settings.

| Model | Comparison | Measured result |
| :--- | :--- | :--- |
| [Qwen3.8-27B](recipes/qwen38-27b/README.md#measured-accuracy) | BF16 → dynamic FP8 | RealWorldQA accuracy rose from 77.65% to 78.30%, while ERQA fell from 51.00% to 48.25%. |
| [Qwen4-35B-A3B](recipes/qwen4-moe-35b-thor/) | BF16 with n-gram table on NVMe → mixed NVFP4 and FP8 | Single-request text decoding rose from 35.3 to **74.2 tokens/s** on Jetson AGX Thor. |
| [InternVLA-N1-DualVLN](recipes/internvla-n1-dualvln/) | TensorRT FP8 → NVFP4 | Control rate rose from 16.3 to **18.0 Hz**. Navigation success went from 68.3% to 67.8% across 199 episodes. |
| [Alpamayo 2 Edge](recipes/alpamayo2-edge-robotics/README.md#results) | Original PyTorch → TensorRT FP8 vision and language models | Median closed-loop latency fell from 382 to **122 ms** per call, with 3.9 cm mean waypoint deviation. |
| [Qwen3-ASR 1.7B](#speech-benchmarks) | BF16 → FP8 | Throughput rose from 15.42 to **19.37 requests/s** on an RTX 5090. |

### Speech benchmarks

![Qwen3-ASR throughput, weight size and word error rate on RTX 5090](docs/assets/qwen3-asr.svg)

In the [Qwen3-ASR 1.7B measurements](recipes/qwen3-asr/README.md#results-summary), **FP8 increased throughput by 26% and reduced weight size by 34% compared with BF16** on an RTX 5090. Word error rate (WER) increased by 0.26 percentage points. NVFP4 used the least memory for weights.

#### Jetson Orin Nano 8 GB · TensorRT-Edge-LLM

| Format | WER ↓ | Samples/s ↑ | Unified RAM ↓ |
| :--- | ---: | ---: | ---: |
| INT8 SmoothQuant | 9.07% | 1.29 | 4.2 GB |
| INT4 AWQ | **8.69%** | **1.72** | **3.3 GB** |

Compare formats on the same device. The Jetson figures measure unified memory usage, while the RTX figures cover model weights only.

<details>
<summary>Qwen3-ASR deployment and training guides</summary>

| Goal | Guide | Output |
| :--- | :--- | :--- |
| Serve speech recognition over HTTP on an RTX GPU | [vLLM](recipes/qwen3-asr/vllm/) | FP8 or NVFP4 checkpoint for serving |
| Run inference on Jetson Orin Nano | [TensorRT-Edge-LLM](recipes/qwen3-asr/trt-edgellm/) | INT8 or INT4 engine |
| Recover accuracy after quantization | [Quantization-aware distillation](recipes/qwen3-asr/llm-qad/) | Trained student checkpoint |

Run `make -C recipes/qwen3-asr help` from the repository root to list available commands.

</details>

## Contributing

Start with the [recipe template](recipes/_template/README.md) and follow the [contribution guide](CONTRIBUTING.md). Include the hardware, package versions, calibration settings, and validation results needed to reproduce your run.

**Contributors** · [Quang Nguyen](https://github.com/quangnd-vr) · [Hung Ho](https://github.com/hungho77) · [An Thai Le](https://github.com/anindex)

[BSD 3-Clause License](LICENSE) · [Security policy](SECURITY.md)
