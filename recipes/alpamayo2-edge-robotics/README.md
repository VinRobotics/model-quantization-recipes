# alpamayo2-edge-robotics

FP16 and FP8 TensorRT Edge-LLM deployment of
[`nvidia/Alpamayo2-Edge-Robotics`](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics), a 2.6B
vision-language-action model for robot navigation, on one Jetson AGX Thor. Includes an optimized PyTorch path with
unchanged weights, and the closed-loop evaluation of every configuration.

## Results

Jetson AGX Thor, MAXN with `jetson_clocks`, GPU otherwise idle. Latency is the median of one policy call (CPU
preprocessing included). Closed loop is 80 consecutive camera frames with history frames served from the ViT cache.

| Configuration | 1 frame | 8 frames | Closed loop | Speedup | Energy per call, 8 frames | Mean waypoint deviation |
|---|--:|--:|--:|--:|--:|--:|
| PyTorch, as released | 244 ms | 409 ms | 382 ms | 1.0x | 29.5 J | - |
| PyTorch, optimized (`runtime/fast_expert.py`) | 100 ms | 270 ms | 227 ms | 1.7x | 22.3 J | 0.1 cm |
| TensorRT FP16 | 68 ms | 179 ms | 145 ms | 2.6x | 16.3 J | 1.5 cm |
| TensorRT FP8 LLM, FP16 ViT and action expert (`fp8llm`) | 61 ms | 160 ms | 128 ms | 3.0x | 15.0 J | 3.0 cm |
| TensorRT FP8 LLM and ViT (`fp8`) | 59 ms | 147 ms | 122 ms | 3.1x | 12.1 J | 3.9 cm |

Speedup is for the closed loop. Energy is the median latency times the mean `VIN` module power. Deviation is against
released PyTorch with the same seeds, over the closed loop. Raw data:
[`results/bench_policy.json`](results/bench_policy.json).

R2R-CE `val_unseen`, all 1,839 episodes, seed 0:

| Configuration | SR | SPL | NE | Success only in PyTorch / only here | McNemar p |
|---|--:|--:|--:|--:|--:|
| PyTorch, optimized | 74.01 | 66.93 | 3.18 m | - | - |
| TensorRT FP16 | 73.36 | 66.31 | 3.22 m | 31 / 19 | 0.12 |
| TensorRT `fp8llm` | 72.65 | 65.72 | 3.25 m | 74 / 49 | 0.03 |

The model card reports SR 73.08. Optimized PyTorch stands in for the released code here: on a 50-episode subset the two
agree on every episode. Per-episode scores are in [`results/r2r_val_unseen.csv`](results/r2r_val_unseen.csv).

Unitree G1 with simulated physics, 50 R2R episodes:

| Configuration | Collision-free SR | Physical-reach SR | Blocked rate |
|---|--:|--:|--:|
| PyTorch, as released (SDPA attention) | 8% | 70% | 66% |
| PyTorch, optimized (FlashAttention2) | 12% | 74% | 62% |
| TensorRT FP16 | 8% | 70% | 60% |
| TensorRT `fp8llm` | 8% | 70% | 78% |

50 episodes are too few to rank these configurations.

**Which one to use.** FP16: its difference to PyTorch on R2R-CE is within noise. `fp8llm` is about 12% faster in closed
loop and its LLM engine is 1.97 GB instead of 4.43 GB, for a small but statistically significant loss in success rate
(1.36 points). Full FP8 is not recommended: on a 50-episode subset it agrees with PyTorch on 45 episodes, against 48
for the other two.

### Limits of these numbers

- **Latency varies between processes.** A second run, on engines rebuilt from scratch with the commands below, gave
  closed-loop medians of 433, 255, 148, 128 and 130 ms in the order of the first table, and single-frame medians 4 to
  20% higher ([`results/bench_policy_rebuild.json`](results/bench_policy_rebuild.json)). Clocks and power mode were the
  same. In that run full FP8 was no faster than `fp8llm`.
- **Rebuilt engines are not bit-identical.** Waypoint deviations stay in the same range, but single episodes can end
  differently: of 3 episodes repeated with rebuilt `fp8llm` engines, one changed from success to failure. The PyTorch
  configurations repeat exactly.
- **The FP8 calibration set overlaps the evaluation split.** 112 of its 192 frames come from 6 `val_unseen` episodes
  (328, 729, 857, 1156, 1409, 1772). Without those 6, SR is 73.98, 73.32 and 72.61, and the paired counts do not
  change. The other 80 frames come from the sequences the latency benchmark uses, so the waypoint deviation of the FP8
  engines is measured partly on calibration frames.
- RxR-CE was not run, and fine-tuning was not done.
- nDTW and SDTW are not reported.

## What is in the engines

| Stage | FP16 | FP8 | Closed-loop time, PyTorch → FP16 → `fp8llm` |
|---|---|---|--:|
| ViT (SigLIP2) | FP16 | FP8; patch embedding and first two layers FP16 | 93 → 30 → 29 ms |
| LLM prefill (28 layers) | FP16 | FP8 per-tensor weights and activations, FP16 K/V cache | 119 → 43 → 27 ms |
| Action expert (28 layers × 10 Euler steps) | FP16, one graph | same engine as FP16 | 191 → 32 → 32 ms |

Stage times come from `bench/profile_stages.py`, which synchronizes the GPU around every stage
([`results/profile_stages.json`](results/profile_stages.json)).

TensorRT Edge-LLM exports and builds the ViT and the LLM. Its action exporter does not cover this model, so
`quantize/export_action.py` writes the expert as one ONNX graph: all Euler steps unrolled, reading the LLM's paged K/V
pool in place through Edge-LLM's attention plugin.

The optimized PyTorch path keeps the weights and BF16 arithmetic. It captures the ten Euler steps in one CUDA graph and
caches ViT features by image content, so a history frame is encoded once.

**Supported:** the `indoor` embodiment, batch 1. The `offroad` embodiment needs pose tokens the action graph does not
have; the runner raises an error for it.

## Files

| Path | Purpose |
|---|---|
| `env.sh` | Paths, all overridable from the environment |
| `scripts/` | Fetch the sources, start the container, export to ONNX, build the engines |
| `quantize/` | Calibration set, FP8 quantization, action expert export |
| `runtime/robotics_trt.py` | `patch_policy_trt(policy, engines)`: run `WaypointPolicy.sample` on the engines |
| `runtime/fast_expert.py` | `patch_policy(policy)`: the optimized PyTorch path |
| `bench/` | Latency and power, time per stage, engines against PyTorch |
| `eval/` | Closed-loop evaluation, paired comparison of runs |
| `patches/` | Changes to the two NVIDIA repositories |
| `results/` | Data behind the tables above |

## Tested environment

| | |
|---|---|
| Device | Jetson AGX Thor, JetPack 7.1 (L4T R38.4), CUDA 13.0 |
| Engines | TensorRT 11.3 in `nvcr.io/nvidia/tensorrt:26.09-py3` (JetPack 7.1 ships 10.13), TensorRT Edge-LLM v0.11.1 |
| Policy | Python 3.12, torch 2.10.0+cu130, torchvision 0.25.0, transformers 5.17.0, flash-attn 2.8.4 (development build) |
| Export | torch 2.13.0, transformers 5.14.1, ModelOpt 0.45.0 |
| Quantization | as export, with transformers 5.17.0 |
| Simulator | Python 3.9, Habitat-Sim and Habitat-Lab 0.2.4, MuJoCo 3.3.7 |

Everything, including export and quantization, runs on the Thor. Plan for 45 GB of free disk space for both precisions.

## Setup

Requires `uv`, Docker with the NVIDIA runtime, and the `hf` command (`uv sync --extra alpamayo2-edge-robotics` from the
repository root). If Docker needs root, `export DOCKER="sudo docker"`.

```bash
cd recipes/alpamayo2-edge-robotics
source env.sh                       # everything goes to ./work; set A2ER_WORK first to change that
scripts/fetch_sources.sh            # NVIDIA sources at the tested commits + patches, checkpoint, sample frames
```

The policy environment. NVIDIA's lock file covers x86_64 only, so install the aarch64 wheels by hand. It must use the
system Python, which exists at the same path in the container:

```bash
uv venv --python /usr/bin/python3.12 "$A2ER_WORK/env/robotics"
uv pip install --python "$A2ER_PYTHON" torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$A2ER_PYTHON" transformers==5.17.0 accelerate einops pillow
uv pip install --python "$A2ER_PYTHON" --no-deps -e "$A2ER_ROBOTICS"
```

The released configuration uses FlashAttention2, which has no aarch64 wheel: build it from
[source](https://github.com/Dao-AILab/flash-attention) against this torch. The results here used a 2.8.4 development
build from its main branch, which has no release tag; v2.8.3.post2 is the closest release and was not tested. The
TensorRT engines do not need FlashAttention2, but `bench/` and `eval/` load the PyTorch model with it.

The export and quantization environments:

```bash
E="$A2ER_EDGELLM/tensorrt-edge-llm[tools]"
uv venv --python 3.12 "$A2ER_HOST_ENV"  && uv pip install --python "$A2ER_HOST_ENV/bin/python" "$E" pillow
uv venv --python 3.12 "$A2ER_QUANT_ENV" && uv pip install --python "$A2ER_QUANT_ENV/bin/python" "$E"
uv pip install --python "$A2ER_QUANT_ENV/bin/python" transformers==5.17.0
```

## Build the engines

```bash
scripts/start_container.sh
scripts/export_onnx.sh fp16
$DOCKER exec -e A2ER_WORK "$A2ER_CONTAINER" "$RECIPE_DIR/scripts/build_engines.sh" fp16
```

The first build also compiles Edge-LLM. The result is `work/engines/fp16/{visual,llm,action}`.

FP8 needs the FP16 step first, and calibration frames. The simulator part needs the [evaluation](#closed-loop-evaluation)
set up; the camera part is the InternNav sample data that `fetch_sources.sh` downloaded:

```bash
eval/run_eval.sh calib "$A2ER_WORK/runs/calib"
python3 quantize/build_calib.py "$A2ER_WORK/calib" --sim "$A2ER_WORK/runs/calib" --real "$A2ER_FRAMES"
scripts/export_onnx.sh fp8 "$A2ER_WORK/calib"
$DOCKER exec -e A2ER_WORK "$A2ER_CONTAINER" "$RECIPE_DIR/scripts/build_engines.sh" fp8
```

This writes `work/engines/fp8` and `work/engines/fp8llm`. To calibrate on frames outside the evaluation split, put them
in `<dir>/images/` and pass `<dir>` to `export_onnx.sh`.

## Use

Inside the container, after `source scripts/container_env.sh`:

```python
from alpamayo2_edge_robotics.policy import WaypointPolicy
from robotics_trt import patch_policy_trt

policy = WaypointPolicy(model_dir, attn_implementation="sdpa")
patch_policy_trt(policy, "work/engines/fp16")
batch = policy.pack(goal="Walk to the door and stop.", frames=[frame], frame_indices=[0], embodiment="indoor")
waypoints = policy.sample(batch, seed=0)      # (1, 8, 3): forward, left, yaw
```

## Validation

Check new engines against PyTorch first, then measure. `scripts/container_python.sh` runs Python in the container:

```bash
scripts/container_python.sh bench/compare_engines.py work/engines/fp16 work/compare_fp16.json
sudo nvpmodel -m 0 && sudo jetson_clocks
scripts/container_python.sh bench/bench_policy.py work/bench.json work/engines/fp16 work/engines/fp8llm work/engines/fp8
scripts/container_python.sh bench/profile_stages.py work/stages.json work/engines/fp16 work/engines/fp8llm
```

For the FP16 engines, expect a mean ViT feature cosine of about 0.998 and a mean waypoint deviation of about 1 cm.

### Closed-loop evaluation

Set up the simulator, the R2R-CE episodes and the Matterport3D scenes as `evaluation/VLN-CE/README.md` of
[alpamayo2-edge-robotics](https://github.com/NVlabs/alpamayo2-edge-robotics) describes. Habitat-Sim 0.2.4 has no aarch64
package; it builds from source in a Python 3.9 environment:

```bash
CXXFLAGS="-include cstdint" python setup.py build_ext --inplace --headless --with-bullet
```

Then:

```bash
export HABITAT_PYTHON=/path/to/habitat-env/bin/python VLNCE_DATA_ROOT=/path/to/vlnce_data
eval/run_eval.sh r2r pytorch_optimized all "$A2ER_WORK/runs/pytorch"
eval/run_eval.sh r2r trt_fp16 all "$A2ER_WORK/runs/fp16"
eval/run_eval.sh g1  trt_fp16 50  "$A2ER_WORK/runs/g1_fp16"
python3 eval/compare_runs.py pytorch="$A2ER_WORK/runs/pytorch" fp16="$A2ER_WORK/runs/fp16"
```

The published R2R-CE comparison, with and without the calibration episodes:

```bash
python3 eval/compare_runs.py --from-csv results/r2r_val_unseen.csv
python3 eval/compare_runs.py --from-csv results/r2r_val_unseen.csv --exclude 328 729 857 1156 1409 1772
```

## Not in this repository

| Artifact | Source |
|---|---|
| Model weights | [`nvidia/Alpamayo2-Edge-Robotics`](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics) at `6331662` |
| Policy and evaluation code | [`NVlabs/alpamayo2-edge-robotics`](https://github.com/NVlabs/alpamayo2-edge-robotics) at `43ad0a2` (Apache-2.0) |
| Export and engine runtime this recipe builds on | [`NVlabs/alpamayo-recipes`](https://github.com/NVlabs/alpamayo-recipes) at `f8528d4`, `recipes/alpamayo2edge_edgellm` (Apache-2.0) |
| TensorRT Edge-LLM | [`NVIDIA/TensorRT-Edge-LLM`](https://github.com/NVIDIA/TensorRT-Edge-LLM) v0.11.1 |
| Camera frames of the benchmark | [`InternRobotics/InternNav`](https://github.com/InternRobotics/InternNav) at `7a5c624`, `assets/realworld_sample_data.tar.gz` (MIT) |
| R2R-CE episodes | [VLN-CE](https://github.com/jacobkrantz/VLN-CE) |
| Matterport3D scenes and renders of them | [Matterport3D](https://niessner.github.io/Matterport/), under its Terms of Use |
| ONNX files and engines | Built by the commands above; engines only load on the TensorRT version and GPU they were built for |

## License

The recipe is BSD-3-Clause like the rest of the repository, except for the files derived from NVIDIA code, which stay
under [Apache-2.0](LICENSE-APACHE): `quantize/export_action.py`, `runtime/robotics_trt.py`, `runtime/fast_expert.py`
and `patches/`.
