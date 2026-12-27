# FoldQuantVLA for LIBERO policies

**Already have a quantized checkpoint?** Skip calibration and go to [verification](#verify-and-deploy) after setting up the matching model environment.

## Published checkpoints

Choose a packed GR00T N1.7 or π0.5 model from the
[FoldQuantVLA collection](https://huggingface.co/collections/vrfai/foldquantvla).
Copy the individual model ID, including the owner. Run from the repository root in an activated Python environment.
The first command after installation reads only the manifest. Check the module
schemes and use the printed commit SHA to download that exact revision.

```bash
uv pip install "huggingface-hub>=0.36.2"
POLICY=pi05  # or groot
REPO_ID=vrfai/REPLACE_WITH_MODEL_NAME
python recipes/foldquant-vla/checkpoint.py "$POLICY" "$REPO_ID"
python recipes/foldquant-vla/checkpoint.py "$POLICY" "$REPO_ID" \
  --revision REPLACE_WITH_COMMIT_SHA --output "outputs/$POLICY"
```

The helper checks the family and packed v1 format in `foldquant_quant.json`.
For other formats, follow the model card. Check both `schemes` and `llm_site_bits`.
W4A4 and W4A4 o/d8 share the same scheme names. The o/d8 variant
reports `{"o": 8, "down": 8}` in the decoder overrides.

## Calibration presets

Both policies accept the same presets. The bit widths describe
the quantized projections in the decoder and action module only.

| `--preset` | Language decoder | DiT or Gemma expert | Decoder overrides |
| --- | --- | --- | --- |
| `w8a8` | `w8a8_sr` | `w8a8_sh` | None |
| `w4a4` | `w4a4_srg` | `w4a4_shg` | None |
| `w4a4-od8` | `w4a4_srg` | `w4a4_shg` | INT8 for attention `o_proj` and MLP `down_proj` |

For o/d8, QKV and the fused gate/up projections stay at W4A4.
The action module also stays at W4A4. See the
[FoldQuant scheme definitions](https://github.com/hungho77/FoldQuantVLA/blob/e5d20f516b8ae85d1ec2ef5c769feefc9734c1a8/README.md#schemes).

### Defaults when omitting `--preset`

Quantize the language decoder and action module separately using the
[FoldQuantVLA adapters](https://github.com/hungho77/FoldQuantVLA/tree/e5d20f516b8ae85d1ec2ef5c769feefc9734c1a8/models).
The launcher uses the policy's own environment for calibration and checkpoint inspection.

| Policy | Language decoder | Action module | LIBERO selection |
| --- | --- | --- | --- |
| GR00T N1.7 | Qwen3-VL · `w8a8_sr` | DiT · `w4a4_shg` | `libero_sim` |
| π0.5 | PaliGemma · `w4a4_srg` | Gemma expert · `w4a4_shg` | `pi05_libero` |

## Setup

Run from the root of this repository on an x86 Linux host with an NVIDIA GPU,
CUDA and uv. Use a separate checkout so each model can keep its own Python
and Transformers versions. Only set up the models you intend to run.

```bash
export FQ="$HOME/FoldQuantVLA"
git clone https://github.com/hungho77/FoldQuantVLA.git "$FQ"
git -C "$FQ" checkout --detach e5d20f516b8ae85d1ec2ef5c769feefc9734c1a8
```

### GR00T N1.7

```bash
(
  set -e
  cd "$FQ/models/groot_n1_7"
  uv sync --python 3.10
  uv pip install --python .venv/bin/python -e ../..
)
```

### π0.5

Apply openpi's Gemma patches only inside its dedicated environment.

```bash
(
  set -e
  cd "$FQ/models/pi05"
  GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11
  cp -r --remove-destination src/openpi/models_pytorch/transformers_replace/* \
    .venv/lib/python3.11/site-packages/transformers/
  uv pip install --python .venv/bin/python -e ../.. "onnx<1.18" "tensorrt-cu12==10.15.1.29"
)
```

## Quantize

Replace the input paths with a local checkpoint and a compatible LeRobot
LIBERO dataset. For π0.5 use a PyTorch checkpoint with `model.safetensors`
and `assets/`. Each run needs a new output directory. Defaults are 128
calibration observations and seed 0. Append `--dry-run` to preview either
command with only the source checkout and Python installed.

```bash
python recipes/foldquant-vla/quantize.py groot --preset w8a8 --root "$FQ" \
  --checkpoint /data/GR00T-N1.7-LIBERO/libero_10 \
  --dataset /data/libero --output outputs/groot-n17

python recipes/foldquant-vla/quantize.py pi05 --preset w4a4-od8 --root "$FQ" \
  --checkpoint /data/pi05_libero \
  --dataset /data/libero --output outputs/pi05
```

## Verify and deploy

For downloaded weights, run the following from the repository root with
`POLICY` and `FQ` set as above.

```bash
MODEL_DIR=pi05
if [ "$POLICY" = groot ]; then MODEL_DIR=groot_n1_7; fi
"$FQ/models/$MODEL_DIR/.venv/bin/python" -m foldquant.quantized info \
  --quantized-model "outputs/$POLICY"
```

For fresh runs, the launcher runs `foldquant.quantized info` after calibration. Check that
both module schemes and any decoder overrides match the selected preset. The output is a fake-quantized PyTorch
checkpoint with quantization metadata. Native low-bit inference requires a
separate ONNX export and TensorRT engine build on the target platform.

Follow the [GR00T guide](https://github.com/hungho77/FoldQuantVLA/blob/e5d20f516b8ae85d1ec2ef5c769feefc9734c1a8/models/groot_n1_7/foldquant_integration/README.md)
or [π0.5 guide](https://github.com/hungho77/FoldQuantVLA/blob/e5d20f516b8ae85d1ec2ef5c769feefc9734c1a8/models/pi05/foldquant_integration/README.md)
to build plugins, export and verify the engines. Compare action predictions
against the float policy with matched inputs and noise, then measure LIBERO
success rates on the same tasks and seeds before deployment.

Local validation covers CPU command construction and FoldQuant core tests.
Full GPU calibration, engine builds and rollouts remain unverified here.
