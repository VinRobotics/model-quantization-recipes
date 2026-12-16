#!/usr/bin/env python3
"""Add FP8 dense layers to the Qwen4-35B-A3B NVFP4 checkpoint.

The source checkpoint stores the routed MoE experts in NVFP4 and the dense decoder layers in BF16.
This script keeps the experts unchanged and converts the dense layers to FP8 E4M3:

  weights            per-output-channel scale, symmetric
  input activations  dynamic per-token scale, computed by the runtime

No calibration data or GPU is needed. Shards without a converted tensor are hard-linked, so only the
rewritten shards use extra disk space. All other files are copied verbatim.
"""

import argparse
import json
import os
import re
import shutil
import struct
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
INDEX_FILE = "model.safetensors.index.json"

DENSE_MODULES = [
    r"model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)",
    r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    r"model\.language_model\.layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)",
]
DENSE_WEIGHT = re.compile(rf"^(?:{'|'.join(DENSE_MODULES)})\.weight$")

# The source config ignores these module groups as a whole. They are replaced by the narrower patterns
# below, which cover only the parts that stay in BF16.
BROAD_IGNORES = {"re:.*linear_attn.*", "re:.*self_attn.*", "re:.*shared_expert.*"}
BF16_IGNORES = [
    r"re:.*linear_attn\.(in_proj_a|in_proj_b|conv1d).*",
    r"re:.*self_attn\.indexer.*",
]

FP8_DYNAMIC_GROUP = {
    "format": "float-quantized",
    "targets": [f"re:{pattern}$" for pattern in DENSE_MODULES],
    "weights": {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "channel",
        "dynamic": False,
        "group_size": None,
        "observer": "minmax",
    },
    "input_activations": {
        "num_bits": 8,
        "type": "float",
        "symmetric": True,
        "strategy": "token",
        "dynamic": True,
        "group_size": None,
        "observer": None,
    },
    "output_activations": None,
}


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(length))


def quantize_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return the FP8 weight, its per-channel scale and the relative L2 error."""
    weight = weight.to(torch.float32)
    scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
    quantized = (weight / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    error = ((quantized.to(torch.float32) * scale - weight).norm() / weight.norm()).item()
    return quantized, scale.to(torch.bfloat16), error


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:  # different file systems
        shutil.copy2(src, dst)


def convert_shards(src: Path, dst: Path, weight_map: dict[str, str]) -> dict:
    """Write every shard to dst, add the new scale tensors to weight_map and return statistics."""
    errors: list[float] = []
    bytes_before = bytes_after = 0
    for shard in sorted(set(weight_map.values())):
        header = read_safetensors_header(src / shard)
        targets = [k for k, v in header.items() if DENSE_WEIGHT.match(k) and v["dtype"] == "BF16"]
        (dst / shard).unlink(missing_ok=True)
        if not targets:
            link_or_copy(src / shard, dst / shard)
            print(f"{shard}: unchanged", flush=True)
            continue

        tensors = load_file(src / shard)
        for name in targets:
            weight = tensors.pop(name)
            quantized, scale, error = quantize_fp8(weight)
            scale_name = name.removesuffix("weight") + "weight_scale"
            tensors[name], tensors[scale_name] = quantized, scale
            weight_map[scale_name] = shard
            errors.append(error)
            bytes_before += weight.numel() * 2
            bytes_after += quantized.numel() + scale.numel() * 2
        save_file(tensors, dst / shard, metadata={"format": "pt"})
        print(f"{shard}: {len(targets)} tensors converted to FP8", flush=True)

    if not errors:
        raise SystemExit("No BF16 dense weights found. Check that --model_path is the NVFP4 checkpoint.")
    return {
        "tensors": len(errors),
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "gib_saved": (bytes_before - bytes_after) / 2**30,
        "mean_relative_error": sum(errors) / len(errors),
        "max_relative_error": max(errors),
    }


def copy_metadata(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        if item.name in (INDEX_FILE, "config.json") or item.suffix == ".safetensors":
            continue
        if item.is_dir():
            if not item.name.startswith("."):  # skip the huggingface-hub download cache
                shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst / item.name)


def update_config(config: dict) -> None:
    quantization = config["quantization_config"]
    quantization["config_groups"]["group_1"] = FP8_DYNAMIC_GROUP
    quantization["format"] = "mixed-precision"
    quantization["ignore"] = [p for p in quantization["ignore"] if p not in BROAD_IGNORES] + BF16_IGNORES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", type=Path, required=True, help="NVFP4 source checkpoint")
    parser.add_argument("--output_path", type=Path, required=True, help="destination directory")
    args = parser.parse_args()

    src, dst = args.model_path.resolve(), args.output_path.resolve()
    if src == dst:
        parser.error("--output_path must differ from --model_path")
    dst.mkdir(parents=True, exist_ok=True)

    index = read_json(src / INDEX_FILE)
    config = read_json(src / "config.json")
    stats = convert_shards(src, dst, index["weight_map"])
    copy_metadata(src, dst)
    update_config(config)
    write_json(dst / INDEX_FILE, index)
    write_json(dst / "config.json", config)
    write_json(dst / "fp8_dense_stats.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
