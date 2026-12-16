# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""Latency, power and waypoint deviation of one policy call: released PyTorch, optimized PyTorch, TensorRT engines.

All configurations run in one process on the same frames; run it in the container with the GPU otherwise idle.

Static: 1, 4 and 8 frames, the same batch repeated, with the ViT cache cleared before every call.
Closed loop: frames 0..79 of realworld_sample_data1 as a robot would call the policy, with the ViT cache active.
Latency is pack (CPU preprocessing) + sample, median over the calls.

    python bench_policy.py OUT.json ENGINES_DIR [ENGINES_DIR ...]
"""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from alpamayo2_edge_robotics.policy import WaypointPolicy
from alpamayo2_edge_robotics.prompt import history_frame_indices
from common import GOAL, MODEL, Tegrastats, load_frames
from fast_expert import patch_policy
from robotics_trt import patch_policy_trt

WARMUP, RUNS = 3, 20
CURRENT_FRAME = {1: 0, 4: 3, 8: 40}  # the frame index whose history has that many frames


def call(policy, frames, current, seed):
    idx = history_frame_indices(current)
    torch.cuda.synchronize()
    start = time.perf_counter()
    batch = policy.pack(goal=GOAL, frames=[frames[i] for i in idx], frame_indices=idx, embodiment="indoor")
    actions = policy.sample(batch, seed=seed)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3, actions[0].numpy()


def closed_loop(policy, frames, clear_cache):
    clear_cache()
    calls = [call(policy, frames, i, i) for i in range(len(frames))]
    return [ms for ms, _ in calls], np.stack([actions for _, actions in calls])


def stats(ms, power):
    median = statistics.median(ms)
    return {
        "median_ms": round(median, 1),
        "p90_ms": round(float(np.percentile(ms, 90)), 1),
        "hz": round(1000 / median, 2),
        "watts": power.watts(),
    }


def measure(label, policy, frames, clear_cache):
    result = {}
    for n, current in CURRENT_FRAME.items():
        ms = []
        with Tegrastats() as power:
            for i in range(WARMUP + RUNS):
                clear_cache()
                ms.append(call(policy, frames, current, i)[0])
        result[f"static_{n}f"] = stats(ms[WARMUP:], power)
    closed_loop(policy, frames, clear_cache)  # warm-up: graph capture and engine shapes
    with Tegrastats() as power:
        ms, actions = closed_loop(policy, frames, clear_cache)
    result["closed_loop"] = {"calls": len(ms), **stats(ms, power)}
    print(label, json.dumps(result), flush=True)
    return result, actions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("engines", type=Path, nargs="+")
    parser.add_argument("--attn", default="flash_attention_2", help="attention of the PyTorch configurations")
    args = parser.parse_args()

    frames = load_frames(80)
    policy = WaypointPolicy(MODEL, attn_implementation=args.attn)
    released_sample = policy.sample
    results, actions = {}, {}

    results["pytorch"], actions["pytorch"] = measure("pytorch", policy, frames, lambda: None)
    patch_policy(policy)
    results["pytorch_optimized"], actions["pytorch_optimized"] = measure(
        "pytorch_optimized", policy, frames, policy._vit_cache.lru.clear
    )
    for path in args.engines:
        name = f"tensorrt_{path.name}"
        policy.sample = released_sample
        backend = patch_policy_trt(policy, path)
        results[name], actions[name] = measure(name, policy, frames, backend.cache.clear)
        del backend, policy._trt
        gc.collect()
        torch.cuda.empty_cache()

    base = results["pytorch"]
    for name, result in results.items():
        diff = np.linalg.norm(actions[name][:, :, :2] - actions["pytorch"][:, :, :2], axis=-1)
        result["waypoint_diff_m"] = {
            "mean": round(float(diff.mean()), 4),
            "max": round(float(diff.max()), 4),
            "final_mean": round(float(diff[:, -1].mean()), 4),
        }
        for key in ("closed_loop", "static_8f"):
            result[f"speedup_{key}"] = round(base[key]["median_ms"] / result[key]["median_ms"], 2)
    results["conditions"] = {"attn": args.attn, "torch": torch.__version__}
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
