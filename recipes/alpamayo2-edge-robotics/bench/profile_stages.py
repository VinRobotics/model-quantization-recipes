# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""Latency of each stage of one policy call: CPU packing, ViT, LLM prefill, action expert (10 Euler steps).

Run it in the container with the GPU otherwise idle. Every stage is synchronized at both ends, so the totals are
higher than those of bench_policy.py. Static: 8 frames, ViT cache cleared. Closed loop: 80 frames, cache active.

    python profile_stages.py OUT.json ENGINES_DIR [ENGINES_DIR ...]
"""

import argparse
import gc
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from alpamayo2_edge_robotics.policy import WaypointPolicy
from alpamayo2_edge_robotics.prompt import history_frame_indices
from common import GOAL, MODEL, load_frames
from fast_expert import patch_policy
from robotics_trt import patch_policy_trt


class StageTimer:
    def __init__(self):
        self.ms = defaultdict(float)
        self.active = False

    def wrap(self, name, fn):
        def timed(*args, **kwargs):
            if not self.active:
                return fn(*args, **kwargs)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            torch.cuda.synchronize()
            self.ms[name] += (time.perf_counter() - start) * 1e3
            return result

        return timed


def call(policy, timer, frames, current, seed):
    idx = history_frame_indices(current)
    timer.ms.clear()
    timer.active = True
    torch.cuda.synchronize()
    start = time.perf_counter()
    batch = policy.pack(goal=GOAL, frames=[frames[i] for i in idx], frame_indices=idx, embodiment="indoor")
    timer.ms["pack"] = (time.perf_counter() - start) * 1e3
    policy.sample(batch, seed=seed)
    torch.cuda.synchronize()
    timer.ms["total"] = (time.perf_counter() - start) * 1e3
    timer.active = False
    return dict(timer.ms)


def summarize(rows, stages):
    def median(key):
        return statistics.median(row.get(key, 0.0) for row in rows)

    out = {"pack": median("pack"), "total": median("total"), **stages(median)}
    out["other"] = max(out["total"] - out["pack"] - out["vit"] - out["llm"] - out["expert"], 0.0)
    return {key: round(value, 1) for key, value in out.items()}


def run(label, policy, timer, frames, clear_cache, stages):
    rows = []
    for i in range(23):
        clear_cache()
        rows.append(call(policy, timer, frames, 40, i))
    result = {"static_8f": summarize(rows[3:], stages)}
    for _ in range(2):  # the first pass is warm-up
        clear_cache()
        rows = [call(policy, timer, frames, i, i) for i in range(len(frames))]
    result["closed_loop"] = summarize(rows, stages)
    print(label, json.dumps(result), flush=True)
    return result


def torch_stages(median):
    return {
        "vit": median("vit"),
        "llm": median("encode") - median("vit"),
        "expert": median("sample") - median("encode"),
    }


def trt_stages(median):
    return {
        "vit": median("vit"),
        "llm": median("llm"),
        "expert": median("expert_load") + median("expert_run"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("engines", type=Path, nargs="+")
    args = parser.parse_args()

    frames = load_frames(80)
    policy = WaypointPolicy(MODEL, attn_implementation="flash_attention_2")
    model, vlm = policy.model, policy.model.vlm.model
    released = policy.sample, vlm.get_image_features, model._encode_observation
    timer = StageTimer()
    results = {}

    def restore():
        policy.sample, vlm.get_image_features, model._encode_observation = released

    def wrap_torch():
        vlm.get_image_features = timer.wrap("vit", vlm.get_image_features)
        model._encode_observation = timer.wrap("encode", model._encode_observation)
        policy.sample = timer.wrap("sample", policy.sample)

    wrap_torch()
    results["pytorch"] = run("pytorch", policy, timer, frames, lambda: None, torch_stages)
    restore()
    patch_policy(policy)
    wrap_torch()
    results["pytorch_optimized"] = run(
        "pytorch_optimized", policy, timer, frames, policy._vit_cache.lru.clear, torch_stages
    )
    restore()
    for path in args.engines:
        name = f"tensorrt_{path.name}"
        restore()
        backend = patch_policy_trt(policy, path)
        backend.encode = timer.wrap("vit", backend.encode)
        backend.lm.prefill = timer.wrap("llm", backend.lm.prefill)
        backend.action.load_prefix = timer.wrap("expert_load", backend.action.load_prefix)
        backend.action.sample = timer.wrap("expert_run", backend.action.sample)
        results[name] = run(name, policy, timer, frames, backend.cache.clear, trt_stages)
        del backend, policy._trt
        gc.collect()
        torch.cuda.empty_cache()
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
