# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""Check a set of TensorRT engines against PyTorch: ViT feature cosine and waypoints with the same seeds.

    python compare_engines.py ENGINES_DIR OUT.json [--frames 60]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from alpamayo2_edge_robotics.policy import WaypointPolicy
from alpamayo2_edge_robotics.prompt import history_frame_indices
from common import GOAL, MODEL, load_frames
from robotics_trt import patch_policy_trt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engines", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--attn", default="flash_attention_2", help="attention of the PyTorch reference")
    args = parser.parse_args()

    frames = load_frames(args.frames)
    policy = WaypointPolicy(MODEL, attn_implementation=args.attn)
    batches = []
    for current in range(len(frames)):
        idx = history_frame_indices(current)
        batches.append(
            policy.pack(goal=GOAL, frames=[frames[i] for i in idx], frame_indices=idx, embodiment="indoor")
        )
    reference = np.stack([policy.sample(b, seed=i)[0].numpy() for i, b in enumerate(batches)])

    inputs = batches[-1]["inputs"]
    grids = inputs["image_grid_thw"].tolist()
    with torch.inference_mode():
        ref_features = policy.model.vlm.model.get_image_features(
            inputs["pixel_values"].cuda(), inputs["image_grid_thw"].cuda()
        ).pooler_output
    backend = patch_policy_trt(policy, args.engines)
    features = backend.encode(inputs["pixel_values"], grids, [("probe", i) for i in range(len(grids))])
    cosine = torch.nn.functional.cosine_similarity(
        torch.cat(ref_features).float(), torch.cat(features).float(), dim=-1
    )
    backend.cache.clear()
    actions = np.stack([policy.sample(b, seed=i)[0].numpy() for i, b in enumerate(batches)])

    diff = np.linalg.norm(actions[:, :, :2] - reference[:, :, :2], axis=-1)
    result = {
        "frames": len(frames),
        "vit_cosine_mean": float(cosine.mean()),
        "vit_cosine_min": float(cosine.min()),
        "waypoint_diff_mean_m": float(diff.mean()),
        "waypoint_diff_max_m": float(diff.max()),
        "final_waypoint_diff_mean_m": float(diff[:, -1].mean()),
        "final_waypoint_distance_mean_m": float(np.linalg.norm(reference[:, -1, :2], axis=-1).mean()),
        "yaw_diff_max_rad": float(np.abs(actions[:, :, 2] - reference[:, :, 2]).max()),
    }
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
