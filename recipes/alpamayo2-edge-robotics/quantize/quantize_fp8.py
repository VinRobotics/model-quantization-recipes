# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""FP8 quantization of the Cosmos3-Edge backbone, calibrated on indoor navigation frames and a navigation instruction.

Runs host/quantize.py of NVIDIA's driving recipe (TensorRT Edge-LLM's quantizer, per-tensor FP8) with the
driving instruction replaced.

    python quantize_fp8.py SHIM_HF OUT_DIR CALIB_DIR [--kv-fp8]
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ["A2ER_EDGELLM"]) / "host"))
import quantize  # noqa: E402

quantize.INSTRUCTION = (
    "You are an indoor navigation robot. Follow the instruction: walk forward down the hallway, turn left at the "
    "door and stop next to the table. Predict the next waypoints."
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shim_hf", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("calib_dir", type=Path)
    parser.add_argument("--kv-fp8", action="store_true", help="also calibrate an FP8 K/V cache")
    args = parser.parse_args()
    quantize.main(args.shim_hf, args.out_dir, [args.calib_dir], kv_fp8=args.kv_fp8)
