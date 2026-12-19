# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""Collect the FP8 calibration frames: simulator renders of R2R-CE episodes plus real indoor camera frames.

    python build_calib.py OUT_DIR --sim RUN_DIR --real FRAMES_DIR

RUN_DIR is a run of the closed-loop evaluation with --save-frames (eval/run_eval.sh calib); every third frame is
taken. FRAMES_DIR holds the InternNav sample sequences; every fourth frame is taken. OUT_DIR/images gets symlinks.
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--max-sim", type=int, default=120)
    parser.add_argument("--max-real", type=int, default=80)
    args = parser.parse_args()

    sim = sorted(args.sim.resolve().glob("**/episodes/*/frames/*.png"))[::3][: args.max_sim]
    real = sorted(args.real.resolve().glob("realworld_sample_data*/*.jpg"))[::4][: args.max_real]
    if not sim or not real:
        raise SystemExit(f"found {len(sim)} simulator and {len(real)} camera frames; both are needed")
    images = args.out_dir / "images"
    images.mkdir(parents=True, exist_ok=False)
    for i, frame in enumerate(sim + real):
        (images / f"{i:04d}{frame.suffix}").symlink_to(frame)
    print(f"{images}: {len(sim)} simulator frames, {len(real)} camera frames")


if __name__ == "__main__":
    main()
