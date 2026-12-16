# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""Shared setup of the benchmarks: the policy, the public InternNav sample sequence and tegrastats power sampling."""

import os
import re
import statistics
import subprocess
import threading
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = os.environ["A2ER_MODEL"]
SEQUENCE = Path(os.environ["A2ER_FRAMES"]) / "realworld_sample_data1"
GOAL = "Walk forward along the corridor and stop at the computer monitor."


def load_frames(count: int) -> list[np.ndarray]:
    files = sorted(SEQUENCE.glob("*.jpg"))[:count]
    if len(files) < count:
        raise SystemExit(f"{SEQUENCE}: {len(files)} frames, {count} needed")
    return [np.array(Image.open(f).convert("RGB")) for f in files]


class Tegrastats:
    """Samples the power rails (mW) from tegrastats while active."""

    def __init__(self, interval_ms: int = 100):
        self.interval_ms = interval_ms
        self.samples: list[dict[str, int]] = []

    def __enter__(self):
        self.samples = []
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)], stdout=subprocess.PIPE, text=True
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self):
        for line in self._proc.stdout:
            self.samples.append({name: int(mw) for name, mw in re.findall(r"(\w+) (\d+)mW/\d+mW", line)})

    def __exit__(self, *exc):
        self._proc.terminate()
        self._proc.wait()
        self._thread.join(timeout=2)

    def watts(self, rails=("VDD_GPU", "VIN")) -> dict[str, float]:
        """Mean power of each rail; VIN is the module input."""
        out = {}
        for rail in rails:
            values = [s[rail] for s in self.samples if rail in s]
            if values:
                out[rail] = round(statistics.mean(values) / 1000, 1)
        return out
