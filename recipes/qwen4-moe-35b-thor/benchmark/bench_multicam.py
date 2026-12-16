#!/usr/bin/env python3
"""Decode speed and board power for one multi-camera driving question.

Pass four synchronized JPEG frames in this order: front wide, front tele, cross left, cross right.
Warm the server up with different frames first; otherwise the prefix cache shortens the time to first token.
"""

import argparse
import base64
import json
import re
import shutil
import statistics
import subprocess
import threading
import time

from client import stream

QUESTION = (
    "You are the co-pilot of an autonomous car. The images are synchronized camera views: "
    "front wide, front tele, cross left, cross right. "
    "What hazards do you see, and what should the car do in the next 3 seconds? "
    "Describe each relevant road user and its position, then give one line 'Action: ...'."
)
# Sampling parameters recommended by the Qwen model card for non-thinking mode.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "seed": 0}


class PowerSampler:
    """Sample total board power (VIN) with tegrastats."""

    def __init__(self) -> None:
        self.samples: list[tuple[float, float]] = []
        self.process: subprocess.Popen | None = None

    def __enter__(self) -> "PowerSampler":
        if shutil.which("tegrastats"):
            self.process = subprocess.Popen(["tegrastats", "--interval", "200"], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self._read, daemon=True).start()
            time.sleep(1)
        return self

    def __exit__(self, *_) -> None:
        if self.process:
            self.process.terminate()
            self.process.wait()

    def _read(self) -> None:
        for line in self.process.stdout:
            match = re.search(r"\bVIN (\d+)mW", line)
            if match:
                self.samples.append((time.time(), int(match.group(1)) / 1000))

    def mean(self, start: float, end: float) -> float | None:
        values = [watts for t, watts in self.samples if start <= t <= end]
        return round(statistics.mean(values), 1) if values else None


def image_part(path: str) -> dict:
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs=4, metavar="IMAGE")
    parser.add_argument("--output", help="write the result to this JSON file")
    args = parser.parse_args()

    content = [image_part(path) for path in args.images] + [{"type": "text", "text": QUESTION}]
    with PowerSampler() as power:
        result = stream({"messages": [{"role": "user", "content": content}], "max_tokens": 1024, **SAMPLING})
    first, end = result.pop("first_token_at"), result.pop("finished_at")
    result["decode_tok_s"] = result["completion_tokens"] / (end - first)  # definition used for the published numbers
    result["board_power_w"] = power.mean(first, end)
    print(result["text"])
    print(f"\nTTFT {result['ttft_s']:.2f} s, {result['completion_tokens']} tokens, "
          f"{result['decode_tok_s']:.1f} tok/s, board power {result['board_power_w']} W")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
