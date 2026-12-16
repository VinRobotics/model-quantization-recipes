#!/usr/bin/env python3
"""Single-request decode speed on real text prompts (greedy, thinking off)."""

import argparse
import json
import statistics

from client import stream

PROMPTS = [
    "Explain how a transformer's attention mechanism works, step by step, in about 300 words.",
    "Write a Python class implementing an LRU cache with get/put and unit tests.",
    "A self-driving car is approaching an intersection with a yellow light and pedestrians. "
    "Analyze the steps of making a safe decision.",
    "Solve: A train leaves at 9:00 at 80 km/h, another at 10:00 at 100 km/h on the same track. "
    "When does the second catch up? Show work.",
]


def run_once() -> list[dict]:
    rows = []
    for prompt in PROMPTS:
        result = stream({"messages": [{"role": "user", "content": prompt}], "max_tokens": 400, "temperature": 0})
        rows.append({
            "ttft_s": round(result["ttft_s"], 3),
            "tokens": result["completion_tokens"],
            "decode_tok_s": round(result["decode_tok_s"], 1),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="write the results to this JSON file")
    parser.add_argument("--passes", type=int, default=2, help="measured passes after one warm-up pass")
    args = parser.parse_args()

    run_once()  # the first requests include kernel compilation
    passes = []
    for i in range(1, args.passes + 1):
        rows = run_once()
        mean = round(statistics.mean(r["decode_tok_s"] for r in rows), 1)
        passes.append({"mean_decode_tok_s": mean, "prompts": rows})
        print(f"pass {i}: {mean} tok/s  {[r['decode_tok_s'] for r in rows]}")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(passes, f, indent=2)


if __name__ == "__main__":
    main()
