# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: BSD-3-Clause
"""Compare closed-loop runs on the same episodes: mean scores and the paired exact McNemar test on success.

    python compare_runs.py NAME=RUN_DIR NAME=RUN_DIR [...] [--exclude ID ...] [--csv OUT.csv]
    python compare_runs.py --from-csv results/r2r_val_unseen.csv [--exclude ID ...]

The first run is the reference.
"""

import argparse
import csv
import json
from math import comb
from pathlib import Path

FIELDS = ("success", "spl", "distance_to_goal", "oracle_success")


def load_run(directory: Path) -> dict[int, dict[str, float]]:
    episodes = {}
    for path in directory.glob("**/episodes/*/metrics.json"):
        metrics = json.loads(path.read_text())
        episode = int(metrics["episode_id"])
        if episode in episodes:
            raise SystemExit(f"{directory}: episode {episode} appears twice; pass one run directory")
        episodes[episode] = {field: float(metrics[field]) for field in FIELDS}
    if not episodes:
        raise SystemExit(f"{directory}: no episodes/*/metrics.json")
    return episodes


def load_csv(path: Path) -> dict[str, dict[int, dict[str, float]]]:
    runs: dict[str, dict[int, dict[str, float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            runs.setdefault(row["run"], {})[int(row["episode_id"])] = {field: float(row[field]) for field in FIELDS}
    return runs


def write_csv(path: Path, runs) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("run", "episode_id", *FIELDS))
        for name, episodes in runs.items():
            for episode, metrics in sorted(episodes.items()):
                writer.writerow((name, episode, *(f"{metrics[field]:.4g}" for field in FIELDS)))


def mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", metavar="NAME=RUN_DIR")
    parser.add_argument("--from-csv", type=Path)
    parser.add_argument("--csv", type=Path, help="write the per-episode scores")
    parser.add_argument("--exclude", type=int, nargs="+", default=[], metavar="ID")
    args = parser.parse_args()
    if bool(args.runs) == bool(args.from_csv):
        parser.error("pass either NAME=RUN_DIR arguments or --from-csv")

    if args.from_csv:
        runs = load_csv(args.from_csv)
    else:
        runs = {name: load_run(Path(path)) for name, path in (run.split("=", 1) for run in args.runs)}
    if args.csv:
        write_csv(args.csv, runs)
    episodes = set.intersection(*(set(run) for run in runs.values())) - set(args.exclude)
    print(f"{len(episodes)} episodes")
    reference = next(iter(runs))
    for name, run in runs.items():
        sr, spl, ne, osr = (sum(run[e][field] for e in episodes) / len(episodes) for field in FIELDS)
        line = f"{name:20s} SR {sr * 100:.2f}  SPL {spl * 100:.2f}  NE {ne:.2f}  OSR {osr * 100:.2f}"
        if name != reference:
            lost = sum(runs[reference][e]["success"] > run[e]["success"] for e in episodes)
            won = sum(runs[reference][e]["success"] < run[e]["success"] for e in episodes)
            line += f"  only {reference} succeeds {lost}, only {name} {won}, McNemar p = {mcnemar(lost, won):.3f}"
        print(line)


if __name__ == "__main__":
    main()
