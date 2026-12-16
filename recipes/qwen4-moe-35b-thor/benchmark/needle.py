#!/usr/bin/env python3
"""Long-context check: retrieve a number hidden at 15% and 85% of a long document."""

import argparse
import json
import random
import time

from client import complete

PLACES = ["river", "harbor", "orchard", "railway", "library", "glacier", "market", "observatory", "vineyard", "canal"]
TOKENS_PER_SENTENCE = 30  # rough estimate, used only to size the document


def build_sentences(count: int, rng: random.Random) -> list[str]:
    sentences = []
    for i in range(count):
        a, b = rng.sample(PLACES, 2)
        sentences.append(
            f"Record {i}: the {a} near the old {b} was surveyed again, and the notes were filed with the "
            f"regional office for review in season {rng.randint(1, 40)}."
        )
    return sentences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=100_000, help="approximate document length")
    parser.add_argument("--output", help="write the results to this JSON file")
    args = parser.parse_args()

    rng = random.Random(7)
    sentences = build_sentences(args.tokens // TOKENS_PER_SENTENCE, rng)
    results = []
    for depth in (0.15, 0.85):
        code = rng.randint(1_000_000, 9_999_999)
        document = list(sentences)
        document.insert(int(len(document) * depth), f"IMPORTANT: the secret access code is {code}.")
        prompt = (
            " ".join(document)
            + "\n\nWhat is the secret access code mentioned in the document? Reply with the number only."
        )
        start = time.time()
        response = complete({"messages": [{"role": "user", "content": prompt}], "max_tokens": 20, "temperature": 0})
        answer = response["choices"][0]["message"]["content"].strip()
        results.append({
            "depth": depth,
            "prompt_tokens": response["usage"]["prompt_tokens"],
            "correct": str(code) in answer,
            "latency_s": round(time.time() - start, 1),
        })
        print(results[-1], flush=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    if not all(r["correct"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
