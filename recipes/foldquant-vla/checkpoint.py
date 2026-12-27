"""Inspect a packed FoldQuant checkpoint before downloading the weights."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

FAMILIES = {"groot": "groot_n1_7", "pi05": "pi05"}


def inspect_manifest(path, policy):
    data = json.loads(Path(path).read_text())
    if data.get("format") != "foldquant-quantized-checkpoint" or data.get("format_version") != 1:
        raise ValueError("Expected a packed FoldQuant v1 checkpoint")
    if data.get("family") != FAMILIES[policy]:
        raise ValueError(f"Expected {FAMILIES[policy]}, found {data.get('family')}")
    if not data.get("weights", {}).get("files") or not data.get("modules"):
        raise ValueError("Missing weight files or module metadata")
    schemes = {name: module["scheme"] for name, module in data["modules"].items()}
    config = data["modules"].get("llm", {}).get("config", {})
    overrides = config.get("site_bits") or (config.get("params") or {}).get("site_bits") or {}
    return {"schemes": schemes, "llm_site_bits": overrides}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=FAMILIES)
    parser.add_argument("repo_id", help="Model ID from the FoldQuantVLA collection")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, help="Download the checkpoint into a new directory")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output directory")
    revision = HfApi().model_info(args.repo_id, revision=args.revision).sha
    if not revision:
        parser.error("Cannot resolve the checkpoint revision")
    manifest = hf_hub_download(args.repo_id, "foldquant_quant.json", revision=revision)
    try:
        metadata = inspect_manifest(manifest, args.policy)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"revision": revision, **metadata}, indent=2), flush=True)
    if args.output:
        snapshot_download(args.repo_id, revision=revision, local_dir=args.output)


if __name__ == "__main__":
    main()
