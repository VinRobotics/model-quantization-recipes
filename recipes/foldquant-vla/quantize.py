"""Launch FoldQuantVLA with the selected policy's isolated interpreter."""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

# Model directory, checkpoint argument, action module, language scheme.
POLICIES = {
    "groot": ("groot_n1_7", "--model-path", "--dit-scheme", "w8a8_sr"),
    "pi05": ("pi05", "--checkpoint-dir", "--expert-scheme", "w4a4_srg"),
}


PRESETS = {
    "w8a8": ("w8a8_sr", "w8a8_sh"),
    "w4a4": ("w4a4_srg", "w4a4_shg"),
    "w4a4-od8": ("w4a4_srg", "w4a4_shg"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("--preset", choices=PRESETS, help="Override the policy defaults")
    parser.add_argument("--root", type=Path, required=True, help="FoldQuantVLA checkout")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-calib", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num_calib < 1:
        parser.error("--num-calib must be positive")

    folder, checkpoint_flag, action_flag, llm = POLICIES[args.policy]
    llm, action = PRESETS.get(args.preset, (llm, "w4a4_shg"))
    model = args.root.resolve() / "models" / folder
    python = model / ".venv/bin/python"
    if not (model / "foldquant_integration/quantize.py").is_file():
        parser.error(f"Missing FoldQuantVLA adapter under {model}")
    output = args.output.resolve()
    command = [
        str(python), "-m", "foldquant_integration.quantize",
        checkpoint_flag, str(args.checkpoint.resolve()),
        "--dataset-path", str(args.dataset.resolve()),
        "--output-dir", str(output),
        "--llm-scheme", llm, action_flag, action,
        "--num-calib", str(args.num_calib), "--seed", str(args.seed),
    ]
    if args.preset == "w4a4-od8":
        command.extend(["--llm-params", json.dumps({"site_bits": {"o": 8, "down": 8}})])
    if args.policy == "groot":
        command.extend(["--embodiment-tag", "libero_sim"])
    else:
        command.extend(["--config", "pi05_libero"])
    print(f"cd {shlex.quote(str(model))} && {shlex.join(command)}", flush=True)
    if args.dry_run:
        return
    for path in (args.checkpoint, args.dataset):
        if not path.is_dir():
            parser.error(f"Missing input directory: {path}")
    if not python.is_file():
        parser.error(f"Set up the model environment first: {python}")
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    subprocess.run(command, cwd=model, check=True)
    subprocess.run(
        [str(python), "-m", "foldquant.quantized", "info", "--quantized-model", str(output)],
        cwd=model, check=True,
    )


if __name__ == "__main__":
    main()
