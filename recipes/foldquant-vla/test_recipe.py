"""Offline tests for checkpoint selection and policy command construction."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import checkpoint
import quantize


class RecipeTests(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "foldquant_quant.json"
            data = {
                "format": "foldquant-quantized-checkpoint",
                "format_version": 1,
                "family": "pi05",
                "weights": {"files": ["model.safetensors"]},
                "modules": {"expert": {"scheme": "w4a4_shg"}},
            }
            path.write_text(json.dumps(data))
            self.assertEqual(checkpoint.inspect_manifest(path, "pi05"), {"expert": "w4a4_shg"})
            with self.assertRaises(ValueError):
                checkpoint.inspect_manifest(path, "groot")
            data["format_version"] = 2
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                checkpoint.inspect_manifest(path, "pi05")

    def test_download_pins_revision_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "weights"
            args = ["checkpoint.py", "pi05", "owner/model", "--output", str(output)]
            with (
                patch.object(sys, "argv", args),
                patch.object(checkpoint, "HfApi") as api,
                patch.object(checkpoint, "hf_hub_download") as manifest,
                patch.object(checkpoint, "snapshot_download") as download,
                patch.object(checkpoint, "inspect_manifest", return_value={}) as inspect,
            ):
                api.return_value.model_info.return_value.sha = "abc123"
                checkpoint.main()
                manifest.assert_called_once_with("owner/model", "foldquant_quant.json", revision="abc123")
                download.assert_called_once_with("owner/model", revision="abc123", local_dir=output)
                download.reset_mock()
                inspect.side_effect = ValueError("Wrong family")
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    checkpoint.main()
                download.assert_not_called()

    def test_policy_commands(self):
        with tempfile.TemporaryDirectory() as root:
            for name, folder, action in (
                ("pi05", "pi05", "--expert-scheme"),
                ("groot", "groot_n1_7", "--dit-scheme"),
            ):
                model = Path(root) / "models" / folder
                for file in ("foldquant_integration/quantize.py", ".venv/bin/python"):
                    path = model / file
                    path.parent.mkdir(parents=True)
                    path.touch()
                args = ["quantize.py", name, "--root", root, "--checkpoint", root,
                        "--dataset", root, "--output", str(model / "result")]
                with patch.object(sys, "argv", args), patch("subprocess.run") as run:
                    quantize.main()
                    command, info = run.call_args_list
                    self.assertEqual(command.kwargs["cwd"], model)
                    self.assertIn(action, command.args[0])
                    self.assertIn("w4a4_shg", command.args[0])
                    self.assertIn("info", info.args[0])


if __name__ == "__main__":
    unittest.main()
