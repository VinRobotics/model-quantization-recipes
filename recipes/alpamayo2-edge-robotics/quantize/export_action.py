# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: Apache-2.0
# Modified by VinRobotics from NVlabs/alpamayo-recipes (recipes/alpamayo2edge_edgellm/host/action_graph.py).
"""Export the Alpamayo2-Edge-Robotics action expert (indoor embodiment) as one ONNX graph.

Adapted from host/action_graph.py of NVIDIA's driving recipe: same Cosmos3 relu2 expert layers and the same Edge-LLM
AttentionPlugin (tree mode) reading the language model's paged K/V pool in place. Differences:

* input projection: token_proj([x, 1...1]) + time_mlp(t) + embodiment + state_proj(0) (+ dt term, zero for
  indoor), then LayerNorm. Everything except the x term is constant per Euler step for a fixed embodiment and no
  measured pose history, so it is folded at export into one FP32 vector per step;
* 8 waypoint tokens x 3 channels (forward, left, yaw), 1 candidate, 10 Euler steps;
* output: normalized actions (denormalize in the runtime with the checkpoint's action_mean/std).

    python export_action.py SHIM OUT_DIR [STEPS] [CAPACITY] [--fp8-kv] [--fp8 SCALES.json]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from onnx import TensorProto as T
from onnx import helper
from safetensors.torch import load_file

sys.path.insert(0, str(Path(os.environ["A2ER_EDGELLM"]) / "host"))
from action_graph import kv_scales_of, tree_attention  # noqa: E402
from onnx_graph import Graph  # noqa: E402

ACTION_DIM = 3


def step_constants(w: dict, release: dict, steps: int, embodiment: str = "indoor") -> list[torch.Tensor]:
    """FP32 [hidden] additive constant of the waypoint tokens for each Euler step (pose slots unused)."""
    names = release["embodiment_names"]
    eid = names.index(embodiment)
    if release["action_interval_s"][eid] > 0:
        raise ValueError("only embodiments without a waypoint clock (indoor) are folded here")
    p = lambda k: w["action_in_proj." + k].float()  # noqa: E731
    tok_w, tok_b = p("token_proj.weight"), p("token_proj.bias")
    base = tok_w[:, ACTION_DIM:].sum(1) + tok_b  # the 7 flags are all ones at inference
    base = base + p("embodiment_embedding.weight")[eid] + p("state_proj.bias")  # state_proj(0) = bias
    out = []
    times = torch.linspace(0.0, 1.0, steps + 1)
    for s in range(steps):
        t = times[s].reshape(1, 1)
        h = torch.nn.functional.silu(t @ p("time_mlp.0.weight").T + p("time_mlp.0.bias"))
        h = h @ p("time_mlp.2.weight").T + p("time_mlp.2.bias")
        out.append(base + h[0])
    return out


def export(shim: Path, out: Path, steps: int, capacity: int, fp8_kv=False, fp8_scales=None) -> Path:
    release = json.load(open(shim / "alpamayo2_edge.config.json"))
    ecfg = release["expert_config"]
    heads, kv_heads, d, layers = (ecfg["num_attention_heads"], ecfg["num_key_value_heads"],
                                  ecfg["head_dim"], ecfg["num_hidden_layers"])
    eps = ecfg["rms_norm_eps"]
    tokens = release["action_horizon"]
    weights = load_file(str(shim / "expert.safetensors"))
    get = lambda k: weights["expert." + k]  # noqa: E731
    consts = step_constants(weights, release, steps)
    amax = json.load(open(fp8_scales))["amax"] if fp8_scales else None

    def linear(x, key, weight):
        return g.fp8_linear(x, weight, amax[key]) if amax else g.linear(x, weight)

    g = Graph(out)
    x = g.input("noise", [tokens, ACTION_DIM], T.FLOAT)
    pool_type = T.FLOAT8E4M3FN if fp8_kv else T.FLOAT16
    attend = tree_attention(g, 1, tokens, heads, kv_heads, d,
                            kv_scales_of(shim, layers) if fp8_kv else None)
    pools = [g.input(f"pool_{i}", [2, "pages", 128, kv_heads, d], pool_type) for i in range(layers)]
    presents = []
    w_x = weights["action_in_proj.token_proj.weight"][:, :ACTION_DIM].float()
    ln_w = weights["action_in_proj.out_norm.weight"]
    ln_b = weights["action_in_proj.out_norm.bias"]
    times = torch.linspace(0.0, 1.0, steps + 1)
    for step in range(steps):
        # input projection in FP32 (3 -> hidden is tiny), LayerNorm, then FP16 trunk
        pre = g.op("Add", g.op("MatMul", x, g.weight(w_x.T.contiguous())),
                   g.weight(consts[step].reshape(1, -1).contiguous()))
        h = g.layer_norm(g.cast(pre, T.FLOAT16), ln_w, ln_b, 1e-5)
        for i in range(layers):
            p = f"layers.{i}."
            n = g.rms_norm(h, get(p + "input_layernorm.weight"), eps)
            qkv = linear(n, p + "self_attn.qkv",
                         torch.cat([get(p + f"self_attn.{r}_proj.weight") for r in "qkv"]))
            present = f"present_{step}_{i}"
            a = attend(qkv, pools[i], present, i)
            presents.append(present)
            h = g.op("Add", h, linear(a, p + "self_attn.o_proj", get(p + "self_attn.o_proj.weight")))
            n = g.rms_norm(h, get(p + "post_attention_layernorm.weight"), eps)
            r = g.op("Relu", linear(n, p + "mlp.up_proj", get(p + "mlp.up_proj.weight")))
            h = g.op("Add", h, linear(g.op("Mul", r, r), p + "mlp.down_proj", get(p + "mlp.down_proj.weight")))
        n = g.rms_norm(h, get("norm.weight"), eps)
        velocity = g.cast(g.linear(n, weights["action_out_proj.weight"], weights["action_out_proj.bias"]), T.FLOAT)
        x = g.op("Add", x, g.op("Mul", g.const(float(times[step + 1] - times[step]), "float32"), velocity))
    g.output(x, "actions", [tokens, ACTION_DIM], T.FLOAT)
    for present in presents:
        g.outputs.append(helper.make_tensor_value_info(present, pool_type, [2, "pages", 128, kv_heads, d]))
    path = g.save("alpamayo2_edge_robotics_action_tree")
    tc = release["vlm_config"]["text_config"]["rope_parameters"]
    (out / "config.json").write_text(json.dumps({
        "graph": "quantize/export_action.py", "embodiment": "indoor",
        "steps": steps, "candidates": 1, "tokens": tokens, "action_dim": ACTION_DIM,
        "capacity": capacity, "num_hidden_layers": layers, "head_dim": d,
        "num_key_value_heads": kv_heads, "attention": "tree_plugin",
        "kv_cache": "fp8" if fp8_kv else "fp16", "gemm": "fp8" if fp8_scales else "fp16",
        "candidates_per_sequence": 1, "rope_theta": tc["rope_theta"],
        "mrope_section": tc["mrope_section"],
        "action_mean": release["action_mean"][release["embodiment_names"].index("indoor")],
        "action_std": release["action_std"][release["embodiment_names"].index("indoor")],
    }, indent=1))
    return path


if __name__ == "__main__":
    argv = sys.argv[1:]
    scales = Path(argv.pop(argv.index("--fp8") + 1)) if "--fp8" in argv else None
    args = [a for a in argv if a not in ("--fp8-kv", "--fp8")]
    print(export(Path(args[0]), Path(args[1]), int(args[2]) if len(args) > 2 else 10,
                 int(args[3]) if len(args) > 3 else 3584, fp8_kv="--fp8-kv" in sys.argv, fp8_scales=scales))
