# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: Apache-2.0
# Modified by VinRobotics from NVlabs/alpamayo-recipes (recipes/alpamayo2edge_edgellm/thor/runtime).
"""TensorRT (Edge-LLM engines) backend for Alpamayo2-Edge-Robotics, indoor embodiment, batch 1.

Engines: <ENGINES>/visual/visual.engine, <ENGINES>/llm/llm.engine (stock Edge-LLM, built by thor/build.py) and
<ENGINES>/action/action.engine (quantize/export_action.py, thor/build_action.py).

The HF processor (WaypointPolicy.pack) still builds the prompt, so tokens, image resizing and normalization are
exactly the PyTorch path's. M-RoPE positions come from the HF model's get_rope_index (cheap, CPU-side logic).

    from robotics_trt import patch_policy_trt
    patch_policy_trt(policy, "/path/to/engines/fp16")   # policy.sample now runs the engines
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

import tensorrt as trt
import torch

sys.path.insert(0, str(Path(os.environ["A2ER_EDGELLM"]) / "thor"))
from runtime.action import TreeActionExpert  # noqa: E402
from runtime.engine import Engine  # noqa: E402
from runtime.llm import PAGE, LanguageModel  # noqa: E402
from runtime.rope import cos_sin, text_cos_sin  # noqa: E402
from runtime.vision import pos_embed_taps  # noqa: E402


class RoboticsAction(TreeActionExpert):
    """TreeActionExpert with a configurable action dimension (3: forward, left, yaw)."""

    def __init__(self, engine, config):
        super().__init__(engine, config, 1)
        self.dim = config["action_dim"]
        self.engine_max_pages = self.max_pages

    def load_prefix(self, pool, pages, length):
        # full-cache-only plugin profile: page-table width M must not exceed the pool's N pages
        self.max_pages = min(self.engine_max_pages, pool[0].shape[1])
        super().load_prefix(pool, pages, length)

    def sample(self, length, rope_delta, steps, noise):
        i32 = lambda v: torch.tensor(v, dtype=torch.int32, device="cuda")  # noqa: E731
        t = self.tokens
        io = {
            "noise": noise.reshape(t, self.dim).float().contiguous().cuda(),
            "rope": text_cos_sin(rope_delta + length, t, self.theta, section=self.section).float().cuda(),
            "past_lengths": i32([length]),
            "kv_page_table": self.table,
            "attention_pos_id": i32([length + k for k in range(t)]),
            "attention_sequence_lengths": i32([length + t]),
            "execution_phase_marker": torch.zeros(5, dtype=torch.int32, device="cuda"),
            "context_sequence_count_carrier": torch.zeros(0, dtype=torch.int32, device="cuda"),
        }
        for i, pool in enumerate(self.pool):
            io[f"pool_{i}"] = pool
        for name in self.engine.outputs:
            if name.startswith("present_"):
                io[name] = self.pool[int(name.rsplit("_", 1)[1])]
        return self.engine(io)["actions"].reshape(t, self.dim).clone()


class TRTBackend:
    def __init__(self, model, engines: Path, layout: str = "chw"):
        self.m = model  # the HF model: config, get_rope_index, image token id
        self.plugin = ctypes.CDLL(os.environ["EDGELLM_PLUGIN_PATH"], mode=ctypes.RTLD_GLOBAL)
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        rt = trt.Runtime(logger)
        cfg = lambda sub: json.load(open(engines / sub / "config.json"))  # noqa: E731
        self.visual = Engine(rt, engines / "visual" / "visual.engine")
        vcfg = cfg("visual")
        self.side = int(round(vcfg["vision_config"]["num_patches"] ** 0.5))
        self.lm = LanguageModel(Engine(rt, engines / "llm" / "llm.engine"), engines / "llm", cfg("llm"))
        acfg = cfg("action")
        self.action = RoboticsAction(Engine(rt, engines / "action" / "action.engine"), acfg)
        self.steps = acfg["steps"]
        self.mean = torch.tensor(acfg["action_mean"], device="cuda")
        self.std = torch.tensor(acfg["action_std"], device="cuda")
        self.layout = layout
        self.cache: dict = {}
        self.taps: dict = {}
        self.stream = torch.cuda.Stream()
        self.image_token = model.config.vlm_config.image_token_id

    # ---- vision ---------------------------------------------------------------------------
    def _to_engine_layout(self, pv: torch.Tensor) -> torch.Tensor:
        """HF pixel_values rows -> the exported graph's patch layout."""
        if self.layout == "hf":
            return pv.half()
        n = pv.shape[0]
        return pv.view(n, 16, 16, 3).permute(0, 3, 1, 2).reshape(n, 768).half()  # (row, col, ch) -> (ch, row, col)

    def encode(self, pixel_values: torch.Tensor, grids: list, keys: list) -> list:
        sizes = [g[1] * g[2] for g in grids]
        chunks = torch.split(pixel_values, sizes)
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            patches, idx, wts, lens = [], [], [], []
            for i in todo:
                _, rows, cols = grids[i]
                if (rows, cols) not in self.taps:
                    self.taps[(rows, cols)] = tuple(t.cuda() for t in pos_embed_taps(rows, cols, self.side))
                patches.append(self._to_engine_layout(chunks[i].cuda()))
                idx.append(self.taps[(rows, cols)][0])
                wts.append(self.taps[(rows, cols)][1])
                lens.append(rows * cols)
            cu = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).to(torch.int32).cuda()
            out = self.visual({
                "input": torch.cat(patches), "cu_seqlens": cu,
                "fast_pos_embed_idx": torch.cat(idx, 1), "fast_pos_embed_weight": torch.cat(wts, 1),
                "max_seqlen_carrier": torch.zeros(
                    max(lens), dtype=self.visual.dtype["max_seqlen_carrier"], device="cuda"),
            })["output"]
            start = 0
            for i, n in zip(todo, lens):
                self.cache[keys[i]] = out[start // 4:(start + n) // 4].clone()
                start += n
        feats = [self.cache[k] for k in keys]
        if len(self.cache) > 64:
            for k in list(self.cache)[: len(self.cache) - 64]:
                if k not in keys:
                    del self.cache[k]
        return feats

    # ---- one observation ------------------------------------------------------------------
    @torch.inference_mode()
    def sample(self, batch, generator=None, temperature: float = 1.0) -> torch.Tensor:
        inputs = batch["inputs"]
        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("TRT backend: batch 1 only")
        ai = batch["action_inputs"]
        if bool(ai.pose_history_mask.any()) or float(ai.action_interval_s[0]) > 0:
            raise ValueError("TRT backend: indoor embodiment without pose history only")
        noise = temperature * torch.randn((1, self.action.tokens, 3), generator=generator, device="cuda")
        pv = inputs["pixel_values"]
        grids = inputs["image_grid_thw"].tolist()
        raw = pv.contiguous().view(torch.uint8).numpy()
        keys, start = [], 0
        for g in grids:
            n = g[1] * g[2]
            keys.append((tuple(g), hashlib.blake2b(raw[start:start + n].tobytes(), digest_size=16).hexdigest()))
            start += n
        with torch.cuda.stream(self.stream):
            feats = torch.cat(self.encode(pv, grids, keys))
            ids_dev = ids[0].cuda()
            embeds = self.lm.embed(ids_dev).clone()
            mask = ids_dev == self.image_token
            embeds[mask] = feats.to(embeds.dtype)
            pos, _ = self.m.vlm.model.get_rope_index(
                ids, mm_token_type_ids=inputs["mm_token_type_ids"],
                image_grid_thw=inputs["image_grid_thw"], attention_mask=inputs["attention_mask"])
            pos = pos[:, 0].to("cuda")  # [3, L]
            L = ids.shape[1]
            rope_delta = int(pos.max()) + 1 - L
            pages = list(range(-(-L // PAGE)))
            table = self.lm.page_table(pages)
            self.lm.prefill(embeds, cos_sin(pos, self.lm.theta, self.lm.section).cuda(), table)
            self.action.load_prefix(self.lm.pool, pages, L)
            x = self.action.sample(L, rope_delta, self.steps, noise[0])
            out = x * self.std + self.mean
        self.stream.synchronize()
        return out[None]


def patch_policy_trt(policy, engines, layout: str = "chw"):
    backend = TRTBackend(policy.model, Path(engines), layout)

    def sample(batch, seed=None, generator=None, temperature=1.0):
        if seed is not None:
            generator = torch.Generator(device="cuda").manual_seed(seed)
        if generator is None:
            generator = policy._generator
        return backend.sample(batch, generator, temperature).to("cpu", torch.float32)

    policy.sample = sample
    policy._trt = backend
    return backend
