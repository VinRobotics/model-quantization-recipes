# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 VinRobotics
# SPDX-License-Identifier: Apache-2.0
# Modified by VinRobotics from NVlabs/alpamayo2-edge-robotics (src/alpamayo2_edge_robotics/models).
"""Faster flow-matching sampler for Alpamayo2-Edge-Robotics (batch 1), for Jetson Thor.

The original loop runs the 28-layer expert 10 times with per-step Python work: rebuilding a
gather index with host syncs, concatenating the prefix keys/values every layer, and a
per-row SDPA loop. Here, for batch 1:

* everything that does not depend on the noisy actions (pose slots, rotary tables, the
  key/value layout) is computed once per observation;
* the backbone keys/values are copied once into static buffers padded to a bucket of
  BUCKET tokens, with the padding masked out;
* all 10 Euler steps are captured in one CUDA graph per (bucket, expert tokens) shape and
  replayed.

Numerics follow the original ops (same projections, rotary and residual helpers); only the
attention call differs: FlashAttention2 varlen when the model was loaded with flash_attention_2,
otherwise two BF16 bmm with an FP32 softmax over the masked buffers (a masked SDPA with GQA falls
back to the FP32 math path on Thor and is 3x slower).

Also here: ViTCache (vision features cached by image content) and patch_prefill (one causal SDPA with
native GQA for the batch-1 prefill; only used with SDPA attention).

Usage:
    from fast_expert import patch_policy
    patch_policy(policy)   # expert CUDA graph, ViT cache, GQA prefill
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from types import SimpleNamespace

import alpamayo2_edge_robotics.models.alpamayo2_edge_robotics as _M
import torch
import torch.nn.functional as F
from alpamayo2_edge_robotics.config import ACTION_DIM
from alpamayo2_edge_robotics.models.joint_attention import PrefixCache, _project, _residual

BUCKET = int(os.environ.get("FAST_EXPERT_BUCKET", "256"))


class _Graph:
    def __init__(self, graph, x_in, out):
        self.graph, self.x_in, self.out = graph, x_in, out


class FastExpertSampler:
    def __init__(self, model, max_prefix: int | None = None):
        self.m = model
        cfg = model.config
        self.steps = cfg.num_inference_steps
        self.horizon = cfg.action_horizon
        dec = model.expert.expert
        self.layers = dec.layers
        attn0 = self.layers[0].self_attn
        self.kv_heads = cfg.expert_config.num_key_value_heads
        self.head_dim = attn0.head_dim
        self.scaling = attn0.scaling
        self.dtype = next(dec.parameters()).dtype
        self.device = next(dec.parameters()).device
        max_prefix = max_prefix or cfg.model_max_length
        self.max_keys = ((max_prefix + BUCKET - 1) // BUCKET) * BUCKET + 2 * self.horizon + 8
        shape = (self.max_keys, self.kv_heads, self.head_dim)
        self.k_buf = [torch.zeros(shape, dtype=self.dtype, device=self.device) for _ in self.layers]
        self.v_buf = [torch.zeros(shape, dtype=self.dtype, device=self.device) for _ in self.layers]
        self.bias = torch.full((self.max_keys,), float("-inf"), device=self.device)
        self.fa2 = model.attention_kernel == "flash_attention_2"
        self.tok_index = torch.zeros(64, dtype=torch.long, device=self.device)
        self.cu_q = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.cu_k = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.graphs: dict[tuple, _Graph] = {}
        self.pool = None
        self.use_graph = os.environ.get("FAST_EXPERT_GRAPH", "1") == "1"

    # ---- per-observation constants -------------------------------------------------
    def _conditioning(self, action_inputs, next_position):
        """Pose-slot embeddings, constant part of waypoint embeddings, cos/sin."""
        proj = self.m.expert.action_in_proj
        dtype = proj.token_proj.weight.dtype
        dev = self.device
        H = self.horizon
        # Constant (flow-time independent) additive terms of the waypoint tokens.
        const = proj.embodiment_embedding(action_inputs.embodiment_id)[:, None, :]
        const = const + proj.state_proj(torch.zeros(1, 1, device=dev, dtype=dtype))[:, None, :]
        interval = action_inputs.action_interval_s[:, None]
        timed = (interval > 0).to(dtype)
        const = const + (proj.dt_proj(interval.to(dtype)) * timed)[:, None, :]
        # Pose slots (measured only), exactly like ActionInputProjection.forward.
        poses = None
        measured = torch.zeros(1, 0, dtype=torch.bool, device=dev)
        if proj.history_proj is not None:
            measured = action_inputs.pose_history_mask.any(dim=-1)
            if bool(measured.any()):
                features = torch.cat(
                    [
                        action_inputs.pose_history.masked_fill(~action_inputs.pose_history_mask, 0),
                        action_inputs.pose_history_mask.float(),
                        action_inputs.pose_history_time_s.masked_fill(
                            ~action_inputs.pose_history_time_mask, 0
                        )[..., None],
                        action_inputs.pose_history_time_mask[..., None].float(),
                    ],
                    dim=-1,
                )
                poses = proj.history_proj(features[measured].to(dtype))  # (P, hidden)
        n_pose = 0 if poses is None else poses.shape[0]
        # Rotary positions: poses after the prompt, then waypoints.
        steps = torch.arange(H, device=dev)
        offsets = torch.cat([torch.arange(n_pose, device=dev), n_pose + steps])
        position_ids = (next_position[:, None] + offsets[None])[None].expand(3, -1, -1)
        dummy = torch.zeros(1, n_pose + H, proj.token_proj.out_features, dtype=dtype, device=dev)
        cos, sin = self.m.expert.expert.rotary_emb(dummy, position_ids)
        return const, poses, cos[0], sin[0], n_pose

    def _embed(self, x, t_value, const, poses):
        """Embeddings of one step, (T, hidden). Mirrors ActionInputProjection.forward."""
        proj = self.m.expert.action_in_proj
        dtype = proj.token_proj.weight.dtype
        H = self.horizon
        flags = x.new_ones(1, H, ACTION_DIM * 2 + 1)
        hidden = proj.token_proj(torch.cat([x, flags], dim=-1).to(dtype))
        hidden = hidden + proj.time_mlp(t_value.expand(1, H, 1).to(dtype))
        hidden = hidden + const
        actions = proj.out_norm(hidden).to(dtype)[0]
        if poses is None:
            return actions
        return torch.cat([poses, actions], dim=0)

    def _attend(self, q, k, v, bias):
        """Grouped-query attention of T queries over K keys, BF16 GEMMs, FP32 softmax.

        q: (T, Hq, D); k, v: (K, Hkv, D); bias: (K,) additive FP32 (0 or -inf).
        Query head h reads key head h // groups, as repeat_interleave does.
        """
        T, Hq, D = q.shape
        Hkv = k.shape[1]
        g = Hq // Hkv
        qg = q.permute(1, 0, 2).reshape(Hkv, g * T, D)           # (Hkv, g*T, D)
        scores = torch.bmm(qg, k.permute(1, 2, 0))               # (Hkv, g*T, K)
        probs = torch.softmax(scores.float() * self.scaling + bias, dim=-1).to(q.dtype)
        out = torch.bmm(probs, v.permute(1, 0, 2))               # (Hkv, g*T, D)
        return out.reshape(Hq, T, D).permute(1, 0, 2)

    def _velocity(self, x, t_value, const, poses, cos, sin, n_keys_prefix, n_tok):
        dec = self.m.expert.expert
        hidden = self._embed(x, t_value, const, poses)
        total = n_keys_prefix + n_tok
        bias = self.bias[:total]
        for li, layer in enumerate(self.layers):
            q, k, v = _project(layer, hidden, cos, sin)
            kb, vb = self.k_buf[li], self.v_buf[li]
            if self.fa2:
                from flash_attn import flash_attn_varlen_func

                idx = self.tok_index[:n_tok]
                kb.index_copy_(0, idx, k)
                vb.index_copy_(0, idx, v)
                attended = flash_attn_varlen_func(
                    q, kb, vb, self.cu_q, self.cu_k, n_tok, total,
                    softmax_scale=self.scaling, causal=False,
                )
            else:
                kb[n_keys_prefix:total].copy_(k)
                vb[n_keys_prefix:total].copy_(v)
                attended = self._attend(q, kb[:total], vb[:total], bias)
            hidden = _residual(layer, hidden, attended)
        hidden = dec.norm(hidden)
        vel = self.m.expert.action_out_proj(hidden[None]).reshape(-1, ACTION_DIM)
        return vel[-self.horizon:][None].to(x.dtype)

    def _loop(self, x, const, poses, cos, sin, n_keys_prefix, n_tok):
        times = torch.linspace(0.0, 1.0, self.steps + 1, device=self.device)
        for s in range(self.steps):
            t = times[s].reshape(1, 1, 1)
            v = self._velocity(x, t, const, poses, cos, sin, n_keys_prefix, n_tok)
            x = x + (times[s + 1] - times[s]) * v
        return x

    # ---- entry point ---------------------------------------------------------------
    @torch.inference_mode()
    def sample_actions(self, inputs, action_inputs, generator=None, temperature: float = 1.0):
        m = self.m
        cfg = m.config
        dev = self.device
        if inputs["input_ids"].shape[0] != 1:
            return m._orig_sample_actions(inputs, action_inputs, generator, temperature)
        action_inputs = action_inputs.to(dev)
        action_inputs.validate(cfg)
        x0 = temperature * torch.randn((1, self.horizon, ACTION_DIM), generator=generator, device=dev)
        prefix, next_position = m._encode_observation(inputs)
        L = prefix.keys_values[0][0].shape[0]
        Lb = ((L + BUCKET - 1) // BUCKET) * BUCKET
        const, poses, cos, sin, n_pose = self._conditioning(action_inputs, next_position)
        n_tok = n_pose + self.horizon
        if Lb + n_tok > self.max_keys:
            return m._orig_sample_actions(inputs, action_inputs, generator, temperature)
        for li, (k, v) in enumerate(prefix.keys_values):
            self.k_buf[li][:L].copy_(k)
            self.v_buf[li][:L].copy_(v)
        # FA2 layout: expert tokens right after the L prefix keys (no padding gap).
        self.tok_index[:n_tok] = torch.arange(L, L + n_tok, device=dev)
        self.cu_q[1] = n_tok
        self.cu_k[1] = L + n_tok
        self.bias.fill_(float("-inf"))
        self.bias[:L] = 0
        self.bias[Lb:Lb + n_tok] = 0
        if not self.use_graph:
            x = self._loop(x0, const, poses, cos, sin, Lb, n_tok)
            return m.expert.denormalize(x, action_inputs.embodiment_id)
        key = (Lb, n_tok)
        g = self.graphs.get(key)
        # const/poses/cos/sin vary per observation: keep them in static buffers too.
        if g is None:
            static = {
                "x": x0.clone(),
                "const": const.clone(),
                "poses": None if poses is None else poses.clone(),
                "cos": cos.clone(),
                "sin": sin.clone(),
            }
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):  # warm up
                    self._loop(static["x"], static["const"], static["poses"], static["cos"],
                               static["sin"], Lb, n_tok)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                out = self._loop(static["x"], static["const"], static["poses"], static["cos"],
                                 static["sin"], Lb, n_tok)
            self.pool = graph.pool()
            g = _Graph(graph, static, out)
            self.graphs[key] = g
        st = g.x_in
        st["x"].copy_(x0)
        st["const"].copy_(const)
        if poses is not None:
            st["poses"].copy_(poses)
        st["cos"].copy_(cos)
        st["sin"].copy_(sin)
        g.graph.replay()
        return m.expert.denormalize(g.out.clone(), action_inputs.embodiment_id)


def patch_model(model, **kw) -> FastExpertSampler:
    """Replace model.sample_actions with the fast sampler (batch 1); keeps the original."""
    if not hasattr(model, "_orig_sample_actions"):
        model._orig_sample_actions = model.sample_actions
    sampler = FastExpertSampler(model, **kw)
    model.sample_actions = sampler.sample_actions
    model._fast_sampler = sampler
    return sampler


# ---------------------------------------------------------------------------------------
# ViT feature cache: each image is encoded on its own (per-image cu_seqlens), so features
# of history frames seen in an earlier call can be reused. Keyed by a hash of the image's
# pixel_values rows and its grid, computed on the CPU before the batch is moved.
# ---------------------------------------------------------------------------------------
class ViTCache:
    def __init__(self, model, capacity: int = 64):
        self.vlm = model.vlm.model
        self.orig = self.vlm.get_image_features
        self.lru: OrderedDict = OrderedDict()
        self.capacity = capacity
        self.pending = None
        self.hits = 0
        self.misses = 0
        self.vlm.get_image_features = self.get_image_features

    def keys_for(self, inputs) -> None:
        pv = inputs["pixel_values"]
        grid = inputs["image_grid_thw"]
        sizes = grid.prod(-1).tolist()
        raw = pv.contiguous().view(torch.uint8).numpy() if pv.device.type == "cpu" else None
        if raw is None:
            self.pending = None
            return
        keys, start = [], 0
        for n, g in zip(sizes, grid.tolist()):
            h = hashlib.blake2b(raw[start:start + n].tobytes(), digest_size=16).hexdigest()
            keys.append((tuple(g), h))
            start += n
        self.pending = (keys, sizes)

    def get_image_features(self, pixel_values, image_grid_thw=None, **kw):
        pending, self.pending = self.pending, None
        if pending is None or len(pending[0]) != image_grid_thw.shape[0]:
            return self.orig(pixel_values, image_grid_thw, **kw)
        keys, sizes = pending
        chunks = torch.split(pixel_values, sizes)
        miss = [i for i, k in enumerate(keys) if k not in self.lru]
        self.hits += len(keys) - len(miss)
        self.misses += len(miss)
        if miss:
            out = self.orig(torch.cat([chunks[i] for i in miss]), image_grid_thw[miss], **kw)
            for i, f in zip(miss, out.pooler_output):
                self.lru[keys[i]] = f
        feats = []
        for k in keys:
            self.lru.move_to_end(k)
            feats.append(self.lru[k])
        while len(self.lru) > self.capacity:
            self.lru.popitem(last=False)
        return SimpleNamespace(pooler_output=tuple(feats))


def patch_policy(policy, vit_cache: bool = True, **kw):
    """Fast expert + (optionally) ViT cache on a WaypointPolicy."""
    sampler = patch_model(policy.model, **kw)
    if os.environ.get("FAST_PREFILL", "1") == "1":
        patch_prefill()
    if vit_cache and os.environ.get("FAST_VIT_CACHE", "1") == "1":
        cache = ViTCache(policy.model)
        orig_sample = policy.sample

        def sample(batch, *a, **k):
            cache.keys_for(batch["inputs"])
            return orig_sample(batch, *a, **k)

        policy.sample = sample
        policy._vit_cache = cache
    return sampler


# ---------------------------------------------------------------------------------------
# Backbone prefill for batch 1: one causal SDPA with native GQA (no repeat_interleave
# copies).
# ---------------------------------------------------------------------------------------
_orig_encode_prefix = _M.encode_prefix


def _prefill_layers(layers, hidden, cos, sin):
    kvs = []
    n = len(layers)
    for i, layer in enumerate(layers):
        q, k, v = _project(layer, hidden, cos, sin)
        kvs.append((k, v))
        if i == n - 1:
            break
        att = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
            is_causal=True, scale=layer.self_attn.scaling, enable_gqa=True,
        )[0].transpose(0, 1)
        hidden = _residual(layer, hidden, att)
    return kvs


def fast_encode_prefix(layers, hidden, cos, sin, cu_seqlens, kernel):
    if cu_seqlens.shape[0] != 2 or kernel == "flash_attention_2":
        return _orig_encode_prefix(layers, hidden, cos, sin, cu_seqlens, kernel)
    return PrefixCache(_prefill_layers(layers, hidden, cos, sin), cu_seqlens)


def patch_prefill():
    _M.encode_prefix = fast_encode_prefix
