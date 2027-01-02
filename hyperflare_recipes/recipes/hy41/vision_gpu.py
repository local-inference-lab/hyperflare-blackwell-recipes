# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Static-shape Hy4.1-flash vision tower for captured Flare graphs.

Runs the 27-layer pre-LN ViT + ``rmsnorm_mlp_adapter`` perceive merger with
pre-decoded dense BF16 weights over a fixed patch capacity.  The op order and
normalization precision match ``vision.py:reference_vision_forward``.

Inside a preparation session every projection is a b12x prepared projection
and attention is ``PreparedVarlenAttention``: raw cuBLASLt GEMMs and
``torch.nn.attention.varlen`` leave cached workspaces pinned in the transient
preparation pool.  ``session=None`` keeps a plain-torch CPU path for tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F

from .vision import VISION_PATCH_DIM, VisionConfig


@dataclass(frozen=True)
class VisionMetadata:
    """Per-graph vision geometry staged by the engine frontend."""

    interpolation_indices: torch.Tensor  # [capacity, 4] int64
    interpolation_weights: torch.Tensor  # [capacity, 4] float32
    position_ids: torch.Tensor  # [capacity, 2] int64
    cu_seqlens: torch.Tensor  # [2] int32
    num_patches: torch.Tensor  # [1] int32


def _layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), weight.float(), bias.float(), eps).to(x.dtype)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * weight.float()


class _TorchLinear(torch.nn.Module):
    """Plain-torch projection used only by the CPU/standalone path."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.weight, self.bias = weight, bias

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return F.linear(source, self.weight, self.bias)


class _Linear(torch.nn.Module):
    """Prepared-projection wrapper (``functional`` releases the static output)."""

    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return self.projection(source)

    def functional(self, *, session):
        self.projection.functional(session=session)
        return self


class _TorchAttention:
    """Segment-diagonal attention over ``cu_seqlens`` (standalone fallback)."""

    def __init__(self, capacity: int):
        self.capacity = capacity

    def forward(self, query, key, value, cu_seqlens):
        cap = self.capacity
        # Pure-torch fallback: one [cu_seqlens[0], cu_seqlens[1]) segment;
        # padded query rows are zeroed without data-dependent shapes.
        rows = torch.arange(cap, device=query.device)
        live = (rows >= cu_seqlens[0].long()) & (rows < cu_seqlens[1].long())
        qf = query.transpose(0, 1).float()
        kf = key.transpose(0, 1).float()
        vf = value.transpose(0, 1).float()
        scores = (qf @ kf.transpose(-1, -2)) * (query.shape[-1] ** -0.5)
        pair = live[:, None] & live[None, :]
        scores = scores.masked_fill(~pair, torch.finfo(torch.float32).min)
        attn = torch.softmax(scores, dim=-1) * live[None, :, None].to(torch.float32)
        out = (attn @ vf).transpose(0, 1).to(torch.bfloat16)
        return out

    def __call__(self, query, key, value, cu_seqlens):
        return self.forward(query, key, value, cu_seqlens)


class _Block:
    def __init__(self, w_in, b_in, w_post, b_post, qkv, o, fc1, fc2, attention,
                 *, eps: float, heads: int, head_dim: int, hidden: int):
        self.w_in, self.b_in, self.w_post, self.b_post = w_in, b_in, w_post, b_post
        self.qkv, self.o, self.fc1, self.fc2 = qkv, o, fc1, fc2
        self.attention = attention
        self.eps, self.heads, self.head_dim, self.hidden = eps, heads, head_dim, hidden

    def projections(self):
        return (self.qkv, self.o, self.fc1, self.fc2)

    def __call__(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        residual = x
        normed = _layer_norm(x, self.w_in, self.b_in, self.eps)
        qkv = self.qkv(normed).view(-1, 3, self.heads, self.head_dim)
        query, key, value = qkv[:, 0].contiguous(), qkv[:, 1].contiguous(), qkv[:, 2].contiguous()
        attended = self.attention(query, key, value, cu_seqlens)
        x = residual + self.o(attended.reshape(x.shape[0], self.hidden))
        residual = x
        normed = _layer_norm(x, self.w_post, self.b_post, self.eps)
        return residual + self.fc2(F.gelu(self.fc1(normed)))


class PreparedHy4Vision:
    """Encode a fixed-capacity patch batch into merged image features.

    ``pixels`` is ``[capacity, 768]`` float32 in 2x2 merge-block patch order.
    The output is ``[capacity // 4, out_hidden]`` BF16 with rows at or beyond
    ``metadata.num_patches // 4`` zeroed.
    """

    def __init__(self, weights: Mapping[str, torch.Tensor], config: VisionConfig, capacity: int, *,
                 session=None, name: str = "vision", workspace=None, examples=None):
        if type(capacity) is not int or capacity <= 0 or capacity % 4:
            raise ValueError("Hy4 vision capacity must be a positive multiple of four")
        if isinstance(config, dict):
            # The checkpoint's vision_config dict: coerce to the recipe's
            # VisionConfig (fields are validated against VISION_GEOMETRY at load).
            from dataclasses import fields

            from .vision import VisionConfig as _VisionConfig

            known = {f.name for f in fields(_VisionConfig)}
            config = _VisionConfig(**{k: v for k, v in config.items() if k in known})
        if config.hidden_size % config.num_attention_heads:
            raise ValueError("Hy4 vision hidden_size must be divisible by num_attention_heads")
        self.config = config
        self.capacity = capacity
        self.hidden = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.out_hidden = config.out_hidden_size
        self.weights = {
            key: (value if value.dtype == torch.bfloat16 else value.to(torch.bfloat16))
            for key, value in weights.items()
        }
        w = self.weights
        eps = config.rms_norm_eps
        device = w["patch_weight"].device
        self.position_embedding = w["position_embedding"]

        if session is None:
            self.patch = _TorchLinear(w["patch_weight"], w["patch_bias"])
            self.blocks = []
            for i in range(config.num_hidden_layers):
                p = f"vit.layers.{i}"
                w_in = w[f"{p}.input_layernorm.weight"]
                b_in = w[f"{p}.input_layernorm.bias"]
                w_post = w[f"{p}.post_attention_layernorm.weight"]
                b_post = w[f"{p}.post_attention_layernorm.bias"]
                self.blocks.append(_Block(
                    w_in, b_in, w_post, b_post,
                    _TorchLinear(w[f"{p}.qkv_weight"], w[f"{p}.qkv_bias"]),
                    _TorchLinear(w[f"{p}.o_weight"], w[f"{p}.o_bias"]),
                    _TorchLinear(w[f"{p}.fc1_weight"], w[f"{p}.fc1_bias"]),
                    _TorchLinear(w[f"{p}.fc2_weight"], w[f"{p}.fc2_bias"]),
                    _TorchAttention(capacity),
                    eps=eps, heads=self.heads, head_dim=self.head_dim, hidden=self.hidden))
            self.merger_fc1 = _TorchLinear(w["perceive_fc1_weight"], w["perceive_fc1_bias"])
            self.merger_fc2 = _TorchLinear(w["perceive_fc2_weight"], w["perceive_fc2_bias"])
            self._functional = None
            return

        from hyperflare_recipes.components.linear import prepare_projection
        from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention

        merged_width = self.hidden * config.spatial_merge_size * config.spatial_merge_size
        # One declaration set per capacity shared by every layer: per-layer copies
        # of these buffers would hold ~20 GiB of scratch until tuning finalizes.
        # Routed through the declaration arena when provided so the buffers are
        # counted in the budget and released with it.
        _role_counter = [0]

        def zeros(*shape):
            if examples is not None:
                from ignition.preparation.examples import declaration_tensor

                _role_counter[0] += 1
                # Distinct role per buffer: several buffers share a shape
                # (hidden_in/hidden_out/projected, query/key/value), so a
                # shape-derived name would alias them onto one tensor.
                return declaration_tensor(examples, f"hy41.vision.{capacity}.{_role_counter[0]}",
                                          shape, torch.bfloat16, device)
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        patches = zeros(capacity, VISION_PATCH_DIM)
        hidden_in = zeros(capacity, self.hidden)
        hidden_out = zeros(capacity, self.hidden)
        qkv_out = zeros(capacity, 3 * self.hidden)
        query = zeros(capacity, self.heads, self.head_dim)
        key = zeros(capacity, self.heads, self.head_dim)
        value = zeros(capacity, self.heads, self.head_dim)
        attention_out = zeros(capacity, self.heads, self.head_dim)
        projected = zeros(capacity, self.hidden)
        intermediates = zeros(capacity, config.intermediate_size)
        merger_in = zeros(capacity // 4, merged_width)
        merger_hidden = zeros(capacity // 4, merged_width)
        merger_out = zeros(capacity // 4, self.out_hidden)
        cu_seqlens = torch.zeros(2, dtype=torch.int32, device=device)

        def project(source, output, weight, bias, name_suffix):
            return _Linear(prepare_projection(
                source, weight, output, session=session,
                name=f"{name}.{name_suffix}", workspace=workspace, bias=bias,
                activation_mode="auto"))

        self.patch = project(patches, hidden_out, w["patch_weight"], w["patch_bias"], "patch_embed")
        attention = PreparedVarlenAttention(
            query, key, value, cu_seqlens, attention_out,
            session=session, workspace=workspace, name=f"{name}.attention",
            max_seqlen=capacity)
        current, projections = [], [self.patch]
        for i in range(config.num_hidden_layers):
            p = f"vit.layers.{i}"
            w_in = w[f"{p}.input_layernorm.weight"]
            b_in = w[f"{p}.input_layernorm.bias"]
            w_post = w[f"{p}.post_attention_layernorm.weight"]
            b_post = w[f"{p}.post_attention_layernorm.bias"]
            qkv = project(hidden_in, qkv_out, w[f"{p}.qkv_weight"], w[f"{p}.qkv_bias"],
                          f"layers.{i}.qkv")
            o = project(projected, hidden_out, w[f"{p}.o_weight"], w[f"{p}.o_bias"],
                        f"layers.{i}.o")
            fc1 = project(hidden_in, intermediates, w[f"{p}.fc1_weight"], w[f"{p}.fc1_bias"],
                          f"layers.{i}.fc1")
            fc2 = project(intermediates, hidden_out, w[f"{p}.fc2_weight"], w[f"{p}.fc2_bias"],
                          f"layers.{i}.fc2")
            projections.extend((qkv, o, fc1, fc2))
            current.append(_Block(
                w_in, b_in, w_post, b_post, qkv, o, fc1, fc2, attention,
                eps=eps, heads=self.heads, head_dim=self.head_dim, hidden=self.hidden))
        self.blocks = current
        self.merger_fc1 = project(merger_in, merger_hidden, w["perceive_fc1_weight"],
                                  w["perceive_fc1_bias"], "merger.fc1")
        self.merger_fc2 = project(merger_hidden, merger_out, w["perceive_fc2_weight"],
                                  w["perceive_fc2_bias"], "merger.fc2")
        projections.extend((self.merger_fc1, self.merger_fc2))

        def functional(*, session):
            for projection in projections:
                projection.functional(session=session)
            attention.functional(session=session)
            return self

        self._functional = functional

    def functional(self, *, session):
        if self._functional is not None:
            self._functional(session=session)
            self._functional = None
        return self

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        w = self.weights
        cfg = self.config
        cap, hidden, heads = self.capacity, self.hidden, self.heads
        eps = cfg.rms_norm_eps

        x = self.patch(pixels.to(torch.bfloat16))
        idx = metadata.interpolation_indices.reshape(-1)
        taps = w["position_embedding"].index_select(0, idx).view(cap, 4, hidden).float()
        pos = (taps * metadata.interpolation_weights.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
        x = x + pos

        cu_seqlens = metadata.cu_seqlens
        for block in self.blocks:
            x = block(x, cu_seqlens)

        merged_width = hidden * cfg.spatial_merge_size * cfg.spatial_merge_size
        x = _rms_norm(x, w["perceive_norm"], eps).to(torch.bfloat16).view(cap // 4, merged_width)
        x = F.gelu(self.merger_fc1(x))
        x = self.merger_fc2(x)
        feature_live = torch.arange(cap // 4, device=pixels.device) < metadata.num_patches // 4
        return torch.where(feature_live[:, None], x, torch.zeros((), dtype=x.dtype, device=x.device))


__all__ = ["PreparedHy4Vision", "VisionMetadata"]
