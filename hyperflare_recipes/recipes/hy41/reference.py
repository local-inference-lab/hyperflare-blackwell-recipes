# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch Hy4.1-flash block semantics: router, LatentMoE, dense MLP, clamp, K-pool.

These functions define the arithmetic a captured serving path must match and
run on CPU without CUDA. They are recipe tests' reference, not the serving
implementation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.ngram_embedding import PreparedNgramTable

from .config import (
    ENGRAM_TABLE_HEAD_DIM,
    ROPE_THETA_SLIDING,
    ROPE_THETA_SPARSE,
    SPARSE_LAYER_IDS,
)

__all__ = [
    "dense_mlp",
    "engram_residual",
    "ihc_collapse",
    "ihc_gates",
    "interleaved_rope",
    "latent_moe",
    "linear_gate",
    "rms_norm",
    "rope_theta",
    "router_topk",
    "scatter_branch",
    "swiglu_limit",
    "text_rope",
]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """FP32-variance RMSNorm matching the checkpoint's ``HYV4FlashRMSNorm``."""
    dtype = x.dtype
    variance = x.float().pow(2).mean(-1, keepdim=True)
    return weight * (x.float() * torch.rsqrt(variance + eps)).to(dtype)


def rope_theta(layer: int) -> float:
    return ROPE_THETA_SPARSE if layer in SPARSE_LAYER_IDS else ROPE_THETA_SLIDING


def text_rope(positions: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved RoPE cos/sin for one text position axis (M-RoPE collapses to one axis)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    cos = freqs.cos().repeat_interleave(2, dim=-1)
    sin = freqs.sin().repeat_interleave(2, dim=-1)
    return cos, sin


def interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the final dim in FP32 over even/odd interleaved pairs."""
    xf = x.float()
    rotated = torch.stack((-xf[..., 1::2], xf[..., 0::2]), dim=-1).flatten(-2)
    return xf * cos + rotated * sin


def swiglu_limit(gate: torch.Tensor, up: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    """Routed-expert SwiGLU: clamp gate above, clamp up both sides, then ``silu(gate) * up``."""
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


def router_topk(hidden: torch.Tensor, weight: torch.Tensor, correction_bias: torch.Tensor | None = None, *,
                top_k: int = 16, routed_scaling_factor: float = 3.998, eps: float = 1e-20):
    """Sigmoid router with expert-bias selection and normalized top-k weights."""
    scores = torch.sigmoid(hidden.float() @ weight.float().t())
    choice = scores + (0.0 if correction_bias is None else correction_bias.float())
    indices = choice.topk(top_k, dim=-1, sorted=False).indices
    weights = scores.gather(-1, indices)
    weights = weights / (weights.sum(-1, keepdim=True) + eps) * routed_scaling_factor
    return weights, indices


def dense_mlp(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """Unclamped SwiGLU MLP (layer 0 and the MoE shared expert)."""
    return (F.silu(x @ gate.t()) * (x @ up.t())) @ down.t()


def latent_moe(
    x: torch.Tensor,
    *,
    router_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    pre_expert: torch.Tensor,
    post_expert: torch.Tensor,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    experts: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    combine_output_norm: torch.Tensor,
    top_k: int = 16,
    routed_scaling_factor: float = 3.998,
    limit: float = 10.0,
    eps: float = 1e-5,
) -> torch.Tensor:
    """LatentMoE block: route in 1536 latent width, shared expert on 3072, then norm.

    ``experts`` maps expert index to dense ``(gate, up, down)`` weights at the
    latent width. The routed experts consume ``pre_expert(x)``; their weighted sum
    is mapped back by ``post_expert``, added to the full-width shared expert, and
    closed by ``combine_output_norm``.
    """
    weights, ids = router_topk(x, router_weight, correction_bias, top_k=top_k,
                               routed_scaling_factor=routed_scaling_factor)
    routed_in = x @ pre_expert.t()
    routed = torch.zeros_like(routed_in)
    for token in range(int(x.shape[0])):
        for slot in range(top_k):
            gate, up, down = experts[int(ids[token, slot])]
            hidden = swiglu_limit(routed_in[token] @ gate.t(), routed_in[token] @ up.t(), limit)
            routed[token] += weights[token, slot] * (hidden @ down.t())
    gate, up, down = shared
    return rms_norm(routed @ post_expert.t() + dense_mlp(x, gate, up, down), combine_output_norm, eps)


def linear_gate(attn_output: torch.Tensor, gate_states: torch.Tensor) -> torch.Tensor:
    """Elementwise ``attn * sigmoid(gate)`` for ``[tokens, heads, head_dim]``."""
    return attn_output * torch.sigmoid(gate_states)


def ihc_gates(
    residual: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    rms_eps: float = 1e-5,
    hc_eps: float = 1e-6,
    magnitude: float = 2.0,
) -> torch.Tensor:
    """FP32 pre/post gates ``[tokens, 8]`` for one pre-only iHC block.

    Mirrors ``HYV4FlashHyperConnection.forward``: one RMS scalar over all four
    flattened streams, ``pre = sigmoid(mixes[:4]*scale[0] + base[:4]) + hc_eps``
    and ``post = magnitude * sigmoid(mixes[4:]*scale[1] + base[4:]) + hc_eps``.
    """
    flat = residual.flatten(1).float()
    mixes = flat @ fn.float().t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :4] * scale[0].float() + base[:4].float()) + hc_eps
    post = magnitude * torch.sigmoid(mixes[:, 4:] * scale[1].float() + base[4:].float()) + hc_eps
    return torch.cat((pre, post), dim=1)


def ihc_collapse(residual: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Collapse the four streams with the pre gates (FP32 sum, cast to residual dtype)."""
    return (gates[:, :4, None].float() * residual.float()).sum(1).to(residual.dtype)


def scatter_branch(residual: torch.Tensor, post: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    """FP32 residual update ``post[:, :, None] * branch[:, None, :] + residual`` cast to BF16."""
    return (post.float()[:, :, None] * branch.float()[:, None, :] + residual.float()).to(residual.dtype)


def engram_residual(
    hidden_streams: torch.Tensor,
    input_ids: torch.Tensor,
    table: PreparedNgramTable,
    *,
    key_proj: torch.Tensor,
    key_bias: torch.Tensor,
    value_proj: torch.Tensor,
    value_bias: torch.Tensor,
    head_norm: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    unified_pre_gamma: torch.Tensor,
    branch_scales: torch.Tensor,
    eps: float = 1e-5,
    hash_stream: torch.Tensor | None = None,
    stream_offset: int = 0,
    position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Engram residual ``[tokens, 4, hidden]`` added to the HC streams before attention.

    Looks up hashed n-gram rows, applies the per-vector FP8 E4M3 round-trip and
    per-head RMSNorm, projects with the checkpoint's biases into ``main_signal``,
    and gates it per HC stream:
    ``sigmoid(sign(g)*sqrt(|g|)) * main_signal + branch_scales * main_signal``
    where ``g = (key . query) / sqrt(hidden)``.

    With a 2-token rolling history the caller passes the combined stream as
    ``hash_stream`` and ``stream_offset=2`` so the lookup covers the history
    rows while the returned delta starts at the current token. ``position_mask``
    (bool ``[tokens]``) zeroes masked positions (visual/padding tokens).
    """
    tokens, streams, hidden = hidden_streams.shape
    if streams != 4:
        raise ValueError("Engram requires four hyper-connection streams")
    if hash_stream is None:
        if stream_offset != 0:
            raise ValueError("stream_offset requires hash_stream")
        lookup = table.lookup(input_ids)[stream_offset:].float()
    else:
        if hash_stream.ndim != 1 or hash_stream.dtype != torch.int64:
            raise ValueError("hash_stream must be int64 [tokens + stream_offset]")
        if int(hash_stream.shape[0]) - int(stream_offset) != tokens:
            raise ValueError("hash_stream length must equal tokens + stream_offset")
        lookup = table.lookup(hash_stream)[stream_offset:].float()
    if lookup.shape != (tokens, 16 * ENGRAM_TABLE_HEAD_DIM):
        raise ValueError(f"Engram lookup must be [tokens, {16 * ENGRAM_TABLE_HEAD_DIM}], got {tuple(lookup.shape)}")
    info = torch.finfo(torch.float8_e4m3fn)
    scale = lookup.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    rounded = (lookup / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).float() * scale
    heads = rounded.view(tokens, 16, ENGRAM_TABLE_HEAD_DIM)
    heads = heads * torch.rsqrt(heads.pow(2).mean(-1, keepdim=True) + eps) * head_norm.float()
    concatenated = heads.reshape(tokens, 16 * ENGRAM_TABLE_HEAD_DIM)
    value = F.linear(concatenated, value_proj.float(), value_bias.float())
    main_signal = unified_pre_gamma.float() * value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + eps)
    gates = []
    for hc in range(streams):
        key = rms_norm(F.linear(concatenated, key_proj[hc * hidden:(hc + 1) * hidden].float(),
                                key_bias[hc * hidden:(hc + 1) * hidden].float()), norm_key[hc].float(), eps)
        query = rms_norm(hidden_streams[:, hc].float(), norm_query[hc].float(), eps)
        gate = (key * query).sum(-1) * hidden ** -0.5
        gates.append(torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign()))
    gate_tensor = torch.stack(gates, dim=1)
    branch = branch_scales.float().unsqueeze(0) * main_signal.unsqueeze(1)
    delta = (gate_tensor.unsqueeze(-1) * main_signal.unsqueeze(1) + branch).to(hidden_streams.dtype)
    if position_mask is not None:
        if tuple(position_mask.shape) != (tokens,):
            raise ValueError("position_mask must be [tokens]")
        delta = delta * position_mask[:, None, None].to(delta.dtype)
    return delta
