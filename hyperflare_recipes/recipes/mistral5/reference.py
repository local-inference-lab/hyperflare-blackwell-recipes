# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure PyTorch eager numerical reference for Mistral 5 layers.

Ports Mistral's reference semantics for wide residual streams, clamped
squared-ReLU dense FFNs, Gated DeltaProduct linear attention, Sparse MQA with
FP8 KV cache and DSA lightning indexer, Shortcut Latent MoE (MXFP4 routed +
MXFP8 shared), and the 1-layer MTP drafter. Runs directly on consolidated
safetensors checkpoint weights for layer-by-layer parity checks.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
import torch.nn.functional as F

from .config import DSAConfig, FusedBlockSpec, GDPConfig, Mistral5Config, MoEConfig
from .pool import effective_mtp_dsa

_FP4_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP8_E4M3_MAX = 448.0


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Reference RMSNorm computing variance in FP32 and downcasting to ``weight.dtype``."""
    x_f32 = x.to(weight.dtype).float()
    var = x_f32.square().mean(dim=-1, keepdim=True)
    return (x_f32 * torch.rsqrt(var + eps) * weight.float()).to(weight.dtype)


def rms_norm_gated_ref(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    group_size: int = 64,
) -> torch.Tensor:
    """Reference Mamba2-style grouped gated RMSNorm (``norm_before_gate=False``).

    Applies ``silu(gate)`` multiplication first, then per-head RMSNorm over
    groups of ``group_size`` elements, matching ``MistralGDPAttention.o_norm``.
    """
    orig_shape = x.shape
    gated = x.float() * F.silu(gate.float())
    grouped = gated.reshape(-1, orig_shape[-1] // group_size, group_size)
    var = grouped.square().mean(dim=-1, keepdim=True)
    normed = grouped * torch.rsqrt(var + eps)
    return (normed.reshape(orig_shape) * weight.float()).to(weight.dtype)


def layer_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference LayerNorm matching DSA indexer ``q_input_norm`` and ``k_norm``."""
    x_f32 = x.float()
    mean = x_f32.mean(dim=-1, keepdim=True)
    var = (x_f32 - mean).square().mean(dim=-1, keepdim=True)
    out = (x_f32 - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return out.to(weight.dtype)


def _ceil_pow2_f32(x: torch.Tensor) -> torch.Tensor:
    """Round positive FP32 values up to the next power of two; zero maps to zero."""
    bits = x.to(torch.float32).contiguous().view(torch.int32)
    rounded_bits = (bits + 0x007FFFFF) & 0x7F800000
    rounded = rounded_bits.view(torch.float32)
    return torch.where(x > 0.0, rounded, torch.zeros_like(rounded))


def quantize_dequantize_mxfp8_activation_ref(x: torch.Tensor) -> torch.Tensor:
    """Simulate dynamic block-32 UE8M0 FP8 E4M3 activation quantization."""
    orig_shape = x.shape
    rows = x.reshape(-1, orig_shape[-1]).float()
    blocked = rows.reshape(rows.shape[0], rows.shape[1] // 32, 32)
    amax = blocked.abs().amax(dim=-1)
    scale = _ceil_pow2_f32(amax / _FP8_E4M3_MAX)
    inv_scale = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q = (blocked * inv_scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    deq = (q.float() * scale.unsqueeze(-1)).reshape(orig_shape)
    return deq


def dequantize_mxfp8_weight_ref(
    weight: torch.Tensor,
    qscale_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Quantize BF16 weight via its FP32 UE8M0 ``qscale_weight`` (if given) and dequantize to FP32."""
    if qscale_weight is None:
        return weight.float()
    rows, cols = weight.shape
    if qscale_weight.dtype == torch.uint8:
        scale_f32 = (qscale_weight.to(torch.int32) << 23).view(torch.float32)
    else:
        scale_f32 = qscale_weight.float()
    if weight.dtype == torch.float8_e4m3fn:
        q = weight
    else:
        scaled = weight.view(rows, cols // 32, 32).float() / scale_f32.unsqueeze(-1)
        q = scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return (q.float().view(rows, cols // 32, 32) * scale_f32.unsqueeze(-1)).reshape(rows, cols)


def mxfp8_linear_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    qscale_weight: torch.Tensor | None = None,
    *,
    quantize_activation: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference linear projection with optional MXFP8 weight and activation simulation."""
    w_f32 = dequantize_mxfp8_weight_ref(weight, qscale_weight)
    x_f32 = (
        quantize_dequantize_mxfp8_activation_ref(x)
        if (quantize_activation and qscale_weight is not None)
        else x.float()
    )
    return F.linear(x_f32, w_f32).to(out_dtype)


def dequantize_mxfp4_weight_ref(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
) -> torch.Tensor:
    """Dequantize packed OCP MXFP4 ``[N, K/2]`` uint8 + ``[N, K/32]`` E8M0 uint8 to ``[N, K]`` FP32."""
    lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=weight_u8.device)
    lo = lut[(weight_u8 & 0x0F).long()]
    hi = lut[((weight_u8 >> 4) & 0x0F).long()]
    rows = weight_u8.shape[0]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(rows, -1, 32)
    scale_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    return (unpacked * scale_f32).reshape(rows, -1)


def wide_residual_expand_ref(x: torch.Tensor, num_streams: int = 3) -> torch.Tensor:
    """Broadcast ``[T, H]`` embeddings to ``[T, num_streams, H]``."""
    return x.unsqueeze(1).expand(-1, num_streams, -1).contiguous()


def wide_residual_read_ref(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    """Compute ``sum_s sigmoid(read_logit[s]) * streams[:, s, :]`` matching ``WideResidualReadout.read``."""
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype)
    return torch.einsum("s,tsh->th", factors, streams)


def wide_residual_read_norm_ref(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute wide-residual stream readout followed by RMSNorm."""
    mixed = wide_residual_read_ref(streams, read_logit)
    return rms_norm_ref(mixed.to(norm_weight.dtype), norm_weight, eps=eps)


def wide_residual_write_ref(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``R_s <- (1 - max_forget * sigmoid(-rho_s)) * R_s + 2 * sigmoid(w_s) * u``."""
    u = update.float()
    if extra_update is not None:
        u = u + extra_update.float()
    write = (2.0 * torch.sigmoid(write_logit.float())).view(1, -1, 1)
    retention = (1.0 - float(max_forget) * torch.sigmoid(-retention_logit.float())).view(1, -1, 1)
    return (streams.float() * retention + u.unsqueeze(1) * write).to(streams.dtype)


def clamped_relu2_ref(
    x: torch.Tensor,
    clamp_scale: float = 16.0,
    *,
    round_clamped: bool = False,
) -> torch.Tensor:
    """Reference tanh-clamped squared ReLU.

    ``round_clamped=False`` matches Mistral's Triton ``ClampedReLU2FeedForward``
    kernel (single downcast after squaring); ``round_clamped=True`` matches
    Mistral's ``moe.py`` fallback (downcasting ``clamped`` to ``x.dtype`` before
    squaring).
    """
    clamped = float(clamp_scale) * torch.tanh(x.float() / float(clamp_scale))
    if round_clamped:
        clamped = clamped.to(x.dtype)
        return torch.relu(clamped).square()
    return torch.relu(clamped).square().to(x.dtype)


def dense_ffn_ref(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2: torch.Tensor,
    w2_scale: torch.Tensor | None,
    *,
    clamp_scale: float = 16.0,
    quantize_activation: bool = True,
) -> torch.Tensor:
    """Reference ungated dense FFN or shared expert."""
    h = mxfp8_linear_ref(x, w1, w1_scale, quantize_activation=quantize_activation)
    h = clamped_relu2_ref(h, clamp_scale=clamp_scale, round_clamped=False)
    return mxfp8_linear_ref(h, w2, w2_scale, quantize_activation=quantize_activation)


def _causal_depthwise_conv1d_silu_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal depthwise conv1d + SiLU on ``[T, C]`` with weight ``[C, K]`` and state ``[C, K-1]``."""
    tokens, channels = x.shape
    kernel_size = weight.shape[1]
    state_len = kernel_size - 1
    if conv_state is None:
        state = torch.zeros((channels, state_len), dtype=x.dtype, device=x.device)
    else:
        state = conv_state.to(device=x.device, dtype=x.dtype)
    seq = torch.cat((state, x.transpose(0, 1)), dim=1)  # [C, state_len + T]
    new_state = seq[:, -state_len:].contiguous() if state_len > 0 else state
    out = F.conv1d(
        seq.float().unsqueeze(0),
        weight.float().unsqueeze(1),
        bias=None,
        groups=channels,
    ).squeeze(0).transpose(0, 1)  # [T, C]
    return F.silu(out).to(x.dtype), new_state


def _l2_norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


def gdp_layer_ref(
    x: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    gdp: GDPConfig,
    *,
    norm_eps: float = 1e-5,
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for one Gated DeltaProduct linear-attention layer.

    ``weights`` maps short checkpoint names under ``layers.<idx>.attention.*``
    (``wq.weight``, ``wk.weight``, ``wv.weight``, ``wo_gate.weight``,
    ``w_decay.weight``, ``w_beta.weight``, ``wo.weight``, ``q_conv1d.weight``,
    ``k_conv1d.weight``, ``v_conv1d.weight``, ``decay.A_log``, ``decay.dt_bias``,
    ``o_norm.weight``).

    Returns ``(output [T, H], new_conv_state [C, K-1], new_ssm_state [H_v, d_v, d_k])``.
    """
    tokens = x.shape[0]
    q = F.linear(x, weights["wq.weight"])
    k = F.linear(x, weights["wk.weight"])
    v = F.linear(x, weights["wv.weight"])
    gate = F.linear(x, weights["wo_gate.weight"])
    decay_logits = F.linear(x, weights["w_decay.weight"])
    beta_logits = F.linear(x, weights["w_beta.weight"])

    mixed_qkv = torch.cat((q, k, v), dim=-1)
    conv_weight = torch.cat(
        (weights["q_conv1d.weight"], weights["k_conv1d.weight"], weights["v_conv1d.weight"]),
        dim=0,
    )
    mixed_qkv, new_conv_state = _causal_depthwise_conv1d_silu_ref(mixed_qkv, conv_weight, conv_state)
    q, k, v = mixed_qkv.split((gdp.q_dim, gdp.k_dim, gdp.v_dim), dim=-1)

    q = q.view(tokens, gdp.n_qk_heads, gdp.qk_head_dim).float()
    k = k.view(tokens, gdp.n_qk_heads, gdp.num_householder, gdp.qk_head_dim).float()
    v = v.view(tokens, gdp.n_v_heads, gdp.num_householder, gdp.v_head_dim).float()

    a_log = weights["decay.A_log"].float()
    dt_bias = weights["decay.dt_bias"].float()
    log_decay = -torch.exp(a_log) * F.softplus(decay_logits.float() + dt_bias)
    if gdp.decay_lower_bound is not None:
        log_decay = log_decay.clamp_min(gdp.decay_lower_bound)
    beta = torch.sigmoid(beta_logits.float()).view(tokens, gdp.n_v_heads, gdp.num_householder)

    state = (
        torch.zeros((gdp.n_v_heads, gdp.v_head_dim, gdp.qk_head_dim), dtype=torch.float32, device=x.device)
        if ssm_state is None
        else ssm_state.float().clone()
    )
    q_scale = gdp.qk_head_dim**-0.5
    ys = torch.empty((tokens, gdp.n_v_heads, gdp.v_head_dim), dtype=torch.float32, device=x.device)

    for t in range(tokens):
        state = state * torch.exp(log_decay[t]).view(gdp.n_v_heads, 1, 1)
        for h in range(gdp.num_householder):
            k_h = _l2_norm_ref(k[t, :, h, :])  # [H, d_k]
            v_h = v[t, :, h, :]               # [H, d_v]
            b_h = beta[t, :, h]               # [H]
            pred = torch.einsum("hvk,hk->hv", state, k_h)
            delta = (v_h - pred) * b_h[:, None]
            state = state + torch.einsum("hv,hk->hvk", delta, k_h)
        q_t = _l2_norm_ref(q[t]) * q_scale    # [H, d_k]
        ys[t] = torch.einsum("hvk,hk->hv", state, q_t)

    normed = rms_norm_gated_ref(
        ys.reshape(tokens, gdp.output_dim).to(x.dtype),
        gate,
        weights["o_norm.weight"],
        eps=norm_eps,
        group_size=gdp.v_head_dim,
    )
    out = F.linear(normed, weights["wo.weight"])
    return out, new_conv_state, state


def fp8_kv_quant_dequant_ref(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    group_size: int = 128,
    scale_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference per-128 power-of-two FP8 KV cache round-trip matching ``sparse_mqa_fp8_cache.py``."""
    amax_floor = _FP8_E4M3_MAX * float(scale_floor)

    def _quant_deq(t: torch.Tensor) -> torch.Tensor:
        orig = t.shape
        x = t.reshape(-1, orig[-1] // group_size, group_size).float()
        amax = x.abs().amax(dim=-1).clamp_min(amax_floor)
        scale = _ceil_pow2_f32(amax / _FP8_E4M3_MAX)
        inv = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
        q = (x * inv.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return (q.float() * scale.unsqueeze(-1)).reshape(orig).to(t.dtype)

    return _quant_deq(key), _quant_deq(value)


def dsa_indexer_ref(
    hidden_states: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    dsa: DSAConfig,
    *,
    topk: int | None = None,
    quantize_activation: bool = True,
    q_amax_floor: float = 1e-10,
    k_amax_floor: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for the DSA lightning indexer.

    ``weights`` maps short names under ``attention.indexer.*``:
    ``q_input_norm.{weight,bias}``, ``wq_b.weight``, optional
    ``wq_b.qscale_weight``, ``wk.weight``, ``weights_proj.weight``,
    ``k_norm.{weight,bias}``.

    Returns ``(topk_indices [T, K] int32 (-1 padded), scores [T, T] float32)``.
    """
    tokens = hidden_states.shape[0]
    k_sel = dsa.topk if topk is None else int(topk)
    q_in = layer_norm_ref(
        hidden_states,
        weights["q_input_norm.weight"],
        weights["q_input_norm.bias"],
        eps=dsa.norm_eps,
    )
    q = mxfp8_linear_ref(
        q_in,
        weights["wq_b.weight"],
        weights.get("wq_b.qscale_weight"),
        quantize_activation=quantize_activation,
    ).view(tokens, dsa.n_heads, dsa.head_dim)
    k_raw = F.linear(hidden_states, weights["wk.weight"])
    k = layer_norm_ref(k_raw, weights["k_norm.weight"], weights["k_norm.bias"], eps=dsa.norm_eps)
    w = F.linear(hidden_states, weights["weights_proj.weight"]).float() * dsa.weights_scale

    if dsa.fp8_indexer:
        q_f32 = q.float()
        q_amax = q_f32.abs().amax(dim=-1).clamp_min(q_amax_floor)
        q_scale = _ceil_pow2_f32(q_amax / _FP8_E4M3_MAX)
        q_inv = torch.where(q_scale > 0.0, 1.0 / q_scale, torch.zeros_like(q_scale))
        q_fp8 = (q_f32 * q_inv.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        q_eff = q_fp8.float() * q_scale.unsqueeze(-1)

        k_f32 = k.float()
        k_amax = k_f32.abs().amax(dim=-1).clamp_min(k_amax_floor)
        k_scale = _ceil_pow2_f32(k_amax / _FP8_E4M3_MAX)
        k_inv = torch.where(k_scale > 0.0, 1.0 / k_scale, torch.zeros_like(k_scale))
        k_fp8 = (k_f32 * k_inv.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        k_eff = k_fp8.float() * k_scale.unsqueeze(-1)
    else:
        q_eff = q.float()
        k_eff = k.float()

    # Lightning indexer score: sum_h w[t, h] * ReLU(q[t, h] . k[s]).
    dot = torch.einsum("thd,sd->ths", q_eff, k_eff)
    scores = torch.einsum("th,ths->ts", w, torch.relu(dot))
    causal = torch.tril(torch.ones((tokens, tokens), dtype=torch.bool, device=hidden_states.device))
    masked_scores = scores.masked_fill(~causal, float("-inf"))

    topk_indices = torch.full((tokens, k_sel), -1, dtype=torch.int32, device=hidden_states.device)
    for t in range(tokens):
        valid = min(k_sel, t + 1)
        idx = torch.topk(masked_scores[t, : t + 1], k=valid, dim=-1).indices
        topk_indices[t, :valid] = idx.to(torch.int32)
    return topk_indices, masked_scores


def sparse_mqa_layer_ref(
    x: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    config: Mistral5Config,
    *,
    dsa: DSAConfig | None = None,
    has_indexer: bool = True,
    topk_indices: torch.Tensor | None = None,
    topk_override: int | None = None,
    quantize_activation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for one Sparse MQA + FP8 KV + DSA layer (NoPE).

    ``weights`` maps short names under ``layers.<idx>.attention.*``.
    Returns ``(output [T, dim], topk_indices [T, topk])``.
    """
    dsa_cfg = config.dsa if dsa is None else dsa
    tokens = x.shape[0]
    q = mxfp8_linear_ref(
        x, weights["wq.weight"], weights.get("wq.qscale_weight"), quantize_activation=quantize_activation
    ).view(tokens, config.n_heads, config.head_dim)
    k = mxfp8_linear_ref(
        x, weights["wk.weight"], weights.get("wk.qscale_weight"), quantize_activation=quantize_activation
    ).view(tokens, config.head_dim)
    v = mxfp8_linear_ref(
        x, weights["wv.weight"], weights.get("wv.qscale_weight"), quantize_activation=quantize_activation
    ).view(tokens, config.head_dim)

    if dsa_cfg.fp8_kv_cache:
        k, v = fp8_kv_quant_dequant_ref(k, v)

    if has_indexer:
        idx_weights = {
            key.removeprefix("indexer."): val
            for key, val in weights.items()
            if key.startswith("indexer.")
        }
        topk_indices, _ = dsa_indexer_ref(
            x,
            idx_weights,
            dsa_cfg,
            topk=topk_override,
            quantize_activation=quantize_activation,
        )
    if topk_indices is None:
        raise ValueError("Sparse MQA layer without indexer requires precomputed topk_indices")

    scale = config.head_dim**-0.5
    q_f32 = q.float()
    k_f32 = k.float()
    v_f32 = v.float()
    attn_out = torch.empty((tokens, config.n_heads, config.head_dim), dtype=torch.float32, device=x.device)
    for t in range(tokens):
        sel = topk_indices[t]
        sel = sel[sel >= 0].long()
        logits = torch.matmul(q_f32[t], k_f32[sel].transpose(0, 1)) * scale  # [H, S]
        probs = torch.softmax(logits, dim=-1)
        attn_out[t] = torch.matmul(probs, v_f32[sel])

    out = mxfp8_linear_ref(
        attn_out.reshape(tokens, config.n_heads * config.head_dim).to(x.dtype),
        weights["wo.weight"],
        weights.get("wo.qscale_weight"),
        quantize_activation=quantize_activation,
    )
    return out, topk_indices


def sigmoid_bias_routing_ref(
    router_logits: torch.Tensor,
    router_biases: torch.Tensor | None,
    *,
    topk: int,
    routed_scale: float,
    bias_space: str = "score",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference normalized sigmoid routing with score-space or logit-space load-balancing bias."""
    logits = router_logits.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * float(routed_scale)
    return topk_weights, topk_ids


def latent_moe_ref(
    ffn_input: torch.Tensor,
    shortcut_input: torch.Tensor,
    weights: Mapping[str, torch.Tensor],
    moe: MoEConfig,
    *,
    clamp_scale: float = 16.0,
    norm_eps: float = 1e-5,
    quantize_activation: bool = True,
    round_expert_clamped: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for one Shortcut Latent MoE block.

    Dequantizes only active routed experts per batch so real 512-expert layers
    run directly on GPU 3 with low memory overhead. Returns
    ``(routed_output [T, dim], shared_output [T, dim])``.
    """
    tokens = ffn_input.shape[0]
    router_logits = F.linear(shortcut_input.float(), weights["gate.weight"].float())
    topk_weights, topk_ids = sigmoid_bias_routing_ref(
        router_logits,
        weights.get("router_biases"),
        topk=moe.num_experts_per_tok,
        routed_scale=moe.routed_scale,
        bias_space=moe.router_bias_space,
    )
    latent = F.linear(shortcut_input, weights["routed_expert_down_proj.weight"])

    routed_latent = torch.zeros((tokens, moe.expert_latent_dim), dtype=torch.float32, device=ffn_input.device)
    active_experts = torch.unique(topk_ids).tolist()
    deq_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for eid in active_experts:
        ep = f"experts.{eid}"
        w1_raw = weights[f"{ep}.w1.weight"]
        w2_raw = weights[f"{ep}.w2.weight"]
        if w1_raw.dtype == torch.uint8:
            w1_f32 = dequantize_mxfp4_weight_ref(w1_raw, weights[f"{ep}.w1.weight_scale"])
            w2_f32 = dequantize_mxfp4_weight_ref(w2_raw, weights[f"{ep}.w2.weight_scale"])
        else:
            w1_f32 = w1_raw.float()
            w2_f32 = w2_raw.float()
        deq_cache[eid] = (w1_f32, w2_f32)

    latent_f32 = quantize_dequantize_mxfp8_activation_ref(latent) if quantize_activation else latent.float()
    for t in range(tokens):
        x_t = latent_f32[t : t + 1]
        acc = torch.zeros((1, moe.expert_latent_dim), dtype=torch.float32, device=ffn_input.device)
        for j in range(moe.num_experts_per_tok):
            eid = int(topk_ids[t, j].item())
            w1_f32, w2_f32 = deq_cache[eid]
            h = F.linear(x_t, w1_f32).to(ffn_input.dtype)
            h = clamped_relu2_ref(h, clamp_scale=clamp_scale, round_clamped=round_expert_clamped)
            h_f32 = quantize_dequantize_mxfp8_activation_ref(h) if quantize_activation else h.float()
            y_e = F.linear(h_f32, w2_f32)
            acc = acc + topk_weights[t, j] * y_e
        routed_latent[t] = acc.squeeze(0)

    routed_normed = rms_norm_ref(routed_latent.to(ffn_input.dtype), weights["routed_expert_norm.weight"], eps=norm_eps)
    routed_out = F.linear(routed_normed, weights["routed_expert_up_proj.weight"])
    shared_out = dense_ffn_ref(
        ffn_input,
        weights["shared_experts.w1.weight"],
        weights.get("shared_experts.w1.qscale_weight"),
        weights["shared_experts.w2.weight"],
        weights.get("shared_experts.w2.qscale_weight"),
        clamp_scale=clamp_scale,
        quantize_activation=quantize_activation,
    )
    return routed_out, shared_out


def fused_block_ref(
    streams: torch.Tensor,
    spec: FusedBlockSpec,
    mixer_weights: Mapping[str, torch.Tensor],
    ffn_weights: Mapping[str, torch.Tensor] | None,
    config: Mistral5Config,
    *,
    conv_state: torch.Tensor | None = None,
    ssm_state: torch.Tensor | None = None,
    topk_indices: torch.Tensor | None = None,
    topk_override: int | None = None,
    quantize_activation: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run one full wide-residual fused block from checkpoint sublayer weight dicts."""
    max_forget = config.wide_residual.max_forget
    mixer_in = wide_residual_read_norm_ref(
        streams,
        mixer_weights["attention_connection.reader.read_logit"],
        mixer_weights["attention_norm.weight"],
        eps=config.norm_eps,
    )
    shortcut_in: torch.Tensor | None = None
    if spec.is_moe and spec.has_shortcut_moe:
        assert ffn_weights is not None
        shortcut_in = wide_residual_read_norm_ref(
            streams,
            ffn_weights["shortcut_moe_reader.read_logit"],
            ffn_weights["shortcut_moe_pre_norm.weight"],
            eps=config.norm_eps,
        )

    attn_sub = {
        key.removeprefix("attention."): val
        for key, val in mixer_weights.items()
        if key.startswith("attention.")
    }
    aux: dict[str, Any] = {}
    if spec.is_gdp:
        mixer_out, new_conv, new_ssm = gdp_layer_ref(
            mixer_in,
            attn_sub,
            config.gdp,
            norm_eps=config.norm_eps,
            conv_state=conv_state,
            ssm_state=ssm_state,
        )
        aux["conv_state"] = new_conv
        aux["ssm_state"] = new_ssm
    else:
        mixer_out, new_topk = sparse_mqa_layer_ref(
            mixer_in,
            attn_sub,
            config,
            dsa=config.dsa,
            has_indexer=spec.has_indexer,
            topk_indices=topk_indices,
            topk_override=topk_override,
            quantize_activation=quantize_activation,
        )
        aux["topk_indices"] = new_topk

    streams = wide_residual_write_ref(
        streams,
        mixer_out,
        mixer_weights["attention_connection.writer.write_logit"],
        mixer_weights["attention_connection.writer.discount.retention_logit"],
        max_forget=max_forget,
    )

    if spec.has_ffn:
        assert ffn_weights is not None
        ffn_in = wide_residual_read_norm_ref(
            streams,
            ffn_weights["ffn_connection.reader.read_logit"],
            ffn_weights["ffn_norm.weight"],
            eps=config.norm_eps,
        )
        if spec.is_dense_ffn:
            ffn_out = dense_ffn_ref(
                ffn_in,
                ffn_weights["ffn.ffn.w1.weight"],
                ffn_weights.get("ffn.ffn.w1.qscale_weight"),
                ffn_weights["ffn.ffn.w2.weight"],
                ffn_weights.get("ffn.ffn.w2.qscale_weight"),
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                quantize_activation=quantize_activation,
            )
            extra = None
        else:
            assert shortcut_in is not None
            ffn_out, extra = latent_moe_ref(
                ffn_in,
                shortcut_in,
                ffn_weights,
                config.moe,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                norm_eps=config.norm_eps,
                quantize_activation=quantize_activation,
            )
        streams = wide_residual_write_ref(
            streams,
            ffn_out,
            ffn_weights["ffn_connection.writer.write_logit"],
            ffn_weights["ffn_connection.writer.discount.retention_logit"],
            max_forget=max_forget,
            extra_update=extra,
        )
    return streams, aux


def mtp_layer_ref(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    mtp_weights: Mapping[str, torch.Tensor],
    config: Mistral5Config,
    *,
    topk_override: int | None = None,
    quantize_activation: bool = True,
    mtp_fp8_kv_cache: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch reference for Mistral 5's 1-layer single-residual MTP drafter.

    ``mtp_weights`` maps full checkpoint names starting with ``mtp_``.
    Returns ``(output_hidden [T, dim], topk_indices [T, topk])``.
    """
    if config.mtp is None:
        raise ValueError("Mistral 5 config does not declare an MTP drafter")
    mtp = config.mtp
    if mtp.norm_strategy == "megatron":
        e_in = rms_norm_ref(inputs_embeds, mtp_weights["mtp_norm_e.weight"], eps=config.norm_eps)
        h_in = rms_norm_ref(hidden_states, mtp_weights["mtp_norm_h.weight"], eps=config.norm_eps)
    else:
        e_in, h_in = inputs_embeds, hidden_states
    fused = torch.cat((e_in, h_in), dim=-1)
    x = mxfp8_linear_ref(
        fused,
        mtp_weights["mtp_linear.weight"],
        mtp_weights.get("mtp_linear.qscale_weight"),
        quantize_activation=quantize_activation,
    )

    residual = x
    mtp_dsa = effective_mtp_dsa(config, mtp_fp8_kv_cache=mtp_fp8_kv_cache)
    topk_out: torch.Tensor | None = None
    for layer_idx in range(mtp.n_layers):
        prefix = f"mtp_layers.{layer_idx}."
        layer_w = {
            key.removeprefix(prefix): val
            for key, val in mtp_weights.items()
            if key.startswith(prefix)
        }
        normed_attn = rms_norm_ref(residual, layer_w["attention_norm.weight"], eps=config.norm_eps)
        shortcut_res = residual if mtp.shortcut_moe else None
        attn_sub = {
            key.removeprefix("attention."): val
            for key, val in layer_w.items()
            if key.startswith("attention.")
        }
        attn_out, topk_out = sparse_mqa_layer_ref(
            normed_attn,
            attn_sub,
            config,
            dsa=mtp_dsa,
            has_indexer=True,
            topk_override=topk_override,
            quantize_activation=quantize_activation,
        )
        residual = (residual.float() + attn_out.float()).to(x.dtype)
        normed_ffn = rms_norm_ref(residual, layer_w["ffn_norm.weight"], eps=config.norm_eps)
        if mtp.is_moe:
            if mtp.shortcut_moe:
                assert shortcut_res is not None
                routed_in = rms_norm_ref(
                    shortcut_res, layer_w["shortcut_moe_pre_norm.weight"], eps=config.norm_eps
                )
            else:
                routed_in = normed_ffn
            routed_out, shared_out = latent_moe_ref(
                normed_ffn,
                routed_in,
                layer_w,
                config.moe,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                norm_eps=config.norm_eps,
                quantize_activation=quantize_activation,
            )
            ffn_out = (routed_out.float() + shared_out.float()).to(x.dtype)
        else:
            ffn_out = dense_ffn_ref(
                normed_ffn,
                layer_w["ffn.ffn.w1.weight"],
                layer_w.get("ffn.ffn.w1.qscale_weight"),
                layer_w["ffn.ffn.w2.weight"],
                layer_w.get("ffn.ffn.w2.qscale_weight"),
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                quantize_activation=quantize_activation,
            )
        residual = (residual.float() + ffn_out.float()).to(x.dtype)

    out = rms_norm_ref(residual, mtp_weights["mtp_norm.weight"], eps=config.norm_eps)
    assert topk_out is not None
    return out, topk_out


def load_raw_checkpoint_prefix(
    snapshot: str | Path,
    prefix: str,
    *,
    device: torch.device | str = "cuda",
    strip_prefix: bool = True,
) -> dict[str, torch.Tensor]:
    """Load raw safetensors tensors matching ``prefix`` directly for reference parity checks."""
    snap = Path(snapshot)
    index_path = snap / "consolidated.safetensors.index.json"
    if not index_path.is_file():
        index_path = snap / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if name.startswith(prefix):
            by_shard.setdefault(shard, []).append(name)
    out: dict[str, torch.Tensor] = {}
    dev_str = str(device)
    for shard, names in sorted(by_shard.items()):
        with safe_open(str(snap / shard), framework="pt", device=dev_str) as handle:
            for name in names:
                key = name.removeprefix(prefix) if strip_prefix else name
                out[key] = handle.get_tensor(name)
    return out
