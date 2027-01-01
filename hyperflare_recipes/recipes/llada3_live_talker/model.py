# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-capturable PyTorch implementation of LLaDA3.0-Live Talker.

Combines four components in a static-shape, zero-host-synchronization graph:
1. ``PreparedTalkerBackbone``: 28-layer dual-track autoregressive Transformer
   (half-split FP32 RoPE ``theta = 1,000,000``, Q/K RMSNorm, ``codec_head``).
2. ``PreparedTemporalCodebookMTP``: 19-layer (4 shared + 15 residual) across-frame
   Temporal Codebook Multi-Token Predictor with interleaved FP32 RoPE, gated time
   attention, deterministic top-k / greedy sampling of ``c_1..c_15``, and
   GPU-side ``mtp_keep_recent_frames = 32`` key-reindexed window compaction.
3. ``PreparedFeedbackRouter``: 15 residual acoustic embedding tables feeding back
   summed residual representations into the next Talker frame.
4. ``PreparedCode2WavDecoder``: FP32 1-frame causal ``Code2Wav`` neural vocoder
   (``SplitResidualVectorQuantizer`` -> causal ``pre_conv`` -> 8-layer causal
   ``pre_transformer`` with 72-frame sliding KV window -> 2x ConvNeXt upsampler ->
   4x ``SnakeBeta`` ``DecoderBlock`` ``[8, 5, 4, 3]``) emitting 1,920 PCM samples
   (80 ms at 24 kHz) per decode step with cuDNN disabled for 44-bit ``CoreStorage``
   virtual-address compatibility.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ignition.preparation.rebuild_manifest import declare_module_buffers
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import (
    Code2WavDecoderConfig,
    LLaDA3LiveTalkerConfig,
    TalkerBackboneConfig,
    TemporalMTPConfig,
)

# Signed 64-bit two's-complement constants for stateless SplitMix64 uniform sampling on GPU.
_SM64_GAMMA_STEP = -7046029254386353131  # 0x9E3779B97F4A7C15
_SM64_GAMMA_SUB_U64 = 0x61C8864680B583EB
_SM64_MUL1 = -4658895280553007687  # 0xBF58476D1CE4E5B9
_SM64_MUL2 = -7723592293110705685  # 0x94D049BB133111EB


@contextmanager
def _cpu_safe_conv_flags(device: torch.device):
    """Disable cuDNN (for 44-bit CoreStorage addresses) and CPU OneDNN (depthwise Conv1d SIGFPE)."""
    prev_mkldnn = torch.backends.mkldnn.enabled
    if device.type == "cpu" and prev_mkldnn:
        torch.backends.mkldnn.enabled = False
    try:
        with torch.backends.cudnn.flags(enabled=False):
            yield
    finally:
        if device.type == "cpu" and prev_mkldnn:
            torch.backends.mkldnn.enabled = prev_mkldnn
def _u64_to_i64(val: int) -> int:
    masked = val & 0xFFFFFFFFFFFFFFFF
    return masked - (1 << 64) if masked >= (1 << 63) else masked


def _u64_rshift(x: Tensor, bits: int) -> Tensor:
    return (x >> bits) & ((1 << (64 - bits)) - 1)


def _splitmix64_uniform(seed_i64: Tensor, step_i64: Tensor, sub_idx: int) -> Tensor:
    """Deterministic uniform float32 in ``(0, 1)`` from ``(seed, frame_step, residual_index)``."""
    sub_offset = _u64_to_i64((sub_idx + 1) * _SM64_GAMMA_SUB_U64)
    z = seed_i64 + step_i64 * _SM64_GAMMA_STEP - sub_offset
    z = (z ^ _u64_rshift(z, 30)) * _SM64_MUL1
    z = (z ^ _u64_rshift(z, 27)) * _SM64_MUL2
    z = z ^ _u64_rshift(z, 31)
    mant = _u64_rshift(z, 40).to(torch.float32)
    return (mant + 0.5) * (1.0 / 16777216.0)


def _materialize_tensor(
    cpu_tensor: Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    allocate: Callable[..., Tensor] | None,
) -> Tensor:
    src = cpu_tensor.detach().to(dtype=dtype)
    if allocate is not None:
        dst = allocate(tuple(src.shape), dtype, device)
        dst.copy_(src)
    else:
        dst = src.to(device=device)
    record_numeric_tensor(dst)
    return dst


class RMSNorm(nn.Module):
    """FP32-accumulated RMSNorm matching Talker, MTP, and Code2Wav precision."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class TalkerMxfp8Linear(nn.Module):
    """Blockscaled ``b12x`` MXFP8 linear projection with optional BF16 bias."""

    def __init__(
        self,
        values: Tensor,
        scale_mma: Tensor,
        in_features: int,
        padded_in_features: int,
        out_features: int,
        bias: Tensor | None = None,
        native_dense_activations: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.padded_in_features = padded_in_features
        self.out_features = out_features
        self.native_dense_activations = bool(native_dense_activations)
        self.register_buffer("values", values)
        self.register_buffer("scale_mma", scale_mma)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self._packed_cache: Any = None
        self._packed_ptrs: tuple[int, int] | None = None
        self._a8_plans: dict[int, Any] = {}

    def _a8_plan(self, source_2d: Tensor) -> Any:
        m_rows = int(source_2d.shape[0])
        plan = self._a8_plans.get(m_rows)
        if plan is None:
            from b12x.gemm.blockscaled._preparation import heuristic_plan
            from b12x.gemm.blockscaled._tuning import BlockscaledQuery

            plan = heuristic_plan(
                BlockscaledQuery(
                    recipe="mxfp8",
                    num_tokens=m_rows,
                    in_features=self.in_features,
                    padded_in_features=self.padded_in_features,
                    out_features=self.out_features,
                    global_scale_kind="none",
                    activation_mode="quantized",
                    activation_scale_available=False,
                    source_contiguous=True,
                    source_aligned=True,
                    output_mode="functional",
                    workspace_form="owned",
                    workspace_nbytes=None,
                ),
                source_2d.device,
            )
            self._a8_plans[m_rows] = plan
        return plan

    def _packed(self) -> Any:
        ptrs = (self.values.data_ptr(), self.scale_mma.data_ptr())
        if self._packed_cache is None or self._packed_ptrs != ptrs:
            from b12x.gemm.blockscaled import MXFP8LinearWeight
            from b12x.quantization.mxfp8 import MXFP8Rows

            self._packed_cache = MXFP8LinearWeight(
                MXFP8Rows(values=self.values, scale_rows=None, scale_mma=self.scale_mma),
                self.in_features,
                self.padded_in_features,
                self.out_features,
            )
            self._packed_ptrs = ptrs
        return self._packed_cache

    @classmethod
    def from_weight_and_bias(
        cls,
        weight_cpu: Tensor,
        bias_cpu: Tensor | None,
        *,
        device: torch.device,
        allocate: Callable[..., Tensor] | None = None,
        native_dense_activations: bool = False,
    ) -> tuple[TalkerMxfp8Linear, int]:
        from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

        w_bf16 = weight_cpu.detach().to(device=device, dtype=torch.bfloat16)
        out_features, in_features = w_bf16.shape
        padded = ((in_features + 127) // 128) * 128
        src = w_bf16 if in_features == padded else F.pad(w_bf16, (0, padded - in_features))
        mx_rows = quantize_mxfp8_rows_torch(src, retain_scale_rows=False, allocate=allocate)
        del w_bf16, src
        record_numeric_tensor(mx_rows.values)
        record_numeric_tensor(mx_rows.scale_mma)

        nbytes = (
            mx_rows.values.numel() * mx_rows.values.element_size()
            + mx_rows.scale_mma.numel() * mx_rows.scale_mma.element_size()
        )
        bias_t: Tensor | None = None
        if bias_cpu is not None:
            bias_t = _materialize_tensor(
                bias_cpu,
                dtype=torch.bfloat16,
                device=device,
                allocate=allocate,
            )
            nbytes += bias_t.numel() * bias_t.element_size()

        return (
            cls(
                values=mx_rows.values,
                scale_mma=mx_rows.scale_mma,
                in_features=in_features,
                padded_in_features=padded,
                out_features=out_features,
                bias=bias_t,
                native_dense_activations=native_dense_activations,
            ),
            nbytes,
        )

    def forward(self, x: Tensor) -> Tensor:
        from b12x.gemm import mxfp8_linear

        orig_dtype = x.dtype
        x_bf16 = x if orig_dtype == torch.bfloat16 else x.to(torch.bfloat16)
        prefix = x_bf16.shape[:-1]
        src_2d = x_bf16.reshape(-1, self.in_features).contiguous()
        plan = self._a8_plan(src_2d) if self.native_dense_activations else None
        req_mode = "quantized" if self.native_dense_activations else "any"
        y = mxfp8_linear.mm(
            src_2d,
            self._packed(),
            plan=plan,
            required_mode=req_mode,
        )
        y = y.reshape(*prefix, self.out_features)
        if self.bias is not None:
            y = y + self.bias
        return y if orig_dtype == torch.bfloat16 else y.to(orig_dtype)


declare_module_buffers(
    "hyperflare_recipes.recipes.llada3_live_talker.model.TalkerMxfp8Linear",
    ("values", "scale_mma"),
)


def _apply_rope_half_fp32(x: Tensor, positions: Tensor, inv_freq: Tensor) -> Tensor:
    """Half-split FP32 RoPE for ``x: [B, H, T, D]`` and ``positions: [B, T]``."""
    freqs = positions.float().unsqueeze(-1) * inv_freq  # [B, T, D/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [B, T, D]
    cos = emb.cos().unsqueeze(1)
    sin = emb.sin().unsqueeze(1)
    xf = x.float()
    half = xf.shape[-1] // 2
    rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cos + rot * sin).to(x.dtype)


def _apply_rope_interleaved_fp32(x: Tensor, positions: Tensor, inv_freq: Tensor) -> Tensor:
    """Interleaved FP32 RoPE for ``x: [B, H, T, D]`` and ``positions: [B, T]``."""
    ang = positions.float().unsqueeze(-1) * inv_freq  # [B, T, D/2]
    cos = ang.cos().unsqueeze(1)
    sin = ang.sin().unsqueeze(1)
    xf = x.float()
    even, odd = xf[..., 0::2], xf[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(x.dtype)


def _rotate_keys_interleaved_minus1_fp32(k: Tensor, cos_m1: Tensor, sin_m1: Tensor) -> Tensor:
    """Rotate cached MTP keys ``[..., H, S, D]`` by ``delta = -1`` in FP32."""
    kf = k.float()
    even, odd = kf[..., 0::2], kf[..., 1::2]
    return torch.stack((even * cos_m1 - odd * sin_m1, odd * cos_m1 + even * sin_m1), dim=-1).flatten(-2).to(k.dtype)


def _resolve_slot_routing(
    slot: Tensor | None,
    commit: Tensor,
    *,
    batch_size: int,
    num_slots: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Map batch rows ``0..B-1`` to physical slots ``0..S-1`` without inactive-row collisions.

    Returns ``(slot_clamped [B], slot_commit [S], slot_row [S])`` so inactive batch rows
    (``commit[b] == False``) with ``slot == 0`` never participate in ``slot_commit`` or
    overwrite resident state in physical slot 0.
    """
    dev = commit.device
    if slot is None:
        slot_clamped = torch.arange(batch_size, device=dev, dtype=torch.int64).clamp(0, num_slots - 1)
    else:
        slot_clamped = slot.long().view(batch_size).clamp(0, num_slots - 1)
    commit_1d = commit.view(batch_size).bool()
    slot_ids = torch.arange(num_slots, device=dev, dtype=torch.int64)
    match = commit_1d.unsqueeze(0) & (slot_clamped.unsqueeze(0) == slot_ids.unsqueeze(1))
    slot_commit = match.any(dim=1)
    slot_row = match.to(torch.int64).argmax(dim=1)
    return slot_clamped, slot_commit, slot_row


class TalkerResizeMLP(nn.Module):
    def __init__(self, input_size: int, intermediate_size: int, output_size: int) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(input_size, intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(intermediate_size, output_size, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_fc2(F.silu(self.linear_fc1(x)))


class TalkerMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TalkerAttention(nn.Module):
    def __init__(self, cfg: TalkerBackboneConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def prefill(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        inv_freq: Tensor,
        attn_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_half_fp32(q, positions, inv_freq)
        k = _apply_rope_half_fp32(k, positions, inv_freq)
        if self.num_kv_groups > 1:
            k_eff = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_eff = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_eff, v_eff = k, v
        out = F.scaled_dot_product_attention(q, k_eff, v_eff, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out), k, v

    def decode_one(
        self,
        hidden_states: Tensor,
        pos: Tensor,
        inv_freq: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        attn_mask: Tensor,
        commit: Tensor,
        *,
        slot: Tensor | None = None,
        slot_commit: Tensor | None = None,
        slot_row: Tensor | None = None,
    ) -> Tensor:
        bsz = hidden_states.shape[0]
        num_slots = k_cache.shape[0]
        max_ctx = k_cache.shape[2]
        if slot_commit is None or slot_row is None:
            slot_c, slot_commit, slot_row = _resolve_slot_routing(
                slot,
                commit,
                batch_size=bsz,
                num_slots=num_slots,
            )
        elif slot is None:
            slot_c = torch.arange(bsz, device=hidden_states.device, dtype=torch.int64).clamp(0, num_slots - 1)
        else:
            slot_c = slot.long().view(bsz).clamp(0, num_slots - 1)

        q = self.q_norm(self.q_proj(hidden_states).view(bsz, 1, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, 1, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, 1, self.num_kv_heads, self.head_dim).transpose(1, 2)
        pos_2d = pos.view(bsz, 1).clamp(0, max_ctx - 1)
        q = _apply_rope_half_fp32(q, pos_2d, inv_freq)
        k = _apply_rope_half_fp32(k, pos_2d, inv_freq)

        slot_pos = pos_2d.squeeze(1).index_select(0, slot_row)
        scatter_idx = slot_pos.view(num_slots, 1, 1, 1).expand(num_slots, self.num_kv_heads, 1, self.head_dim)
        old_k = k_cache.gather(2, scatter_idx)
        old_v = v_cache.gather(2, scatter_idx)
        cand_k = k.index_select(0, slot_row)
        cand_v = v.index_select(0, slot_row)
        commit_4d = slot_commit.view(num_slots, 1, 1, 1)
        k_cache.scatter_(2, scatter_idx, torch.where(commit_4d, cand_k, old_k))
        v_cache.scatter_(2, scatter_idx, torch.where(commit_4d, cand_v, old_v))

        if bsz == 1:
            k_row = k_cache.index_select(0, slot_c)
            v_row = v_cache.index_select(0, slot_c)
            row_scatter = pos_2d.view(1, 1, 1, 1).expand(1, self.num_kv_heads, 1, self.head_dim)
            k_row.scatter_(2, row_scatter, k)
            v_row.scatter_(2, row_scatter, v)
            if self.num_kv_groups > 1:
                k_eff = k_row.repeat_interleave(self.num_kv_groups, dim=1)
                v_eff = v_row.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_eff, v_eff = k_row, v_row
            out = F.scaled_dot_product_attention(q, k_eff, v_eff, attn_mask=attn_mask)
            out = out.transpose(1, 2).contiguous().view(1, 1, self.num_heads * self.head_dim)
        else:
            q_slot = q.index_select(0, slot_row)
            mask_slot = attn_mask.index_select(0, slot_row) if attn_mask.shape[0] == bsz else attn_mask
            if self.num_kv_groups > 1:
                k_eff = k_cache.repeat_interleave(self.num_kv_groups, dim=1)
                v_eff = v_cache.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_eff, v_eff = k_cache, v_cache
            out_slot = F.scaled_dot_product_attention(q_slot, k_eff, v_eff, attn_mask=mask_slot)
            out_slot = out_slot.transpose(1, 2).contiguous().view(num_slots, 1, self.num_heads * self.head_dim)
            out = out_slot.index_select(0, slot_c)
        return self.o_proj(out)


class TalkerDecoderLayer(nn.Module):
    def __init__(self, cfg: TalkerBackboneConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = TalkerAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = TalkerMLP(cfg.hidden_size, cfg.intermediate_size)


class TalkerInnerModel(nn.Module):
    def __init__(self, cfg: TalkerBackboneConfig) -> None:
        super().__init__()
        self.codec_embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.text_embedding = nn.Embedding(cfg.text_vocab_size, cfg.text_hidden_size)
        self.layers = nn.ModuleList([TalkerDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)


class PreparedTalkerBackbone(nn.Module):
    """28-layer dual-track Talker backbone matching ``talker.*`` checkpoint layout."""

    def __init__(self, cfg: TalkerBackboneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = TalkerInnerModel(cfg)
        self.text_projection = TalkerResizeMLP(cfg.text_hidden_size, cfg.text_hidden_size, cfg.hidden_size)
        self.codec_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def embed_text(self, text_ids: Tensor) -> Tensor:
        return self.text_projection(self.model.text_embedding(text_ids))

    def embed_codec(self, codec_ids: Tensor) -> Tensor:
        return self.model.codec_embedding(codec_ids)

    def prefill_header(
        self,
        header_embeds: Tensor,
        valid_len: Tensor,
        inv_freq: Tensor,
        kv_k: Tensor,
        kv_v: Tensor,
        commit: Tensor,
        *,
        slot: Tensor | None = None,
    ) -> Tensor:
        """Run Talker over static padded ``header_embeds: [B, S_cap, H]`` valid up to ``valid_len: [B]``."""
        bsz, s_cap, _ = header_embeds.shape
        num_slots = kv_k.shape[1]
        dev = header_embeds.device
        _, slot_commit, slot_row = _resolve_slot_routing(
            slot,
            commit,
            batch_size=bsz,
            num_slots=num_slots,
        )
        idx = torch.arange(s_cap, device=dev, dtype=torch.int64)
        vlen = valid_len.view(bsz, 1)
        positions = idx.unsqueeze(0).clamp(max=(vlen - 1).clamp(min=0))
        q_idx = idx.view(1, s_cap, 1)
        k_idx = idx.view(1, 1, s_cap)
        # Rows q < valid_len attend causally to k <= q; padded rows q >= valid_len attend to k == 0 so softmax stays finite.
        causal_valid = (q_idx < vlen.unsqueeze(-1)) & (k_idx <= q_idx)
        fallback_pad = (q_idx >= vlen.unsqueeze(-1)) & (k_idx == 0)
        attn_mask = (causal_valid | fallback_pad).unsqueeze(1)

        hidden = header_embeds
        valid_k_mask = (idx.unsqueeze(0) < vlen).view(bsz, 1, s_cap, 1)
        commit_4d = slot_commit.view(num_slots, 1, 1, 1)
        for layer_idx, layer in enumerate(self.model.layers):
            attn_out, k_out, v_out = layer.self_attn.prefill(
                layer.input_layernorm(hidden),
                positions,
                inv_freq,
                attn_mask,
            )
            hidden = hidden + attn_out
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
            k_clean = torch.where(valid_k_mask, k_out, torch.zeros_like(k_out)).index_select(0, slot_row)
            v_clean = torch.where(valid_k_mask, v_out, torch.zeros_like(v_out)).index_select(0, slot_row)
            kv_k[layer_idx, :, :, :s_cap, :].copy_(
                torch.where(commit_4d, k_clean, kv_k[layer_idx, :, :, :s_cap, :])
            )
            kv_v[layer_idx, :, :, :s_cap, :].copy_(
                torch.where(commit_4d, v_clean, kv_v[layer_idx, :, :, :s_cap, :])
            )
        return self.model.norm(hidden)

    def decode_step(
        self,
        step_embed: Tensor,
        pos: Tensor,
        inv_freq: Tensor,
        kv_k: Tensor,
        kv_v: Tensor,
        commit: Tensor,
        *,
        slot: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run one Talker step across ``B`` batch rows at ``pos: [B]``, updating ``kv_{k,v}`` for committing slots."""
        bsz = step_embed.shape[0]
        num_slots = kv_k.shape[1]
        max_ctx = kv_k.shape[3]
        slot_c, slot_commit, slot_row = _resolve_slot_routing(
            slot,
            commit,
            batch_size=bsz,
            num_slots=num_slots,
        )
        idx = torch.arange(max_ctx, device=step_embed.device, dtype=torch.int64)
        pos_clamped = pos.view(bsz, 1).clamp(0, max_ctx - 1)
        attn_mask = (idx.unsqueeze(0) <= pos_clamped).view(bsz, 1, 1, max_ctx)
        hidden = step_embed
        for layer_idx, layer in enumerate(self.model.layers):
            attn_out = layer.self_attn.decode_one(
                layer.input_layernorm(hidden),
                pos,
                inv_freq,
                kv_k[layer_idx],
                kv_v[layer_idx],
                attn_mask,
                commit,
                slot=slot_c,
                slot_commit=slot_commit,
                slot_row=slot_row,
            )
            hidden = hidden + attn_out
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        normed = self.model.norm(hidden)
        logits = self.codec_head(normed[:, 0, :])
        return normed, logits


class MTPTimeAttention(nn.Module):
    def __init__(self, cfg: TemporalMTPConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.attention_gate = cfg.attention_gate
        q_w = self.num_heads * self.head_dim
        kv_w = self.num_kv_heads * self.head_dim
        self.q_width = q_w
        self.kv_width = kv_w
        self.qkvg = nn.Linear(self.dim, q_w + 2 * kv_w + (q_w if self.attention_gate else 0), bias=False)
        self.out = nn.Linear(q_w, self.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def _split_qkvg(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        bsz, seqlen, _ = x.shape
        if self.attention_gate:
            q, k, v, g = self.qkvg(x).split([self.q_width, self.kv_width, self.kv_width, self.q_width], dim=-1)
        else:
            q, k, v = self.qkvg(x).split([self.q_width, self.kv_width, self.kv_width], dim=-1)
            g = None
        q = self.q_norm(q.view(bsz, seqlen, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(bsz, seqlen, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v, g

    def prefill(
        self,
        x: Tensor,
        positions: Tensor,
        inv_freq: Tensor,
        attn_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seqlen, _ = x.shape
        q, k, v, g = self._split_qkvg(x)
        q = _apply_rope_interleaved_fp32(q, positions, inv_freq)
        k = _apply_rope_interleaved_fp32(k, positions, inv_freq)
        if self.num_kv_groups > 1:
            k_eff = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_eff = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_eff, v_eff = k, v
        res = F.scaled_dot_product_attention(q, k_eff, v_eff, attn_mask=attn_mask)
        res = res.transpose(1, 2).contiguous().view(bsz, seqlen, self.q_width)
        if g is not None:
            res = res * g.sigmoid()
        return self.out(res), k, v

    def decode_one(
        self,
        x: Tensor,
        pos: Tensor,
        inv_freq: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        attn_mask: Tensor,
        commit: Tensor,
        *,
        slot: Tensor | None = None,
        slot_commit: Tensor | None = None,
        slot_row: Tensor | None = None,
    ) -> Tensor:
        bsz = x.shape[0]
        num_slots = k_cache.shape[0]
        cache_cap = k_cache.shape[2]
        if slot_commit is None or slot_row is None:
            slot_c, slot_commit, slot_row = _resolve_slot_routing(
                slot,
                commit,
                batch_size=bsz,
                num_slots=num_slots,
            )
        elif slot is None:
            slot_c = torch.arange(bsz, device=x.device, dtype=torch.int64).clamp(0, num_slots - 1)
        else:
            slot_c = slot.long().view(bsz).clamp(0, num_slots - 1)

        q, k, v, g = self._split_qkvg(x)
        pos_2d = pos.view(bsz, 1).clamp(0, cache_cap - 1)
        q = _apply_rope_interleaved_fp32(q, pos_2d, inv_freq)
        k = _apply_rope_interleaved_fp32(k, pos_2d, inv_freq)

        slot_pos = pos_2d.squeeze(1).index_select(0, slot_row)
        scatter_idx = slot_pos.view(num_slots, 1, 1, 1).expand(num_slots, self.num_kv_heads, 1, self.head_dim)
        old_k = k_cache.gather(2, scatter_idx)
        old_v = v_cache.gather(2, scatter_idx)
        cand_k = k.index_select(0, slot_row)
        cand_v = v.index_select(0, slot_row)
        commit_4d = slot_commit.view(num_slots, 1, 1, 1)
        k_cache.scatter_(2, scatter_idx, torch.where(commit_4d, cand_k, old_k))
        v_cache.scatter_(2, scatter_idx, torch.where(commit_4d, cand_v, old_v))

        k_row = k_cache.index_select(0, slot_c)
        v_row = v_cache.index_select(0, slot_c)
        row_scatter = pos_2d.view(bsz, 1, 1, 1).expand(bsz, self.num_kv_heads, 1, self.head_dim)
        k_row.scatter_(2, row_scatter, k)
        v_row.scatter_(2, row_scatter, v)
        if self.num_kv_groups > 1:
            k_eff = k_row.repeat_interleave(self.num_kv_groups, dim=1)
            v_eff = v_row.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_eff, v_eff = k_row, v_row
        res = F.scaled_dot_product_attention(q, k_eff, v_eff, attn_mask=attn_mask)
        res = res.transpose(1, 2).contiguous().view(bsz, 1, self.q_width)
        if g is not None:
            res = res * g.sigmoid()
        return self.out(res)


class MTPCodebookLayer(nn.Module):
    def __init__(self, cfg: TemporalMTPConfig, *, has_final_norm: bool = True) -> None:
        super().__init__()
        self.residual_stream = cfg.residual_stream
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.e_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.h_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.merge = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = MTPTimeAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.gate = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.up = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps) if has_final_norm else None

    def _merge_stream(self, hidden: Tensor, e: Tensor, extra: Tensor | None) -> Tensor:
        if extra is not None:
            e = e + extra
        merged = self.merge(torch.cat((self.e_norm(e), self.h_norm(hidden)), dim=-1))
        return (hidden + merged) if self.residual_stream else merged

    def _post_ffn(self, h: Tensor) -> Tensor:
        ffn_in = self.ffn_norm(h)
        h = h + self.down(F.silu(self.gate(ffn_in)) * self.up(ffn_in))
        if (not self.residual_stream) and self.final_norm is not None:
            h = self.final_norm(h)
        return h


class PreparedTemporalCodebookMTP(nn.Module):
    """19-layer Temporal Codebook MTP matching ``mtp.*`` checkpoint layout."""

    def __init__(self, cfg: TemporalMTPConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.residual_stream = cfg.residual_stream
        self.hidden_projection = nn.Linear(cfg.backbone_dim, cfg.dim, bias=False)
        self.detail_projection = nn.Linear(cfg.backbone_dim, cfg.dim, bias=False)
        self.shared = nn.ModuleList([MTPCodebookLayer(cfg, has_final_norm=False) for _ in range(cfg.shared_layers)])
        self.residual = nn.ModuleList([MTPCodebookLayer(cfg, has_final_norm=True) for _ in range(cfg.num_residual)])
        self.heads = nn.ModuleList([nn.Linear(cfg.dim, cfg.vocab_size, bias=False) for _ in range(cfg.num_residual)])

    def prefill_prefix(
        self,
        talker_hidden: Tensor,
        valid_len: Tensor,
        inv_freq: Tensor,
        mtp_kv_k: Tensor,
        mtp_kv_v: Tensor,
        commit: Tensor,
        *,
        slot: Tensor | None = None,
    ) -> None:
        bsz, s_cap, _ = talker_hidden.shape
        num_slots = mtp_kv_k.shape[1]
        dev = talker_hidden.device
        _, slot_commit, slot_row = _resolve_slot_routing(
            slot,
            commit,
            batch_size=bsz,
            num_slots=num_slots,
        )
        idx = torch.arange(s_cap, device=dev, dtype=torch.int64)
        vlen = valid_len.view(bsz, 1)
        positions = idx.unsqueeze(0).clamp(max=(vlen - 1).clamp(min=0))
        q_idx = idx.view(1, s_cap, 1)
        k_idx = idx.view(1, 1, s_cap)
        causal_valid = (q_idx < vlen.unsqueeze(-1)) & (k_idx <= q_idx)
        fallback_pad = (q_idx >= vlen.unsqueeze(-1)) & (k_idx == 0)
        attn_mask = (causal_valid | fallback_pad).unsqueeze(1)
        valid_k_mask = (idx.unsqueeze(0) < vlen).view(bsz, 1, s_cap, 1)
        commit_4d = slot_commit.view(num_slots, 1, 1, 1)

        h = self.hidden_projection(talker_hidden)
        zero_e = torch.zeros_like(h)
        extra = self.detail_projection(torch.zeros_like(talker_hidden))

        all_layers = [*self.shared, *self.residual]
        for layer_idx, layer in enumerate(all_layers):
            h = layer._merge_stream(h, zero_e, extra if layer_idx == 0 else None)
            attn_out, k_out, v_out = layer.attn.prefill(
                layer.attn_norm(h),
                positions,
                inv_freq,
                attn_mask,
            )
            h = layer._post_ffn(h + attn_out)
            k_clean = torch.where(valid_k_mask, k_out, torch.zeros_like(k_out)).index_select(0, slot_row)
            v_clean = torch.where(valid_k_mask, v_out, torch.zeros_like(v_out)).index_select(0, slot_row)
            mtp_kv_k[layer_idx, :, :, :s_cap, :].copy_(
                torch.where(commit_4d, k_clean, mtp_kv_k[layer_idx, :, :, :s_cap, :])
            )
            mtp_kv_v[layer_idx, :, :, :s_cap, :].copy_(
                torch.where(commit_4d, v_clean, mtp_kv_v[layer_idx, :, :, :s_cap, :])
            )
            if mtp_kv_k.shape[3] > s_cap:
                mtp_kv_k[layer_idx, :, :, s_cap:, :].masked_fill_(commit_4d, 0)
                mtp_kv_v[layer_idx, :, :, s_cap:, :].masked_fill_(commit_4d, 0)

    def decode_frame(
        self,
        talker_hidden_step: Tensor,
        codec0: Tensor,
        detail: Tensor,
        mtp_plen: Tensor,
        mtp_len: Tensor,
        inv_freq: Tensor,
        cos_m1: Tensor,
        sin_m1: Tensor,
        mtp_kv_k: Tensor,
        mtp_kv_v: Tensor,
        *,
        temperature: Tensor,
        top_k: int,
        seed_i64: Tensor,
        step_i64: Tensor,
        keep_recent_frames: int,
        commit: Tensor,
        slot: Tensor | None = None,
    ) -> Tensor:
        """Predict 15 residual RVQ codes across ``B`` rows and maintain per-slot 32-frame windows."""
        bsz = talker_hidden_step.shape[0]
        num_slots = mtp_kv_k.shape[1]
        cache_cap = mtp_kv_k.shape[3]
        dev = talker_hidden_step.device
        slot_c, slot_commit, slot_row = _resolve_slot_routing(
            slot,
            commit,
            batch_size=bsz,
            num_slots=num_slots,
        )
        write_pos = mtp_len.index_select(0, slot_c).clamp(0, cache_cap - 1)
        idx = torch.arange(cache_cap, device=dev, dtype=torch.int64)
        attn_mask = (idx.unsqueeze(0) <= write_pos.unsqueeze(1)).view(bsz, 1, 1, cache_cap)

        h = self.hidden_projection(talker_hidden_step)  # [B, 1, dim]
        extra = self.detail_projection(detail)
        c0_2d = codec0.view(bsz, 1).clamp(0, self.cfg.vocab_size - 1)
        codes: list[Tensor] = [c0_2d]

        layer_cursor = 0
        for s_idx, layer in enumerate(self.shared):
            e = layer.embedding(c0_2d)
            h = layer._merge_stream(h, e, extra if s_idx == 0 else None)
            attn_out = layer.attn.decode_one(
                layer.attn_norm(h),
                write_pos,
                inv_freq,
                mtp_kv_k[layer_cursor],
                mtp_kv_v[layer_cursor],
                attn_mask,
                commit,
                slot=slot_c,
                slot_commit=slot_commit,
                slot_row=slot_row,
            )
            h = layer._post_ffn(h + attn_out)
            layer_cursor += 1

        k_eff = min(int(top_k), self.cfg.vocab_size)
        temp_clamped = temperature.float().clamp(min=1e-5).view(bsz, 1, 1)
        use_greedy = (temperature.float() <= 0.0).view(bsz, 1)
        seed_1d = seed_i64.view(bsz)
        step_1d = step_i64.view(bsz)

        for r_idx, (layer, head) in enumerate(zip(self.residual, self.heads)):
            e = layer.embedding(codes[-1])
            h = layer._merge_stream(h, e, None)
            attn_out = layer.attn.decode_one(
                layer.attn_norm(h),
                write_pos,
                inv_freq,
                mtp_kv_k[layer_cursor],
                mtp_kv_v[layer_cursor],
                attn_mask,
                commit,
                slot=slot_c,
                slot_commit=slot_commit,
                slot_row=slot_row,
            )
            h = layer._post_ffn(h + attn_out)
            layer_cursor += 1

            head_in = layer.final_norm(h) if (self.residual_stream and layer.final_norm is not None) else h
            logits = head(head_in).float()  # [B, 1, vocab_size]
            greedy = logits.argmax(dim=-1)  # [B, 1]
            vals, top_idx = torch.topk(logits, k_eff, dim=-1)
            probs = F.softmax(vals / temp_clamped, dim=-1)
            cdf = probs.cumsum(dim=-1)
            u = _splitmix64_uniform(seed_1d, step_1d, r_idx).view(bsz, 1, 1)
            pick = (cdf < u).to(torch.int64).sum(dim=-1, keepdim=True).clamp(0, k_eff - 1)
            sampled = top_idx.gather(-1, pick).squeeze(-1)  # [B, 1]
            chosen = torch.where(use_greedy, greedy, sampled)
            codes.append(chosen)

        # Slide each committing slot's recent MTP temporal KV window when slot_next_len > mtp_plen + keep_recent_frames.
        slot_write_pos = mtp_len.clamp(0, cache_cap - 1)
        slot_next_len = slot_write_pos + 1
        need_compact = slot_commit & (keep_recent_frames > 0) & (slot_next_len > (mtp_plen + keep_recent_frames))
        shifted_idx = (idx + 1).clamp(max=cache_cap - 1)
        shifted_k = _rotate_keys_interleaved_minus1_fp32(
            mtp_kv_k.index_select(3, shifted_idx),
            cos_m1,
            sin_m1,
        )
        shifted_v = mtp_kv_v.index_select(3, shifted_idx)

        idx_row = idx.view(1, cache_cap)
        plen_col = mtp_plen.view(num_slots, 1)
        in_prefix = (idx_row < plen_col).view(1, num_slots, 1, cache_cap, 1)
        in_window = ((idx_row >= plen_col) & (idx_row < (plen_col + keep_recent_frames))).view(
            1, num_slots, 1, cache_cap, 1
        )
        compacted_k = torch.where(in_prefix, mtp_kv_k, torch.where(in_window, shifted_k, torch.zeros_like(mtp_kv_k)))
        compacted_v = torch.where(in_prefix, mtp_kv_v, torch.where(in_window, shifted_v, torch.zeros_like(mtp_kv_v)))

        compact_5d = need_compact.view(1, num_slots, 1, 1, 1)
        mtp_kv_k.copy_(torch.where(compact_5d, compacted_k, mtp_kv_k))
        mtp_kv_v.copy_(torch.where(compact_5d, compacted_v, mtp_kv_v))
        updated_len = torch.where(need_compact, mtp_plen + keep_recent_frames, slot_next_len)
        mtp_len.copy_(torch.where(slot_commit, updated_len, mtp_len))

        return torch.stack(codes, dim=-1)  # [B, 1, 16]


class PreparedFeedbackRouter(nn.Module):
    """15 residual acoustic codebook embedding tables matching ``feedback.*``."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_residual: int,
        feedback_codebooks: int = 16,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(vocab_size, hidden_size) for _ in range(num_residual)])
        self.feedback_codebooks = feedback_codebooks

    def forward(self, codes: Tensor) -> tuple[Tensor, Tensor]:
        main = torch.zeros(
            (*codes.shape[:2], self.embeddings[0].embedding_dim),
            device=codes.device,
            dtype=self.embeddings[0].weight.dtype,
        )
        detail = torch.zeros_like(main)
        for k, emb in enumerate(self.embeddings, start=1):
            e = emb(codes[..., k])
            if k < self.feedback_codebooks:
                main = main + e
            else:
                detail = detail + e
        return main, detail


class SnakeBeta(nn.Module):
    """Periodic ``SnakeBeta`` activation ``x + (1 / (exp(beta) + 1e-9)) * sin^2(exp(alpha) * x)``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor) -> Tensor:
        a = self.alpha.unsqueeze(0).unsqueeze(-1).exp()
        b = self.beta.unsqueeze(0).unsqueeze(-1).exp()
        return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).square()


class CausalConvNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        dilation: int = 1,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
        )
        eff_k = (kernel_size - 1) * dilation + 1
        self.padding = eff_k - stride

    def forward_stream(
        self,
        x: Tensor,
        state: Tensor,
        commit: Tensor,
        *,
        slot_c: Tensor | None = None,
        slot_commit: Tensor | None = None,
        slot_row: Tensor | None = None,
    ) -> Tensor:
        if self.padding <= 0:
            return self.conv(x)
        row_state = state if slot_c is None else state.index_select(0, slot_c)
        full = torch.cat((row_state, x), dim=-1)
        out = self.conv(full)
        new_state = full[..., -self.padding :]
        if slot_commit is None or slot_row is None:
            state.copy_(torch.where(commit.view(-1, 1, 1), new_state, state))
        else:
            cand_state = new_state.index_select(0, slot_row)
            state.copy_(torch.where(slot_commit.view(state.shape[0], 1, 1), cand_state, state))
        return out


class CausalTransConvNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride)
        self.right_pad = int(kernel_size - stride)

    def forward_stream(
        self,
        x: Tensor,
        overlap_state: Tensor | None,
        commit: Tensor,
        *,
        slot_c: Tensor | None = None,
        slot_commit: Tensor | None = None,
        slot_row: Tensor | None = None,
    ) -> Tensor:
        raw = self.conv(x)
        rp = self.right_pad
        if rp > 0 and overlap_state is not None:
            row_overlap = overlap_state if slot_c is None else overlap_state.index_select(0, slot_c)
            head = raw[..., :rp] + row_overlap
            body = raw[..., rp:-rp]
            out = torch.cat((head, body), dim=-1)
            new_overlap = raw[..., -rp:].clone()
            if self.conv.bias is not None:
                new_overlap = new_overlap - self.conv.bias.view(1, -1, 1)
            if slot_commit is None or slot_row is None:
                overlap_state.copy_(torch.where(commit.view(-1, 1, 1), new_overlap, overlap_state))
            else:
                cand_overlap = new_overlap.index_select(0, slot_row)
                overlap_state.copy_(
                    torch.where(slot_commit.view(overlap_state.shape[0], 1, 1), cand_overlap, overlap_state)
                )
            return out
        return raw


class Code2WavConvNeXtBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = CausalConvNet(dim, dim, kernel_size=7, groups=dim, dilation=1)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward_stream(
        self,
        x: Tensor,
        conv_state: Tensor,
        commit: Tensor,
        *,
        slot_c: Tensor | None = None,
        slot_commit: Tensor | None = None,
        slot_row: Tensor | None = None,
    ) -> Tensor:
        inp = x
        h = self.dwconv.forward_stream(
            x,
            conv_state,
            commit,
            slot_c=slot_c,
            slot_commit=slot_commit,
            slot_row=slot_row,
        )
        h = h.permute(0, 2, 1)
        h = self.norm(h)
        h = F.gelu(self.pwconv1(h))
        h = self.gamma * self.pwconv2(h)
        return inp + h.permute(0, 2, 1)


class Code2WavResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConvNet(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConvNet(dim, dim, kernel_size=1)

    def forward_stream(
        self,
        x: Tensor,
        conv_state: Tensor,
        commit: Tensor,
        *,
        slot_c: Tensor | None = None,
        slot_commit: Tensor | None = None,
        slot_row: Tensor | None = None,
    ) -> Tensor:
        res = x
        h = self.act1(x)
        h = self.conv1.forward_stream(
            h,
            conv_state,
            commit,
            slot_c=slot_c,
            slot_commit=slot_commit,
            slot_row=slot_row,
        )
        h = self.act2(h)
        h = self.conv2.forward_stream(
            h,
            conv_state,
            commit,
            slot_c=slot_c,
            slot_commit=slot_commit,
            slot_row=slot_row,
        )
        return res + h


class Code2WavDecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int) -> None:
        super().__init__()
        self.block = nn.ModuleList(
            [
                SnakeBeta(in_dim),
                CausalTransConvNet(in_dim, out_dim, 2 * upsample_rate, upsample_rate),
                Code2WavResidualUnit(out_dim, 1),
                Code2WavResidualUnit(out_dim, 3),
                Code2WavResidualUnit(out_dim, 9),
            ]
        )


class Code2WavLayerScale(nn.Module):
    def __init__(self, channels: int, initial_scale: float = 0.01) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels,), initial_scale))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * x


class Code2WavSelfAttention(nn.Module):
    def __init__(self, cfg: Code2WavDecoderConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)


class Code2WavTransformerLayer(nn.Module):
    def __init__(self, cfg: Code2WavDecoderConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Code2WavSelfAttention(cfg)
        self.self_attn_layer_scale = Code2WavLayerScale(cfg.hidden_size)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = TalkerMLP(cfg.hidden_size, cfg.intermediate_size)
        self.mlp_layer_scale = Code2WavLayerScale(cfg.hidden_size)


class Code2WavPreTransformer(nn.Module):
    def __init__(self, cfg: Code2WavDecoderConfig) -> None:
        super().__init__()
        self.input_proj = nn.Linear(cfg.latent_dim, cfg.hidden_size, bias=True)
        self.layers = nn.ModuleList([Code2WavTransformerLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.output_proj = nn.Linear(cfg.hidden_size, cfg.latent_dim, bias=True)


@dataclass
class Code2WavStaticState:
    """Persistent GPU buffers for 1-frame causal Code2Wav streaming."""

    kv_k: Tensor
    kv_v: Tensor
    conv_states: tuple[Tensor, ...]
    transconv_states: tuple[Tensor, ...]
    frame_index: Tensor

    def zero_(self) -> None:
        self.kv_k.zero_()
        self.kv_v.zero_()
        for buf in self.conv_states:
            buf.zero_()
        for buf in self.transconv_states:
            buf.zero_()
        self.frame_index.zero_()

    def tensors(self) -> tuple[Tensor, ...]:
        return (self.kv_k, self.kv_v, *self.conv_states, *self.transconv_states, self.frame_index)


class PreparedCode2WavDecoder(nn.Module):
    """Causal 1-frame FP32 Code2Wav vocoder matching ``speech_decoder.*``."""

    def __init__(self, cfg: Code2WavDecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        vq_dim = cfg.codebook_dim // 2
        self.rvq_first_codebook = nn.Parameter(torch.zeros(cfg.codebook_size, vq_dim), requires_grad=False)
        self.rvq_first_out = nn.Conv1d(vq_dim, cfg.codebook_dim, kernel_size=1, bias=False)
        self.rvq_rest_codebooks = nn.Parameter(
            torch.zeros(cfg.num_quantizers - 1, cfg.codebook_size, vq_dim),
            requires_grad=False,
        )
        self.rvq_rest_out = nn.Conv1d(vq_dim, cfg.codebook_dim, kernel_size=1, bias=False)

        self.pre_conv = CausalConvNet(cfg.codebook_dim, cfg.latent_dim, kernel_size=3)
        self.pre_transformer = Code2WavPreTransformer(cfg)

        self.upsample = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        CausalTransConvNet(cfg.latent_dim, cfg.latent_dim, factor, factor),
                        Code2WavConvNeXtBlock(cfg.latent_dim),
                    ]
                )
                for factor in cfg.upsampling_ratios
            ]
        )

        dec_blocks: list[nn.Module] = [CausalConvNet(cfg.latent_dim, cfg.decoder_dim, kernel_size=7)]
        for i, rate in enumerate(cfg.upsample_rates):
            in_dim = cfg.decoder_dim // (2**i)
            out_dim = cfg.decoder_dim // (2 ** (i + 1))
            dec_blocks.append(Code2WavDecoderBlock(in_dim, out_dim, rate))
        final_dim = cfg.decoder_dim // (2 ** len(cfg.upsample_rates))
        dec_blocks.append(SnakeBeta(final_dim))
        dec_blocks.append(CausalConvNet(final_dim, 1, kernel_size=7))
        self.decoder = nn.ModuleList(dec_blocks)

    def allocate_state(self, device: torch.device, batch_size: int = 1) -> Code2WavStaticState:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"Code2Wav batch_size must be a positive integer, got {batch_size!r}")
        cfg = self.cfg
        win = cfg.sliding_window
        dt = torch.float32
        kv_k = torch.zeros(
            (cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, win, cfg.head_dim),
            device=device,
            dtype=dt,
        )
        kv_v = torch.zeros(
            (cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, win, cfg.head_dim),
            device=device,
            dtype=dt,
        )

        conv_list: list[Tensor] = [
            torch.zeros((batch_size, cfg.codebook_dim, self.pre_conv.padding), device=device, dtype=dt),
        ]
        for up_pair in self.upsample:
            convnext: Code2WavConvNeXtBlock = up_pair[1]  # type: ignore[assignment]
            conv_list.append(torch.zeros((batch_size, cfg.latent_dim, convnext.dwconv.padding), device=device, dtype=dt))
        first_dec: CausalConvNet = self.decoder[0]  # type: ignore[assignment]
        conv_list.append(torch.zeros((batch_size, cfg.latent_dim, first_dec.padding), device=device, dtype=dt))

        trans_list: list[Tensor] = []
        num_stages = len(cfg.upsample_rates)
        for stage_idx in range(num_stages):
            blk: Code2WavDecoderBlock = self.decoder[1 + stage_idx]  # type: ignore[assignment]
            out_dim = cfg.decoder_dim // (2 ** (stage_idx + 1))
            trans: CausalTransConvNet = blk.block[1]  # type: ignore[assignment]
            trans_list.append(torch.zeros((batch_size, out_dim, trans.right_pad), device=device, dtype=dt))
            for ru_idx in range(3):
                ru: Code2WavResidualUnit = blk.block[2 + ru_idx]  # type: ignore[assignment]
                conv_list.append(torch.zeros((batch_size, out_dim, ru.conv1.padding), device=device, dtype=dt))

        final_dim = cfg.decoder_dim // (2**num_stages)
        last_dec: CausalConvNet = self.decoder[1 + num_stages + 1]  # type: ignore[assignment]
        conv_list.append(torch.zeros((batch_size, final_dim, last_dec.padding), device=device, dtype=dt))

        return Code2WavStaticState(
            kv_k=kv_k,
            kv_v=kv_v,
            conv_states=tuple(conv_list),
            transconv_states=tuple(trans_list),
            frame_index=torch.zeros(batch_size, device=device, dtype=torch.int64),
        )

    def decode_frame(
        self,
        codes_step: Tensor,
        state: Code2WavStaticState,
        inv_freq: Tensor,
        commit: Tensor,
        *,
        slot: Tensor | None = None,
    ) -> Tensor:
        """Causally decode acoustic frames ``codes_step: [B, 16]`` -> ``[B, 1, 1920]`` FP32 PCM."""
        cfg = self.cfg
        bsz = codes_step.shape[0]
        num_slots = state.frame_index.shape[0]
        slot_c, slot_commit, slot_row = _resolve_slot_routing(
            slot,
            commit,
            batch_size=bsz,
            num_slots=num_slots,
        )
        codes_clamped = codes_step.long().clamp(0, cfg.codebook_size - 1)  # [B, Q]
        stream_kw = {"slot_c": slot_c, "slot_commit": slot_commit, "slot_row": slot_row}

        with _cpu_safe_conv_flags(codes_step.device):
            c0 = F.embedding(codes_clamped[:, 0:1], self.rvq_first_codebook).transpose(1, 2)  # [B, vq_dim, 1]
            q_first = self.rvq_first_out(c0)
            q_rest_sum = torch.zeros_like(c0)
            for q_idx in range(cfg.num_quantizers - 1):
                q_rest_sum = q_rest_sum + F.embedding(
                    codes_clamped[:, q_idx + 1 : q_idx + 2],
                    self.rvq_rest_codebooks[q_idx],
                ).transpose(1, 2)
            hidden = q_first + self.rvq_rest_out(q_rest_sum)  # [B, codebook_dim, 1]

            conv_cursor = 0
            hidden = self.pre_conv.forward_stream(hidden, state.conv_states[conv_cursor], commit, **stream_kw)
            conv_cursor += 1
            hidden = hidden.transpose(1, 2)  # [B, 1, latent_dim]

            pt = self.pre_transformer
            hidden = pt.input_proj(hidden)
            row_frame_idx = state.frame_index.index_select(0, slot_c)
            pos_2d = row_frame_idx.view(bsz, 1)

            win = cfg.sliding_window
            valid_count = (row_frame_idx + 1).clamp(min=1, max=win)
            win_idx = torch.arange(win, device=hidden.device, dtype=torch.int64)
            attn_mask = (win_idx.unsqueeze(0) >= (win - valid_count).unsqueeze(1)).view(bsz, 1, 1, win)
            commit_4d = slot_commit.view(num_slots, 1, 1, 1)

            for layer_idx, layer in enumerate(pt.layers):
                residual = hidden
                h_norm = layer.input_layernorm(hidden)
                attn = layer.self_attn
                q = attn.q_proj(h_norm).view(bsz, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(h_norm).view(bsz, 1, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                v = attn.v_proj(h_norm).view(bsz, 1, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
                q = _apply_rope_half_fp32(q, pos_2d, inv_freq)
                k = _apply_rope_half_fp32(k, pos_2d, inv_freq)

                row_kv_k = state.kv_k[layer_idx].index_select(0, slot_c)
                row_kv_v = state.kv_v[layer_idx].index_select(0, slot_c)
                k_shifted = torch.cat((row_kv_k[:, :, 1:, :], k), dim=2)
                v_shifted = torch.cat((row_kv_v[:, :, 1:, :], v), dim=2)
                cand_k = k_shifted.index_select(0, slot_row)
                cand_v = v_shifted.index_select(0, slot_row)
                state.kv_k[layer_idx].copy_(torch.where(commit_4d, cand_k, state.kv_k[layer_idx]))
                state.kv_v[layer_idx].copy_(torch.where(commit_4d, cand_v, state.kv_v[layer_idx]))

                if attn.num_kv_groups > 1:
                    k_eff = k_shifted.repeat_interleave(attn.num_kv_groups, dim=1)
                    v_eff = v_shifted.repeat_interleave(attn.num_kv_groups, dim=1)
                else:
                    k_eff, v_eff = k_shifted, v_shifted

                attn_out = F.scaled_dot_product_attention(q, k_eff, v_eff, attn_mask=attn_mask)
                attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, 1, attn.num_heads * attn.head_dim)
                hidden = residual + layer.self_attn_layer_scale(attn.o_proj(attn_out))
                hidden = hidden + layer.mlp_layer_scale(layer.mlp(layer.post_attention_layernorm(hidden)))

            hidden = pt.output_proj(pt.norm(hidden)).permute(0, 2, 1)  # [B, latent_dim, 1]

            for up_pair in self.upsample:
                transconv: CausalTransConvNet = up_pair[0]  # type: ignore[assignment]
                convnext: Code2WavConvNeXtBlock = up_pair[1]  # type: ignore[assignment]
                hidden = transconv.forward_stream(hidden, None, commit)
                hidden = convnext.forward_stream(hidden, state.conv_states[conv_cursor], commit, **stream_kw)
                conv_cursor += 1

            first_dec: CausalConvNet = self.decoder[0]  # type: ignore[assignment]
            hidden = first_dec.forward_stream(hidden, state.conv_states[conv_cursor], commit, **stream_kw)
            conv_cursor += 1

            num_stages = len(cfg.upsample_rates)
            for stage_idx in range(num_stages):
                blk: Code2WavDecoderBlock = self.decoder[1 + stage_idx]  # type: ignore[assignment]
                act0: SnakeBeta = blk.block[0]  # type: ignore[assignment]
                trans: CausalTransConvNet = blk.block[1]  # type: ignore[assignment]
                hidden = act0(hidden)
                hidden = trans.forward_stream(hidden, state.transconv_states[stage_idx], commit, **stream_kw)
                for ru_idx in range(3):
                    ru: Code2WavResidualUnit = blk.block[2 + ru_idx]  # type: ignore[assignment]
                    hidden = ru.forward_stream(hidden, state.conv_states[conv_cursor], commit, **stream_kw)
                    conv_cursor += 1

            final_act: SnakeBeta = self.decoder[1 + num_stages]  # type: ignore[assignment]
            final_conv: CausalConvNet = self.decoder[1 + num_stages + 1]  # type: ignore[assignment]
            hidden = final_act(hidden)
            wav = final_conv.forward_stream(hidden, state.conv_states[conv_cursor], commit, **stream_kw)

        cand_frame_idx = (row_frame_idx + 1).index_select(0, slot_row)
        state.frame_index.copy_(torch.where(slot_commit, cand_frame_idx, state.frame_index))
        return wav.clamp(min=-1.0, max=1.0).float()


class PreparedLLaDA3LiveTalker(nn.Module):
    """Complete LLaDA3.0-Live Talker module hierarchy with streaming BF16 / MXFP8 weight loading."""

    def __init__(self, cfg: LLaDA3LiveTalkerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.talker = PreparedTalkerBackbone(cfg.talker)
        self.mtp = PreparedTemporalCodebookMTP(cfg.mtp)
        self.feedback = PreparedFeedbackRouter(
            vocab_size=cfg.mtp.vocab_size,
            hidden_size=cfg.talker.hidden_size,
            num_residual=cfg.mtp.num_residual,
            feedback_codebooks=cfg.feedback_codebooks,
        )
        self.speech_decoder = PreparedCode2WavDecoder(cfg.decoder)

    @classmethod
    def empty_on_meta(cls, cfg: LLaDA3LiveTalkerConfig) -> PreparedLLaDA3LiveTalker:
        with torch.device("meta"):
            return cls(cfg)

    def load_from_safetensors(
        self,
        safetensors_path: Path | str,
        *,
        device: torch.device,
        quantization: str = "bf16",
        allocate: Callable[..., Tensor] | None = None,
        native_dense_activations: bool = False,
    ) -> int:
        """Stream Talker, MTP, FeedbackRouter, and FP32 Code2Wav weights onto ``device``."""
        if quantization not in ("bf16", "mxfp8"):
            raise ValueError(f"Unsupported Talker quantization {quantization!r}; expected 'bf16' or 'mxfp8'")

        total_bytes = 0
        consumed: set[str] = set()

        with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
            all_keys = set(f.keys())

            def get_cpu(key: str) -> Tensor:
                if key not in all_keys:
                    raise KeyError(f"Missing Talker checkpoint tensor {key!r}")
                consumed.add(key)
                return f.get_tensor(key)

            # 1. Pre-normalize FP32 RVQ codebooks (epsilon = 1e-5 matching EuclideanCodebook).
            for unused_key in (
                "speech_decoder.quantizer.rvq_first.input_proj.weight",
                "speech_decoder.quantizer.rvq_rest.input_proj.weight",
            ):
                if unused_key in all_keys:
                    consumed.add(unused_key)

            u0 = get_cpu("speech_decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage").float().clamp(min=1e-5)
            e0 = get_cpu("speech_decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum").float()
            cb_first = _materialize_tensor(e0 / u0.unsqueeze(-1), dtype=torch.float32, device=device, allocate=allocate)
            self.speech_decoder.rvq_first_codebook = nn.Parameter(cb_first, requires_grad=False)
            total_bytes += cb_first.numel() * 4

            rest_cbs: list[Tensor] = []
            for q_idx in range(self.cfg.decoder.num_quantizers - 1):
                ui = get_cpu(
                    f"speech_decoder.quantizer.rvq_rest.vq.layers.{q_idx}._codebook.cluster_usage"
                ).float().clamp(min=1e-5)
                ei = get_cpu(f"speech_decoder.quantizer.rvq_rest.vq.layers.{q_idx}._codebook.embedding_sum").float()
                rest_cbs.append(ei / ui.unsqueeze(-1))
            cb_rest = _materialize_tensor(
                torch.stack(rest_cbs, dim=0),
                dtype=torch.float32,
                device=device,
                allocate=allocate,
            )
            self.speech_decoder.rvq_rest_codebooks = nn.Parameter(cb_rest, requires_grad=False)
            total_bytes += cb_rest.numel() * 4

            w_first_out = _materialize_tensor(
                get_cpu("speech_decoder.quantizer.rvq_first.output_proj.weight"),
                dtype=torch.float32,
                device=device,
                allocate=allocate,
            )
            self.speech_decoder.rvq_first_out.weight = nn.Parameter(w_first_out, requires_grad=False)
            total_bytes += w_first_out.numel() * 4

            w_rest_out = _materialize_tensor(
                get_cpu("speech_decoder.quantizer.rvq_rest.output_proj.weight"),
                dtype=torch.float32,
                device=device,
                allocate=allocate,
            )
            self.speech_decoder.rvq_rest_out.weight = nn.Parameter(w_rest_out, requires_grad=False)
            total_bytes += w_rest_out.numel() * 4

            # 2. Materialize remaining submodules without holding duplicate full-model copies.
            replacements: list[tuple[nn.Module, str, nn.Module]] = []
            for mod_path, mod in self.named_modules():
                if not mod_path:
                    continue
                in_speech_decoder = mod_path.startswith("speech_decoder")
                if in_speech_decoder and mod_path in (
                    "speech_decoder.rvq_first_out",
                    "speech_decoder.rvq_rest_out",
                ):
                    continue

                is_quant_target = (
                    quantization == "mxfp8"
                    and isinstance(mod, nn.Linear)
                    and (mod_path.startswith("talker") or mod_path.startswith("mtp"))
                )
                if is_quant_target:
                    w_cpu = get_cpu(f"{mod_path}.weight")
                    b_key = f"{mod_path}.bias"
                    b_cpu = get_cpu(b_key) if mod.bias is not None else None
                    mx_mod, nbytes = TalkerMxfp8Linear.from_weight_and_bias(
                        w_cpu,
                        b_cpu,
                        device=device,
                        allocate=allocate,
                        native_dense_activations=native_dense_activations,
                    )
                    total_bytes += nbytes
                    parent_path, _, attr_name = mod_path.rpartition(".")
                    parent = self.get_submodule(parent_path) if parent_path else self
                    replacements.append((parent, attr_name, mx_mod))
                    continue

                target_dtype = torch.float32 if in_speech_decoder else torch.bfloat16
                for param_name, param in list(mod.named_parameters(recurse=False)):
                    if mod_path == "speech_decoder" and param_name in ("rvq_first_codebook", "rvq_rest_codebooks"):
                        continue
                    ckpt_key = f"{mod_path}.{param_name}"
                    t_dev = _materialize_tensor(
                        get_cpu(ckpt_key),
                        dtype=target_dtype,
                        device=device,
                        allocate=allocate,
                    )
                    setattr(mod, param_name, nn.Parameter(t_dev, requires_grad=False))
                    total_bytes += t_dev.numel() * t_dev.element_size()

            for parent, attr_name, mx_mod in replacements:
                setattr(parent, attr_name, mx_mod)

            unconsumed = sorted(all_keys - consumed)
            if unconsumed:
                raise ValueError(f"Unconsumed Talker checkpoint tensors ({len(unconsumed)}): {unconsumed[:5]}")

        meta_left = [name for name, p in self.named_parameters() if p.is_meta]
        if meta_left:
            raise RuntimeError(f"Talker parameters left on meta device: {meta_left[:5]}")
        self.eval()
        return total_bytes

    def warm_mxfp8(self, device: torch.device, token_counts: tuple[int, ...] = (1, 160)) -> None:
        """Warm ``b12x`` MXFP8 GEMM kernels for all unique ``(num_tokens, in_features, out_features)`` shapes."""
        seen_shapes: set[tuple[int, int, int]] = set()
        for mod in self.modules():
            if isinstance(mod, TalkerMxfp8Linear):
                for m_rows in token_counts:
                    key = (m_rows, mod.in_features, mod.out_features)
                    if key in seen_shapes:
                        continue
                    seen_shapes.add(key)
                    dummy = torch.zeros((m_rows, mod.in_features), device=device, dtype=torch.bfloat16)
                    _ = mod(dummy)
