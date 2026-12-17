# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Causal Whisper-style 32-layer audio encoder for FishOmni (realtime1-mini-thinker).

Supports MXFP8 or BF16 linear weights, static CUDA-graph-capturable buckets
(100 / 500 / 3000 mel frames -> 13 / 65 / 390 audio tokens), and TP2 Rank-0-only
encoding with RoCE broadcast into Rank 1 AudioState arena.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from .config import (
    AUDIO_MEL_BINS,
    FishAudioEncoderConfig,
    fish_omni_output_tokens,
)


def _dequant_mxfp8(weight: torch.Tensor, scale_u8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize OCP MXFP8 (E4M3 + E8M0 block-32 scales) into dense BF16/FP16."""
    # E8M0 exponent bias = 127: scale = 2^(e8m0 - 127)
    exp = scale_u8.to(torch.int32) - 127
    scale = torch.ldexp(torch.ones(exp.shape, device=weight.device, dtype=torch.float32), exp)
    w_f32 = weight.to(torch.float32).view(weight.shape[0], -1, 32)
    return (w_f32 * scale.unsqueeze(-1)).reshape(weight.shape).to(dtype)


def _linear(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None, scale: torch.Tensor | None = None) -> torch.Tensor:
    if scale is not None:
        w = _dequant_mxfp8(w, scale, x.dtype)
    return F.linear(x, w, bias)


def _precompute_rope_cos_sin(max_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved complex RoPE tables [max_len, head_dim // 2] in fp32 (matches FishCausalAudioEncoder)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved complex RoPE to [B, H, T, D] tensor."""
    # x: [B, H, T, D] -> pairs (even, odd)
    x_f32 = x.float()
    x_even = x_f32[..., 0::2]
    x_odd = x_f32[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, D/2]
    s = sin.unsqueeze(0).unsqueeze(0)
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(x.dtype)


@dataclass
class FishAudioLayerWeights:
    self_attn_ln_weight: torch.Tensor
    self_attn_ln_bias: torch.Tensor
    q_weight: torch.Tensor
    q_bias: torch.Tensor
    q_scale: torch.Tensor | None
    k_weight: torch.Tensor
    k_bias: torch.Tensor
    k_scale: torch.Tensor | None
    v_weight: torch.Tensor
    v_bias: torch.Tensor
    v_scale: torch.Tensor | None
    out_weight: torch.Tensor
    out_bias: torch.Tensor
    out_scale: torch.Tensor | None
    final_ln_weight: torch.Tensor
    final_ln_bias: torch.Tensor
    fc1_weight: torch.Tensor
    fc1_bias: torch.Tensor
    fc1_scale: torch.Tensor | None
    fc2_weight: torch.Tensor
    fc2_bias: torch.Tensor
    fc2_scale: torch.Tensor | None


@dataclass
class FishAudioEncoderWeights:
    conv2d1_weight: torch.Tensor
    conv2d1_bias: torch.Tensor
    conv2d2_weight: torch.Tensor
    conv2d2_bias: torch.Tensor
    conv2d3_weight: torch.Tensor
    conv2d3_bias: torch.Tensor
    conv_out_weight: torch.Tensor
    layers: list[FishAudioLayerWeights]
    ln_post_weight: torch.Tensor
    ln_post_bias: torch.Tensor
    proj1_weight: torch.Tensor
    proj1_bias: torch.Tensor
    proj1_scale: torch.Tensor | None
    proj2_weight: torch.Tensor
    proj2_bias: torch.Tensor
    proj2_scale: torch.Tensor | None
    dtype: torch.dtype = torch.bfloat16

    @classmethod
    def from_state_dict(cls, sd: dict[str, torch.Tensor], config: FishAudioEncoderConfig, *, prefix: str = "audio_encoder.") -> "FishAudioEncoderWeights":
        def g(k: str) -> torch.Tensor:
            return sd[prefix + k]
        def g_opt(k: str) -> torch.Tensor | None:
            return sd.get(prefix + k)

        layers = []
        for i in range(config.encoder_layers):
            lp = f"layers.{i}."
            layers.append(FishAudioLayerWeights(
                self_attn_ln_weight=g(lp + "self_attn_layer_norm.weight"),
                self_attn_ln_bias=g(lp + "self_attn_layer_norm.bias"),
                q_weight=g(lp + "self_attn.q_proj.weight"),
                q_bias=g(lp + "self_attn.q_proj.bias"),
                q_scale=g_opt(lp + "self_attn.q_proj.weight_scale"),
                k_weight=g(lp + "self_attn.k_proj.weight"),
                k_bias=g(lp + "self_attn.k_proj.bias"),
                k_scale=g_opt(lp + "self_attn.k_proj.weight_scale"),
                v_weight=g(lp + "self_attn.v_proj.weight"),
                v_bias=g(lp + "self_attn.v_proj.bias"),
                v_scale=g_opt(lp + "self_attn.v_proj.weight_scale"),
                out_weight=g(lp + "self_attn.out_proj.weight"),
                out_bias=g(lp + "self_attn.out_proj.bias"),
                out_scale=g_opt(lp + "self_attn.out_proj.weight_scale"),
                final_ln_weight=g(lp + "final_layer_norm.weight"),
                final_ln_bias=g(lp + "final_layer_norm.bias"),
                fc1_weight=g(lp + "fc1.weight"),
                fc1_bias=g(lp + "fc1.bias"),
                fc1_scale=g_opt(lp + "fc1.weight_scale"),
                fc2_weight=g(lp + "fc2.weight"),
                fc2_bias=g(lp + "fc2.bias"),
                fc2_scale=g_opt(lp + "fc2.weight_scale"),
            ))
        return cls(
            conv2d1_weight=g("conv2d1.weight"),
            conv2d1_bias=g("conv2d1.bias"),
            conv2d2_weight=g("conv2d2.weight"),
            conv2d2_bias=g("conv2d2.bias"),
            conv2d3_weight=g("conv2d3.weight"),
            conv2d3_bias=g("conv2d3.bias"),
            conv_out_weight=g("conv_out.weight"),
            layers=layers,
            ln_post_weight=g("ln_post.weight"),
            ln_post_bias=g("ln_post.bias"),
            proj1_weight=g("proj1.weight"),
            proj1_bias=g("proj1.bias"),
            proj1_scale=g_opt("proj1.weight_scale"),
            proj2_weight=g("proj2.weight"),
            proj2_bias=g("proj2.bias"),
            proj2_scale=g_opt("proj2.weight_scale"),
            dtype=g("conv2d1.weight").dtype,
        )


class FishCausalAudioEncoder:
    """Static-shape CUDA-graph-compatible FishCausalAudioEncoder for one frame bucket."""

    def __init__(self, config: FishAudioEncoderConfig, weights: FishAudioEncoderWeights, frame_capacity: int):
        if frame_capacity <= 0 or frame_capacity % 100 != 0:
            raise ValueError(f"FishCausalAudioEncoder frame_capacity must be a positive multiple of 100, got {frame_capacity}")
        self.config = config
        self.weights = weights
        self.frame_capacity = frame_capacity
        self.num_blocks = frame_capacity // 100
        self.token_capacity = self.num_blocks * 13
        device = weights.conv2d1_weight.device
        self._rope_cos, self._rope_sin = _precompute_rope_cos_sin(
            self.token_capacity, config.head_dim, config.rope_theta, device
        )
        # Static past-only sliding-window attention mask [1, 1, T, T]: True = allowed
        idx = torch.arange(self.token_capacity, device=device)
        diff = idx[:, None] - idx[None, :]
        allowed = (diff >= -config.sliding_window_right) & (diff <= config.sliding_window_left)
        self._static_attn_mask = allowed.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T] bool

    def forward(self, mel_bf16: torch.Tensor, *, frame_count: torch.Tensor | None = None) -> torch.Tensor:
        """Encode mel [1, frame_capacity, 128] -> text-space embeddings [1, token_capacity, 2048]."""
        w = self.weights
        c = self.config
        if mel_bf16.ndim != 3 or mel_bf16.shape[1] != self.frame_capacity or mel_bf16.shape[2] != c.num_mel_bins:
            raise ValueError(f"expected [1, {self.frame_capacity}, {c.num_mel_bins}], got {tuple(mel_bf16.shape)}")

        # Chunk into [num_blocks, 1, 128, 100] (FishAudio processes 100-frame = 1.0s blocks independently in conv2d)
        # mel_bf16 is [1, T, 128] -> transpose to [1, 128, T] -> [num_blocks, 1, 128, 100]
        x = mel_bf16[0].transpose(0, 1).contiguous()  # [128, T]
        x = x.view(c.num_mel_bins, self.num_blocks, 100).permute(1, 0, 2).unsqueeze(1).contiguous()
        x = F.gelu(F.conv2d(x, w.conv2d1_weight, w.conv2d1_bias, stride=2, padding=1))
        x = F.gelu(F.conv2d(x, w.conv2d2_weight, w.conv2d2_bias, stride=2, padding=1))
        x = F.gelu(F.conv2d(x, w.conv2d3_weight, w.conv2d3_bias, stride=2, padding=1))
        # x: [num_blocks, 480, 16, 13] -> [num_blocks, 13, 480 * 16] -> [1, token_capacity, 7680]
        b, ch, freq, t_blk = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(1, b * t_blk, ch * freq)
        hidden = F.linear(x, w.conv_out_weight)  # [1, T_tok, 1280]

        if frame_count is not None:
            # Compute token count on-device (matching fish_omni_output_tokens)
            fc = frame_count.to(torch.int64).clamp(0, self.frame_capacity)
            leave = fc % 100
            f1 = (leave - 1).clamp_min(0) // 2 + 1
            f2 = (f1 - 1).clamp_min(0) // 2 + 1
            f3 = (f2 - 1).clamp_min(0) // 2 + 1
            rem = torch.where(leave == 0, torch.zeros_like(leave), f3)
            tok_count = (fc // 100) * 13 + rem
            tok_pos = torch.arange(self.token_capacity, device=hidden.device, dtype=torch.int64)
            tok_valid = tok_pos.unsqueeze(0) < tok_count.unsqueeze(1)  # [1, T_tok]
            # Key mask: invalid keys masked out (query self-masked safe via diagonal)
            attn_mask = self._static_attn_mask & tok_valid[:, None, None, :]
            # Ensure masked query rows still have at least 1 unmasked key (self) to avoid NaN softmax
            diag = torch.eye(self.token_capacity, device=hidden.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
            attn_mask = attn_mask | diag
        else:
            tok_valid = None
            attn_mask = self._static_attn_mask

        n_heads = c.encoder_attention_heads
        head_dim = c.head_dim
        scale = 1.0 / math.sqrt(head_dim)

        for layer in w.layers:
            residual = hidden
            h = F.layer_norm(hidden, (c.d_model,), layer.self_attn_ln_weight, layer.self_attn_ln_bias, c.layer_norm_eps)
            q = _linear(h, layer.q_weight, layer.q_bias, layer.q_scale).view(1, self.token_capacity, n_heads, head_dim).transpose(1, 2)
            k = _linear(h, layer.k_weight, layer.k_bias, layer.k_scale).view(1, self.token_capacity, n_heads, head_dim).transpose(1, 2)
            v = _linear(h, layer.v_weight, layer.v_bias, layer.v_scale).view(1, self.token_capacity, n_heads, head_dim).transpose(1, 2)
            q = _apply_interleaved_rope(q, self._rope_cos, self._rope_sin)
            k = _apply_interleaved_rope(k, self._rope_cos, self._rope_sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, self.token_capacity, c.d_model)
            hidden = residual + _linear(attn_out, layer.out_weight, layer.out_bias, layer.out_scale)

            residual = hidden
            h = F.layer_norm(hidden, (c.d_model,), layer.final_ln_weight, layer.final_ln_bias, c.layer_norm_eps)
            h = F.gelu(_linear(h, layer.fc1_weight, layer.fc1_bias, layer.fc1_scale))
            hidden = residual + _linear(h, layer.fc2_weight, layer.fc2_bias, layer.fc2_scale)

        hidden = F.layer_norm(hidden, (c.d_model,), w.ln_post_weight, w.ln_post_bias, c.layer_norm_eps)
        hidden = F.gelu(_linear(hidden, w.proj1_weight, w.proj1_bias, w.proj1_scale))
        out = _linear(hidden, w.proj2_weight, w.proj2_bias, w.proj2_scale)
        if tok_valid is not None:
            out = out.masked_fill(~tok_valid.unsqueeze(-1), 0.0)
        return out

    __call__ = forward


@dataclass(frozen=True)
class AudioGraphInputs:
    """Shared host-upload input buffers for captured GraphKind::Audio graphs."""

    audio_mel_features: torch.Tensor
    audio_num_frames: torch.Tensor
    audio_num_features: torch.Tensor
    audio_feature_offset: torch.Tensor
    audio_slot: torch.Tensor
    audio_generation: torch.Tensor

    @classmethod
    def allocate(cls, max_frames: int, device: torch.device | str, *, mel_bins: int = AUDIO_MEL_BINS) -> "AudioGraphInputs":
        return cls(
            audio_mel_features=torch.zeros((max_frames, mel_bins), dtype=torch.float32, device=device),
            audio_num_frames=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_num_features=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_feature_offset=torch.zeros((1,), dtype=torch.int32, device=device),
            audio_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            audio_generation=torch.zeros((1,), dtype=torch.int64, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedFishAudioGeneration:
    """Validate uploaded Mel frames, run FishCausalAudioEncoder on Rank 0, broadcast over TP, and publish."""

    def __init__(self, encoder: FishCausalAudioEncoder | None, inputs: AudioGraphInputs, state, completion, frame, sequence,
                 *, frame_capacity: int, hidden_size: int, reducer=None, reduce_buf=None):
        from ignition.components.vision_delivery import PreparedFeaturePublication
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.frame_capacity = frame_capacity
        self.token_capacity = (frame_capacity // 100) * 13
        self.hidden_size = hidden_size
        self.reducer = reducer
        self.reduce_buf = reduce_buf
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence, prefix="audio")

    def __call__(self):
        return self.forward()

    def forward(self):
        i, s = self.inputs, self.state
        r = s.requests
        capacity = self.frame_capacity
        token_capacity = self.token_capacity
        slot = i.audio_slot.long().clamp(0, r.capacity - 1)
        frames = i.audio_num_frames
        features = i.audio_num_features
        offset = i.audio_feature_offset
        fc = frames.to(torch.int64).clamp(0, capacity)
        leave = fc % 100
        f1 = (leave - 1).clamp_min(0) // 2 + 1
        f2 = (f1 - 1).clamp_min(0) // 2 + 1
        f3 = (f2 - 1).clamp_min(0) // 2 + 1
        expected_features = ((fc // 100) * 13 + torch.where(leave == 0, torch.zeros_like(leave), f3)).to(torch.int32)
        current = (i.audio_slot >= 0) & (i.audio_slot < r.capacity)
        current &= (i.audio_generation > 0) & (i.audio_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (frames > 0) & (frames <= capacity) & (features == expected_features)
        same_epoch = s.generation[slot] == i.audio_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=frames.device) < frames
        mel = i.audio_mel_features[:capacity]
        valid &= (~live[:, None] | torch.isfinite(mel)).all()
        errors = (~valid).to(torch.int32)
        if self.encoder is not None:
            safe_frames = torch.where(valid, frames, 0)
            safe_mel = torch.where(valid.view(1, 1) & live[:, None], mel, 0.0).to(self.encoder.weights.dtype).unsqueeze(0)
            local_out = self.encoder(safe_mel, frame_count=safe_frames)[0].contiguous()
        else:
            local_out = torch.zeros((token_capacity, self.hidden_size), dtype=torch.bfloat16, device=frames.device)
        if self.reducer is None:
            output = local_out
        else:
            self.reduce_buf.copy_(local_out)
            output = self.reducer(self.reduce_buf)
        live_features = torch.where(valid, features, 0)
        feature_live = torch.arange(token_capacity, device=frames.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(output, live_features, errors)
        return output, errors
