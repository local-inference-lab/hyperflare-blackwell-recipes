# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact stateful causal streaming 12 Hz Qwen3TTSTokenizerV2Decoder (1 frame -> 1920 f32 PCM samples)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen3TTSConfig


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _snake_beta(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    # x: [B, C, T], alpha/beta: [1, C, 1] pre-exponentiated inv_beta & alpha_exp
    xf = x.float()
    return (xf + beta * torch.sin(xf * alpha).pow(2)).to(x.dtype)


class StreamingCausalConv1d:
    """Exact stateful streaming causal Conv1d (stride=1) backed by a per-slot ring buffer."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, *, dilation: int = 1, groups: int = 1,
                 slots: int, device: torch.device):
        self.weight = weight
        self.bias = bias
        self.dilation = dilation
        self.groups = groups
        k = weight.shape[-1]
        self.pad = (k - 1) * dilation
        self.in_channels = weight.shape[1] * groups
        self.buf = (
            torch.zeros((slots, self.in_channels, self.pad), dtype=weight.dtype, device=device)
            if self.pad > 0
            else None
        )

    def reset(self, slot_ids: torch.Tensor) -> None:
        if self.buf is not None:
            self.buf.index_fill_(0, slot_ids, 0.0)

    def __call__(self, x: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, T]
        if self.buf is None:
            return F.conv1d(x, self.weight, self.bias, dilation=self.dilation, groups=self.groups)
        hist = self.buf.index_select(0, slot_ids)
        cat = torch.cat((hist, x), dim=-1)
        out = F.conv1d(cat, self.weight, self.bias, dilation=self.dilation, groups=self.groups)
        self.buf.index_copy_(0, slot_ids, cat[:, :, -self.pad :].contiguous())
        return out


class StreamingCausalTransConv1d:
    """Exact stateful streaming causal ConvTranspose1d (kernel_size in {s, 2*s}, stride=s)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, *, stride: int, slots: int, device: torch.device):
        self.weight = weight
        self.bias = bias.view(1, -1, 1)
        self.stride = stride
        self.overlap = weight.shape[-1] - stride
        out_channels = weight.shape[1]
        self.tail = (
            torch.zeros((slots, out_channels, self.overlap), dtype=weight.dtype, device=device)
            if self.overlap > 0
            else None
        )

    def reset(self, slot_ids: torch.Tensor) -> None:
        if self.tail is not None:
            self.tail.index_fill_(0, slot_ids, 0.0)

    def __call__(self, x: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        # x: [B, C_in, T] -> [B, C_out, T * stride]
        t_out = x.shape[-1] * self.stride
        y = F.conv_transpose1d(x, self.weight, bias=None, stride=self.stride)
        if self.tail is not None:
            prev = self.tail.index_select(0, slot_ids)
            head = y[:, :, : t_out].clone()
            head[:, :, : self.overlap] = head[:, :, : self.overlap] + prev
            self.tail.index_copy_(0, slot_ids, y[:, :, t_out:].contiguous())
            return head + self.bias
        return y + self.bias


class StreamingVocoder12Hz(nn.Module):
    """Exact stateful single-frame (80 ms -> 1920 samples @ 24 kHz) Qwen3-TTS 12 Hz decoder."""

    def __init__(self, cfg: Qwen3TTSConfig, state_dict: dict[str, torch.Tensor], *, slots: int, device: torch.device):
        super().__init__()
        dc = cfg.speech_decoder
        self.slots = slots
        self.num_quantizers = int(dc["num_quantizers"])  # 16
        self.num_layers = int(dc["num_hidden_layers"])  # 8
        self.num_heads = int(dc["num_attention_heads"])  # 16
        self.head_dim = int(dc["head_dim"])  # 64
        self.window = int(dc["sliding_window"])  # 72
        self.eps = float(dc["rms_norm_eps"])  # 1e-5
        self.rope_theta = float(dc["rope_theta"])  # 10000.0
        self.upsample_rates = tuple(int(r) for r in dc["upsample_rates"])  # (8, 5, 4, 3)
        self.upsampling_ratios = tuple(int(r) for r in dc["upsampling_ratios"])  # (2, 2)
        dtype = torch.float32  # 457 MB decoder in FP32 guarantees crisp vocoder audio with zero BF16 hiss

        def get(name: str) -> torch.Tensor:
            return state_dict[f"decoder.{name}"].to(device=device, dtype=dtype)

        # 1. Pre-normalize RVQ codebooks + fold output_proj -> single [16, 2048, 512] table
        tables = []
        proj0 = get("quantizer.rvq_first.output_proj.weight").squeeze(-1)  # [512, 256]
        emb_sum = get("quantizer.rvq_first.vq.layers.0._codebook.embedding_sum")
        usage = get("quantizer.rvq_first.vq.layers.0._codebook.cluster_usage").clamp(min=1e-5)
        tables.append((emb_sum / usage[:, None]) @ proj0.T)

        proj_rest = get("quantizer.rvq_rest.output_proj.weight").squeeze(-1)  # [512, 256]
        for i in range(self.num_quantizers - 1):
            emb_sum = get(f"quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum")
            usage = get(f"quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage").clamp(min=1e-5)
            tables.append((emb_sum / usage[:, None]) @ proj_rest.T)
        self.register_buffer("rvq_tables", torch.stack(tables, dim=0).contiguous())  # [16, 2048, 512]
        self.register_buffer("q_offsets", torch.arange(self.num_quantizers, device=device, dtype=torch.int64) * 2048)

        # 2. Pre-conv + 8-layer sliding-window pre_transformer
        self.stateful_ops: list = []

        def mk_conv(prefix: str, dilation: int = 1, groups: int = 1) -> StreamingCausalConv1d:
            op = StreamingCausalConv1d(
                get(f"{prefix}.conv.weight"), get(f"{prefix}.conv.bias"),
                dilation=dilation, groups=groups, slots=slots, device=device,
            )
            self.stateful_ops.append(op)
            return op

        def mk_tconv(prefix: str, stride: int) -> StreamingCausalTransConv1d:
            op = StreamingCausalTransConv1d(
                get(f"{prefix}.conv.weight"), get(f"{prefix}.conv.bias"),
                stride=stride, slots=slots, device=device,
            )
            self.stateful_ops.append(op)
            return op

        self.pre_conv = mk_conv("pre_conv", dilation=1)
        self.pt_in_w = get("pre_transformer.input_proj.weight")
        self.pt_in_b = get("pre_transformer.input_proj.bias")
        self.pt_out_w = get("pre_transformer.output_proj.weight")
        self.pt_out_b = get("pre_transformer.output_proj.bias")
        self.pt_norm_w = get("pre_transformer.norm.weight")

        self.pt_layers = []
        for i in range(self.num_layers):
            lp = f"pre_transformer.layers.{i}"
            self.pt_layers.append({
                "in_ln": get(f"{lp}.input_layernorm.weight"),
                "q": get(f"{lp}.self_attn.q_proj.weight"),
                "k": get(f"{lp}.self_attn.k_proj.weight"),
                "v": get(f"{lp}.self_attn.v_proj.weight"),
                "o": get(f"{lp}.self_attn.o_proj.weight"),
                "attn_scale": get(f"{lp}.self_attn_layer_scale.scale"),
                "post_ln": get(f"{lp}.post_attention_layernorm.weight"),
                "gate": get(f"{lp}.mlp.gate_proj.weight"),
                "up": get(f"{lp}.mlp.up_proj.weight"),
                "down": get(f"{lp}.mlp.down_proj.weight"),
                "mlp_scale": get(f"{lp}.mlp_layer_scale.scale"),
            })

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)
        self.register_buffer("window_range", torch.arange(self.window, device=device, dtype=torch.int64))
        self.register_buffer("pt_k_cache", torch.zeros((self.num_layers, slots * self.window, self.num_heads, self.head_dim), dtype=dtype, device=device))
        self.register_buffer("pt_v_cache", torch.zeros((self.num_layers, slots * self.window, self.num_heads, self.head_dim), dtype=dtype, device=device))
        self.register_buffer("pt_step", torch.zeros((slots,), dtype=torch.int64, device=device))

        # 3. Upsample stages (2x ConvTranspose + ConvNeXt)
        self.upsample_stages = []
        for i, ratio in enumerate(self.upsampling_ratios):
            up_prefix = f"upsample.{i}"
            self.upsample_stages.append({
                "tconv": mk_tconv(f"{up_prefix}.0", stride=ratio),
                "dwconv": mk_conv(f"{up_prefix}.1.dwconv", dilation=1, groups=int(dc["latent_dim"])),
                "norm_w": get(f"{up_prefix}.1.norm.weight"),
                "norm_b": get(f"{up_prefix}.1.norm.bias"),
                "pw1_w": get(f"{up_prefix}.1.pwconv1.weight"),
                "pw1_b": get(f"{up_prefix}.1.pwconv1.bias"),
                "pw2_w": get(f"{up_prefix}.1.pwconv2.weight"),
                "pw2_b": get(f"{up_prefix}.1.pwconv2.bias"),
                "gamma": get(f"{up_prefix}.1.gamma"),
            })

        # 4. BigVGAN-style causal decoder (conv0 + 4 upsample blocks + final snake + conv)
        def mk_snake(prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
            a = torch.exp(get(f"{prefix}.alpha")).view(1, -1, 1)
            b = 1.0 / (torch.exp(get(f"{prefix}.beta")) + 1e-9).view(1, -1, 1)
            return a, b

        self.dec_in_conv = mk_conv("decoder.0", dilation=1)
        self.dec_blocks = []
        for i, rate in enumerate(self.upsample_rates):
            bp = f"decoder.{i + 1}.block"
            res_units = []
            for j, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.{j + 2}"
                res_units.append({
                    "s1": mk_snake(f"{rp}.act1"),
                    "c1": mk_conv(f"{rp}.conv1", dilation=dil),
                    "s2": mk_snake(f"{rp}.act2"),
                    "c2": mk_conv(f"{rp}.conv2", dilation=1),
                })
            self.dec_blocks.append({
                "snake": mk_snake(f"{bp}.0"),
                "tconv": mk_tconv(f"{bp}.1", stride=rate),
                "res_units": res_units,
            })
        self.dec_out_snake = mk_snake(f"decoder.{len(self.upsample_rates) + 1}")
        self.dec_out_conv = mk_conv(f"decoder.{len(self.upsample_rates) + 2}", dilation=1)

    def reset_slots_if(self, slot_ids: torch.Tensor, cond: torch.Tensor) -> None:
        """Branchless CUDA-graph-safe per-slot reset when cond[b] is True (safe with duplicate padded slot_ids)."""
        slot_range = torch.arange(self.slots, device=slot_ids.device, dtype=torch.int64)
        reset_mask = torch.zeros((self.slots,), dtype=torch.bool, device=slot_ids.device)
        s_long = slot_ids.long()
        c_bool = cond.bool()
        for r in range(s_long.shape[0]):
            reset_mask = reset_mask | ((slot_range == s_long[r : r + 1]) & c_bool[r : r + 1])
        keep_i = (~reset_mask).long()
        keep_f = keep_i.float()
        self.pt_step.mul_(keep_i)
        k_view = self.pt_k_cache.view(self.num_layers, self.slots, self.window, self.num_heads, self.head_dim)
        v_view = self.pt_v_cache.view(self.num_layers, self.slots, self.window, self.num_heads, self.head_dim)
        k_view.mul_(keep_f[None, :, None, None, None])
        v_view.mul_(keep_f[None, :, None, None, None])
        for op in self.stateful_ops:
            if hasattr(op, 'buf') and op.buf is not None:
                op.buf.mul_(keep_f[:, None, None])
            if hasattr(op, 'tail') and op.tail is not None:
                op.tail.mul_(keep_f[:, None, None])

    def decode_frame(self, codes: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
        """Decode one 16-codebook frame `[B, 16]` for `slot_ids [B]` -> `[B, 1, 1920]` f32 PCM."""
        bsz = codes.shape[0]
        flat_tables = self.rvq_tables.view(-1, self.rvq_tables.shape[-1])  # [16*2048, 512]
        flat_idx = codes.clamp(0, 2047).long() + self.q_offsets[None, :]  # [B, 16]
        h = F.embedding(flat_idx, flat_tables).sum(dim=1).unsqueeze(-1)  # [B, 512, 1]

        h = self.pre_conv(h, slot_ids).transpose(1, 2)  # [B, 1, 1024]
        h = F.linear(h, self.pt_in_w, self.pt_in_b)  # [B, 1, 512]

        steps = self.pt_step.index_select(0, slot_ids)  # [B]
        ring_idx = steps % self.window  # [B]
        freqs = steps.float()[:, None] * self.inv_freq[None, :]  # [B, 32]
        cos = torch.cos(freqs).view(bsz, 1, 1, -1)
        sin = torch.sin(freqs).view(bsz, 1, 1, -1)

        # Valid sliding-window mask: positions with ring_idx < min(step+1, window)
        valid_count = (steps + 1).clamp(max=self.window)  # [B]
        # Before wrap (step < window): slots 0..step are valid; after wrap: all window slots valid
        attn_mask = (self.window_range[None, :] < valid_count[:, None]).view(bsz, 1, 1, self.window)
        attn_bias = torch.where(attn_mask, 0.0, float("-inf"))
        scale = 1.0 / math.sqrt(self.head_dim)

        for i, lp in enumerate(self.pt_layers):
            res = h
            n = _rmsnorm(h, lp["in_ln"], self.eps)
            q = F.linear(n, lp["q"]).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, 1, D]
            k = F.linear(n, lp["k"]).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)
            v = F.linear(n, lp["v"]).view(bsz, 1, self.num_heads, self.head_dim).transpose(1, 2)

            half = self.head_dim // 2
            q = torch.cat((q[..., :half] * cos - q[..., half:] * sin, q[..., half:] * cos + q[..., :half] * sin), dim=-1)
            k = torch.cat((k[..., :half] * cos - k[..., half:] * sin, k[..., half:] * cos + k[..., :half] * sin), dim=-1)

            # Zero-sync CUDA-graph-safe ring-buffer K/V write via flat index_copy_
            flat_ring = slot_ids * self.window + ring_idx
            self.pt_k_cache[i].index_copy_(0, flat_ring, k.squeeze(2))
            self.pt_v_cache[i].index_copy_(0, flat_ring, v.squeeze(2))

            kc = self.pt_k_cache[i].view(self.slots, self.window, self.num_heads, self.head_dim).index_select(0, slot_ids).transpose(1, 2)
            vc = self.pt_v_cache[i].view(self.slots, self.window, self.num_heads, self.head_dim).index_select(0, slot_ids).transpose(1, 2)
            scores = torch.matmul(q, kc.transpose(-2, -1)) * scale + attn_bias
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, vc).transpose(1, 2).reshape(bsz, 1, self.num_heads * self.head_dim)
            h = res + F.linear(ctx, lp["o"]) * lp["attn_scale"]

            res = h
            n = _rmsnorm(h, lp["post_ln"], self.eps)
            mlp_out = F.linear(F.silu(F.linear(n, lp["gate"])) * F.linear(n, lp["up"]), lp["down"])
            h = res + mlp_out * lp["mlp_scale"]

        self.pt_step.index_copy_(0, slot_ids, steps + 1)
        h = F.linear(_rmsnorm(h, self.pt_norm_w, self.eps), self.pt_out_w, self.pt_out_b)  # [B, 1, 1024]
        h = h.transpose(1, 2)  # [B, 1024, 1]

        for st in self.upsample_stages:
            h = st["tconv"](h, slot_ids)
            res = h
            x = st["dwconv"](h, slot_ids).transpose(1, 2)
            x = F.layer_norm(x, (x.shape[-1],), st["norm_w"], st["norm_b"], eps=1e-6)
            x = F.linear(F.gelu(F.linear(x, st["pw1_w"], st["pw1_b"])), st["pw2_w"], st["pw2_b"])
            h = res + (x * st["gamma"]).transpose(1, 2)

        wav = self.dec_in_conv(h, slot_ids)
        for blk in self.dec_blocks:
            wav = _snake_beta(wav, *blk["snake"])
            wav = blk["tconv"](wav, slot_ids)
            for ru in blk["res_units"]:
                r = wav
                wav = ru["c1"](_snake_beta(wav, *ru["s1"]), slot_ids)
                wav = ru["c2"](_snake_beta(wav, *ru["s2"]), slot_ids)
                wav = r + wav
        wav = self.dec_out_conv(_snake_beta(wav, *self.dec_out_snake), slot_ids)
        return wav.clamp(-1.0, 1.0)
