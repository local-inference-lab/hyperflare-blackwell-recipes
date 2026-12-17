# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe 5-layer AR CodePredictor with fused Q8_0 projections (15 residual codec groups)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

from .config import Qwen3TTSConfig


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class GraphSafeCodePredictor(nn.Module):
    """Unrolled 15-step AR code predictor producing residual codes 1..15 in one static CUDA graph."""

    def __init__(self, cfg: Qwen3TTSConfig, state_dict: dict[str, torch.Tensor], device: torch.device):
        super().__init__()
        self.num_layers = cfg.cp_num_layers
        self.num_heads = cfg.cp_num_heads
        self.num_kv_heads = cfg.cp_num_kv_heads
        self.head_dim = cfg.cp_head_dim
        self.hidden_size = cfg.cp_hidden_size
        self.intermediate_size = cfg.cp_intermediate_size
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.eps = cfg.cp_rms_norm_eps
        self.num_groups = cfg.num_code_groups  # 16 (predicts 1..15)
        self.n_rep = self.num_heads // self.num_kv_heads

        # Precompute RoPE cos/sin for positions 0..16
        inv_freq = 1.0 / (cfg.cp_rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(self.num_groups + 1, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", torch.cos(freqs).to(torch.bfloat16))
        self.register_buffer("sin_table", torch.sin(freqs).to(torch.bfloat16))

        prefix = "talker.code_predictor."
        dtype = torch.bfloat16
        skip_suffixes = (
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
            ".mlp.down_proj.weight",
        )
        self.w = nn.ParameterDict()
        for k, v in state_dict.items():
            if k.startswith(prefix):
                sub = k[len(prefix) :]
                if sub.endswith(skip_suffixes) or sub.startswith("lm_head."):
                    continue
                self.w[sub.replace(".", "__")] = nn.Parameter(v.to(device=device, dtype=dtype), requires_grad=False)
        self.has_proj = "small_to_mtp_projection__weight" in self.w

        # Quantize 5-layer attention/MLP (fused QKV + Gate/Up) + 15 residual lm_heads to b12x Q8_0 (W8A16).
        self.layer_qkv = []
        self.layer_o = []
        self.layer_gu = []
        self.layer_down = []
        for idx in range(self.num_layers):
            lp = f"{prefix}model.layers.{idx}"
            wq = state_dict[f"{lp}.self_attn.q_proj.weight"].to(device=device, dtype=dtype)
            wk = state_dict[f"{lp}.self_attn.k_proj.weight"].to(device=device, dtype=dtype)
            wv = state_dict[f"{lp}.self_attn.v_proj.weight"].to(device=device, dtype=dtype)
            wo = state_dict[f"{lp}.self_attn.o_proj.weight"].to(device=device, dtype=dtype)
            wg = state_dict[f"{lp}.mlp.gate_proj.weight"].to(device=device, dtype=dtype)
            wu = state_dict[f"{lp}.mlp.up_proj.weight"].to(device=device, dtype=dtype)
            wd = state_dict[f"{lp}.mlp.down_proj.weight"].to(device=device, dtype=dtype)
            self.layer_qkv.append(quantize_bf16_linear_as_q8_0(torch.cat((wq, wk, wv), dim=0).contiguous()))
            self.layer_o.append(quantize_bf16_linear_as_q8_0(wo.contiguous()))
            self.layer_gu.append(quantize_bf16_linear_as_q8_0(torch.cat((wg, wu), dim=0).contiguous()))
            self.layer_down.append(quantize_bf16_linear_as_q8_0(wd.contiguous()))
            del wq, wk, wv, wo, wg, wu, wd

        self.lm_heads_q8 = [
            quantize_bf16_linear_as_q8_0(state_dict[f"{prefix}lm_head.{g - 1}.weight"].to(device=device, dtype=dtype).contiguous())
            for g in range(1, self.num_groups)
        ]
        self.lm_head_out = state_dict[f"{prefix}lm_head.0.weight"].shape[0]

    def _p(self, name: str) -> torch.Tensor:
        return self.w[name.replace(".", "__")]

    def _project_in(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_proj:
            return F.linear(x, self._p("small_to_mtp_projection.weight"), self._p("small_to_mtp_projection.bias"))
        return x

    def embed_residual(self, group_idx: int, code: torch.Tensor) -> torch.Tensor:
        return F.embedding(code, self._p(f"model.codec_embedding.{group_idx - 1}.weight"))

    def prepare_projections(self, bsz: int, *, session, workspace, tag: str) -> dict:
        """Prepare functional b12x Q8_0 projections for CodePredictor step0 (`2*bsz`) and steps 1..14 (`bsz`)."""
        dev = self.cos_table.device

        def make_group(rows: int, sub: str) -> dict:
            x_h = torch.zeros((rows, self.hidden_size), dtype=torch.bfloat16, device=dev)
            x_q = torch.zeros((rows, self.q_dim), dtype=torch.bfloat16, device=dev)
            x_m = torch.zeros((rows, self.intermediate_size), dtype=torch.bfloat16, device=dev)
            o_qkv = torch.zeros((rows, self.q_dim + 2 * self.kv_dim), dtype=torch.bfloat16, device=dev)
            o_h = torch.zeros((rows, self.hidden_size), dtype=torch.bfloat16, device=dev)
            o_gu = torch.zeros((rows, 2 * self.intermediate_size), dtype=torch.bfloat16, device=dev)
            grp = {
                "qkv": prepare_projection(x_h, self.layer_qkv[0], o_qkv, session=session, name=f"cp.{tag}.{sub}.qkv", workspace=workspace, activation_mode="a16"),
                "o": prepare_projection(x_q, self.layer_o[0], o_h, session=session, name=f"cp.{tag}.{sub}.o", workspace=workspace, activation_mode="a16"),
                "gu": prepare_projection(x_h, self.layer_gu[0], o_gu, session=session, name=f"cp.{tag}.{sub}.gu", workspace=workspace, activation_mode="a16"),
                "down": prepare_projection(x_m, self.layer_down[0], o_h, session=session, name=f"cp.{tag}.{sub}.down", workspace=workspace, activation_mode="a16"),
            }
            for p in grp.values():
                p.functional(session=session, release_weight=True)
            return grp

        x_head = torch.zeros((bsz, self.hidden_size), dtype=torch.bfloat16, device=dev)
        o_head = torch.zeros((bsz, self.lm_head_out), dtype=torch.bfloat16, device=dev)
        head_proj = prepare_projection(x_head, self.lm_heads_q8[0], o_head, session=session, name=f"cp.{tag}.head", workspace=workspace, activation_mode="a16")
        head_proj.functional(session=session, release_weight=True)

        return {
            "step0": make_group(bsz * 2, "s0"),
            "step1": make_group(bsz, "s1"),
            "head": head_proj,
        }

    def _step(
        self,
        hidden: torch.Tensor,
        pos_start: int,
        k_cache: list[torch.Tensor],
        v_cache: list[torch.Tensor],
        projs: dict,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        total_rows = bsz * seq_len
        cos = self.cos_table[pos_start : pos_start + seq_len].view(1, 1, seq_len, -1)
        sin = self.sin_table[pos_start : pos_start + seq_len].view(1, 1, seq_len, -1)
        kv_end = pos_start + seq_len

        p_qkv, p_o, p_gu, p_down = projs["qkv"], projs["o"], projs["gu"], projs["down"]
        for idx in range(self.num_layers):
            lp = f"model.layers.{idx}"
            normed = _rmsnorm(hidden, self._p(f"{lp}.input_layernorm.weight"), self.eps)
            qkv = p_qkv(normed.reshape(total_rows, self.hidden_size), weight=self.layer_qkv[idx])
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = _rmsnorm(q.view(bsz, seq_len, self.num_heads, self.head_dim), self._p(f"{lp}.self_attn.q_norm.weight"), self.eps).transpose(1, 2)
            k = _rmsnorm(k.view(bsz, seq_len, self.num_kv_heads, self.head_dim), self._p(f"{lp}.self_attn.k_norm.weight"), self.eps).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

            k_cache[idx][:, :, pos_start:kv_end, :] = k
            v_cache[idx][:, :, pos_start:kv_end, :] = v

            attn = F.scaled_dot_product_attention(
                q, k_cache[idx][:, :, :kv_end, :], v_cache[idx][:, :, :kv_end, :],
                is_causal=(seq_len > 1), enable_gqa=True,
            )
            attn_flat = attn.transpose(1, 2).reshape(total_rows, self.q_dim)
            hidden = hidden + p_o(attn_flat, weight=self.layer_o[idx]).view(bsz, seq_len, self.hidden_size)

            normed = _rmsnorm(hidden, self._p(f"{lp}.post_attention_layernorm.weight"), self.eps)
            gu = p_gu(normed.reshape(total_rows, self.hidden_size), weight=self.layer_gu[idx])
            gate, up = gu.chunk(2, dim=-1)
            mlp_in = (F.silu(gate) * up).contiguous()
            hidden = hidden + p_down(mlp_in, weight=self.layer_down[idx]).view(bsz, seq_len, self.hidden_size)

        return _rmsnorm(hidden, self._p("model.norm.weight"), self.eps)

    def forward(
        self,
        talker_hidden: torch.Tensor,
        code0: torch.Tensor,
        code0_embed: torch.Tensor,
        *,
        projs: dict,
        rng_noise: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = talker_hidden.shape[0]
        device = talker_hidden.device
        max_len = self.num_groups + 1
        k_cache = [torch.zeros((bsz, self.num_kv_heads, max_len, self.head_dim), dtype=torch.bfloat16, device=device) for _ in range(self.num_layers)]
        v_cache = [torch.zeros((bsz, self.num_kv_heads, max_len, self.head_dim), dtype=torch.bfloat16, device=device) for _ in range(self.num_layers)]

        codes = [code0]
        summed_embed = code0_embed

        inp0 = self._project_in(torch.stack([talker_hidden, code0_embed], dim=1))
        h = self._step(inp0, 0, k_cache, v_cache, projs["step0"])[:, -1, :]

        head_proj = projs["head"]
        for g in range(1, self.num_groups):
            logits = head_proj(h.contiguous(), weight=self.lm_heads_q8[g - 1]).float()
            if rng_noise is not None and temperature > 0.0:
                if 0 < top_k < logits.shape[-1]:
                    kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                code_g = (logits / temperature + rng_noise[:, g - 1, :]).argmax(dim=-1)
            else:
                code_g = logits.argmax(dim=-1)
            codes.append(code_g)
            emb_g = self.embed_residual(g, code_g)
            summed_embed = summed_embed + emb_g
            if g < self.num_groups - 1:
                inp_g = self._project_in(emb_g.unsqueeze(1))
                h = self._step(inp_g, g + 1, k_cache, v_cache, projs["step1"])[:, 0, :]

        return torch.stack(codes, dim=-1), summed_embed
