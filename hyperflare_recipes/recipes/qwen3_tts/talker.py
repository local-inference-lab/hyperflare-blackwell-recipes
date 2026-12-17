# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-graph-safe 28-layer Qwen3-TTS Talker with fused Q8_0 projections and per-slot KV cache."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.weights import quantize_bf16_linear_as_q8_0

from .config import AUDIO_FEATURE_SLOTS, Qwen3TTSConfig


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def _apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [B, 1, T, D//2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class Qwen3TTSTalker(nn.Module):
    """28-layer Qwen3-TTS Talker supporting x-vector voice cloning (`non_streaming_mode=True` prefill + streaming AR decode)."""

    PREFIX_TOKENS = 9  # 3 role + 4 codec_think/lang + 1 speaker + 1 tts_bos/codec_pad
    SUFFIX_TOKENS = 2  # 1 tts_eos/codec_pad + 1 tts_pad/codec_bos

    def __init__(
        self,
        cfg: Qwen3TTSConfig,
        state_dict: dict[str, torch.Tensor],
        *,
        slots: int,
        max_kv_len: int,
        device: torch.device,
    ):
        super().__init__()
        self.cfg = cfg
        self.slots = slots
        self.max_kv_len = max_kv_len
        self.num_layers = cfg.num_layers
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.hidden_size = cfg.hidden_size
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.eps = cfg.rms_norm_eps
        self.n_rep = self.num_heads // self.num_kv_heads
        self.codec_vocab_size = cfg.codec_vocab_size
        self.codec_eos_id = cfg.codec_eos_id
        self.intermediate_size = cfg.intermediate_size

        dtype = torch.bfloat16
        # Load non-layer weights (embeddings, text_projection, codec_head, norms) in BF16.
        self.w = nn.ParameterDict()
        layer_linear_suffixes = (
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
            ".mlp.down_proj.weight",
        )
        for k, v in state_dict.items():
            if k.startswith("talker.") and not k.startswith("talker.code_predictor."):
                sub = k[len("talker.") :]
                if sub.endswith(layer_linear_suffixes):
                    continue
                self.w[sub.replace(".", "__")] = nn.Parameter(v.to(device=device, dtype=dtype), requires_grad=False)

        # Fuse QKV + Gate/Up per layer and quantize to b12x Q8_0 (W8A16) for ~2x lower VRAM & ~2-3x faster SM121 GEMV.
        self.layer_qkv = []
        self.layer_o = []
        self.layer_gu = []
        self.layer_down = []
        for idx in range(self.num_layers):
            lp = f"talker.model.layers.{idx}"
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

        # Precompute RoPE table for positions 0..max_kv_len
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(max_kv_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_table", torch.cos(freqs).to(dtype))
        self.register_buffer("sin_table", torch.sin(freqs).to(dtype))
        self.register_buffer("kv_positions", torch.arange(max_kv_len, device=device, dtype=torch.int64))

        # Precompute constant special token embeddings
        with torch.no_grad():
            def txt_emb(ids: list[int]) -> torch.Tensor:
                t = torch.tensor(ids, device=device, dtype=torch.int64)
                return self._text_proj(F.embedding(t, self._p("model.text_embedding.weight")))

            def cod_emb(ids: list[int]) -> torch.Tensor:
                t = torch.tensor(ids, device=device, dtype=torch.int64)
                return F.embedding(t, self._p("model.codec_embedding.weight"))

            # <|im_start|>, assistant, \n (198 in Qwen2 BPE)
            self.register_buffer("role_embeds", txt_emb([cfg.im_start_token_id, cfg.assistant_token_id, 198]))
            special_txt = txt_emb([cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id])
            self.register_buffer("tts_bos_embed", special_txt[0])
            self.register_buffer("tts_eos_embed", special_txt[1])
            self.register_buffer("tts_pad_embed", special_txt[2])

            special_cod = cod_emb([
                cfg.codec_pad_id,
                cfg.codec_bos_id,
                cfg.codec_think_id,
                cfg.codec_think_bos_id,
                cfg.codec_think_eos_id,
            ])
            self.register_buffer("codec_pad_embed", special_cod[0])
            self.register_buffer("codec_bos_embed", special_cod[1])
            self.register_buffer("codec_think_embed", special_cod[2])
            self.register_buffer("codec_think_bos_embed", special_cod[3])
            self.register_buffer("codec_think_eos_embed", special_cod[4])
            self.register_buffer("lang_codec_embeds", cod_emb(list(cfg.language_ids)))

            # Suppress non-acoustic control tokens [2048..3072) except codec_eos_id (2150)
            suppress = torch.zeros(self.codec_vocab_size, dtype=torch.bool, device=device)
            suppress[2048:] = True
            suppress[self.codec_eos_id] = False
            self.register_buffer("suppress_mask", suppress)

        # Continuation-backed Talker KV cache & state (bound via bind_pool() into StatePool so Snapshot/Restore work natively)
        self.pool_rows = slots + 1
        self.k_cache = None
        self.v_cache = None
        self.slot_kv_len = None
        self.last_codec_embed = None
        self.register_buffer("audio_feature_arena", torch.zeros((AUDIO_FEATURE_SLOTS, self.hidden_size), dtype=dtype, device=device))

    def bind_pool(self, pool) -> None:
        self.k_cache = pool.region("talker_k")  # [pool_rows, num_layers, max_kv_len, num_kv_heads, head_dim]
        self.v_cache = pool.region("talker_v")
        self.slot_kv_len = pool.region("talker_kv_len")  # [pool_rows, 1]
        self.last_codec_embed = pool.region("talker_last_codec_embed")  # [pool_rows, hidden_size]
        self.pool_rows = int(self.k_cache.shape[0])

    def _p(self, name: str) -> torch.Tensor:
        return self.w[name.replace(".", "__")]

    def _text_proj(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self._p("text_projection.linear_fc1.weight"), self._p("text_projection.linear_fc1.bias"))
        h = F.silu(h)
        return F.linear(h, self._p("text_projection.linear_fc2.weight"), self._p("text_projection.linear_fc2.bias"))

    def codec_embed(self, code0: torch.Tensor) -> torch.Tensor:
        return F.embedding(code0, self._p("model.codec_embedding.weight"))

    def prepare_projections(self, rows: int, *, session, workspace, tag: str) -> dict:
        """Prepare functional b12x Q8_0 projections shared across all 28 Talker layers for static `rows`."""
        dev = self.cos_table.device
        x_h = torch.zeros((rows, self.hidden_size), dtype=torch.bfloat16, device=dev)
        x_q = torch.zeros((rows, self.q_dim), dtype=torch.bfloat16, device=dev)
        x_m = torch.zeros((rows, self.intermediate_size), dtype=torch.bfloat16, device=dev)
        o_qkv = torch.zeros((rows, self.q_dim + 2 * self.kv_dim), dtype=torch.bfloat16, device=dev)
        o_h = torch.zeros((rows, self.hidden_size), dtype=torch.bfloat16, device=dev)
        o_gu = torch.zeros((rows, 2 * self.intermediate_size), dtype=torch.bfloat16, device=dev)

        projs = {
            "qkv": prepare_projection(x_h, self.layer_qkv[0], o_qkv, session=session, name=f"talker.{tag}.qkv", workspace=workspace, activation_mode="a16"),
            "o": prepare_projection(x_q, self.layer_o[0], o_h, session=session, name=f"talker.{tag}.o", workspace=workspace, activation_mode="a16"),
            "gu": prepare_projection(x_h, self.layer_gu[0], o_gu, session=session, name=f"talker.{tag}.gu", workspace=workspace, activation_mode="a16"),
            "down": prepare_projection(x_m, self.layer_down[0], o_h, session=session, name=f"talker.{tag}.down", workspace=workspace, activation_mode="a16"),
        }
        for p in projs.values():
            p.functional(session=session, release_weight=True)
        return projs

    def _forward_layers(
        self,
        hidden: torch.Tensor,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
        valid_token_mask: torch.Tensor,
        base_kv_len: torch.Tensor,
        projs: dict,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden.shape
        pos_clamped = positions.clamp(0, self.max_kv_len - 1)
        cos = self.cos_table.index_select(0, pos_clamped.reshape(-1)).view(bsz, seq_len, 1, -1).transpose(1, 2)
        sin = self.sin_table.index_select(0, pos_clamped.reshape(-1)).view(bsz, seq_len, 1, -1).transpose(1, 2)

        kv_pos = self.kv_positions[None, None, None, :]
        q_pos = pos_clamped[:, None, :, None]
        allow = (kv_pos <= q_pos) & (kv_pos < (self.max_kv_len - 1))
        attn_bias = torch.where(allow, torch.zeros((), dtype=hidden.dtype, device=hidden.device), torch.full((), -1e4, dtype=hidden.dtype, device=hidden.device))
        scale = 1.0 / math.sqrt(self.head_dim)

        write_pos = torch.where(valid_token_mask, pos_clamped, self.max_kv_len - 1)
        row_exp = slot_ids[:, None].expand(bsz, seq_len)
        total_rows = bsz * seq_len

        p_qkv, p_o, p_gu, p_down = projs["qkv"], projs["o"], projs["gu"], projs["down"]
        for idx in range(self.num_layers):
            lp = f"model.layers.{idx}"
            normed = _rmsnorm(hidden, self._p(f"{lp}.input_layernorm.weight"), self.eps)
            qkv = p_qkv(normed.reshape(total_rows, self.hidden_size), weight=self.layer_qkv[idx])
            q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
            q = _rmsnorm(q.view(bsz, seq_len, self.num_heads, self.head_dim), self._p(f"{lp}.self_attn.q_norm.weight"), self.eps).transpose(1, 2)
            k = _rmsnorm(k.view(bsz, seq_len, self.num_kv_heads, self.head_dim), self._p(f"{lp}.self_attn.k_norm.weight"), self.eps).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q = _apply_rope_2d(q, cos, sin)
            k = _apply_rope_2d(k, cos, sin)

            k_layer = self.k_cache[:, idx]  # [pool_rows, max_kv_len, H_kv, D] (strided on dim 0)
            v_layer = self.v_cache[:, idx]
            k_layer.index_put_((row_exp, write_pos), k.transpose(1, 2))
            v_layer.index_put_((row_exp, write_pos), v.transpose(1, 2))

            kc = k_layer.index_select(0, slot_ids).transpose(1, 2)
            vc = v_layer.index_select(0, slot_ids).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, kc, vc, attn_mask=attn_bias, scale=scale, enable_gqa=True)
            attn_flat = attn.transpose(1, 2).reshape(total_rows, self.q_dim)
            hidden = hidden + p_o(attn_flat, weight=self.layer_o[idx]).view(bsz, seq_len, self.hidden_size)

            normed = _rmsnorm(hidden, self._p(f"{lp}.post_attention_layernorm.weight"), self.eps)
            gu = p_gu(normed.reshape(total_rows, self.hidden_size), weight=self.layer_gu[idx])
            gate, up = gu.chunk(2, dim=-1)
            mlp_in = (F.silu(gate) * up).contiguous()
            hidden = hidden + p_down(mlp_in, weight=self.layer_down[idx]).view(bsz, seq_len, self.hidden_size)

        return _rmsnorm(hidden, self._p("model.norm.weight"), self.eps)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden, self._p("codec_head.weight"))
        return logits.masked_fill(self.suppress_mask[None, :], -1e9)

    def prefill_chunk(
        self,
        token_ids: torch.Tensor,
        query_len: torch.Tensor,
        past_len: torch.Tensor,
        slot_id: torch.Tensor,
        lang_idx: torch.Tensor,
        audio_slot: torch.Tensor,
        *,
        terminal: bool,
        projs: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_cap = token_ids.shape[0]
        device = token_ids.device
        slot_vec = slot_id.reshape(1).long().clamp(0, self.pool_rows - 1)
        past_l = past_len.reshape(1).long()
        is_fresh = (past_l == 0)
        q_len = query_len.reshape(1).long().clamp(0, chunk_cap)

        safe_lang = lang_idx.reshape(1).long().clamp(0, self.lang_codec_embeds.shape[0] - 1)
        lang_emb = self.lang_codec_embeds.index_select(0, safe_lang).squeeze(0)
        safe_aslot = audio_slot.reshape(1).long().clamp(0, AUDIO_FEATURE_SLOTS - 1)
        spk_emb = self.audio_feature_arena.index_select(0, safe_aslot).squeeze(0)

        prefix_embeds = torch.stack([
            self.role_embeds[0],
            self.role_embeds[1],
            self.role_embeds[2],
            self.tts_pad_embed + self.codec_think_embed,
            self.tts_pad_embed + self.codec_think_bos_embed,
            self.tts_pad_embed + lang_emb,
            self.tts_pad_embed + self.codec_think_eos_embed,
            self.tts_pad_embed + spk_emb,
            self.tts_bos_embed + self.codec_pad_embed,
        ], dim=0)

        safe_toks = token_ids.long().clamp(0, self.cfg.text_vocab_size - 1)
        text_embeds = self._text_proj(F.embedding(safe_toks, self._p("model.text_embedding.weight"))) + self.codec_pad_embed[None, :]

        buf_len = self.PREFIX_TOKENS + chunk_cap + (self.SUFFIX_TOKENS if terminal else 0)
        idx = torch.arange(buf_len, device=device, dtype=torch.int64)
        prefix_len = torch.where(is_fresh, self.PREFIX_TOKENS, 0)

        pref_idx = idx.clamp(0, self.PREFIX_TOKENS - 1)
        txt_idx = (idx - prefix_len).clamp(0, chunk_cap - 1)
        in_prefix = idx < prefix_len
        embeds = torch.where(in_prefix[:, None], prefix_embeds[pref_idx], text_embeds[txt_idx])

        if terminal:
            suf0 = self.tts_eos_embed + self.codec_pad_embed
            suf1 = self.tts_pad_embed + self.codec_bos_embed
            embeds = torch.where((idx == prefix_len + q_len)[:, None], suf0[None, :], embeds)
            embeds = torch.where((idx == prefix_len + q_len + 1)[:, None], suf1[None, :], embeds)
            total_new = prefix_len + q_len + self.SUFFIX_TOKENS
        else:
            total_new = prefix_len + q_len

        # When continuing from a previous chunk or restored anchor snapshot, rewind past any prior SUFFIX_TOKENS.
        cont_kv = (self.PREFIX_TOKENS + past_l).clamp(max=self.max_kv_len - 1)
        base_kv = torch.where(is_fresh, torch.zeros_like(slot_vec), cont_kv)
        positions = base_kv[:, None] + idx[None, :]
        valid_mask = (idx[None, :] < total_new[:, None]) & (q_len[:, None] > 0)

        normed = self._forward_layers(embeds.unsqueeze(0), slot_vec, positions, valid_mask, base_kv, projs)
        new_kv_len = torch.where(q_len > 0, base_kv + total_new, base_kv).clamp(max=self.max_kv_len - 1)
        self.slot_kv_len.index_copy_(0, slot_vec, new_kv_len.unsqueeze(1))

        last_pos = (total_new - 1).clamp(0, buf_len - 1)
        last_hidden = normed[0].index_select(0, last_pos)
        logits = self.project_logits(last_hidden)
        return last_hidden, logits

    def decode_step(self, state_rows: torch.Tensor, active_mask: torch.Tensor, *, projs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = state_rows.shape[0]
        active_b = active_mask.bool()
        # Route inactive lanes to null row 0 so they never collide with active lanes on index_copy_ / index_put_.
        safe_rows = torch.where(active_b, state_rows.long().clamp(0, self.pool_rows - 1), torch.zeros_like(state_rows, dtype=torch.int64))
        inp = self.last_codec_embed.index_select(0, safe_rows).unsqueeze(1)
        kv_len = self.slot_kv_len.index_select(0, safe_rows).squeeze(1)
        positions = kv_len[:, None]
        valid = active_b.view(bsz, 1)

        normed = self._forward_layers(inp, safe_rows, positions, valid, kv_len, projs)
        new_kv_len = torch.where(active_b, kv_len + 1, kv_len).clamp(max=self.max_kv_len - 1)
        self.slot_kv_len.index_copy_(0, safe_rows, new_kv_len.unsqueeze(1))

        h = normed[:, 0, :]
        logits = self.project_logits(h)
        return h, logits
