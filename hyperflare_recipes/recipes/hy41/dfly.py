# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch DFly2.1 draft model and speculative acceptance reference for Hy4.1-flash.

This is the pure-torch CPU oracle for the 5-layer DFly2.1 draft, mirroring the
prepared implementation in ``dfly_gpu.py`` (``PreparedDFly`` /
``PreparedDFlyLayer`` / ``PreparedDFlyCorrection``). It reads the target
continuation cache (1152-byte BF16 576-wide records in
``layer{L}.latent_page``, page size 128). It is recipe test/reference code, not
the captured serving graph: the CUDA-graph port runs through
``PreparedDenseMLA`` and the target-anchor index buffers wired in ``model.py`` /
``bootstrap.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import (
    DFLY_TARGET_INDEX_TOPK,
    PAGE_TOKENS,
    ROPE_THETA_SPARSE,
    TEXT_GEOMETRY,
)
from .dfly_weights import DFlyLayerWeights, DFlyWeights
from .reference import interleaved_rope, rms_norm, text_rope

__all__ = [
    "DFlyReference",
    "combine_three_way_lse",
    "draft_acceptance",
    "resolve_logical_slots",
]

_VOCAB = int(TEXT_GEOMETRY["vocab_size"])
_HIDDEN = int(TEXT_GEOMETRY["hidden_size"])
_Q_LORA_RANK = int(TEXT_GEOMETRY["q_lora_rank"])
_KV_LORA_RANK = int(TEXT_GEOMETRY["kv_lora_rank"])
_QK_NOPE = int(TEXT_GEOMETRY["qk_nope_head_dim"])
_QK_ROPE = int(TEXT_GEOMETRY["qk_rope_head_dim"])
_V_DIM = int(TEXT_GEOMETRY["v_head_dim"])
_RECORD_WIDTH = _KV_LORA_RANK + _QK_ROPE
_HEADS = 32
_SM_SCALE = 256 ** -0.5


@dataclass(frozen=True)
class DFlyGeometry:
    """Draft attention/embedding geometry (published defaults; overridable for small tests)."""

    hidden: int = _HIDDEN
    vocab: int = _VOCAB
    q_lora_rank: int = _Q_LORA_RANK
    kv_lora_rank: int = _KV_LORA_RANK
    qk_nope: int = _QK_NOPE
    qk_rope: int = _QK_ROPE
    v_dim: int = _V_DIM
    heads: int = _HEADS
    sm_scale: float = _SM_SCALE

    @property
    def record_width(self) -> int:
        return self.kv_lora_rank + self.qk_rope


DEFAULT_GEOMETRY = DFlyGeometry()


def resolve_logical_slots(
    logical_tokens: torch.Tensor,
    page_tables: torch.Tensor,
    active: torch.Tensor | None = None,
    *,
    page_tokens: int = PAGE_TOKENS,
) -> torch.Tensor:
    """Resolve logical token positions ``[B, K]`` through live page tables ``[B, blocks]`` to physical slots.

    ``active`` (``[B]`` bool) masks inactive rows; ``-1`` logical positions and
    out-of-range / unbacked pages resolve to ``-1``.
    """
    if active is None:
        active = torch.ones(logical_tokens.shape[0], dtype=torch.bool, device=logical_tokens.device)
    valid = active[:, None] & (logical_tokens >= 0)
    safe_tok = logical_tokens.clamp_min(0).long()
    blocks = page_tables.shape[1]
    page_idx = safe_tok // page_tokens
    in_bounds = page_idx < blocks
    phys_page = page_tables.long().gather(1, page_idx.clamp(0, blocks - 1))
    valid = valid & in_bounds & (phys_page >= 0)
    slots = phys_page * page_tokens + (safe_tok % page_tokens)
    return torch.where(valid, slots.to(torch.int32), torch.full_like(slots, -1, dtype=torch.int32))


def combine_three_way_lse(
    out_hist: torch.Tensor,
    lse_hist: torch.Tensor,
    out_blk: torch.Tensor,
    lse_blk: torch.Tensor,
    sink: torch.Tensor,
    selected_lengths: torch.Tensor,
) -> torch.Tensor:
    """Combine target history attention, causal draft block attention, and learnable sink in FP32."""
    has_hist = (selected_lengths > 0)[:, None] & torch.isfinite(lse_hist)
    safe_lse_hist = torch.where(has_hist, lse_hist, float("-inf"))
    sink_row = sink[None, :]
    max_lse = torch.maximum(torch.maximum(safe_lse_hist, lse_blk), sink_row)
    w_hist = torch.where(has_hist, torch.exp(safe_lse_hist - max_lse), 0.0)
    w_blk = torch.exp(lse_blk - max_lse)
    w_sink = torch.exp(sink_row - max_lse)
    denom = (w_hist + w_blk + w_sink).unsqueeze(-1)
    return ((w_hist.unsqueeze(-1) * out_hist.float() + w_blk.unsqueeze(-1) * out_blk.float()) / denom).to(
        out_hist.dtype
    )


def _swiglu(gu: torch.Tensor) -> torch.Tensor:
    gate, up = gu.chunk(2, dim=-1)
    return F.silu(gate) * up


def _kv_b_slices(kv_b: torch.Tensor, heads: int,
                 geom: DFlyGeometry = DEFAULT_GEOMETRY) -> tuple[torch.Tensor, torch.Tensor]:
    expected = heads * (geom.qk_nope + geom.v_dim)
    if tuple(kv_b.shape) != (expected, geom.kv_lora_rank):
        raise ValueError(f"kv_b_proj must be [{expected}, {geom.kv_lora_rank}], got {tuple(kv_b.shape)}")
    parts = kv_b.view(heads, geom.qk_nope + geom.v_dim, geom.kv_lora_rank)
    return parts[:, :geom.qk_nope], parts[:, geom.qk_nope:]


def _layer_attention(
    w: DFlyLayerWeights,
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    batch: int,
    width: int,
    eps: float,
    history_kv: torch.Tensor | None,
    selected_slots: torch.Tensor | None,
    selected_lengths: torch.Tensor | None,
    causal_mask: torch.Tensor,
    geom: DFlyGeometry = DEFAULT_GEOMETRY,
) -> torch.Tensor:
    """Absorbed 32-head MLA over target history + causal draft block + learned sink."""
    heads, kv_rank, qk_nope, qk_rope, v_dim = geom.heads, geom.kv_lora_rank, geom.qk_nope, geom.qk_rope, geom.v_dim
    rec = geom.record_width
    tokens = hidden.shape[0]
    dtype = hidden.dtype
    normed = rms_norm(hidden, w.input_norm, eps)
    q_resid = rms_norm(F.linear(normed, w.q_a_proj).to(dtype), w.q_a_norm, eps)
    kv = F.linear(normed, w.kv_a_proj_with_mqa).to(dtype)
    kv_nope = rms_norm(kv[:, :kv_rank], w.kv_a_norm, eps)
    k_rope = kv[:, kv_rank:]
    q_raw = F.linear(q_resid, w.q_b_proj).to(dtype).view(tokens, heads, qk_nope + qk_rope)
    q_nope, q_rope = q_raw.split((qk_nope, qk_rope), dim=-1)
    q_rope = interleaved_rope(q_rope, cos[:, None, :], sin[:, None, :]).to(dtype)
    k_rope = interleaved_rope(k_rope, cos, sin).to(dtype)

    key_half, value_half = _kv_b_slices(w.kv_b_proj.to(torch.bfloat16), heads, geom)
    q_abs = torch.einsum("rhd,hdk->rhk", q_nope.float(), key_half.float()).to(dtype)
    q_absorbed = torch.cat((q_abs, q_rope), dim=-1)  # [T, H, 576]
    k_block = torch.cat((kv_nope, k_rope), dim=-1)  # [T, 576]

    b = int(batch)
    q_abs_b = q_absorbed.view(b, width, heads, rec)
    q_f = q_abs_b.float()  # [B, W, H, 576]

    # 1. Target history attention over selected physical slots of the target latent cache.
    out_hist = torch.zeros(tokens, heads, kv_rank, dtype=dtype, device=hidden.device)
    lse_hist = torch.full((tokens, heads), float("-inf"), dtype=torch.float32, device=hidden.device)
    if history_kv is not None and selected_slots is not None and selected_lengths is not None:
        # history_kv: [slots, 576] (bf16/fp32); selected_slots: [T, K] int physical indices (-1 pad).
        kv_f = history_kv.float()
        k_all = kv_f[:, :rec]
        v_all = kv_f[:, :kv_rank]
        num_slots = k_all.shape[0]
        slots = selected_slots.long()
        lengths = selected_lengths.long()
        arange = torch.arange(slots.shape[1], device=hidden.device)[None, :]
        mask = (arange < lengths[:, None]) & (slots >= 0) & (slots < num_slots)
        safe = slots.clamp(0, max(num_slots - 1, 0))
        k_sel = k_all[safe]  # [T, K, 576]
        v_sel = v_all[safe]  # [T, K, 512]
        scores = torch.einsum("thd,tkd->thk", q_f.reshape(tokens, heads, rec), k_sel) * geom.sm_scale
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        row_max = scores.amax(dim=-1, keepdim=True)
        finite = torch.isfinite(row_max)
        safe_max = torch.where(finite, row_max, torch.zeros_like(row_max))
        exp_scores = torch.where(finite, torch.exp(scores - safe_max), torch.zeros_like(scores))
        denom = exp_scores.sum(dim=-1, keepdim=True)
        finite_2d = finite.squeeze(-1)
        denom_2d = denom.squeeze(-1)
        lse = torch.where(
            finite_2d & (denom_2d > 0),
            safe_max.squeeze(-1) + torch.log(denom_2d.clamp_min(1e-30)),
            torch.full((tokens, heads), float("-inf"), device=hidden.device),
        )
        probs = torch.where(denom > 0, exp_scores / denom.clamp_min(1e-30), torch.zeros_like(exp_scores))
        hist_out = torch.einsum("thk,tkv->thv", probs, v_sel)
        out_hist = hist_out.to(dtype)
        lse_hist = lse

    # 2. Exact FP32 causal self-attention over this layer's own [B, W] draft block.
    k_blk = k_block.view(b, 1, width, rec).float()
    v_blk = kv_nope.view(b, 1, width, kv_rank).float()
    q_blk = q_f.view(b, width, heads, rec).transpose(1, 2)  # [B,H,W,576]
    scores_blk = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * geom.sm_scale  # [B,H,W,W]
    scores_blk = scores_blk.masked_fill(~causal_mask[None, None, :, :], float("-inf"))
    lse_blk = torch.logsumexp(scores_blk, dim=-1)  # [B,H,W]
    probs_blk = torch.exp(scores_blk - lse_blk.unsqueeze(-1))
    out_blk = torch.matmul(probs_blk, v_blk).transpose(1, 2).reshape(tokens, heads, kv_rank)
    lse_blk_tok = lse_blk.transpose(1, 2).reshape(tokens, heads)

    # 3. 3-way LogSumExp combine with the learnable per-head sink.
    attended = combine_three_way_lse(out_hist, lse_hist, out_blk, lse_blk_tok, w.sink.float(),
                                     selected_lengths if selected_lengths is not None
                                     else torch.zeros(tokens, dtype=torch.int32, device=hidden.device))
    expanded = torch.einsum("rhk,hvk->rhv", attended.float(), value_half.float()).to(dtype)
    expanded = expanded.reshape(tokens, heads * v_dim)
    gate = F.linear(normed, w.linear_gate).to(dtype)
    gated = expanded * torch.sigmoid(gate)
    attn_out = F.linear(gated, w.o_proj).to(dtype)
    if w.post_proj_norm is not None:
        attn_out = rms_norm(attn_out, w.post_proj_norm, eps)
    out = hidden + attn_out

    normed_mlp = rms_norm(out, w.post_attn_norm, eps)
    gu = F.linear(normed_mlp, torch.cat((w.mlp_gate, w.mlp_up), dim=0)).to(dtype)
    mlp_out = F.linear(_swiglu(gu), w.mlp_down).to(dtype)
    return out + mlp_out


@dataclass
class DFlyReference:
    """Pure-torch DFly2.1 draft forward + DFly2.1 logit correction.

    ``weights`` is a :class:`~.dfly_weights.DFlyWeights`; ``embed`` is the
    target's BF16 ``[vocab, hidden]`` embedding table and ``lm_head`` the
    target's ``[vocab, hidden]`` (EXL3-dequantized in the reference) head.
    """

    weights: DFlyWeights
    embed: torch.Tensor
    lm_head: torch.Tensor
    eps: float | None = None
    geometry: DFlyGeometry = DEFAULT_GEOMETRY

    @property
    def config(self):
        return self.weights.config

    @property
    def eps_value(self) -> float:
        return self.config.rms_norm_eps if self.eps is None else self.eps

    def fuse_block_embeddings(self, anchor_tokens: torch.Tensor, target_hidden: torch.Tensor,
                              width: int) -> torch.Tensor:
        """Embed ``[anchor, MASK, ...]`` and apply fuse012 anchor fusion -> ``[B, W, hidden]``."""
        cfg = self.config
        geom_dims = self.geometry
        b = int(anchor_tokens.shape[0])
        device = anchor_tokens.device
        block_ids = torch.full((b, width), cfg.mask_token_id, dtype=torch.int64, device=device)
        block_ids[:, 0].copy_(anchor_tokens.clamp(0, geom_dims.vocab - 1))
        embeds = F.embedding(block_ids, self.embed.to(self.embed.dtype))  # [B, W, H]
        anchors = embeds[:, 0]
        mf = self.weights.mtp_fusion
        cat = torch.cat((rms_norm(anchors, mf.enorm, self.eps_value),
                         rms_norm(target_hidden, mf.hnorm, self.eps_value)), dim=-1)
        fused = F.linear(cat, mf.eh_proj).to(anchors.dtype)
        parts = [(anchors + mf.gate.to(fused.dtype) * fused).unsqueeze(1)]
        if width > 1:
            parts.append((embeds[:, 1] + mf.gate1.to(fused.dtype) * fused).unsqueeze(1))
        if width > 2:
            parts.append((embeds[:, 2] + mf.gate2.to(fused.dtype) * fused).unsqueeze(1))
        if width > 3:
            parts.append(embeds[:, 3:])
        return torch.cat(parts, dim=1)

    def encode_block(
        self,
        anchor_tokens: torch.Tensor,
        before: torch.Tensor,
        target_hidden: torch.Tensor,
        *,
        width: int,
        target_indices: torch.Tensor | None = None,
        page_tables: torch.Tensor | None = None,
        target_kv: dict[int, torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
        active: torch.Tensor | None = None,
        rope_base: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the 5 DFly layers over ``[anchor, MASK, ..., MASK]`` -> ``[B, W, hidden]``.

        ``target_indices`` is the saved top-2048 per-anchor-layer logical selection
        ``[B, layers, topk]`` (target indexers at layers 25/29/33/37/41); it is
        resolved through ``page_tables`` ``[B, blocks]`` to physical slots in
        ``target_kv[layer]`` (``[slots, 576]`` BF16/FP32 records).
        """
        cfg = self.config
        geom_dims = self.geometry
        b = int(anchor_tokens.shape[0])
        w = width
        if w < 2:
            raise ValueError(f"DFly encode_block requires width >= 2, got {w}")
        device = anchor_tokens.device
        hidden_dtype = self.embed.dtype
        if active is None:
            active = torch.ones(b, dtype=torch.bool, device=device)
        embeds = self.fuse_block_embeddings(anchor_tokens, target_hidden, w).reshape(b * w, geom_dims.hidden)
        cols = torch.arange(w, dtype=torch.int64, device=device)[None, :]
        base = before if rope_base is None else rope_base.to(before.dtype)
        logical_pos = base[:, None] + cols
        rope_pos = torch.where(active[:, None], logical_pos, 0).reshape(-1)
        cos, sin = text_rope(rope_pos, geom_dims.qk_rope, ROPE_THETA_SPARSE)
        cos = cos.to(hidden_dtype)
        sin = sin.to(hidden_dtype)
        causal_mask = torch.tril(torch.ones((w, w), dtype=torch.bool, device=device))

        all_slots = all_lengths = None
        if target_indices is not None and page_tables is not None:
            if target_indices.shape[1] != cfg.layers:
                raise ValueError(f"target_indices has {target_indices.shape[1]} layers, expected {cfg.layers}")
            resolved = resolve_logical_slots(target_indices.reshape(b, -1), page_tables, active,
                                             page_tokens=PAGE_TOKENS)
            all_slots = resolved.view(b, cfg.layers, -1)
            all_lengths = (all_slots >= 0).sum(dim=-1, dtype=torch.int32)

        hidden = embeds
        for d, layer in enumerate(self.weights.layers):
            slots_rep = lengths_rep = None
            history_kv = None
            if all_slots is not None and target_kv is not None:
                layer_slots = all_slots[:, d, None, :].expand(b, w, all_slots.shape[-1]).reshape(b * w, -1).contiguous()
                slots_rep = layer_slots
                lengths_rep = all_lengths[:, d, None].expand(b, w).reshape(b * w).contiguous()
                target_layer = cfg.target_kv_layers[d]
                history_kv = (target_kv[d] if isinstance(target_kv, (tuple, list))
                              else target_kv[target_layer])
            hidden = _layer_attention(
                layer, hidden, cos, sin, batch=b, width=w, eps=self.eps_value,
                history_kv=history_kv, selected_slots=slots_rep, selected_lengths=lengths_rep,
                causal_mask=causal_mask, geom=geom_dims,
            )
        normed = rms_norm(hidden, self.weights.final_norm, self.eps_value)
        return normed.view(b, w, geom_dims.hidden)

    def logits(self, block_hidden: torch.Tensor, anchor_tokens: torch.Tensor) -> torch.Tensor:
        """Project draft slot hiddens through shared ``lm_head`` and DFly2.1 low-rank correction.

        Returns ``[B, num_steps, vocab]`` where ``num_steps = query_width`` for
        ``sample_from_anchor`` drafts.
        """
        cfg = self.config
        geom_dims = self.geometry
        b, w, hidden_dim = block_hidden.shape
        num_steps = w if cfg.sample_from_anchor else w - 1
        if num_steps < 1:
            raise ValueError(f"DFly logits require width >= {2 if cfg.sample_from_anchor else 3}, got {w}")
        offset = cfg.slot_offset
        step_hiddens = block_hidden[:, offset:offset + num_steps].transpose(0, 1).contiguous()  # [S,B,H]
        flat = step_hiddens.reshape(num_steps * b, hidden_dim)
        base = F.linear(flat, self.lm_head).to(torch.float32).view(num_steps, b, geom_dims.vocab)
        lc = self.weights.logit_correction
        lc_dtype = lc.gate_proj.dtype
        prev_tokens = anchor_tokens  # step 0 conditioned on the pending anchor token
        out = []
        for step in range(num_steps):
            slot_hidden = step_hiddens[step]
            prev_embed = F.embedding(prev_tokens.clamp(0, geom_dims.vocab - 1), self.embed.to(lc_dtype)).to(lc_dtype)
            combined = torch.cat((rms_norm(slot_hidden.to(lc_dtype), lc.hidden_norm, self.eps_value),
                                  rms_norm(prev_embed, lc.embed_norm, self.eps_value)), dim=-1)
            gate = F.linear(combined, lc.gate_proj).to(lc_dtype)
            up = F.linear(combined, lc.up_proj).to(lc_dtype)
            inter = (F.silu(gate) * up)
            low = F.linear(inter, lc.down_proj).to(lc_dtype)
            low = low * lc.slot_scale[step].to(low.dtype)
            delta = F.linear(low, lc.out_proj).to(torch.float32)
            step_logits = base[step] + delta
            out.append(step_logits)
            # Next step's conditioning token is the argmax draft (greedy reference).
            prev_tokens = step_logits.argmax(dim=-1)
        return torch.stack(out, dim=1)  # [B, S, V]


def draft_acceptance(
    draft_probs: torch.Tensor,
    draft_tokens: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    seed: int = 0,
    offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch stochastic chain acceptance rule (CPU reference of ``verify_chain``).

    ``draft_probs`` ``[B, S, V]``, ``draft_tokens`` ``[B, S]`` int, ``target_probs``
    ``[B, S+1, V]``. For each row and step: accept ``draft_tokens[b, s]`` with
    probability ``min(1, target/draft)``; on rejection sample from the residual
    ``normalize(max(0, target - draft))`` and stop; if all S drafts pass, emit a
    bonus token sampled from ``target_probs[:, S]``. Emitted tokens after the
    stopping point are ``-1``. Returns ``(emitted [B, S+1] int64, accepted_drafts [B])``.
    """
    if draft_probs.ndim != 3 or target_probs.ndim != 3:
        raise ValueError("draft_probs and target_probs must be rank-3")
    b, s, vocab = draft_probs.shape
    if draft_tokens.shape != (b, s) or target_probs.shape != (b, s + 1, vocab):
        raise ValueError("acceptance shapes do not match")
    device = draft_probs.device
    dp = draft_probs.to(torch.float32)
    tp = target_probs.to(torch.float32)
    dt = draft_tokens.to(torch.int64)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if offsets is not None:
        offsets = offsets.to(torch.int64)
    emitted = torch.full((b, s + 1), -1, dtype=torch.int64, device=device)
    accepted_counts = torch.zeros(b, dtype=torch.int32, device=device)
    for row in range(b):
        bit_offset = int(offsets[row]) if offsets is not None else row * 17
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + bit_offset)
        stopped = False
        accepted = 0
        for step in range(s):
            tok = int(dt[row, step].item())
            if not 0 <= tok < vocab:
                raise ValueError(f"draft token {tok} out of range [0, {vocab})")
            p_draft = float(dp[row, step, tok])
            p_target = float(tp[row, step, tok])
            ratio = 1.0 if p_draft <= 0.0 else min(1.0, p_target / p_draft)
            u = float(torch.rand((), generator=gen).item())
            if u < ratio:
                emitted[row, step] = tok
                accepted += 1
                continue
            residual = (tp[row, step] - dp[row, step]).clamp_min(0.0)
            mass = float(residual.sum())
            if mass > 0.0:
                replacement = int(torch.multinomial(residual / mass, 1, generator=gen).item())
            else:
                replacement = int(tp[row, step].argmax())
            emitted[row, step] = replacement
            stopped = True
            break
        if not stopped:
            bonus = int(torch.multinomial(tp[row, s].clamp_min(0.0) /
                                          max(float(tp[row, s].clamp_min(0.0).sum()), 1e-30),
                                          1, generator=gen).item())
            emitted[row, s] = bonus
        accepted_counts[row] = accepted
    return emitted, accepted_counts.to(torch.int32)
