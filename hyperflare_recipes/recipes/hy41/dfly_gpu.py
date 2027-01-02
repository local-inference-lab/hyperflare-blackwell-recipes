# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared DFly2.1 draft body and logit correction for Hy4.1-flash.

This is the serving-shape counterpart of ``dfly.py``'s pure-torch
``DFlyReference``. ``PreparedDFly``:

* resolves the saved top-2048 target selections (``draft_index{ordinal}`` in the
  continuation row) through the live page table to physical slots of each anchor
  layer's ``layer{L}.latent_page`` plane, and builds the ``page_size=1`` slot
  table the dense-MLA history attention reads;
* runs the 5 dense-MLP draft layers (fuse012 anchor fusion -> absorbed 32-head
  MLA over target history + exact causal draft-block attention + learned sink ->
  post-proj norm -> dense SwiGLU), then the final norm;
* applies the rank-128 7-slot low-rank logit correction one slot at a time,
  each step conditioned on the previous token (greedy argmax in the reference;
  the proposal round feeds the sampled draft instead).

Two execution paths share the arithmetic:

* ``session is not None and device.type == "cuda"``: projections are
  ``prepare_projection`` components and history attention is
  ``PreparedDenseMLA`` (``lse`` output), so ``capture_forwards`` can capture the
  speculative graph. Declaration tensors hold every intermediate buffer.
* otherwise (CPU tests): the identical math runs through torch on the shard
  tensors, which is what makes ``PreparedDFly`` directly comparable with
  ``DFlyReference`` on small geometries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from b12x.attention import dense_mla
from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.linear import prepare_projection
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.rebuild_manifest import weight_container

from .config import PAGE_TOKENS, ROPE_THETA_SPARSE
from .dfly import (
    DEFAULT_GEOMETRY,
    DFlyGeometry,
    combine_three_way_lse,
    resolve_logical_slots,
)
from .dfly_weights import DFlyLayerWeights, DFlyWeights
from .reference import interleaved_rope, rms_norm, text_rope

__all__ = [
    "DFlyDraftWeights",
    "PreparedDFly",
    "PreparedDFlyCorrection",
    "PreparedDFlyLayer",
    "draft_block_positions",
]


class _Proj:
    """One projection: BF16 tensor or quantized weight (e.g. NVFP4 lm_head).

    On CUDA with a session it binds a prepared components; otherwise a BF16
    tensor weight falls back to ``F.linear`` (the CPU reference path).
    """

    def __init__(self, source_shape, weight, *, session=None, name=None, workspace=None):
        self.quantized = not isinstance(weight, torch.Tensor)
        if self.quantized:
            # Quantized linear weight (NVFP4/MXFP8): the components prepare it
            # directly; keep the object rather than casting it.
            self.weight = weight
            out_features = int(weight.out_features)
            device = weight.values.device
        else:
            self.weight = weight.to(torch.bfloat16).contiguous()
            out_features = int(self.weight.shape[0])
            device = weight.device
        self.prepared = None
        if session is not None:
            source = torch.zeros(source_shape, dtype=torch.bfloat16, device=device)
            output = torch.zeros((source_shape[0], out_features), dtype=torch.bfloat16,
                                 device=device)
            self.prepared = prepare_projection(
                source, self.weight, output, session=session, name=name, workspace=workspace)

    def functional(self, *, session):
        if self.prepared is not None:
            self.prepared.functional(session=session)
        return self

    def __call__(self, source: torch.Tensor) -> torch.Tensor:
        if self.prepared is not None:
            return self.prepared(source).to(torch.bfloat16)
        if self.quantized:
            raise RuntimeError("quantized projection requires a CUDA session (no torch fallback)")
        return F.linear(source, self.weight).to(torch.bfloat16)


@weight_container(("draft", "mlp_gate_up", "kv_b_halves", "correction_gate_up"))
@dataclass
class DFlyDraftWeights:
    """Draft shard plus the target tensors the draft shares (embedding, head, last hidden, selections)."""

    config: object
    draft: DFlyWeights
    embed_tokens: torch.Tensor
    lm_head: torch.Tensor
    last_hidden: torch.Tensor
    draft_index: torch.Tensor
    geometry: DFlyGeometry = DEFAULT_GEOMETRY
    shard: object = field(default_factory=lambda: SimpleNamespace(world_size=1, rank=0))
    # Fused draft tensors are materialised once per bundle (in ``__post_init__``,
    # before ``declare_weights`` walks the container) so every prepared graph
    # reads the same declared buffers: per-layer ``[gate ; up]``, per-layer
    # ``(key_half, value_half)`` views of ``kv_b_proj``, and the
    # ``[gate_proj ; up_proj]`` logit-correction input projection.
    mlp_gate_up: tuple[torch.Tensor, ...] = ()
    kv_b_halves: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()
    correction_gate_up: torch.Tensor | None = None

    def __post_init__(self) -> None:
        geom = self.geometry
        self.mlp_gate_up = tuple(
            torch.cat((layer.mlp_gate, layer.mlp_up), dim=0) for layer in self.draft.layers)
        halves = []
        for layer in self.draft.layers:
            parts = layer.kv_b_proj.to(torch.bfloat16).contiguous().view(
                geom.heads, geom.qk_nope + geom.v_dim, geom.kv_lora_rank)
            halves.append((parts[:, :geom.qk_nope].contiguous(),
                           parts[:, geom.qk_nope:].contiguous()))
        self.kv_b_halves = tuple(halves)
        lc = self.draft.logit_correction
        self.correction_gate_up = torch.cat((lc.gate_proj, lc.up_proj), dim=0)


class PreparedDFlyLayer:
    """One DFly2.1 draft layer (absorbed 32-head MLA over target history + draft block + sink, dense MLP)."""

    def __init__(self, ordinal: int, weights: DFlyLayerWeights, geometry: DFlyGeometry, *,
                 tokens: int, target_layer: int, latent: torch.Tensor, draft_page_table: torch.Tensor,
                 lengths: torch.Tensor, starts: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                 mlp_gate_up: torch.Tensor, kv_b_halves: tuple[torch.Tensor, torch.Tensor],
                 session=None, name: str = "", workspace=None, eps: float = 1e-5,
                 examples: dict | None = None) -> None:
        self.ordinal, self.weights, self.geometry = ordinal, weights, geometry
        self.target_layer, self.eps = int(target_layer), float(eps)
        self.tokens = int(tokens)
        self.latent = latent
        self.draft_page_table, self.lengths, self.starts = draft_page_table, lengths, starts
        self.cos, self.sin = cos, sin
        heads, hidden, kv_rank = geometry.heads, geometry.hidden, geometry.kv_lora_rank
        rec = geometry.record_width
        device = latent.device
        hidden_src = (self.tokens, hidden)

        self.q_a = _Proj(hidden_src, weights.q_a_proj, session=session, name=name + ".q_a",
                         workspace=workspace)
        self.q_b = _Proj((self.tokens, geometry.q_lora_rank), weights.q_b_proj, session=session,
                         name=name + ".q_b", workspace=workspace)
        self.kv_a = _Proj(hidden_src, weights.kv_a_proj_with_mqa, session=session,
                          name=name + ".kv_a", workspace=workspace)
        self.linear_gate = _Proj(hidden_src, weights.linear_gate, session=session,
                                 name=name + ".linear_gate", workspace=workspace)
        self.o_proj = _Proj((self.tokens, heads * geometry.v_dim), weights.o_proj, session=session,
                            name=name + ".o_proj", workspace=workspace)
        self.mlp_gate_up = _Proj(hidden_src, mlp_gate_up, session=session,
                                 name=name + ".mlp_gate_up", workspace=workspace)
        self.mlp_down = _Proj((self.tokens, int(weights.mlp_gate.shape[0])), weights.mlp_down,
                              session=session, name=name + ".mlp_down", workspace=workspace)
        self.q_a_weight = weights.q_a_norm.to(torch.bfloat16).contiguous()
        self.kv_a_weight = weights.kv_a_norm.to(torch.bfloat16).contiguous()
        self.input_norm = weights.input_norm.to(torch.bfloat16).contiguous()
        self.post_attn_norm = weights.post_attn_norm.to(torch.bfloat16).contiguous()
        self.post_proj_norm = weights.post_proj_norm.to(torch.bfloat16).contiguous()
        self.sink = weights.sink.float()

        self.key_half, self.value_half = kv_b_halves

        # Declaration-arena buffers: one shared role across the 5 draft layers of
        # each speculative graph (the CAPTURED graph shows one address per role).
        ex = None
        if examples is not None:
            ex = lambda role, shape, dtype: declaration_tensor(  # noqa: E731
                examples, f"hy41.dfly.layer{self.ordinal}.{role}", shape, dtype, device)

        def _buf(role, shape, dtype):
            return ex(role, shape, dtype) if ex is not None else torch.zeros(shape, dtype=dtype, device=device)

        self.q_absorbed = _buf("q_absorbed", (self.tokens, heads, rec), torch.bfloat16)
        self.attended = _buf("attended", (self.tokens, heads, kv_rank), torch.bfloat16)
        self.lse_hist = _buf("lse_hist", (self.tokens, heads), torch.float32)
        self.history = None
        if session is not None and latent.is_cuda:
            cache = latent.view(-1, 1, rec)
            caps = dense_mla.Caps(
                device=device, mode="decode", kv_dtype=torch.bfloat16, q_dtype=torch.bfloat16,
                num_q_heads=heads, page_size=1, max_total_q=self.tokens,
                max_batch=int(draft_page_table.shape[0]),
                # Like the target decoder: cap by the page-table reach, not the raw
                # page count (the latent plane can exceed dense_mla's 1M token bound).
                max_cache_tokens=min(int(latent.shape[0]), int(draft_page_table.shape[1])),
                max_page_table_width=int(draft_page_table.shape[1]),
                num_cache_pages=int(latent.shape[0]), head_dim=rec, v_head_dim=kv_rank,
                physical_record_width=rec, window_size=None, causal=False,
                attention_sink=False, partial_dtype=torch.float32)
            self.history = PreparedDenseMLA(
                self.q_absorbed, cache, self.attended, draft_page_table, lengths, starts,
                caps=caps, scale=geometry.sm_scale, lse=self.lse_hist, session=session,
                name=name + ".history", workspace=workspace)

    def functional(self, *, session):
        if self.history is not None:
            self.history.functional(session=session)
        for proj in (self.q_a, self.q_b, self.kv_a, self.linear_gate, self.o_proj,
                     self.mlp_gate_up, self.mlp_down):
            proj.functional(session=session)
        # ``PreparedDenseMLA.__call__`` returns fresh output/lse, and its
        # functional path drops its own references, so these pre-allocated buffers
        # would otherwise stay pinned on the layer for the server's lifetime.
        self.attended = self.lse_hist = None
        return self

    def _history_attention(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.history is not None:
            out, lse = self.history(self.q_absorbed, page_table=self.draft_page_table,
                                    lengths=self.lengths, starts=self.starts)
            return out, lse
        geom = self.geometry
        q = self.q_absorbed.float()
        slots = self.draft_page_table.long()
        lengths = self.lengths.long()
        num_slots = int(self.latent.shape[0])
        arange = torch.arange(slots.shape[1], device=q.device)[None, :]
        mask = (arange < lengths[:, None]) & (slots >= 0) & (slots < num_slots)
        safe = slots.clamp(0, max(num_slots - 1, 0))
        kv = self.latent.float()
        k_sel = kv[safe][:, :, : geom.record_width]
        v_sel = kv[safe][:, :, : geom.kv_lora_rank]
        scores = torch.einsum("thd,tkd->thk", q, k_sel) * geom.sm_scale
        scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
        row_max = scores.amax(dim=-1, keepdim=True)
        finite = torch.isfinite(row_max)
        safe_max = torch.where(finite, row_max, torch.zeros_like(row_max))
        exp_scores = torch.where(finite, torch.exp(scores - safe_max), torch.zeros_like(scores))
        denom = exp_scores.sum(dim=-1, keepdim=True)
        lse = torch.where(
            finite.squeeze(-1) & (denom.squeeze(-1) > 0),
            safe_max.squeeze(-1) + torch.log(denom.squeeze(-1).clamp_min(1e-30)),
            torch.full((self.tokens, geom.heads), float("-inf"), device=q.device))
        probs = torch.where(denom > 0, exp_scores / denom.clamp_min(1e-30), torch.zeros_like(exp_scores))
        return torch.einsum("thk,tkv->thv", probs, v_sel).to(torch.bfloat16), lse

    def __call__(self, hidden: torch.Tensor, batch: int, width: int) -> torch.Tensor:
        geom, eps = self.geometry, self.eps
        heads, kv_rank, v_dim = geom.heads, geom.kv_lora_rank, geom.v_dim
        tokens, dtype = self.tokens, torch.bfloat16

        normed = rms_norm(hidden, self.input_norm, eps)
        q_resid = rms_norm(self.q_a(normed), self.q_a_weight, eps)
        kv = self.kv_a(normed)
        kv_nope = rms_norm(kv[:, :kv_rank], self.kv_a_weight, eps)
        k_rope = interleaved_rope(kv[:, kv_rank:], self.cos, self.sin).to(dtype)
        q_raw = self.q_b(q_resid).view(tokens, heads, geom.qk_nope + geom.qk_rope)
        q_nope, q_rope = q_raw.split((geom.qk_nope, geom.qk_rope), dim=-1)
        q_rope = interleaved_rope(q_rope, self.cos[:, None, :], self.sin[:, None, :]).to(dtype)
        q_absorbed = torch.cat(
            (torch.einsum("rhd,hdk->rhk", q_nope.float(), self.key_half.float()).to(dtype), q_rope),
            dim=-1)
        self.q_absorbed.copy_(q_absorbed)

        out_hist, lse_hist = self._history_attention()
        k_blk = torch.cat((kv_nope, k_rope), dim=-1).view(batch, width, geom.record_width).float()
        v_blk = kv_nope.view(batch, width, kv_rank).float()
        q_blk = q_absorbed.float().view(batch, width, heads, geom.record_width)
        scores_blk = torch.einsum("bwhd,bkd->bhwk", q_blk, k_blk) * geom.sm_scale
        causal = torch.tril(torch.ones((width, width), dtype=torch.bool, device=hidden.device))
        scores_blk = scores_blk.masked_fill(~causal, float("-inf"))
        lse_blk = torch.logsumexp(scores_blk, dim=-1)
        probs_blk = torch.exp(scores_blk - lse_blk.unsqueeze(-1))
        out_blk = torch.einsum("bhwk,bkv->bwhv", probs_blk, v_blk).reshape(tokens, heads, kv_rank)
        lse_blk_tok = lse_blk.transpose(1, 2).reshape(tokens, heads)

        attended = combine_three_way_lse(
            out_hist, lse_hist, out_blk.to(dtype), lse_blk_tok, self.sink,
            self.lengths.to(torch.int32))
        expanded = torch.einsum("rhk,hvk->rhv", attended.float(), self.value_half.float()).to(dtype)
        gate = self.linear_gate(normed).view(tokens, heads, v_dim)
        gated = (expanded * torch.sigmoid(gate)).reshape(tokens, heads * v_dim)
        attn_out = rms_norm(self.o_proj(gated), self.post_proj_norm, eps)
        out = hidden + attn_out

        mlp_normed = rms_norm(out, self.post_attn_norm, eps)
        gu = self.mlp_gate_up(mlp_normed)
        gate_v, up_v = gu.chunk(2, dim=-1)
        mlp_out = self.mlp_down(F.silu(gate_v) * up_v)
        return out + mlp_out


class PreparedDFlyCorrection:
    """Rank-128 7-slot low-rank logit correction over the draft block, one slot at a time."""

    def __init__(self, weights: DFlyDraftWeights, *, tokens: int, session=None, name: str = "",
                 workspace=None) -> None:
        cfg, geom = weights.draft.config, weights.geometry
        self.weights, self.geometry = weights, geom
        self.eps = float(cfg.rms_norm_eps)
        self.tokens = int(tokens)
        self.vocabulary = int(weights.embed_tokens.shape[0])
        self.hidden_size = int(weights.embed_tokens.shape[1])
        lc = weights.draft.logit_correction
        self.lc = lc
        # The head is the shared (possibly quantized) lm_head: bind it through
        # PreparedVocabularyProjection exactly like the target decoder so an
        # NVFP4/MXFP8 head routes to WidenedQuantizedProjection (FP32 logits)
        # instead of being dequantized on the fly.
        from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

        self.head = None
        if session is not None:
            head_src = torch.zeros((self.tokens, geom.hidden), dtype=torch.bfloat16,
                                   device=weights.last_hidden.device)
            head_out = torch.zeros((self.tokens, self.vocabulary), dtype=torch.float32,
                                   device=weights.last_hidden.device)
            self.head = PreparedVocabularyProjection(
                head_src, weights.lm_head, head_out, head_out, runtime=None, session=session,
                coordinator=None, name=name + ".head", workspace=workspace, gather=False)
        else:
            self._head_weight = weights.lm_head.to(torch.bfloat16).contiguous()
        self.gate_up = _Proj((self.tokens, 2 * geom.hidden), weights.correction_gate_up,
                             session=session, name=name + ".gate_up", workspace=workspace)
        self.down = _Proj((self.tokens, int(lc.gate_proj.shape[0])), lc.down_proj, session=session,
                          name=name + ".down", workspace=workspace)
        # out_proj consumes down_proj's output (rank 128 = down_proj rows), not its
        # input width: source is [tokens, down_proj.shape[0]].
        self.out_proj = _Proj((self.tokens, int(lc.down_proj.shape[0])), lc.out_proj,
                              session=session, name=name + ".out_proj", workspace=workspace)
        self.hidden_norm = lc.hidden_norm.to(torch.bfloat16).contiguous()
        self.embed_norm = lc.embed_norm.to(torch.bfloat16).contiguous()
        self.slot_scale = lc.slot_scale.float().contiguous()
        from .byte_levers import is_host_embedded

        self.host_embedding = None
        if is_host_embedded(weights.embed_tokens):
            from hyperflare_recipes.components.host_embedding import HostRowGather

            self.host_embedding = HostRowGather(weights.embed_tokens, rows=self.tokens)
        self.logit_shape = (self.tokens, self.vocabulary)
        self.local_logit_shape = self.logit_shape
        self.logit_dtype = torch.float32
        self.local_logit_dtype = torch.float32

    def functional(self, *, session):
        if self.head is not None:
            self.head.functional(session=session)
        for proj in (self.gate_up, self.down, self.out_proj):
            proj.functional(session=session)
        return self

    def _head_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.head is not None:
            return self.head(hidden).float()
        return F.linear(hidden.to(torch.bfloat16), self._head_weight).float()

    # -- PreparedParallelDraftRound.recurrent protocol (`recurrent_only` draft) --
    def begin(self, context):
        """Start one proposal round; ``context`` is the draft features from ``PreparedDFly``."""
        del context
        return (0,)

    def step(self, state, previous, hidden, context, base, *, out=None):
        """One proposal step: ``hidden`` is ``[B, hidden]`` for slot ``state[0]``."""
        del base
        slot, = state
        logits = self.step_slot(hidden, previous, slot)
        if out is not None:
            out.copy_(logits)
            logits = out
        return (slot + 1,), logits

    def step_slot(self, slot_hidden: torch.Tensor, prev_tokens: torch.Tensor,
                  slot: int) -> torch.Tensor:
        """Return FP32 corrected logits ``[B, V]`` for one slot conditioned on ``prev_tokens``."""
        lc = self.lc
        lc_dtype = self.gate_up.weight.dtype
        ids = prev_tokens.clamp(0, self.vocabulary - 1)
        if self.host_embedding is not None:
            prev_embed = self.host_embedding(ids.reshape(-1)).view(*ids.shape, self.hidden_size).to(lc_dtype)
        else:
            prev_embed = F.embedding(ids, self.weights.embed_tokens.to(lc_dtype)).to(lc_dtype)
        combined = torch.cat(
            (rms_norm(slot_hidden.to(lc_dtype), self.hidden_norm, self.eps),
             rms_norm(prev_embed, self.embed_norm, self.eps)), dim=-1)
        gate_v, up_v = self.gate_up(combined).chunk(2, dim=-1)
        inter = (F.silu(gate_v.float()) * up_v.float()).to(lc_dtype)
        low = self.down(inter) * self.slot_scale[slot].to(lc_dtype)
        delta = self.out_proj(low).float()
        base = self._head_logits(slot_hidden)
        return base + delta


class PreparedDFly:
    """DFly2.1 draft body + correction: the 5 draft layers and the low-rank logit correction.

    The draft reads the saved *logical* target top-2048 selections from the
    continuation ``draft_index{ordinal}`` regions (one per anchor layer), resolves
    them through the live page table to physical slots of each anchor layer's
    ``layer{L}.latent_page`` plane, and attends over them.
    """

    recurrent_only = True

    def __init__(self, weights: DFlyDraftWeights, *, metadata, pool, session=None, name: str = "",
                 workspace=None, examples: dict | None = None) -> None:
        self.weights, self.metadata, self.pool = weights, metadata, pool
        cfg, geom = weights.draft.config, weights.geometry
        self.geometry, self.eps = geom, float(cfg.rms_norm_eps)
        self.batch = int(metadata.starts.numel())
        self.width = int(metadata.max_query_tokens)
        self.tokens = self.batch * self.width
        device = metadata.starts.device
        tokens, rec = self.tokens, geom.record_width
        self.examples = {} if examples is None else examples
        self.topk = int(weights.draft_index.shape[-1])

        def ex(role, shape, dtype):
            return declaration_tensor(self.examples, f"hy41.dfly.{role}", shape, dtype, device)

        # Shared across layers: each layer copies its resolved table before attending.
        self.page_table = ex("page_table", (tokens, self.topk), torch.int32)
        self.lengths = ex("lengths", (tokens,), torch.int32)
        self.starts = torch.arange(tokens + 1, dtype=torch.int32, device=device)
        self.cos = ex("cos", (tokens, geom.qk_rope), torch.float32)
        self.sin = ex("sin", (tokens, geom.qk_rope), torch.float32)
        self.block_ids = ex("block_ids", (tokens,), torch.int64)
        self.anchors = ex("anchors", (self.batch, geom.hidden), torch.bfloat16)
        self.fuse_cat = ex("fuse_cat", (self.batch, 2 * geom.hidden), torch.bfloat16)
        self.fuse_out = ex("fuse_out", (self.batch, geom.hidden), torch.bfloat16)
        self.block_hidden = ex("block_hidden", (tokens, geom.hidden), torch.bfloat16)
        self.final_normed = ex("final_normed", (tokens, geom.hidden), torch.bfloat16)
        self.target_hidden = ex("target_hidden", (self.batch, geom.hidden), torch.bfloat16)
        self.final_norm_weight = weights.draft.final_norm.to(torch.bfloat16).contiguous()
        self.mtp_fusion = weights.draft.mtp_fusion
        from .byte_levers import is_host_embedded

        self.block_embedding = None
        if is_host_embedded(weights.embed_tokens):
            from hyperflare_recipes.components.host_embedding import HostRowGather

            self.block_embedding = HostRowGather(
                weights.embed_tokens, rows=tokens, noise_token=int(cfg.mask_token_id))

        layers_n = int(cfg.layers)
        self.target_kv_layers = tuple(cfg.target_kv_layers[:layers_n])
        planes = {layer_id: pool.pages[f"layer{layer_id}.latent_page"].view(torch.bfloat16).reshape(-1, rec)
                  for layer_id in self.target_kv_layers}
        self.layers = tuple(
            PreparedDFlyLayer(
                ordinal, layer, geom, tokens=tokens, target_layer=self.target_kv_layers[ordinal],
                latent=planes[self.target_kv_layers[ordinal]], draft_page_table=self.page_table,
                lengths=self.lengths, starts=self.starts, cos=self.cos, sin=self.sin,
                mlp_gate_up=weights.mlp_gate_up[ordinal],
                kv_b_halves=weights.kv_b_halves[ordinal],
                session=session, name=f"{name}.layer{ordinal}", workspace=workspace, eps=self.eps,
                examples=self.examples)
            for ordinal, layer in enumerate(weights.draft.layers))
        # The recurrent proposal step runs per draft row `[b, hidden]` (one step per
        # width position), so the correction projections are sized by batch, not by
        # the packed b*block token count.
        self.correction = PreparedDFlyCorrection(
            weights, tokens=self.batch, session=session, name=name + ".correction",
            workspace=workspace)
        self.recurrent = self.correction
        self.logit_dtype = torch.float32
        self.local_logit_dtype = torch.float32
        self.local_logit_shape = self.correction.logit_shape
        self.logit_shape = self.correction.logit_shape

    def release_outputs(self):
        return None

    def __call__(self, metadata):
        """Run one proposal block; ``metadata`` is the packed draft block metadata."""
        m = metadata
        device = m.token_ids.device
        b = self.batch
        before = m.starts
        active, anchors, rope_base = draft_block_positions(m, batch=b, width=self.width)
        target_hidden = torch.empty((b, self.geometry.hidden), dtype=torch.bfloat16, device=device)
        _gather(self.pool.last_hidden, m.state_rows, target_hidden)
        hidden = self.encode_block(anchors, before, target_hidden=target_hidden,
                                   page_tables=m.page_table, active=active,
                                   state_rows=m.state_rows, rope_base=rope_base)
        return None, None, {"hidden": hidden.view(self.tokens, self.geometry.hidden),
                            "recurrent_context": (before, active)}

    def functional(self, *, session):
        for layer in self.layers:
            layer.functional(session=session)
        self.correction.functional(session=session)
        return self

    def encode_block(self, anchor_tokens: torch.Tensor, before: torch.Tensor, *,
                     target_hidden: torch.Tensor | None = None,
                     target_indices: torch.Tensor | None = None,
                     page_tables: torch.Tensor | None = None,
                     active: torch.Tensor | None = None,
                     state_rows: torch.Tensor | None = None,
                     rope_base: torch.Tensor | None = None) -> torch.Tensor:
        """Run the 5 draft layers over ``[anchor, MASK...]`` ``[B, W]`` -> ``[B, W, hidden]``.

        ``target_indices`` is the saved ``[B, layers, topk]`` logical selection
        (defaults to gathering the continuation ``draft_index{ordinal}`` regions
        at ``metadata.state_rows``); ``page_tables`` defaults to
        ``metadata.page_table``. ``target_hidden`` defaults to gathering
        ``pool.last_hidden`` at ``metadata.state_rows``.
        """
        geom, cfg = self.geometry, self.weights.draft.config
        b, w = self.batch, self.width
        device = anchor_tokens.device
        if active is None:
            active = torch.ones(b, dtype=torch.bool, device=device)
        # The runtime ``Metadata.pack`` object carries fresh state_rows buffers;
        # the construction-time metadata is never written, so reading it would
        # gather row 0 (null) every round and make the draft attend zero history.
        state_rows = self.metadata.state_rows if state_rows is None else state_rows
        if target_hidden is None:
            target_hidden = self.target_hidden
            _gather(self.pool.last_hidden, state_rows, target_hidden)
        if page_tables is None:
            page_tables = self.metadata.page_table
        if target_indices is None:
            gathered = []
            for ordinal in range(cfg.layers):
                buf = torch.empty((b, self.topk), dtype=torch.int32, device=device)
                _gather(self.pool.draft_index(ordinal), state_rows, buf)
                gathered.append(buf)
            target_indices = torch.stack(gathered, dim=1)  # [B, layers, topk]
        else:
            target_indices = target_indices.to(torch.int64)

        # Resolve [B, layers*topk] logical positions -> physical slots, per layer.
        resolved = resolve_logical_slots(target_indices.reshape(b, -1), page_tables, active,
                                         page_tokens=PAGE_TOKENS)
        layer_slots = resolved.view(b, cfg.layers, -1).to(torch.int32)
        layer_lengths = (layer_slots >= 0).sum(dim=-1, dtype=torch.int32)
        # Repeat each row's per-layer slots across its W block positions.
        slots = (layer_slots[:, :, None, :].expand(b, cfg.layers, w, self.topk)
                 .permute(0, 2, 1, 3).reshape(b * w, cfg.layers, self.topk))
        lengths = layer_lengths[:, None, :].expand(b, w, cfg.layers).reshape(b * w, cfg.layers)

        # fuse012 block embedding.
        block_ids = torch.full((b, w), cfg.mask_token_id, dtype=torch.int64, device=device)
        block_ids[:, 0].copy_(anchor_tokens.clamp(0, geom.vocab - 1))
        self.block_ids.copy_(block_ids.reshape(-1))
        if self.block_embedding is not None:
            embeds = self.block_embedding(block_ids.reshape(-1)).view(b, w, geom.hidden)
        else:
            embeds = F.embedding(block_ids, self.weights.embed_tokens.to(torch.bfloat16))
        anchors = embeds[:, 0]
        self.anchors.copy_(anchors)
        mf = self.mtp_fusion
        cat = torch.cat((rms_norm(anchors, mf.enorm.to(torch.bfloat16), self.eps),
                         rms_norm(target_hidden, mf.hnorm.to(torch.bfloat16), self.eps)), dim=-1)
        self.fuse_cat.copy_(cat)
        fused = F.linear(cat, mf.eh_proj.to(torch.bfloat16)).to(torch.bfloat16)
        self.fuse_out.copy_(fused)
        parts = [(anchors + mf.gate.to(torch.bfloat16) * fused).unsqueeze(1)]
        if w > 1:
            parts.append((embeds[:, 1] + mf.gate1.to(torch.bfloat16) * fused).unsqueeze(1))
        if w > 2:
            parts.append((embeds[:, 2] + mf.gate2.to(torch.bfloat16) * fused).unsqueeze(1))
        if w > 3:
            parts.append(embeds[:, 3:])
        hidden = torch.cat(parts, dim=1).reshape(b * w, geom.hidden)

        cols = torch.arange(w, dtype=torch.int64, device=device)[None, :]
        base = before if rope_base is None else rope_base.to(before.dtype)
        logical_pos = base[:, None] + cols
        rope_pos = torch.where(active[:, None], logical_pos, torch.zeros_like(logical_pos)).reshape(-1)
        cos, sin = text_rope(rope_pos, geom.qk_rope, ROPE_THETA_SPARSE)
        self.cos.copy_(cos.float())
        self.sin.copy_(sin.float())

        for ordinal, layer in enumerate(self.layers):
            self.page_table.copy_(slots[:, ordinal, :])
            self.lengths.copy_(lengths[:, ordinal].contiguous())
            hidden = layer(hidden, b, w)
        self.block_hidden.copy_(hidden)
        normed = rms_norm(hidden, self.final_norm_weight, self.eps)
        self.final_normed.copy_(normed)
        return normed.view(b, w, geom.hidden)

    def logits(self, block_hidden: torch.Tensor, anchor_tokens: torch.Tensor) -> torch.Tensor:
        """``[B, S, vocab]`` FP32 logits with the rank-128 correction (greedy chaining)."""
        cfg = self.weights.draft.config
        b, w, hidden_dim = block_hidden.shape
        num_steps = w if cfg.sample_from_anchor else w - 1
        if num_steps < 1:
            raise ValueError(f"DFly logits require section >= 1, got {num_steps}")
        offset = cfg.slot_offset
        step_hiddens = block_hidden[:, offset:offset + num_steps].transpose(0, 1).contiguous()
        flat = step_hiddens.reshape(num_steps * b, hidden_dim)
        prev_tokens = anchor_tokens
        out = []
        for step in range(num_steps):
            logits = self.correction.step_slot(flat[step * b:(step + 1) * b], prev_tokens, step)
            out.append(logits)
            prev_tokens = logits.argmax(dim=-1)
        return torch.stack(out, dim=1)


def draft_block_positions(metadata, *, batch: int, width: int):
    """Return ``(active, anchors, rope_base)`` for the packed draft block metadata.

    ``Metadata.pack`` compacts the active rows contiguously from token offset 0
    (row ``r`` starts at ``query_start_loc[r]``) and pads inactive lanes at the
    tail, so row ``r``'s first token is ``token_ids[query_start_loc[r]]``, not
    ``token_ids.view(batch, width)[r, 0]``. With three-axis vision prompts the
    block's RoPE base is that first token's absolute rotary position (logical
    start + continuation rotary offset); text-only metadata has no
    ``rotary_positions`` column and the two are identical.
    """
    tokens = batch * width
    active = metadata.lengths > 0
    slot0 = metadata.query_start_loc[:-1].long().clamp(0, tokens - 1)
    zeros = torch.zeros_like(slot0)
    anchors = torch.where(active, metadata.token_ids[slot0], zeros).contiguous()
    before = metadata.starts
    rotary = getattr(metadata, "rotary_positions", None)
    if rotary is None:
        rope_base = before
    else:
        rope_base = torch.where(active, rotary.reshape(tokens, -1)[slot0, 0], before)
    return active, anchors, rope_base


def _gather(source: torch.Tensor, rows: torch.Tensor, destination: torch.Tensor) -> None:
    from ignition.components.state import gather_rows

    gather_rows(source, rows, destination)


class PreparedDFlyContext:
    """Save each request's endpoint top-2048 target selections into the continuation rows.

    Runs after a target forward (prefill or verification) when the target decoder
    returned the 5 anchor layers' ``selected`` buffers as its auxiliary. Only the
    last live token of each request row is retained, matching the target
    indexer's selection at the pending token (``dfly.py``'s ``target_indices``).
    """

    def __init__(self, weights, auxiliary, metadata, pool, *, session=None, name: str = "",
                 workspace=None) -> None:
        del weights, auxiliary, session, name, workspace
        self.pool = pool

    def functional(self):
        return self

    def __call__(self, auxiliary, counts, metadata) -> None:
        if auxiliary is None:
            return
        pool = self.pool
        m = metadata
        # Fixed-shape endpoint selection: boolean-mask indexing here would
        # introduce data-dependent (symbolic) shapes and break compiled
        # forwards (``_flare_pool_sizes`` cannot convert a SymInt).  Mirrors
        # deepseek41's PreparedDFly2Context: gather the endpoint row per
        # request and write it with the slot-masked ``save_hidden`` kernel.
        last = (m.query_start_loc[:-1] + counts - 1).long().clamp(0, auxiliary[0].shape[0] - 1)
        active = counts > 0
        for ordinal, selected in enumerate(auxiliary):
            if selected is None:
                continue
            destination = pool.draft_index(ordinal)
            from ignition.components.state import save_hidden

            save_hidden(selected[last].to(destination.dtype), destination, m.state_rows, active)
