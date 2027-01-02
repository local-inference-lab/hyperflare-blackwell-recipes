# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Prepared bidirectional Ministral 3 NVFP4 text encoder (Embed & Rerank) with vision fusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.rms_norm import PreparedRMSNorm
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_empty
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .config import NemotronRetrievalConfig
from .vision import VisionFeatureArena, _apply_rotary_inplace
from .weights import NemotronRetrievalWeights


@triton.jit
def _encode_vision_inject_kernel(
    Hidden,
    Arena,
    IsImg,
    RowOfTok,
    FeatureSlots,
    LocalImgIdx,
    HIDDEN: tl.constexpr,
    FEATURE_SLOTS: tl.constexpr,
    FEATURES_PER_REQ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tl.load(IsImg + tok) != 0:
        row = tl.load(RowOfTok + tok).to(tl.int64)
        fslot = tl.load(FeatureSlots + row).to(tl.int64)
        feat_idx = tl.load(LocalImgIdx + tok).to(tl.int64)
        if (fslot >= 0) & (fslot < FEATURE_SLOTS) & (feat_idx >= 0) & (feat_idx < FEATURES_PER_REQ):
            src_base = (fslot * FEATURES_PER_REQ + feat_idx) * HIDDEN
            dst_base = tok * HIDDEN
            for start in range(0, HIDDEN, BLOCK):
                cols = start + tl.arange(0, BLOCK)
                mask = cols < HIDDEN
                vals = tl.load(Arena + src_base + cols, mask, other=0.0)
                tl.store(Hidden + dst_base + cols, vals, mask)


@torch.library.custom_op("flare::nemotron_encode_vision_inject", mutates_args=("hidden",))
def _encode_vision_inject_op(
    hidden: torch.Tensor,
    arena: torch.Tensor,
    is_img: torch.Tensor,
    row_of_tok: torch.Tensor,
    feature_slots_buf: torch.Tensor,
    local_img_idx: torch.Tensor,
    token_cap: int,
    hidden_size: int,
    feature_slots: int,
    features_per_req: int,
) -> None:
    with torch.cuda.device(hidden.device):
        _encode_vision_inject_kernel[(token_cap,)](
            hidden,
            arena,
            is_img,
            row_of_tok,
            feature_slots_buf,
            local_img_idx,
            HIDDEN=hidden_size,
            FEATURE_SLOTS=feature_slots,
            FEATURES_PER_REQ=features_per_req,
            BLOCK=256,
        )


@_encode_vision_inject_op.register_fake
def _encode_vision_inject_fake(
    hidden: torch.Tensor,
    arena: torch.Tensor,
    is_img: torch.Tensor,
    row_of_tok: torch.Tensor,
    feature_slots_buf: torch.Tensor,
    local_img_idx: torch.Tensor,
    token_cap: int,
    hidden_size: int,
    feature_slots: int,
    features_per_req: int,
) -> None:
    pass


@triton.jit
def _encode_mean_pool_kernel(
    NormOut,
    CuSeqlens,
    Pooled,
    TOKEN_CAP: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    cols = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    start = tl.minimum(tl.maximum(tl.load(CuSeqlens + row).to(tl.int64), 0), TOKEN_CAP)
    end = tl.minimum(tl.maximum(tl.load(CuSeqlens + row + 1).to(tl.int64), start), TOKEN_CAP)
    length = end - start
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for tok in range(start, end):
        vals = tl.load(NormOut + tok * HIDDEN + cols, mask, other=0.0).to(tl.float32)
        acc += vals
    denom = tl.where(length > 0, length.to(tl.float32), 1.0)
    tl.store(Pooled + row * HIDDEN + cols, acc / denom, mask)


@torch.library.custom_op("flare::nemotron_encode_mean_pool", mutates_args=("pooled",))
def _encode_mean_pool_op(
    norm_out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pooled: torch.Tensor,
    batch_cap: int,
    token_cap: int,
    hidden_size: int,
) -> None:
    block = 256
    grid = (batch_cap, triton.cdiv(hidden_size, block))
    with torch.cuda.device(norm_out.device):
        _encode_mean_pool_kernel[grid](
            norm_out,
            cu_seqlens,
            pooled,
            TOKEN_CAP=token_cap,
            HIDDEN=hidden_size,
            BLOCK=block,
        )


@_encode_mean_pool_op.register_fake
def _encode_mean_pool_fake(
    norm_out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    pooled: torch.Tensor,
    batch_cap: int,
    token_cap: int,
    hidden_size: int,
) -> None:
    pass


def _build_ministral3_rope_and_scale(
    cfg: NemotronRetrievalConfig,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute [max_seq_len, head_dim] YaRN RoPE cos/sin and [max_seq_len] llama4 Q-scale."""
    from transformers.models.ministral3.configuration_ministral3 import Ministral3Config
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rope_params = {
        "rope_type": cfg.rope_type,
        "rope_theta": cfg.rope_theta,
        "factor": cfg.rope_factor,
        "beta_fast": cfg.rope_beta_fast,
        "beta_slow": cfg.rope_beta_slow,
        "original_max_position_embeddings": cfg.rope_original_max_pos,
        "apply_yarn_scaling": cfg.rope_apply_yarn_scaling,
        "mscale": cfg.rope_mscale,
        "mscale_all_dim": cfg.rope_mscale_all_dim,
    }
    hf_cfg = Ministral3Config(
        head_dim=cfg.head_dim,
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=max(max_seq_len, 262144),
        rope_parameters=rope_params,
    )
    if cfg.rope_type in ROPE_INIT_FUNCTIONS:
        inv_freq, attn_factor = ROPE_INIT_FUNCTIONS[cfg.rope_type](hf_cfg)
    else:
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        attn_factor = 1.0
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq.float())
    emb = torch.cat([freqs, freqs], dim=-1)
    cos_cpu = (emb.cos() * attn_factor).to(torch.bfloat16).contiguous()
    sin_cpu = (emb.sin() * attn_factor).to(torch.bfloat16).contiguous()
    cos = persistent_empty(cos_cpu.shape, dtype=cos_cpu.dtype, device=device)
    cos.copy_(cos_cpu)
    record_numeric_tensor(cos)
    sin = persistent_empty(sin_cpu.shape, dtype=sin_cpu.dtype, device=device)
    sin.copy_(sin_cpu)
    record_numeric_tensor(sin)

    # get_llama_4_attn_scale(pos, beta=0.1, orig_max=16384) = 1 + beta * log(1 + floor(pos / orig_max))
    if cfg.llama_4_scaling_beta != 0.0 and cfg.rope_original_max_pos > 0:
        q_scale = 1.0 + cfg.llama_4_scaling_beta * torch.log(
            1.0 + torch.floor(pos / float(cfg.rope_original_max_pos))
        )
    else:
        q_scale = torch.ones_like(pos)
    q_scale_cpu = q_scale.to(torch.bfloat16).contiguous()
    q_scale_t = persistent_empty(q_scale_cpu.shape, dtype=q_scale_cpu.dtype, device=device)
    q_scale_t.copy_(q_scale_cpu)
    record_numeric_tensor(q_scale_t)
    return cos, sin, q_scale_t


@dataclass
class EncodeIOBuffers:
    """Fixed persistent input/output GPU buffers shared across all ENCODE graph buckets."""

    token_ids: torch.Tensor  # [MAX_PACKED_TOKENS] int32
    position_ids: torch.Tensor  # [MAX_PACKED_TOKENS] int32
    query_lengths: torch.Tensor  # [MAX_BATCH] int32
    row_generations: torch.Tensor  # [MAX_BATCH] int64
    vision_feature_slots: torch.Tensor  # [MAX_BATCH] int32 (-1 for text-only rows)
    live_rows: torch.Tensor  # [1] int32
    frame_index: torch.Tensor  # [1] int32
    submission_sequence: torch.Tensor  # [1] int64
    completion_records: torch.Tensor  # [2, max_active, 17] int64
    bucket_outputs: dict[int, torch.Tensor]  # batch_cap -> [batch_cap, out_dim] f32
    max_active: int


class PreparedNemotronTextEncoder:
    """Prepared CUDA-graph-capturable bidirectional Ministral 3 NVFP4 encoder with vision fusion."""

    def __init__(
        self,
        cfg: NemotronRetrievalConfig,
        weights: NemotronRetrievalWeights,
        io: EncodeIOBuffers,
        vision_arena: VisionFeatureArena,
        *,
        buckets: tuple[tuple[int, int, int], ...],
        device: torch.device,
        session,
        workspace,
    ) -> None:
        self.cfg = cfg
        self.weights = weights
        self.io = io
        self.vision_arena = vision_arena
        self.device = device

        max_seq = max(seq_cap for _, _, seq_cap in buckets)
        self.rope_cos, self.rope_sin, self.q_scale = _build_ministral3_rope_and_scale(
            cfg, max_seq, device
        )

        # Shared activation scratch sized for the largest packed token bucket
        max_tokens = max(p for p, _, _ in buckets)
        max_batch = max(b for _, b, _ in buckets)
        h = cfg.hidden_size
        inter = cfg.intermediate_size
        nh = cfg.num_attention_heads
        nkv = cfg.num_key_value_heads
        hd = cfg.head_dim

        self._hidden_buf = torch.empty((max_tokens, h), dtype=torch.bfloat16, device=device)
        self._norm_buf = torch.empty((max_tokens, h), dtype=torch.bfloat16, device=device)
        self._q_buf = torch.empty((max_tokens, nh * hd), dtype=torch.bfloat16, device=device)
        self._k_buf = torch.empty((max_tokens, nkv * hd), dtype=torch.bfloat16, device=device)
        self._v_buf = torch.empty((max_tokens, nkv * hd), dtype=torch.bfloat16, device=device)
        self._attn_out = torch.empty((max_tokens, nh, hd), dtype=torch.bfloat16, device=device)
        self._o_buf = torch.empty((max_tokens, h), dtype=torch.bfloat16, device=device)
        self._gate_buf = torch.empty((max_tokens, inter), dtype=torch.bfloat16, device=device)
        self._up_buf = torch.empty((max_tokens, inter), dtype=torch.bfloat16, device=device)
        self._down_buf = torch.empty((max_tokens, h), dtype=torch.bfloat16, device=device)
        self._pooled_buf = torch.zeros((max_batch, h), dtype=torch.float32, device=device)
        self._cu_seqlens = torch.zeros((max_batch + 1,), dtype=torch.int32, device=device)
        self._frame_ids = torch.arange(2, device=device, dtype=torch.long)
        self._rec_template = torch.tensor(
            [0, 0, 0, 0, -1, 2, 0, 0, 0, 0, 0, 0, -1, -1, 0, 1, -1],
            dtype=torch.int64,
            device=device,
        )
        self._idle_rec_template = torch.tensor(
            [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0, 0, -1],
            dtype=torch.int64,
            device=device,
        )
        self._col_gen = torch.tensor([i == 0 for i in range(17)], dtype=torch.bool, device=device)
        self._col_seq = torch.tensor([i == 1 for i in range(17)], dtype=torch.bool, device=device)
        self._col_cons = torch.tensor([i == 2 for i in range(17)], dtype=torch.bool, device=device)
        for const_t in (
            self._frame_ids,
            self._rec_template,
            self._idle_rec_template,
            self._col_gen,
            self._col_seq,
            self._col_cons,
        ):
            record_numeric_tensor(const_t)

        self._bucket_ops: dict[tuple[int, int, int], tuple] = {}
        for token_cap, batch_cap, seq_cap in buckets:
            t_cap = min(seq_cap, token_cap, cfg.max_seq_len)
            hidden_s = self._hidden_buf[:token_cap]
            norm_s = self._norm_buf[:token_cap]
            q_s = self._q_buf[:token_cap]
            k_s = self._k_buf[:token_cap]
            v_s = self._v_buf[:token_cap]
            attn_s = self._attn_out[:token_cap]
            o_s = self._o_buf[:token_cap]
            gate_s = self._gate_buf[:token_cap]
            up_s = self._up_buf[:token_cap]
            down_s = self._down_buf[:token_cap]
            cu_s = self._cu_seqlens[: batch_cap + 1]

            attn_op = PreparedVarlenAttention(
                q_s.view(token_cap, nh, hd),
                k_s.view(token_cap, nkv, hd),
                v_s.view(token_cap, nkv, hd),
                cu_s,
                attn_s,
                session=session,
                workspace=workspace,
                name=f"enc_p{token_cap}_b{batch_cap}.attn",
                max_seqlen=t_cap,
            )

            layer_ops = []
            for idx, lw in enumerate(weights.layers):
                prefix = f"enc_p{token_cap}_b{batch_cap}.l{idx}"
                in_norm = PreparedRMSNorm(
                    hidden_s, lw.input_layernorm, norm_s, eps=cfg.rms_norm_eps, session=session, name=f"{prefix}.inorm"
                )
                post_norm = PreparedRMSNorm(
                    hidden_s, lw.post_attention_layernorm, norm_s, eps=cfg.rms_norm_eps, session=session, name=f"{prefix}.pnorm"
                )
                q_op = prepare_projection(norm_s, lw.q_proj, q_s, session=session, name=f"{prefix}.q", workspace=workspace)
                k_op = prepare_projection(norm_s, lw.k_proj, k_s, session=session, name=f"{prefix}.k", workspace=workspace)
                v_op = prepare_projection(norm_s, lw.v_proj, v_s, session=session, name=f"{prefix}.v", workspace=workspace)
                o_op = prepare_projection(attn_s.view(token_cap, nh * hd), lw.o_proj, o_s, session=session, name=f"{prefix}.o", workspace=workspace)
                gate_op = prepare_projection(norm_s, lw.gate_proj, gate_s, session=session, name=f"{prefix}.gate", workspace=workspace)
                up_op = prepare_projection(norm_s, lw.up_proj, up_s, session=session, name=f"{prefix}.up", workspace=workspace)
                down_op = prepare_projection(gate_s, lw.down_proj, down_s, session=session, name=f"{prefix}.down", workspace=workspace)
                layer_ops.append((in_norm, post_norm, q_op, k_op, v_op, o_op, gate_op, up_op, down_op))

            final_norm = PreparedRMSNorm(
                hidden_s, weights.norm, norm_s, eps=cfg.rms_norm_eps, session=session, name=f"enc_p{token_cap}_b{batch_cap}.fnorm"
            )
            self._bucket_ops[(token_cap, batch_cap, t_cap)] = (attn_op, layer_ops, final_norm)

    def forward_bucket(self, token_cap: int, batch_cap: int, seq_cap: int) -> None:
        cfg = self.cfg
        w = self.weights
        io = self.io
        nh = cfg.num_attention_heads
        nkv = cfg.num_key_value_heads
        hd = cfg.head_dim
        h = cfg.hidden_size

        attn_op, layer_ops, final_norm = self._bucket_ops[(token_cap, batch_cap, seq_cap)]

        # 1. Build bounded cu_seqlens[0..batch_cap+1] clamped to [0, seq_cap] / [0, token_cap]
        row_idx = torch.arange(batch_cap, device=self.device, dtype=torch.int32)
        active_row = row_idx < io.live_rows
        lengths = torch.where(active_row, io.query_lengths[:batch_cap].clamp(0, seq_cap), 0)
        cu = self._cu_seqlens[: batch_cap + 1]
        cu[:1].zero_()
        cu[1:].copy_(torch.cumsum(lengths, dim=0, dtype=torch.int32).clamp(0, token_cap))
        total_live = cu[batch_cap : batch_cap + 1]

        # 2. Embed tokens in-place & fuse projected vision features at [IMG] token positions
        tok_ids = io.token_ids[:token_cap].long().clamp(0, cfg.vocab_size - 1)
        hidden = self._hidden_buf[:token_cap]
        torch.index_select(w.embed_tokens, 0, tok_ids, out=hidden)  # [token_cap, H] bf16

        # Map each packed token index to its row index [0..batch_cap-1]
        tok_pos_global = torch.arange(token_cap, device=self.device, dtype=torch.int32)
        row_of_tok = (tok_pos_global[:, None] >= cu[1:][None, :]).sum(dim=1).clamp(0, batch_cap - 1)
        tok_live = tok_pos_global < total_live

        # Per-row image feature index via cumsum of (tok_ids == image_token_id)
        is_img = (tok_ids == cfg.image_token_id) & tok_live
        img_cumsum = torch.cumsum(is_img.to(torch.int32), dim=0)
        cu_starts = cu[:batch_cap].long()
        prev_idx = (cu_starts - 1).clamp(0, token_cap - 1)
        row_img_base = torch.where(cu_starts > 0, img_cumsum[prev_idx], 0)
        # Inject projected vision features in-place only at [IMG] tokens (zero arena loads on text-only batches)
        local_img_idx = (img_cumsum - 1 - row_img_base[row_of_tok]).to(torch.int32)
        torch.ops.flare.nemotron_encode_vision_inject(
            hidden,
            self.vision_arena.arena,
            is_img.to(torch.int8),
            row_of_tok.to(torch.int32),
            io.vision_feature_slots[:batch_cap],
            local_img_idx,
            token_cap,
            h,
            self.vision_arena.arena.shape[0],
            self.vision_arena.arena.shape[1],
        )

        # 3. RoPE cos/sin and llama4 query scale lookup from prompt_positions
        pos = io.position_ids[:token_cap].long().clamp(0, self.rope_cos.shape[0] - 1)
        cos = self.rope_cos[pos].unsqueeze(1)  # [token_cap, 1, hd]
        sin = self.rope_sin[pos].unsqueeze(1)
        q_scale = self.q_scale[pos].view(token_cap, 1, 1)

        norm_s = self._norm_buf[:token_cap]
        q_s = self._q_buf[:token_cap]
        k_s = self._k_buf[:token_cap]
        v_s = self._v_buf[:token_cap]
        attn_s = self._attn_out[:token_cap]
        o_s = self._o_buf[:token_cap]
        gate_s = self._gate_buf[:token_cap]
        up_s = self._up_buf[:token_cap]
        down_s = self._down_buf[:token_cap]

        # 4. Bidirectional Ministral 3 transformer layers (in-place to minimize CUDA graph pool)
        for in_norm, post_norm, q_op, k_op, v_op, o_op, gate_op, up_op, down_op in layer_ops:
            in_norm(hidden)
            q_op(norm_s)
            k_op(norm_s)
            v_op(norm_s)
            # Reuse attn_s as scratch for in-place RoPE on Q and K before attn_op writes attn_s
            _apply_rotary_inplace(q_s.view(token_cap, nh, hd), cos, sin, attn_s)
            q_s.view(token_cap, nh, hd).mul_(q_scale)
            k_rot_tmp = attn_s.view(-1)[: token_cap * nkv * hd].view(token_cap, nkv, hd)
            _apply_rotary_inplace(k_s.view(token_cap, nkv, hd), cos, sin, k_rot_tmp)
            attn_op()
            o_op(attn_s.view(token_cap, nh * hd))
            hidden.add_(o_s)

            post_norm(hidden)
            gate_op(norm_s)
            up_op(norm_s)
            F.silu(gate_s, inplace=True)
            gate_s.mul_(up_s)
            down_op(gate_s)
            hidden.add_(down_s)

        # 5. Final RMSNorm into norm_s
        final_norm(hidden)

        # 6. Segmented FP32 mean pooling directly from BF16 norm_s (zero [token_cap, H] FP32 temporary)
        pooled = self._pooled_buf[:batch_cap]
        torch.ops.flare.nemotron_encode_mean_pool(norm_s, cu, pooled, batch_cap, token_cap, h)

        out_buf = io.bucket_outputs[batch_cap]
        if cfg.mode == "embed":
            norm = pooled.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-12)
            out_buf.copy_(pooled / norm)
        else:
            # Rerank: raw FP32 relevance logit = pooled @ score.T
            logits = F.linear(pooled, w.score.float())  # [batch_cap, 1]
            out_buf.copy_(logits)

        # 7. Publish CompletionRecord for each active row (100% GPU-only, CUDA-graph safe)
        frame = io.frame_index.long() & 1
        max_active = io.completion_records.shape[1]
        pad_rows = max_active - batch_cap
        clamped_lengths = (cu[1:] - cu[:-1]).to(torch.int64)
        if pad_rows > 0:
            full_active = F.pad(active_row, (0, pad_rows), value=False)
            full_gen = F.pad(io.row_generations[:batch_cap], (0, pad_rows), value=0)
            full_len = F.pad(clamped_lengths, (0, pad_rows), value=0)
        else:
            full_active = active_row
            full_gen = io.row_generations[:batch_cap]
            full_len = clamped_lengths
        base = self._rec_template.unsqueeze(0).expand(max_active, 17)
        rows = torch.where(self._col_gen.unsqueeze(0), full_gen.unsqueeze(1), base)
        rows = torch.where(self._col_seq.unsqueeze(0), io.submission_sequence.view(1, 1), rows)
        rows = torch.where(self._col_cons.unsqueeze(0), full_len.unsqueeze(1), rows)
        frame_rows = torch.where(full_active.unsqueeze(1), rows, self._idle_rec_template.unsqueeze(0))
        is_target_frame = (self._frame_ids == frame).view(2, 1, 1)
        io.completion_records.copy_(
            torch.where(is_target_frame, frame_rows.unsqueeze(0), io.completion_records)
        )
