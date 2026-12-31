# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Prepared Pixtral 24L NVFP4 vision encoder + projector for Nemotron-3.5 Embed/Rerank."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from hyperflare_recipes.components.linear import QuantizedProjection, prepare_projection
from hyperflare_recipes.components.varlen_attention import PreparedVarlenAttention
from ignition.preparation.persistent import persistent_empty

from .config import (
    NemotronRetrievalConfig,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_PATCHES,
    VISION_PATCH_FEATURES,
)
from .weights import VisionWeights


def _rms_norm_into(x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor) -> None:
    """In-place-output RMSNorm writing directly into `out` to avoid graph-pool temporaries."""
    var = x.float().pow_(2).mean(dim=-1, keepdim=True)
    var.add_(eps).rsqrt_()
    out.copy_(x)
    out.mul_(var.to(x.dtype))
    out.mul_(weight)


def _apply_rotary_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, tmp: torch.Tensor) -> None:
    """Apply rotate_half RoPE in-place on x: [N, H, D] using pre-allocated tmp: [N, H, D]."""
    d2 = x.shape[-1] // 2
    tmp[..., :d2].copy_(x[..., d2:]).neg_()
    tmp[..., d2:].copy_(x[..., :d2])
    x.mul_(cos)
    tmp.mul_(sin)
    x.add_(tmp)


def _build_pixtral_2d_rope(
    max_patches_per_side: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute [max_side, max_side, head_dim] cos/sin tables for Pixtral 2D axial RoPE."""
    # Pixtral interleaves height freqs on even pairs (0, 4, 8, ...) and width freqs on odd pairs (2, 6, 10, ...)
    # matching HF PixtralRotaryEmbedding: freqs_h = inv_freq[0::2], freqs_w = inv_freq[1::2],
    # cat([h_freqs, w_freqs], dim=-1) then cat([freqs, freqs], dim=-1) for rotate_half.
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    inv_h = inv_freq[0::2]  # [head_dim // 4]
    inv_w = inv_freq[1::2]  # [head_dim // 4]
    rows = torch.arange(max_patches_per_side, dtype=torch.float32)
    cols = torch.arange(max_patches_per_side, dtype=torch.float32)
    fh = torch.outer(rows, inv_h)  # [S, D/4]
    fw = torch.outer(cols, inv_w)  # [S, D/4]
    # Broadcast to [S, S, D/2]
    fh_grid = fh[:, None, :].expand(max_patches_per_side, max_patches_per_side, -1)
    fw_grid = fw[None, :, :].expand(max_patches_per_side, max_patches_per_side, -1)
    freqs = torch.cat([fh_grid, fw_grid], dim=-1)  # [S, S, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, S, D]
    cos_cpu = emb.cos().to(torch.bfloat16).contiguous()
    sin_cpu = emb.sin().to(torch.bfloat16).contiguous()
    cos = persistent_empty(cos_cpu.shape, dtype=cos_cpu.dtype, device=device)
    cos.copy_(cos_cpu)
    sin = persistent_empty(sin_cpu.shape, dtype=sin_cpu.dtype, device=device)
    sin.copy_(sin_cpu)
    return cos, sin


def _apply_rotary_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [N, H, D], cos/sin: [N, 1, D]
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


@dataclass(frozen=True)
class VisionIOBuffers:
    """Fixed-capacity device input buffers matching Helios Pixtral/MaxSidePatchMerge ABI."""

    vision_pixel_values: torch.Tensor  # [max_patches, 588] f32
    vision_position_ids: torch.Tensor  # [max_patches, 2] i64
    vision_cu_seqlens: torch.Tensor  # [2] i32
    vision_num_patches: torch.Tensor  # [1] i32
    vision_slot: torch.Tensor  # [1] i32
    vision_generation: torch.Tensor  # [1] i64
    vision_feature_offset: torch.Tensor  # [1] i32
    vision_feature_slot: torch.Tensor  # [1] i32

    @classmethod
    def allocate(cls, device: torch.device, *, max_patches: int = VISION_MAX_PATCHES) -> VisionIOBuffers:
        return cls(
            vision_pixel_values=torch.zeros((max_patches, VISION_PATCH_FEATURES), dtype=torch.float32, device=device),
            vision_position_ids=torch.zeros((max_patches, 2), dtype=torch.int64, device=device),
            vision_cu_seqlens=torch.zeros((2,), dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_slot=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_generation=torch.zeros((1,), dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_feature_slot=torch.zeros((1,), dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class VisionFeatureArena:
    """GPU feature arena shared between Vision graphs and Encode graphs."""

    arena: torch.Tensor  # [feature_slots, features_per_request, text_hidden_size] bf16

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        feature_slots: int,
        text_hidden_size: int,
        features_per_request: int = VISION_FEATURES_PER_REQUEST,
    ) -> VisionFeatureArena:
        return cls(
            arena=torch.zeros(
                (feature_slots, features_per_request, text_hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
        )


@dataclass(frozen=True)
class VisionScratch:
    """Single shared vision activation scratch reused across all vision patch buckets."""

    hidden: torch.Tensor
    norm_buf: torch.Tensor
    q_buf: torch.Tensor
    k_buf: torch.Tensor
    v_buf: torch.Tensor
    rot_tmp: torch.Tensor
    attn_out: torch.Tensor
    o_buf: torch.Tensor
    gate_buf: torch.Tensor
    up_buf: torch.Tensor
    down_buf: torch.Tensor
    cu_buf: torch.Tensor
    proj_in: torch.Tensor
    proj_mid: torch.Tensor
    proj_out: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        max_patches: int,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        head_dim: int,
        patches_per_feature: int,
        text_hidden_size: int,
    ) -> VisionScratch:
        feat_cap = max_patches // patches_per_feature
        return cls(
            hidden=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            norm_buf=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            q_buf=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            k_buf=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            v_buf=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            rot_tmp=torch.empty((max_patches, num_heads, head_dim), dtype=torch.bfloat16, device=device),
            attn_out=torch.empty((max_patches, num_heads, head_dim), dtype=torch.bfloat16, device=device),
            o_buf=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            gate_buf=torch.empty((max_patches, intermediate_size), dtype=torch.bfloat16, device=device),
            up_buf=torch.empty((max_patches, intermediate_size), dtype=torch.bfloat16, device=device),
            down_buf=torch.empty((max_patches, hidden_size), dtype=torch.bfloat16, device=device),
            cu_buf=torch.zeros((2,), dtype=torch.int32, device=device),
            proj_in=torch.empty((feat_cap, hidden_size), dtype=torch.bfloat16, device=device),
            proj_mid=torch.empty((feat_cap, text_hidden_size), dtype=torch.bfloat16, device=device),
            proj_out=torch.empty((feat_cap, text_hidden_size), dtype=torch.bfloat16, device=device),
        )

    def all_tensors(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f) for f in self.__dataclass_fields__)


class PreparedNemotronVisionEncoder:
    """Prepared CUDA-graph-capturable Pixtral 24L NVFP4 vision encoder for one patch capacity."""

    def __init__(
        self,
        cfg: NemotronRetrievalConfig,
        weights: VisionWeights,
        io: VisionIOBuffers,
        arena: VisionFeatureArena,
        scratch: VisionScratch,
        completion_records: torch.Tensor,
        frame_index: torch.Tensor,
        submission_sequence: torch.Tensor,
        *,
        capacity: int,
        device: torch.device,
        session,
        workspace,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> None:
        self.cfg = cfg
        self.vc = cfg.vision
        self.weights = weights
        self.io = io
        self.arena = arena
        self.scratch = scratch
        self.completion_records = completion_records
        self.frame_index = frame_index
        self.submission_sequence = submission_sequence
        self.capacity = capacity
        self.device = device
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin

        h = self.vc.hidden_size
        nh = self.vc.num_attention_heads
        hd = self.vc.head_dim
        m2 = self.vc.patches_per_feature
        feat_cap = capacity // m2

        # Slice views into the single shared VisionScratch
        self._hidden = scratch.hidden[:capacity]
        self._norm_buf = scratch.norm_buf[:capacity]
        self._q_buf = scratch.q_buf[:capacity]
        self._k_buf = scratch.k_buf[:capacity]
        self._v_buf = scratch.v_buf[:capacity]
        self._rot_tmp = scratch.rot_tmp[:capacity]
        self._attn_out = scratch.attn_out[:capacity]
        self._o_buf = scratch.o_buf[:capacity]
        self._gate_buf = scratch.gate_buf[:capacity]
        self._up_buf = scratch.up_buf[:capacity]
        self._down_buf = scratch.down_buf[:capacity]
        self._cu_buf = scratch.cu_buf
        self._proj_in = scratch.proj_in[:feat_cap]
        self._proj_mid = scratch.proj_mid[:feat_cap]
        self._proj_out = scratch.proj_out[:feat_cap]
        self._slot_ids = torch.arange(arena.arena.shape[0], device=device, dtype=torch.long)
        self._rec_slot_ids = torch.arange(completion_records.shape[1], device=device, dtype=torch.long)
        self._frame_ids = torch.arange(2, device=device, dtype=torch.long)
        self._feat_arange = torch.arange(feat_cap, device=device, dtype=torch.long)
        self._cap_arange = torch.arange(cap := capacity, device=device, dtype=torch.long)
        self._rec_template = torch.tensor(
            [0, 0, 0, 0, -1, 2, 0, 0, 0, 0, 0, 0, -1, -1, 0, 1, -1],
            dtype=torch.int64,
            device=device,
        )
        self._rec_col_gen = torch.tensor([i == 0 for i in range(17)], dtype=torch.bool, device=device)
        self._rec_col_seq = torch.tensor([i == 1 for i in range(17)], dtype=torch.bool, device=device)

        self.attn = PreparedVarlenAttention(
            self._q_buf.view(capacity, nh, hd),
            self._k_buf.view(capacity, nh, hd),
            self._v_buf.view(capacity, nh, hd),
            self._cu_buf,
            self._attn_out,
            session=session,
            workspace=workspace,
            name=f"vision_c{capacity}.attn",
            max_seqlen=capacity,
        )

        # Prepare NVFP4 projections for each vision layer
        self.layer_ops = []
        for idx, lw in enumerate(weights.layers):
            prefix = f"vision_c{capacity}.l{idx}"
            q_op = prepare_projection(self._norm_buf, lw.q_proj, self._q_buf, session=session, name=f"{prefix}.q", workspace=workspace)
            k_op = prepare_projection(self._norm_buf, lw.k_proj, self._k_buf, session=session, name=f"{prefix}.k", workspace=workspace)
            v_op = prepare_projection(self._norm_buf, lw.v_proj, self._v_buf, session=session, name=f"{prefix}.v", workspace=workspace)
            o_op = prepare_projection(self._attn_out.view(capacity, h), lw.o_proj, self._o_buf, session=session, name=f"{prefix}.o", workspace=workspace)
            gate_op = prepare_projection(self._norm_buf, lw.gate_proj, self._gate_buf, session=session, name=f"{prefix}.gate", workspace=workspace)
            up_op = prepare_projection(self._norm_buf, lw.up_proj, self._up_buf, session=session, name=f"{prefix}.up", workspace=workspace)
            down_op = prepare_projection(self._gate_buf, lw.down_proj, self._down_buf, session=session, name=f"{prefix}.down", workspace=workspace)
            self.layer_ops.append((q_op, k_op, v_op, o_op, gate_op, up_op, down_op))

        self.proj_l1 = prepare_projection(
            self._proj_in, weights.linear_1, self._proj_mid, session=session, name=f"vision_c{capacity}.proj1", workspace=workspace
        )
        self.proj_l2 = prepare_projection(
            self._proj_mid, weights.linear_2, self._proj_out, session=session, name=f"vision_c{capacity}.proj2", workspace=workspace
        )

    def forward(self) -> None:
        io = self.io
        vc = self.vc
        w = self.weights
        cap = self.capacity
        m2 = vc.patches_per_feature
        feat_cap = cap // m2
        nh = vc.num_attention_heads
        hd = vc.head_dim
        h = vc.hidden_size
        max_side = vc.max_patches_per_side

        count = io.vision_num_patches.clamp(0, cap)
        slot = io.vision_slot.long().clamp(0, self.arena.arena.shape[0] - 1)
        fslot = io.vision_feature_slot.long().clamp(0, self.arena.arena.shape[0] - 1)
        offset = io.vision_feature_offset.long().clamp(0, self.arena.arena.shape[1] - 1)

        live = self._cap_arange < count
        pixels = torch.where(live[:, None], io.vision_pixel_values[:cap], 0.0).to(torch.bfloat16)
        pos = torch.where(live[:, None], io.vision_position_ids[:cap], 0).clamp(0, max_side - 1)

        # Patch conv (linear over flattened patch features) + pre-LN into shared _hidden
        torch.matmul(pixels, w.patch_conv.t(), out=self._norm_buf)
        _rms_norm_into(self._norm_buf, w.ln_pre, vc.norm_eps, self._hidden)

        # 2D axial RoPE lookup
        cos = self.rope_cos[pos[:, 0], pos[:, 1]].unsqueeze(1)  # [cap, 1, hd]
        sin = self.rope_sin[pos[:, 0], pos[:, 1]].unsqueeze(1)

        self._cu_buf[:1].zero_()
        self._cu_buf[1:].copy_(count)

        for lw, (q_op, k_op, v_op, o_op, gate_op, up_op, down_op) in zip(w.layers, self.layer_ops, strict=True):
            _rms_norm_into(self._hidden, lw.attention_norm, vc.norm_eps, self._norm_buf)
            q_op(self._norm_buf)
            k_op(self._norm_buf)
            v_op(self._norm_buf)
            _apply_rotary_inplace(self._q_buf.view(cap, nh, hd), cos, sin, self._rot_tmp)
            _apply_rotary_inplace(self._k_buf.view(cap, nh, hd), cos, sin, self._rot_tmp)
            self.attn()
            o_op(self._attn_out.view(cap, h))
            self._hidden.add_(self._o_buf)

            _rms_norm_into(self._hidden, lw.ffn_norm, vc.norm_eps, self._norm_buf)
            gate_op(self._norm_buf)
            up_op(self._norm_buf)
            F.silu(self._gate_buf, inplace=True)
            self._gate_buf.mul_(self._up_buf)
            down_op(self._gate_buf)
            self._hidden.add_(self._down_buf)

        # MultiModalProjector: RMSNorm -> PatchMerger -> linear_1 -> GELU(exact) -> linear_2
        _rms_norm_into(self._hidden, w.projector_norm, vc.norm_eps, self._norm_buf)
        torch.matmul(self._norm_buf.view(feat_cap, m2 * h), w.patch_merger.t(), out=self._proj_in)
        self.proj_l1(self._proj_in)
        self._proj_mid.copy_(F.gelu(self._proj_mid, approximate="none"))
        self.proj_l2(self._proj_mid)

        # Scatter valid merged features into vision_arena[fslot, offset : offset + valid_features]
        valid_feats = (count // m2).long()
        feat_live = self._feat_arange < valid_feats
        dst_idx = (offset + self._feat_arange).clamp(0, self.arena.arena.shape[1] - 1)
        # Update only the targeted feature slot without CPU/GPU sync
        cur_slot_slice = self.arena.arena.index_select(0, fslot).squeeze(0)  # [F_max, H]
        existing = cur_slot_slice.index_select(0, dst_idx)
        updated = torch.where(feat_live[:, None], self._proj_out, existing)
        cur_slot_slice.index_copy_(0, dst_idx, updated)
        slot_mask = (self._slot_ids == fslot).view(-1, 1, 1)
        self.arena.arena.copy_(torch.where(slot_mask, cur_slot_slice.unsqueeze(0), self.arena.arena))

        # Write CompletionRecord (17 int64 fields matching Helios transport.rs), 100% GPU-only
        frame = self.frame_index.long() & 1
        row_rec = torch.where(self._rec_col_gen, io.vision_generation, self._rec_template)
        row_rec = torch.where(self._rec_col_seq, self.submission_sequence, row_rec)
        is_target_slot = (self._rec_slot_ids == slot).unsqueeze(1)
        frame_rows = torch.where(is_target_slot, row_rec.unsqueeze(0), 0)
        is_target_frame = (self._frame_ids == frame).view(2, 1, 1)
        self.completion_records.copy_(
            torch.where(is_target_frame, frame_rows.unsqueeze(0), self.completion_records)
        )
