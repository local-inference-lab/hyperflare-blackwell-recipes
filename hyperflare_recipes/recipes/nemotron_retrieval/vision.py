# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Prepared Pixtral 24L NVFP4 vision encoder + projector for Nemotron-3.5 Embed/Rerank."""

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

from .config import (
    NemotronRetrievalConfig,
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_PATCHES,
    VISION_PATCH_FEATURES,
)
from .weights import VisionWeights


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
    fh_grid = fh[:, None, :].expand(max_patches_per_side, max_patches_per_side, -1)
    fw_grid = fw[None, :, :].expand(max_patches_per_side, max_patches_per_side, -1)
    freqs = torch.cat([fh_grid, fw_grid], dim=-1)  # [S, S, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [S, S, D]
    cos_cpu = emb.cos().to(torch.bfloat16).contiguous()
    sin_cpu = emb.sin().to(torch.bfloat16).contiguous()
    cos = persistent_empty(cos_cpu.shape, dtype=cos_cpu.dtype, device=device)
    cos.copy_(cos_cpu)
    record_numeric_tensor(cos)
    sin = persistent_empty(sin_cpu.shape, dtype=sin_cpu.dtype, device=device)
    sin.copy_(sin_cpu)
    record_numeric_tensor(sin)
    return cos, sin


@triton.jit
def _vision_validate_kernel(
    Pixels,
    Positions,
    Cu,
    Num,
    Slot,
    FeatureSlot,
    Offset,
    Errors,
    CAPACITY: tl.constexpr,
    PATCH_FEATURES: tl.constexpr,
    MERGE_AREA: tl.constexpr,
    MAX_SIDE: tl.constexpr,
    MAX_ACTIVE: tl.constexpr,
    FEATURE_SLOTS: tl.constexpr,
    FEATURES_PER_REQ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slot)
    fslot = tl.load(FeatureSlot)
    count = tl.load(Num)
    offset = tl.load(Offset)
    active = (slot != -1) | (count != 0)
    if active:
        slot_valid = (slot >= 0) & (slot < MAX_ACTIVE)
        fslot_valid = (fslot >= 0) & (fslot < FEATURE_SLOTS)
        error = tl.where(~slot_valid | ~fslot_valid, 1, 0)
        geom = (
            (count > 0)
            & (count <= CAPACITY)
            & (count % MERGE_AREA == 0)
            & (tl.load(Cu) == 0)
            & (tl.load(Cu + 1) == count)
        )
        error |= tl.where(~geom, 4, 0)
        valid_feats = (count // MERGE_AREA).to(tl.int64)
        offset_i64 = offset.to(tl.int64)
        range_ok = (offset_i64 >= 0) & (offset_i64 + valid_feats <= FEATURES_PER_REQ)
        error |= tl.where(~range_ok, 8, 0)
        live_patches = tl.minimum(tl.maximum(count, 0), CAPACITY)
        pos_mask = index < live_patches * 2
        pos_val = tl.load(Positions + index, pos_mask, other=0)
        bad_pos = pos_mask & ((pos_val < 0) | (pos_val >= MAX_SIDE))
        error |= tl.where(tl.sum(bad_pos.to(tl.int32), 0) > 0, 16, 0)
        px_mask = index < live_patches * PATCH_FEATURES
        px_val = tl.load(Pixels + index, px_mask, other=0.0)
        bad_px = px_mask & ~(tl.abs(px_val) < float("inf"))
        error |= tl.where(tl.sum(bad_px.to(tl.int32), 0) > 0, 32, 0)
        if error != 0:
            tl.atomic_or(Errors, error, sem="relaxed")


@triton.jit
def _vision_check_output_finite_kernel(
    ProjOut,
    Num,
    Slot,
    Errors,
    CAPACITY: tl.constexpr,
    MERGE_AREA: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.load(Slot)
    count = tl.load(Num)
    active = (slot != -1) | (count != 0)
    if active & (tl.load(Errors) == 0):
        live_feats = tl.minimum(tl.maximum(count, 0), CAPACITY) // MERGE_AREA
        index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = index < live_feats * HIDDEN
        val = tl.load(ProjOut + index, mask, other=0.0).to(tl.float32)
        bad = mask & ~(tl.abs(val) < float("inf"))
        if tl.sum(bad.to(tl.int32), 0) > 0:
            tl.atomic_or(Errors, 64, sem="relaxed")


@triton.jit
def _vision_scatter_kernel(
    ProjOut,
    Arena,
    Num,
    Slot,
    FeatureSlot,
    Offset,
    Errors,
    MERGE_AREA: tl.constexpr,
    HIDDEN: tl.constexpr,
    FEATURE_SLOTS: tl.constexpr,
    FEATURES_PER_REQ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    slot = tl.load(Slot)
    count = tl.load(Num)
    active = (slot != -1) | (count != 0)
    err = tl.load(Errors)
    fslot = tl.load(FeatureSlot).to(tl.int64)
    offset = tl.load(Offset).to(tl.int64)
    valid_feats = (count // MERGE_AREA).to(tl.int64)
    feat_idx = tl.program_id(0).to(tl.int64)
    dst_feat = offset + feat_idx
    can_write = (
        active
        & (err == 0)
        & (fslot >= 0)
        & (fslot < FEATURE_SLOTS)
        & (feat_idx < valid_feats)
        & (dst_feat >= 0)
        & (dst_feat < FEATURES_PER_REQ)
    )
    if can_write:
        src_base = feat_idx * HIDDEN
        dst_base = (fslot * FEATURES_PER_REQ + dst_feat) * HIDDEN
        for start in range(0, HIDDEN, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            mask = cols < HIDDEN
            vals = tl.load(ProjOut + src_base + cols, mask, other=0.0)
            tl.store(Arena + dst_base + cols, vals, mask)


@triton.jit
def _vision_complete_kernel(
    Records,
    Frame,
    Sequence,
    Slot,
    Generation,
    Num,
    Errors,
    MAX_ACTIVE: tl.constexpr,
):
    lane = tl.program_id(0)
    slot = tl.load(Slot)
    count = tl.load(Num)
    active = (slot != -1) | (count != 0)
    if active & (lane < MAX_ACTIVE):
        frame = tl.load(Frame) & 1
        base = ((frame * MAX_ACTIVE + lane) * 17).to(tl.int64)
        is_target = lane == slot
        err = tl.load(Errors)
        gen = tl.where(is_target, tl.load(Generation), 0)
        seq = tl.where(is_target, tl.load(Sequence), 0)
        status = tl.where(is_target, tl.where(err != 0, 3, 2), 0).to(tl.int64)
        err_out = tl.where(is_target, err, 0).to(tl.int64)
        vw = tl.where(is_target, 1, 0).to(tl.int64)
        tl.store(Records + base + 0, gen)
        tl.store(Records + base + 1, seq)
        tl.store(Records + base + 2, 0)
        tl.store(Records + base + 3, 0)
        tl.store(Records + base + 4, -1)
        tl.store(Records + base + 5, status)
        tl.store(Records + base + 6, err_out)
        tl.store(Records + base + 7, 0)
        tl.store(Records + base + 8, 0)
        tl.store(Records + base + 9, 0)
        tl.store(Records + base + 10, 0)
        tl.store(Records + base + 11, 0)
        tl.store(Records + base + 12, -1)
        tl.store(Records + base + 13, -1)
        tl.store(Records + base + 14, 0)
        tl.store(Records + base + 15, vw)
        tl.store(Records + base + 16, -1)


@torch.library.custom_op("flare::nemotron_vision_validate", mutates_args=("errors",))
def _vision_validate_op(
    pixels: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_patches: torch.Tensor,
    slot: torch.Tensor,
    feature_slot: torch.Tensor,
    offset: torch.Tensor,
    errors: torch.Tensor,
    capacity: int,
    patch_features: int,
    merge_area: int,
    max_side: int,
    max_active: int,
    feature_slots: int,
    features_per_req: int,
) -> None:
    block = 1024
    grid = (triton.cdiv(capacity * patch_features, block),)
    with torch.cuda.device(pixels.device):
        _vision_validate_kernel[grid](
            pixels,
            positions,
            cu_seqlens,
            num_patches,
            slot,
            feature_slot,
            offset,
            errors,
            CAPACITY=capacity,
            PATCH_FEATURES=patch_features,
            MERGE_AREA=merge_area,
            MAX_SIDE=max_side,
            MAX_ACTIVE=max_active,
            FEATURE_SLOTS=feature_slots,
            FEATURES_PER_REQ=features_per_req,
            BLOCK=block,
        )


@_vision_validate_op.register_fake
def _vision_validate_fake(
    pixels: torch.Tensor,
    positions: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_patches: torch.Tensor,
    slot: torch.Tensor,
    feature_slot: torch.Tensor,
    offset: torch.Tensor,
    errors: torch.Tensor,
    capacity: int,
    patch_features: int,
    merge_area: int,
    max_side: int,
    max_active: int,
    feature_slots: int,
    features_per_req: int,
) -> None:
    pass


@torch.library.custom_op("flare::nemotron_vision_check_finite", mutates_args=("errors",))
def _vision_check_finite_op(
    proj_out: torch.Tensor,
    num_patches: torch.Tensor,
    slot: torch.Tensor,
    errors: torch.Tensor,
    capacity: int,
    merge_area: int,
    hidden: int,
) -> None:
    block = 1024
    feat_cap = capacity // merge_area
    grid = (triton.cdiv(feat_cap * hidden, block),)
    with torch.cuda.device(proj_out.device):
        _vision_check_output_finite_kernel[grid](
            proj_out,
            num_patches,
            slot,
            errors,
            CAPACITY=capacity,
            MERGE_AREA=merge_area,
            HIDDEN=hidden,
            BLOCK=block,
        )


@_vision_check_finite_op.register_fake
def _vision_check_finite_fake(
    proj_out: torch.Tensor,
    num_patches: torch.Tensor,
    slot: torch.Tensor,
    errors: torch.Tensor,
    capacity: int,
    merge_area: int,
    hidden: int,
) -> None:
    pass


@torch.library.custom_op("flare::nemotron_vision_scatter", mutates_args=("arena",))
def _vision_scatter_op(
    proj_out: torch.Tensor,
    arena: torch.Tensor,
    num_patches: torch.Tensor,
    slot: torch.Tensor,
    feature_slot: torch.Tensor,
    offset: torch.Tensor,
    errors: torch.Tensor,
    feat_cap: int,
    merge_area: int,
    hidden: int,
    feature_slots: int,
    features_per_req: int,
) -> None:
    with torch.cuda.device(proj_out.device):
        _vision_scatter_kernel[(feat_cap,)](
            proj_out,
            arena,
            num_patches,
            slot,
            feature_slot,
            offset,
            errors,
            MERGE_AREA=merge_area,
            HIDDEN=hidden,
            FEATURE_SLOTS=feature_slots,
            FEATURES_PER_REQ=features_per_req,
            BLOCK=256,
        )


@_vision_scatter_op.register_fake
def _vision_scatter_fake(
    proj_out: torch.Tensor,
    arena: torch.Tensor,
    num_patches: torch.Tensor,
    slot: torch.Tensor,
    feature_slot: torch.Tensor,
    offset: torch.Tensor,
    errors: torch.Tensor,
    feat_cap: int,
    merge_area: int,
    hidden: int,
    feature_slots: int,
    features_per_req: int,
) -> None:
    pass


@torch.library.custom_op("flare::nemotron_vision_complete", mutates_args=("records",))
def _vision_complete_op(
    records: torch.Tensor,
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    slot: torch.Tensor,
    generation: torch.Tensor,
    num_patches: torch.Tensor,
    errors: torch.Tensor,
    max_active: int,
) -> None:
    with torch.cuda.device(records.device):
        _vision_complete_kernel[(max_active,)](
            records,
            frame_index,
            submission_sequence,
            slot,
            generation,
            num_patches,
            errors,
            MAX_ACTIVE=max_active,
        )


@_vision_complete_op.register_fake
def _vision_complete_fake(
    records: torch.Tensor,
    frame_index: torch.Tensor,
    submission_sequence: torch.Tensor,
    slot: torch.Tensor,
    generation: torch.Tensor,
    num_patches: torch.Tensor,
    errors: torch.Tensor,
    max_active: int,
) -> None:
    pass


@dataclass(frozen=True)
class VisionIOBuffers:
    """Fixed-capacity device input buffers matching Helios Pixtral/MaxSidePatchMerge ABI."""

    vision_pixel_values: torch.Tensor  # [max_patches, patch_features] f32
    vision_position_ids: torch.Tensor  # [max_patches, 2] i64
    vision_cu_seqlens: torch.Tensor  # [2] i32
    vision_num_patches: torch.Tensor  # [1] i32
    vision_slot: torch.Tensor  # [1] i32
    vision_generation: torch.Tensor  # [1] i64
    vision_feature_offset: torch.Tensor  # [1] i32
    vision_feature_slot: torch.Tensor  # [1] i32

    @classmethod
    def allocate(
        cls,
        device: torch.device,
        *,
        max_patches: int = VISION_MAX_PATCHES,
        patch_features: int = VISION_PATCH_FEATURES,
    ) -> VisionIOBuffers:
        return cls(
            vision_pixel_values=torch.zeros((max_patches, patch_features), dtype=torch.float32, device=device),
            vision_position_ids=torch.zeros((max_patches, 2), dtype=torch.int64, device=device),
            vision_cu_seqlens=torch.zeros((2,), dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros((1,), dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros((1,), dtype=torch.int32, device=device),
            vision_feature_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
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
    errors: torch.Tensor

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
            errors=torch.zeros((1,), dtype=torch.int32, device=device),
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
        self._errors = scratch.errors
        self._cap_arange = torch.arange(capacity, device=device, dtype=torch.long)
        record_numeric_tensor(self._cap_arange)

        self.ln_pre_op = PreparedRMSNorm(
            self._norm_buf,
            weights.ln_pre,
            self._hidden,
            eps=self.vc.norm_eps,
            session=session,
            name=f"vision_c{capacity}.ln_pre",
        )
        self.proj_norm_op = PreparedRMSNorm(
            self._hidden,
            weights.projector_norm,
            self._norm_buf,
            eps=self.vc.norm_eps,
            session=session,
            name=f"vision_c{capacity}.proj_norm",
        )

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

        # Prepare NVFP4 projections and RMSNorms for each vision layer
        self.layer_ops = []
        for idx, lw in enumerate(weights.layers):
            prefix = f"vision_c{capacity}.l{idx}"
            attn_norm = PreparedRMSNorm(
                self._hidden, lw.attention_norm, self._norm_buf, eps=self.vc.norm_eps, session=session, name=f"{prefix}.anorm"
            )
            ffn_norm = PreparedRMSNorm(
                self._hidden, lw.ffn_norm, self._norm_buf, eps=self.vc.norm_eps, session=session, name=f"{prefix}.fnorm"
            )
            q_op = prepare_projection(self._norm_buf, lw.q_proj, self._q_buf, session=session, name=f"{prefix}.q", workspace=workspace)
            k_op = prepare_projection(self._norm_buf, lw.k_proj, self._k_buf, session=session, name=f"{prefix}.k", workspace=workspace)
            v_op = prepare_projection(self._norm_buf, lw.v_proj, self._v_buf, session=session, name=f"{prefix}.v", workspace=workspace)
            o_op = prepare_projection(self._attn_out.view(capacity, h), lw.o_proj, self._o_buf, session=session, name=f"{prefix}.o", workspace=workspace)
            gate_op = prepare_projection(self._norm_buf, lw.gate_proj, self._gate_buf, session=session, name=f"{prefix}.gate", workspace=workspace)
            up_op = prepare_projection(self._norm_buf, lw.up_proj, self._up_buf, session=session, name=f"{prefix}.up", workspace=workspace)
            down_op = prepare_projection(self._gate_buf, lw.down_proj, self._down_buf, session=session, name=f"{prefix}.down", workspace=workspace)
            self.layer_ops.append((attn_norm, ffn_norm, q_op, k_op, v_op, o_op, gate_op, up_op, down_op))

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
        patch_features = vc.patch_features
        max_active = self.completion_records.shape[1]
        feature_slots = self.arena.arena.shape[0]
        features_per_req = self.arena.arena.shape[1]
        text_hidden = self.arena.arena.shape[2]

        # 1. Validate inputs on GPU (no-op on inactive launches)
        self._errors.zero_()
        torch.ops.flare.nemotron_vision_validate(
            io.vision_pixel_values,
            io.vision_position_ids,
            io.vision_cu_seqlens,
            io.vision_num_patches,
            io.vision_slot,
            io.vision_feature_slot,
            io.vision_feature_offset,
            self._errors,
            cap,
            patch_features,
            m2,
            max_side,
            max_active,
            feature_slots,
            features_per_req,
        )

        # Sanitize active count to 0 whenever validation failed (prevents NaN/OOB in encoder)
        valid_launch = self._errors == 0
        count = torch.where(valid_launch, io.vision_num_patches.clamp(0, cap), 0)

        live = self._cap_arange < count
        pixels = torch.where(live[:, None], io.vision_pixel_values[:cap], 0.0).to(torch.bfloat16)
        pos = torch.where(live[:, None], io.vision_position_ids[:cap], 0).clamp(0, max_side - 1)

        # 2. Patch conv + pre-LN
        torch.matmul(pixels, w.patch_conv.t(), out=self._norm_buf)
        self.ln_pre_op(self._norm_buf)

        # 3. 2D axial RoPE lookup
        cos = self.rope_cos[pos[:, 0], pos[:, 1]].unsqueeze(1)  # [cap, 1, hd]
        sin = self.rope_sin[pos[:, 0], pos[:, 1]].unsqueeze(1)

        self._cu_buf[:1].zero_()
        self._cu_buf[1:].copy_(count)

        # 4. 24 Pixtral transformer layers
        for attn_norm, ffn_norm, q_op, k_op, v_op, o_op, gate_op, up_op, down_op in self.layer_ops:
            attn_norm(self._hidden)
            q_op(self._norm_buf)
            k_op(self._norm_buf)
            v_op(self._norm_buf)
            _apply_rotary_inplace(self._q_buf.view(cap, nh, hd), cos, sin, self._rot_tmp)
            _apply_rotary_inplace(self._k_buf.view(cap, nh, hd), cos, sin, self._rot_tmp)
            self.attn()
            o_op(self._attn_out.view(cap, h))
            self._hidden.add_(self._o_buf)

            ffn_norm(self._hidden)
            gate_op(self._norm_buf)
            up_op(self._norm_buf)
            F.silu(self._gate_buf, inplace=True)
            self._gate_buf.mul_(self._up_buf)
            down_op(self._gate_buf)
            self._hidden.add_(self._down_buf)

        # 5. MultiModalProjector: RMSNorm -> PatchMerger -> linear_1 -> GELU(exact) -> linear_2
        self.proj_norm_op(self._hidden)
        torch.matmul(self._norm_buf.view(feat_cap, m2 * h), w.patch_merger.t(), out=self._proj_in)
        self.proj_l1(self._proj_in)
        torch.ops.aten.gelu.out(self._proj_mid, approximate="none", out=self._proj_mid)
        self.proj_l2(self._proj_mid)

        # 6. Check output finiteness, scatter valid features directly into arena, and write CompletionRecord
        torch.ops.flare.nemotron_vision_check_finite(
            self._proj_out,
            io.vision_num_patches,
            io.vision_slot,
            self._errors,
            cap,
            m2,
            text_hidden,
        )
        torch.ops.flare.nemotron_vision_scatter(
            self._proj_out,
            self.arena.arena,
            io.vision_num_patches,
            io.vision_slot,
            io.vision_feature_slot,
            io.vision_feature_offset,
            self._errors,
            feat_cap,
            m2,
            text_hidden,
            feature_slots,
            features_per_req,
        )
        torch.ops.flare.nemotron_vision_complete(
            self.completion_records,
            self.frame_index,
            self.submission_sequence,
            io.vision_slot,
            io.vision_generation,
            io.vision_num_patches,
            self._errors,
            max_active,
        )
