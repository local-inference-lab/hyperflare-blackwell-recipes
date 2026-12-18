# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk Pixtral patch uploads and generation-scoped image feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.pixtral_vision_sm103 import (
    PixtralVisionMetadata,
    PreparedPixtralVisionEncoder,
)
from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.triton import launch_triton, prepare_triton

from .config import (
    VISION_MAX_GRID,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
    VISION_PATCHES_PER_FEATURE,
)


@triton.jit
def _validate_vision_patches_kernel(
    PixelsF32,
    PositionsI64,
    NumPatches,
    BadFlag,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    MAX_GRID: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Check finiteness of active patch pixels and grid bounds of active 2D positions."""
    row = tl.program_id(0).to(tl.int64)
    if row >= ROWS:
        return
    n_p = tl.load(NumPatches).to(tl.int64)
    if row >= n_p:
        return
    r = tl.load(PositionsI64 + row * 2)
    c_pos = tl.load(PositionsI64 + row * 2 + 1)
    bad_pos = (r < 0) | (r >= MAX_GRID) | (c_pos < 0) | (c_pos >= MAX_GRID)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < COLS
    vals = tl.load(PixelsF32 + row * COLS + cols, mask=mask, other=0.0)
    # NaN or Inf fails (vals - vals == 0.0)
    bad_pix = tl.sum(tl.where(mask & ((vals - vals) != 0.0), 1, 0), axis=0) > 0
    if bad_pos | bad_pix:
        tl.atomic_or(BadFlag, 1)


@triton.jit
def _mask_vision_positions_kernel(
    PositionsIn,
    PositionsOut,
    ValidFlag,
    NumPatches,
    ROWS: tl.constexpr,
):
    """Write active 2D positions to encoder metadata, filling inactive/invalid rows with -1."""
    row = tl.program_id(0).to(tl.int64)
    if row >= ROWS:
        return
    valid = tl.load(ValidFlag) != 0
    n_p = tl.load(NumPatches).to(tl.int64)
    if valid & (row < n_p):
        r = tl.load(PositionsIn + row * 2)
        c = tl.load(PositionsIn + row * 2 + 1)
    else:
        r = tl.cast(-1, tl.int64)
        c = tl.cast(-1, tl.int64)
    tl.store(PositionsOut + row * 2, r)
    tl.store(PositionsOut + row * 2 + 1, c)


@triton.jit
def _check_vision_output_finite_kernel(
    OutputBf16,
    NumFeatures,
    BadFlag,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Check finiteness of active vision output feature rows without intermediate allocations."""
    row = tl.program_id(0).to(tl.int64)
    if row >= ROWS:
        return
    n_f = tl.load(NumFeatures).to(tl.int64)
    if row >= n_f:
        return
    bad = tl.cast(0, tl.int32)
    for base in range(0, COLS, BLOCK_C):
        offs = base + tl.arange(0, BLOCK_C)
        mask = offs < COLS
        vals = tl.load(OutputBf16 + row * COLS + offs, mask=mask, other=0.0).to(tl.float32)
        bad |= tl.where(tl.sum(tl.where(mask & ((vals - vals) != 0.0), 1, 0), axis=0) > 0, 1, 0)
    if bad != 0:
        tl.atomic_or(BadFlag, 1)


@dataclass(frozen=True)
class VisionInputs:
    """Host-to-device upload buffers shared across all captured Pixtral vision buckets."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_num_features: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> VisionInputs:
        patches = max(VISION_PATCH_CAPACITIES)
        return cls(
            vision_pixel_values=torch.zeros(
                (patches, VISION_PATCH_FEATURES), dtype=torch.float32, device=device
            ),
            vision_position_ids=torch.full((patches, 2), -1, dtype=torch.int64, device=device),
            vision_cu_seqlens=torch.zeros(2, dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros(1, dtype=torch.int32, device=device),
            vision_num_features=torch.zeros(1, dtype=torch.int32, device=device),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros(1, dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedNemoChonkVisionGeneration:
    """Validate uploaded Pixtral patches, run one captured vision bucket, and publish features."""

    def __init__(
        self,
        encoder: PreparedPixtralVisionEncoder,
        inputs: VisionInputs,
        state,
        completion,
        frame: torch.Tensor,
        sequence: torch.Tensor,
    ) -> None:
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

        device = inputs.vision_num_patches.device
        capacity = encoder.capacity
        feat_cap = capacity // VISION_PATCHES_PER_FEATURE
        text_dim = int(encoder.scratch.output.shape[1])
        self._input_bad = torch.zeros(1, dtype=torch.int32, device=device)
        self._output_bad = torch.zeros(1, dtype=torch.int32, device=device)
        self._valid_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        self._valid_features = torch.zeros(1, dtype=torch.int32, device=device)

        self._validate_args = (
            inputs.vision_pixel_values[:capacity],
            inputs.vision_position_ids[:capacity],
            inputs.vision_num_patches,
            self._input_bad,
            capacity,
            VISION_PATCH_FEATURES,
            VISION_MAX_GRID,
            triton.next_power_of_2(VISION_PATCH_FEATURES),
        )
        self._validate_compiled = prepare_triton(
            _validate_vision_patches_kernel,
            self._validate_args,
            (capacity, 1, 1),
            num_warps=4,
        ).compiled

        self._mask_pos_args = (
            inputs.vision_position_ids[:capacity],
            encoder.metadata.position_ids,
            self._valid_i32,
            inputs.vision_num_patches,
            capacity,
        )
        self._mask_pos_compiled = prepare_triton(
            _mask_vision_positions_kernel,
            self._mask_pos_args,
            (capacity, 1, 1),
            num_warps=1,
        ).compiled

        self._check_out_args = (
            encoder.scratch.output,
            self._valid_features,
            self._output_bad,
            feat_cap,
            text_dim,
            1024,
        )
        self._check_out_compiled = prepare_triton(
            _check_vision_output_finite_kernel,
            self._check_out_args,
            (feat_cap, 1, 1),
            num_warps=4,
        ).compiled

    def __call__(self) -> None:
        e, i, s = self.encoder, self.inputs, self.state
        r = s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count = i.vision_num_patches
        offset = i.vision_feature_offset
        features = count // VISION_PATCHES_PER_FEATURE

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = (
            current
            & (count > 0)
            & (count <= capacity)
            & (count % VISION_PATCHES_PER_FEATURE == 0)
            & (i.vision_num_features == features)
        )
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | (
            (s.generation[slot] == i.vision_generation) & (s.count[slot] == offset)
        )
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        self._input_bad.zero_()
        launch_triton(
            _validate_vision_patches_kernel,
            self._validate_compiled,
            self._validate_args,
            (capacity, 1, 1),
            num_warps=4,
        )
        valid &= self._input_bad == 0

        # Verify the final active patch describes an even 2x2-mergeable (H_p, W_p) grid matching count.
        positions = i.vision_position_ids[:capacity]
        last_idx = (count - 1).clamp(0, capacity - 1).long()
        last_pos = positions[last_idx].reshape(2)
        h_p = last_pos[0] + 1
        w_p = last_pos[1] + 1
        valid &= (h_p >= 2) & (w_p >= 2) & ((h_p % 2) == 0) & ((w_p % 2) == 0)
        valid &= (h_p * w_p) == count.long()

        self._valid_i32.copy_(valid.to(torch.int32))
        launch_triton(
            _mask_vision_positions_kernel,
            self._mask_pos_compiled,
            self._mask_pos_args,
            (capacity, 1, 1),
            num_warps=1,
        )
        e.metadata.cu_seqlens.copy_(torch.where(valid, i.vision_cu_seqlens, 0))
        e.metadata.num_patches.copy_(torch.where(valid, count, 0))

        # _cast_mask_pixels_kernel zeros rows >= num_patches before loading pixels,
        # so invalid/inactive rows never load from vision_pixel_values.
        output = e(i.vision_pixel_values[:capacity])

        self._valid_features.copy_(e.metadata.num_patches // VISION_PATCHES_PER_FEATURE)
        self._output_bad.zero_()
        feat_cap = capacity // VISION_PATCHES_PER_FEATURE
        launch_triton(
            _check_vision_output_finite_kernel,
            self._check_out_compiled,
            self._check_out_args,
            (feat_cap, 1, 1),
            num_warps=4,
        )
        errors = (~valid).to(torch.int32) | (self._output_bad != 0).to(torch.int32) * 64
        self.publish(output, self._valid_features, errors)
