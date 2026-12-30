# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM-o 5.5 sliced-canvas patch uploads and generation-scoped image feature publication."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

from .config import (
    VISION_FEATURES_PER_REQUEST,
    VISION_MAX_IMAGES,
    VISION_MAX_PATCHES,
    VISION_MAX_VIEWS,
    VISION_NUM_POSITIONS,
    VISION_PATCHES_PER_FEATURE,
    VISION_PATCH_CAPACITIES,
    VISION_PATCH_FEATURES,
)
from .vision import PreparedVision, VisionMetadata

FEATURES = VISION_FEATURES_PER_REQUEST
MAX_IMAGES = VISION_MAX_IMAGES
PATCH_FEATURES = VISION_PATCH_FEATURES
PATCHES_PER_FEATURE = VISION_PATCHES_PER_FEATURE
PATCH_CAPACITIES = VISION_PATCH_CAPACITIES


@dataclass(frozen=True)
class VisionInputs:
    """Fixed-capacity device input buffers matching the Helios ``SlicedCanvas`` image upload ABI."""

    vision_pixel_values: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(
        cls,
        device: torch.device | str,
        *,
        max_patches: int = VISION_MAX_PATCHES,
    ) -> VisionInputs:
        if max_patches <= 0 or max_patches % PATCHES_PER_FEATURE != 0:
            raise ValueError(
                f"MiniCPM-o vision max_patches must be positive and divisible by {PATCHES_PER_FEATURE}"
            )
        return cls(
            vision_pixel_values=torch.zeros((max_patches, PATCH_FEATURES), dtype=torch.float32, device=device),
            vision_position_ids=torch.zeros((max_patches, 2), dtype=torch.int64, device=device),
            vision_cu_seqlens=torch.zeros(2, dtype=torch.int32, device=device),
            vision_num_patches=torch.zeros(1, dtype=torch.int32, device=device),
            vision_slot=torch.full((1,), -1, dtype=torch.int32, device=device),
            vision_generation=torch.zeros(1, dtype=torch.int64, device=device),
            vision_feature_offset=torch.zeros(1, dtype=torch.int32, device=device),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


class PreparedVisionGeneration:
    """Validate ``SlicedCanvas`` patch uploads, execute ``PreparedVision``, and publish soft tokens."""

    def __init__(
        self,
        encoder: PreparedVision,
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

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.encoder.scratch_tensors()

    def __call__(self) -> None:
        self.forward()

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        m2 = PATCHES_PER_FEATURE

        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // m2

        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % m2 == 0)
        valid &= (offset >= 0) & (offset + features <= s.arena.shape[1])
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])

        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        positions = i.vision_position_ids[:capacity]
        pos_ids = positions[:, 0]
        view_ids = positions[:, 1]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live | ((pos_ids >= 0) & (pos_ids < VISION_NUM_POSITIONS))).all()
        valid &= (~live | ((view_ids >= 0) & (view_ids < VISION_MAX_VIEWS))).all()

        # Verify that every view's patch count is a multiple of 16 and sums to `count`.
        live_views = torch.where(valid & live, view_ids, -1)
        view_counts = (live_views[None, :] == e._view_ids[:, None]).sum(dim=1, dtype=torch.int32)
        valid &= (~valid) | ((view_counts % m2 == 0).all() & (view_counts.sum(dtype=torch.int32) == count.reshape(())))

        errors = (~valid).to(torch.int32)
        usable_1d = valid & live
        usable_2d = usable_1d[:, None]
        metadata = VisionMetadata(
            pos_ids=torch.where(usable_1d, pos_ids, 0),
            view_ids=torch.where(usable_1d, view_ids, -1),
            num_patches=torch.where(valid, count, 0),
        )
        source = torch.where(usable_2d, pixels, 0).to(torch.bfloat16)
        output = e(source, metadata)

        valid_features = metadata.num_patches // m2
        feature_live = torch.arange(capacity // m2, device=count.device) < valid_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).int() * 64
        self.publish(output, valid_features, errors)
        return output, errors


__all__ = [
    "FEATURES",
    "MAX_IMAGES",
    "PATCHES_PER_FEATURE",
    "PATCH_CAPACITIES",
    "PATCH_FEATURES",
    "PreparedVisionGeneration",
    "VisionInputs",
]
