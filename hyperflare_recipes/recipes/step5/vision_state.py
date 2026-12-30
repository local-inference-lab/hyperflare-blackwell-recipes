# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate crop and overview geometry and publish request-owned image features."""

import torch

from ignition.components.vision_delivery import PreparedFeaturePublication

from .vision import FEATURES


class PreparedVisionGeneration:
    def __init__(self, encoder, state, completion, frame, sequence):
        self.encoder, self.state = encoder, state
        self.publish = PreparedFeaturePublication(state, encoder.inputs, completion, frame, sequence)

    def __call__(self):
        e, s = self.encoder, self.state
        i, r = e.inputs, s.requests
        capacity = e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, features, offset = i.vision_num_patches, i.vision_num_features, i.vision_feature_offset
        valid = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        valid &= (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid &= (count > 0) & (count <= capacity) & (count == features * 16)
        valid &= (offset >= 0) & (offset + features <= FEATURES)
        valid &= (offset == 0) | ((s.generation[slot] == i.vision_generation) & (s.count[slot] == offset))
        cu = i.vision_cu_seqlens
        lengths = cu[1:] - cu[:-1]
        valid &= (cu[0] == 0) & (cu[-1] == count) & ((lengths == 0) | (lengths == 1296) | (lengths == 2704)).all()
        valid &= ((lengths == 2704).sum() == 1)
        live = torch.arange(capacity, device=count.device) < count
        positions = i.vision_position_ids[:capacity]
        indices, weights = i.vision_interpolation_indices[:capacity], i.vision_interpolation_weights[:capacity]
        valid &= (~live[:, None] | torch.isfinite(i.vision_pixel_values[:capacity])).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < 52))).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < 2704))).all()
        valid &= (~live[:, None] | (torch.isfinite(weights) & (weights >= 0) & (weights <= 1))).all()
        valid &= (~live | ((weights.sum(-1) - 1).abs() < 1e-5)).all()
        first_active = torch.arange(capacity // 4, device=count.device) < count // 4
        first_source = i.vision_downsample1_indices[:capacity // 4]
        valid &= (~first_active[:, None] | ((first_source >= -1) & (first_source < count))).all()
        second_active = torch.arange(capacity // 16, device=count.device) < count // 16
        second_source = i.vision_downsample2_indices[:capacity // 16]
        valid &= (~second_active[:, None] | ((second_source >= -1) & (second_source < count // 4))).all()
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        errors = (~valid).to(torch.int32)
        patches = torch.where(valid & live[:, None], i.vision_pixel_values[:capacity], 0).bfloat16()
        positions = torch.where(valid & live[:, None], positions, 0)
        interpolation_indices = torch.where(valid & live[:, None], indices, 0)
        interpolation_weights = torch.where(valid & live[:, None], weights, 0)
        first_indices = torch.where(valid & first_active[:, None], first_source, -1)
        second_indices = torch.where(valid & second_active[:, None], second_source, -1)
        cu = torch.where(valid, cu, 0)
        num_features = torch.where(valid, features, 0)
        output = e(patches, positions, interpolation_indices, interpolation_weights, first_indices, second_indices, cu)
        active = torch.arange(capacity // 16, device=count.device) < features
        errors = errors | (~((~active[:, None]) | torch.isfinite(output)).all()).int() * 64
        self.publish(output, num_features, errors)
