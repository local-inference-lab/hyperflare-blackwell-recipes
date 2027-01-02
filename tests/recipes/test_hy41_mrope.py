# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only Hy4.1-flash three-axis M-RoPE tables and vision continuation layout."""

from __future__ import annotations

import torch

from hyperflare_recipes.recipes.hy41.config import ROPE_SECTIONS
from hyperflare_recipes.recipes.hy41.decoder import rope_axes_for, rotary_embeddings
from hyperflare_recipes.recipes.hy41.pool import continuation_layout


def test_rope_axes_for_three_sections_hand_table():
    axes = rope_axes_for(ROPE_SECTIONS, 32)
    assert axes.dtype == torch.int64 and axes.shape == (32,)
    expected = [0, 1, 2] * 10 + [0, 0]
    assert axes.tolist() == expected


def test_rotary_embeddings_three_axis_equal_positions_match_one_dimensional():
    inverse = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    axes = rope_axes_for(ROPE_SECTIONS, 32)
    positions = torch.tensor([3, 7, 11, 4096], dtype=torch.int64)
    three_axis = positions[:, None].expand(-1, 3).contiguous()
    cos_1d, sin_1d = rotary_embeddings(positions, inverse)
    cos_3d, sin_3d = rotary_embeddings(three_axis, inverse, axes, 3)
    # HF keeps the rotation angles in FP32 (apply_rotary_pos_emb rotates in fp32).
    assert cos_3d.dtype == torch.float32 and sin_3d.dtype == torch.float32
    assert cos_3d.shape == (4, 64) and sin_3d.shape == (4, 64)
    assert torch.equal(cos_3d, cos_1d) and torch.equal(sin_3d, sin_1d)


def test_continuation_layout_declares_rotary_region_only_with_vision():
    assert continuation_layout(None, vision=True).rotary_region == "rotary_offset"
    assert continuation_layout(None, vision=False).rotary_region is None
    assert continuation_layout(None).rotary_region is None
