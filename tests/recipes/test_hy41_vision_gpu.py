# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only Hy4.1-flash vision tower graph parity against the reference."""

from __future__ import annotations

import torch

from hyperflare_recipes.recipes.hy41 import vision as v
from hyperflare_recipes.recipes.hy41 import vision_gpu


def _synthetic_weights(hidden: int, layers: int, inter: int, out_hidden: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    weights: dict[str, torch.Tensor] = {
        "patch_weight": torch.randn(hidden, v.VISION_PATCH_DIM) * 0.1,
        "patch_bias": torch.randn(hidden) * 0.1,
        "position_embedding": torch.randn(v.VISION_POSITION_SIDE ** 2, hidden) * 0.1,
        "perceive_norm": torch.ones(hidden),
        "image_newline": torch.full((out_hidden,), 7.0),
        "perceive_fc1_weight": torch.randn(hidden * 4, hidden * 4) * 0.1,
        "perceive_fc1_bias": torch.randn(hidden * 4) * 0.1,
        "perceive_fc2_weight": torch.randn(out_hidden, hidden * 4) * 0.1,
        "perceive_fc2_bias": torch.randn(out_hidden) * 0.1,
    }
    for layer in range(layers):
        p = f"vit.layers.{layer}"
        weights.update({
            f"{p}.input_layernorm.weight": torch.ones(hidden),
            f"{p}.input_layernorm.bias": torch.zeros(hidden),
            f"{p}.qkv_weight": torch.randn(3 * hidden, hidden) * 0.1,
            f"{p}.qkv_bias": torch.zeros(3 * hidden),
            f"{p}.o_weight": torch.randn(hidden, hidden) * 0.1,
            f"{p}.o_bias": torch.zeros(hidden),
            f"{p}.post_attention_layernorm.weight": torch.ones(hidden),
            f"{p}.post_attention_layernorm.bias": torch.zeros(hidden),
            f"{p}.fc1_weight": torch.randn(inter, hidden) * 0.1,
            f"{p}.fc1_bias": torch.zeros(inter),
            f"{p}.fc2_weight": torch.randn(hidden, inter) * 0.1,
            f"{p}.fc2_bias": torch.zeros(hidden),
        })
    return weights


def test_prepared_hy4_vision_matches_reference_and_zero_pads():
    hidden, layers, heads, inter, out_hidden = 8, 1, 2, 16, 6
    config = v.VisionConfig(
        hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
        num_attention_heads=heads, out_hidden_size=out_hidden,
    )
    weights = _synthetic_weights(hidden, layers, inter, out_hidden)
    grid = v.image_grid(64, 64)  # 4x4 patches -> 2x2 merged features
    assert (grid.grid_h, grid.grid_w, grid.patches) == (4, 4, 16)

    patches = torch.randn(grid.patches, v.VISION_PATCH_DIM)
    indices, tap_weights = v.position_embedding_taps(grid)
    rows, cols = grid.rows, grid.cols

    capacity = 2 * grid.patches
    metadata = vision_gpu.VisionMetadata(
        interpolation_indices=torch.zeros((capacity, 4), dtype=torch.int64),
        interpolation_weights=torch.zeros((capacity, 4), dtype=torch.float32),
        position_ids=torch.zeros((capacity, 2), dtype=torch.int64),
        cu_seqlens=torch.tensor([0, grid.patches], dtype=torch.int32),
        num_patches=torch.tensor([grid.patches], dtype=torch.int32),
    )
    metadata.interpolation_indices[:grid.patches] = indices
    metadata.interpolation_weights[:grid.patches] = tap_weights
    pixels = torch.zeros((capacity, v.VISION_PATCH_DIM), dtype=torch.float32)
    pixels[:grid.patches] = patches

    encoder = vision_gpu.PreparedHy4Vision(weights, config, capacity)
    output = encoder(pixels, metadata)
    assert output.shape == (capacity // 4, out_hidden)
    assert output.dtype == torch.bfloat16

    reference = v.reference_vision_forward(weights, patches, [grid], config=config)
    reference = reference.view(rows, cols + 1, out_hidden)[:, :cols].reshape(grid.merged_tokens, out_hidden)
    got = output[:grid.merged_tokens].float()
    cosine = torch.nn.functional.cosine_similarity(got.flatten(), reference.float().flatten(), dim=0)
    assert cosine > 0.999
    assert (got - reference.float()).abs().max() < 0.02

    # Rows beyond num_patches // 4 stay zero.
    assert torch.equal(output[grid.merged_tokens:], torch.zeros_like(output[grid.merged_tokens:]))
