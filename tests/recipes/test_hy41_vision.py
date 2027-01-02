# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only Hy4.1-flash vision geometry, token expansion, and tower reference tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.hy41 import vision as v
from hyperflare_recipes.recipes.hy41 import contract as hy41_contract
from hyperflare_recipes.recipes.hy41.config import VISION_GEOMETRY, VISION_TOKEN_IDS

_EXL3_SNAPSHOT = os.environ.get("FLARE_HY41_EXL3_SNAPSHOT", "")
_SNAPSHOT_PRESENT = bool(_EXL3_SNAPSHOT) and (
    Path(_EXL3_SNAPSHOT) / "model.safetensors.index.json"
).is_file()


def test_geometry_constants_match_checkpoint_config():
    for key, expected in VISION_GEOMETRY.items():
        assert v.VISION_GEOMETRY[key] == expected
    assert v.IMAGE_TOKEN_IDS == (
        VISION_TOKEN_IDS["image_start_token_id"],
        VISION_TOKEN_IDS["image_end_token_id"],
        VISION_TOKEN_IDS["image_token_id"],
        VISION_TOKEN_IDS["image_newline_token_id"],
    )
    assert v.IMAGE_PAD_TOKEN_ID == VISION_TOKEN_IDS["image_token_id"] == 120120
    assert v.VISION_PATCH_DIM == 768
    assert v.VISION_POSITION_SIDE == 128


def test_smart_resize_matches_hf_bounds():
    assert v.smart_resize(1080, 1920) == (1088, 1920)
    assert v.smart_resize(4096, 4096) == (2048, 2048)
    assert v.smart_resize(16, 16) == (64, 64)
    with pytest.raises(ValueError, match="aspect ratio"):
        v.smart_resize(10, 2010)


def test_image_grid_derives_rows_cols_and_expansion():
    grid = v.image_grid(64, 96)
    assert grid.grid_thw == (1, 4, 6)
    assert grid.patches == 24
    assert (grid.rows, grid.cols) == (2, 3)
    assert grid.merged_tokens == 6
    assert grid.expanded_tokens == 8

    big = v.image_grid(4096, 4096)
    assert (big.resized_height, big.resized_width) == (2048, 2048)
    assert big.patches == v.VISION_MAX_PATCHES
    assert (big.rows, big.cols) == (64, 64)
    assert big.expanded_tokens == 64 * 65


def test_expand_image_tokens_matches_hy4_mrope_reference():
    grid = v.image_grid(64, 96)
    tokens, positions, indices = v.expand_image_tokens(
        [10, v.IMAGE_START_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID, v.IMAGE_END_TOKEN_ID, 20], [grid])
    assert tokens == [
        10, v.IMAGE_START_TOKEN_ID,
        v.IMAGE_PAD_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID,
        v.IMAGE_PAD_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID, v.IMAGE_PAD_TOKEN_ID,
        v.IMAGE_END_TOKEN_ID, 20,
    ]
    assert positions == [
        (0, 0, 0),
        (1, 1, 1),
        (2, 2, 2), (2, 2, 3), (2, 2, 4), (2, 2, 5),
        (2, 3, 2), (2, 3, 3), (2, 3, 4), (2, 3, 5),
        (6, 6, 6),
        (7, 7, 7),
    ]
    # HF expands every slot (including each row's newline slot) to the image
    # token and masked-scatters one feature per slot, so all 8 slots index features.
    assert indices == [-1, -1, 0, 1, 2, 3, 4, 5, 6, 7, -1, -1]


def test_expand_image_tokens_rejects_placeholder_mismatch():
    grid = v.image_grid(64, 96)
    with pytest.raises(ValueError, match="placeholder count"):
        v.expand_image_tokens([1, 2, 3], [grid])
    with pytest.raises(ValueError, match="placeholder count"):
        v.expand_image_tokens([v.IMAGE_PAD_TOKEN_ID], [grid, grid])


def test_interpolation_taps_are_identity_at_side_and_consistent_when_inside():
    # A 128x128 patch grid resizes identically (weight 1 on the exact row): a
    # point's four taps all resolve to the same 128x128 cell.
    grid = v.image_grid(2048, 2048)
    idx, weights = v.position_embedding_taps(grid)
    assert grid.grid_h == grid.grid_w == 128
    assert idx[0].tolist() == [0, 0, 0, 0]
    assert weights[0][0] == pytest.approx(1.0)
    assert sum(weights[0].tolist()) == pytest.approx(1.0)

    # Patch order matches patchify: first four patches are the top-left 2x2 block
    # at (y,x) = (0,0), (0,1), (1,0), (1,1).
    assert idx[:4, 0].tolist() == [0, 1, 128, 129]


def test_patchify_orders_merge_blocks_and_normalizes():
    grid = v.image_grid(64, 96)  # 4x6 patches -> 2x3 merge blocks
    height, width = grid.resized_height, grid.resized_width
    # encode (row, col) in the blue channel so patch order is observable.
    rgb = torch.zeros((height, width, 3), dtype=torch.uint8)
    for py in range(height):
        for px in range(width):
            rgb[py, px, 2] = (py // 16) * 8 + (px // 16)
    patches = v.patchify(rgb, grid)
    assert patches.shape == (grid.patches, 768)
    # First four rows are the top-left block's patches in (dh, dw) order:
    # (y,x) = (0,0),(0,1),(1,0),(1,1); channel 2 (blue) is offset 512 in the CHW patch.
    top_left = [0, 1, 8, 9]
    for index, expected in enumerate(top_left):
        assert float(patches[index, 512]) == pytest.approx((expected - 127.5) / 127.5, abs=1e-4)


def test_patchify_float_image_is_not_rescaled_by_the_uint8_path():
    """A float image above 1.0 is already in pixel units, not a uint8 0..255 range."""
    grid = v.image_grid(64, 96)
    rgb = torch.full((grid.resized_height, grid.resized_width, 3), 2.0, dtype=torch.float32)
    patches = v.patchify(rgb, grid)
    assert torch.allclose(patches, torch.full_like(patches, (2.0 - 0.5) / 0.5))


def test_image_processor_spec_fails_closed_without_engine_profile():
    from ignition.preparation.frontend import IMAGE_PROFILES

    if v.HY41_IMAGE_PROFILE in IMAGE_PROFILES:
        spec = v.image_processor_spec()
        assert spec.profile == v.HY41_IMAGE_PROFILE
    else:
        with pytest.raises(v.EngineVisionProfileMissing):
            v.image_processor_spec()


def test_frontend_contract_vision_off_matches_recipe_contract():
    assert v.frontend_contract(vision=False) == hy41_contract.FRONTEND


def test_reference_vision_forward_shapes_and_newline_appending():
    # Tiny synthetic tower (same op order, reduced width) to exercise the merger path.
    hidden, layers, heads, inter, out_hidden = 8, 1, 2, 16, 6
    config = v.VisionConfig(
        hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
        num_attention_heads=heads, out_hidden_size=out_hidden,
    )
    torch.manual_seed(0)
    weights = {
        "patch_weight": torch.randn(hidden, v.VISION_PATCH_DIM) * 0.02,
        "patch_bias": torch.zeros(hidden),
        "position_embedding": torch.randn(v.VISION_POSITION_SIDE ** 2, hidden) * 0.02,
        "perceive_norm": torch.ones(hidden),
        "image_newline": torch.full((out_hidden,), 7.0),
        "perceive_fc1_weight": torch.randn(hidden * 4, hidden * 4) * 0.02,
        "perceive_fc1_bias": torch.zeros(hidden * 4),
        "perceive_fc2_weight": torch.randn(out_hidden, hidden * 4) * 0.02,
        "perceive_fc2_bias": torch.zeros(out_hidden),
    }
    for layer in range(layers):
        p = f"vit.layers.{layer}"
        weights.update({
            f"{p}.input_layernorm.weight": torch.ones(hidden),
            f"{p}.input_layernorm.bias": torch.zeros(hidden),
            f"{p}.qkv_weight": torch.randn(3 * hidden, hidden) * 0.02,
            f"{p}.qkv_bias": torch.zeros(3 * hidden),
            f"{p}.o_weight": torch.randn(hidden, hidden) * 0.02,
            f"{p}.o_bias": torch.zeros(hidden),
            f"{p}.post_attention_layernorm.weight": torch.ones(hidden),
            f"{p}.post_attention_layernorm.bias": torch.zeros(hidden),
            f"{p}.fc1_weight": torch.randn(inter, hidden) * 0.02,
            f"{p}.fc1_bias": torch.zeros(inter),
            f"{p}.fc2_weight": torch.randn(hidden, inter) * 0.02,
            f"{p}.fc2_bias": torch.zeros(hidden),
        })
    grid = v.image_grid(64, 96)  # 1 row of 2 x 3 merged blocks -> 2 * 4 = 8 slots
    patches = torch.randn(grid.patches, v.VISION_PATCH_DIM)
    output = v.reference_vision_forward(weights, patches, [grid], config=config)
    assert output.shape == (grid.expanded_tokens, out_hidden)
    # The fourth slot of each merged row is the appended image_newline feature.
    assert torch.allclose(output[3], torch.full((out_hidden,), 7.0))
    assert torch.allclose(output[7], torch.full((out_hidden,), 7.0))


def test_vision_weight_names_cover_checkpoint_check_against_snapshot():
    names = v.vision_weight_names()
    assert len(names) == len(set(names))
    assert "vit.perceive.image_newline" in names
    assert "vit.layers.26.self_attn.o_proj.trellis" in names
    assert "vit.embeddings.position_embedding.weight" in names


@pytest.mark.skipif(not _SNAPSHOT_PRESENT, reason="set FLARE_HY41_EXL3_SNAPSHOT to the local Hy4.1 EXL3 snapshot")
def test_snapshot_tower_lines_decode_to_logical_shapes():
    """Decode one real ViT line: the EXL3 K=6 MUL1 projection is padded to 4352 -> 4304."""
    from safetensors import safe_open

    snapshot = Path(_EXL3_SNAPSHOT)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = {}
    for key in ("vit.layers.0.mlp.dense_h_to_4h", "vit.layers.0.mlp.dense_4h_to_h"):
        for suffix in ("trellis", "suh", "svh", "mul1", "bias"):
            name = f"{key}.{suffix}"
            shards.setdefault(index["weight_map"][name], []).append(name)
    with safe_open(str(snapshot / next(iter(shards))), framework="pt") as handle:
        read = handle.get_tensor
        fc1_w, fc1_b = v._decode_exl3_linear(read, "vit.layers.0.mlp.dense_h_to_4h", out_dim=4304, in_dim=1152)
        fc2_w, fc2_b = v._decode_exl3_linear(read, "vit.layers.0.mlp.dense_4h_to_h", out_dim=1152, in_dim=4304)
    assert tuple(fc1_w.shape) == (4304, 1152) and tuple(fc1_b.shape) == (4304,)
    assert tuple(fc2_w.shape) == (1152, 4304) and tuple(fc2_b.shape) == (1152,)
    assert bool(torch.isfinite(fc1_w).all()) and bool(torch.isfinite(fc2_w).all())


@pytest.mark.skipif(not _SNAPSHOT_PRESENT, reason="set FLARE_HY41_EXL3_SNAPSHOT to the local Hy4.1 EXL3 snapshot")
def test_snapshot_declares_every_vision_weight_key():
    snapshot = Path(_EXL3_SNAPSHOT)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    present = set(index["weight_map"])
    assert set(v.vision_weight_names()) <= present
    assert sum(1 for key in present if key.startswith("vit.")) == 927


# ---- video (HYV4VLVideoProcessor + replace_video_token + get_rope_index) ----


def test_video_grid_matches_hf_frame_budget():
    grid = v.video_grid(3, 64, 128)
    assert grid.grid_t == 3
    assert grid.resized_height == 64 and grid.resized_width == 128
    assert (grid.rows, grid.cols) == (2, 4)
    assert grid.frame_expanded_tokens == 2 * (4 + 1)
    assert grid.expanded_tokens == 3 * grid.frame_expanded_tokens


def test_video_grid_shrinks_when_the_token_budget_binds():
    grid = v.video_grid(200, 1024, 1024)
    budget = v.VIDEO_MAX_PIXELS // v.VISION_FACTOR ** 2
    assert grid.grid_t * grid.rows * (grid.cols + 1) <= budget
    assert grid.resized_height <= 1024 and grid.resized_width <= 1024
    # idempotent on its own output (HF smart_resize contract)
    assert v.video_smart_resize(grid.resized_height, grid.resized_width, 200) == (
        grid.resized_height, grid.resized_width)
    with pytest.raises(ValueError, match="positive"):
        v.video_grid(0, 64, 64)
    with pytest.raises(ValueError, match="aspect ratio"):
        v.video_grid(2, 10, 2010)


def test_expand_video_tokens_lines_up_delimiters_and_mrope():
    grid = v.video_grid(2, 64, 96)  # grid_t=2, rows=2, cols=3, frame_expanded=8
    assert (grid.grid_t, grid.rows, grid.cols) == (2, 2, 3)
    tokens, positions, indices = v.expand_video_tokens(
        [10, v.VIDEO_PAD_TOKEN_ID, 20], [grid], add_timestamps=True, tokenize=lambda _text: [700])
    frame = grid.frame_expanded_tokens
    # 1 text + 2 timestamps + 2*(start + 8 pads + end) + 1 text
    assert len(tokens) == 1 + 2 + 2 * (frame + 2) + 1
    assert tokens.count(v.VIDEO_PAD_TOKEN_ID) == 2 * frame
    assert tokens.count(v.IMAGE_START_TOKEN_ID) == 2
    assert tokens.count(v.IMAGE_END_TOKEN_ID) == 2
    # token 10 at 0, then each temporal patch's timestamp immediately precedes its frame:
    # <ts> start pads end <ts> start pads end
    assert tokens[:4] == [10, 700, v.IMAGE_START_TOKEN_ID, v.VIDEO_PAD_TOKEN_ID]
    end = tokens.index(v.IMAGE_END_TOKEN_ID)
    assert tokens[end + 1] == 700                      # 2nd timestamp follows the 1st frame
    assert tokens[end + 2] == v.IMAGE_START_TOKEN_ID
    assert tokens.count(700) == 2
    visual = [i for i, idx in enumerate(indices) if idx >= 0]
    assert len(visual) == 2 * frame
    assert indices[visual[0]] == 0 and indices[visual[-1]] == 2 * frame - 1
    # token 10@0, ts@1, start@2 -> pads base 3; rows=2 so the second row is current+1
    assert positions[visual[0]:visual[0] + 4] == [(3, 3, 3), (3, 3, 4), (3, 3, 5), (3, 3, 6)]
    assert positions[visual[4]:visual[4] + 4] == [(3, 4, 3), (3, 4, 4), (3, 4, 5), (3, 4, 6)]
    # frame 2: current += max(rows, cols+1)=4 -> end@7; ts@8, start@9, pads base 10
    end = visual[0] + frame
    assert tokens[end] == v.IMAGE_END_TOKEN_ID
    assert tokens[end + 1] == 700 and tokens[end + 2] == v.IMAGE_START_TOKEN_ID
    assert positions[visual[frame]] == (10, 10, 10)
    # the trailing text token is not visual and has its own 1-D position
    assert indices[-1] == -1 and positions[-1] == (positions[-1][0],) * 3


def test_expand_video_tokens_requires_tokenizer_for_timestamps_and_counts_pads():
    grid = v.video_grid(2, 64, 96)
    with pytest.raises(ValueError, match="tokenize"):
        v.expand_video_tokens([v.VIDEO_PAD_TOKEN_ID], [grid], add_timestamps=True)
    with pytest.raises(ValueError, match="placeholder count"):
        v.expand_video_tokens([1, 2], [grid])
    # without timestamps the frame starts immediately
    tokens, positions, indices = v.expand_video_tokens(
        [v.VIDEO_PAD_TOKEN_ID], [grid], add_timestamps=False)
    assert tokens[0] == v.IMAGE_START_TOKEN_ID
    assert positions[1] == (1, 1, 1)


def test_video_timestamps_default_to_temporal_indices():
    assert v.video_timestamp_text(None, 3) == ["<0.0 seconds>", "<1.0 seconds>", "<2.0 seconds>"]
    assert v.video_timestamp_text([0.5, 1.0, 1.5], 3) == [
        "<0.5 seconds>", "<1.0 seconds>", "<1.5 seconds>"]
    assert v.video_timestamp_text([0.5], 3) == ["<0.0 seconds>", "<1.0 seconds>", "<2.0 seconds>"]


def test_reference_video_forward_runs_each_frame_through_the_image_tower():
    hidden, inter, out_hidden = 8, 16, 6
    config = v.VisionConfig(hidden_size=hidden, intermediate_size=inter, num_hidden_layers=1,
                            num_attention_heads=2, out_hidden_size=out_hidden,
                            position_side=v.VISION_POSITION_SIDE)
    torch.manual_seed(0)
    weights = {
        "patch_weight": torch.randn(hidden, v.VISION_PATCH_DIM) * 0.02,
        "patch_bias": torch.zeros(hidden),
        "position_embedding": torch.randn(v.VISION_POSITION_SIDE ** 2, hidden) * 0.02,
        "perceive_norm": torch.ones(hidden),
        "image_newline": torch.full((out_hidden,), 7.0),
        "perceive_fc1_weight": torch.randn(hidden * 4, hidden * 4) * 0.02,
        "perceive_fc1_bias": torch.zeros(hidden * 4),
        "perceive_fc2_weight": torch.randn(out_hidden, hidden * 4) * 0.02,
        "perceive_fc2_bias": torch.zeros(out_hidden),
        "vit.layers.0.input_layernorm.weight": torch.ones(hidden),
        "vit.layers.0.input_layernorm.bias": torch.zeros(hidden),
        "vit.layers.0.qkv_weight": torch.randn(3 * hidden, hidden) * 0.02,
        "vit.layers.0.qkv_bias": torch.zeros(3 * hidden),
        "vit.layers.0.o_weight": torch.randn(hidden, hidden) * 0.02,
        "vit.layers.0.o_bias": torch.zeros(hidden),
        "vit.layers.0.post_attention_layernorm.weight": torch.ones(hidden),
        "vit.layers.0.post_attention_layernorm.bias": torch.zeros(hidden),
        "vit.layers.0.fc1_weight": torch.randn(inter, hidden) * 0.02,
        "vit.layers.0.fc1_bias": torch.zeros(inter),
        "vit.layers.0.fc2_weight": torch.randn(hidden, inter) * 0.02,
        "vit.layers.0.fc2_bias": torch.zeros(hidden),
    }
    grid = v.video_grid(2, 64, 96)
    frames = [torch.zeros((grid.resized_height, grid.resized_width, 3), dtype=torch.uint8)
              for _ in range(grid.grid_t)]
    out = v.reference_video_forward(weights, frames, grid, config=config)
    assert out.shape == (grid.expanded_tokens, out_hidden)
    # each frame's row-newline slot carries the learned newline feature
    frame = grid.frame_expanded_tokens
    assert torch.allclose(out[frame - 1], torch.full((out_hidden,), 7.0))
    assert torch.allclose(out[2 * frame - 1], torch.full((out_hidden,), 7.0))
    with pytest.raises(ValueError, match="expected 2 frames"):
        v.reference_video_forward(weights, frames[:1], grid, config=config)


def test_expand_prompt_tokens_shares_one_cursor_across_image_and_video():
    ig, vg = v.image_grid(64, 96), v.video_grid(2, 64, 96)
    tokens, positions, indices = v.expand_prompt_tokens(
        [5, v.IMAGE_PAD_TOKEN_ID, v.VIDEO_PAD_TOKEN_ID, 6], [ig], [vg], add_timestamps=False)
    img_only = v.expand_image_tokens([5, v.IMAGE_PAD_TOKEN_ID], [ig])
    assert tokens[:len(img_only[0])] == img_only[0]
    assert positions[:len(img_only[1])] == img_only[1]
    # the video span continues the image's cursor, not a fresh one
    assert positions[len(img_only[1])][0] > img_only[1][-1][0]
    assert max(indices) + 1 == len([i for i in indices if i >= 0])
    # a video-only call is unchanged
    assert v.expand_prompt_tokens([v.VIDEO_PAD_TOKEN_ID], [], [vg], add_timestamps=False) == \
        v.expand_video_tokens([v.VIDEO_PAD_TOKEN_ID], [vg], add_timestamps=False)
