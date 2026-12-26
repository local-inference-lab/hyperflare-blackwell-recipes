# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pinned DFlash2 and MMFlash DFlash draft checkpoints and feature geometry for Qwen dense models."""

from __future__ import annotations

import json
from pathlib import Path

REPOSITORY = "incoai/Qwen3.8-27B-DFlash2"
REVISION = "015e795645c74b1a0eeef3b570031fb62e769bc5"
DRAFT_BYTES_27B = 3_953_666_560
PROFILE = dict(hidden_size=5120, intermediate_size=17408, num_hidden_layers=5,
    num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=248320,
    max_position_embeddings=262144, num_target_layers=64, rms_norm_eps=1e-6, sliding_window=2048,
    rope_parameters=dict(rope_type="default", rope_theta=10000000),
    dflash_config=dict(block_size=8, conv_kernel_size=2, conv_group_size=16, selector_rank=256,
        selector_top_k=16, mask_token_id=248070, target_layer_ids=[5, 19, 33, 47, 61]))

MMFLASH_9B_REPOSITORY = "FSCCS/Qwen3.5-9B-MMFlash"
MMFLASH_9B_REVISION = "d41c2801c3dde5656f266f8c25489698f975cbbd"
# BF16 tensor payload plus stacked context_kv for the pinned Qwen3.5-9B MMFlash DFlashDraftModel checkpoint.
DRAFT_BYTES_9B = 2_181_138_944
MMFLASH_9B_PROFILE = dict(
    hidden_size=4096,
    intermediate_size=12288,
    num_hidden_layers=5,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=248320,
    draft_vocab_size=248320,
    max_position_embeddings=262144,
    num_target_layers=32,
    rms_norm_eps=1e-6,
    block_size=16,
    use_sliding_window=False,
    sliding_window=None,
    rope_parameters=dict(rope_type="default", rope_theta=10000000),
    dflash_config=dict(mask_token_id=248070, target_layer_ids=[1, 8, 15, 22, 29]),
)

GEOMETRY_27B = (5120, 64, 4, 256, 16, 48)
GEOMETRY_9B = (4096, 32, 4, 256, 16, 32)

_PINNED_SOURCES = {
    GEOMETRY_27B: (REPOSITORY, REVISION),
    GEOMETRY_9B: (MMFLASH_9B_REPOSITORY, MMFLASH_9B_REVISION),
}

_PINNED_DFLASH_PROFILES = {
    GEOMETRY_9B: MMFLASH_9B_PROFILE,
}


def _target_geometry(target) -> tuple[int, int, int, int, int, int]:
    return (
        target.hidden,
        len(target.layers),
        target.text["num_key_value_heads"],
        target.text["head_dim"],
        target.gdn_key_heads,
        target.gdn_value_heads,
    )


def draft_source(
    geometry: tuple[int, int, int, int, int, int] | None,
    *,
    draft_bytes: int | None = None,
) -> tuple[str, str]:
    """Return the pinned Hugging Face (repository, revision) for a Qwen dense text geometry."""
    if geometry is not None:
        if geometry in _PINNED_SOURCES:
            return _PINNED_SOURCES[geometry]
        raise ValueError(f"no pinned draft checkpoint for Qwen dense geometry {geometry}")
    if draft_bytes == DRAFT_BYTES_9B:
        return MMFLASH_9B_REPOSITORY, MMFLASH_9B_REVISION
    return REPOSITORY, REVISION


def from_dict(text: dict, target, *, expected: dict | None = None):
    if text.get("architectures") == ["DFlashDraftModel"]:
        from hyperflare_recipes.components.dflash import DFlashConfig

        if expected is None:
            geometry = _target_geometry(target)
            if geometry not in _PINNED_DFLASH_PROFILES:
                raise ValueError(
                    f"DFlashDraftModel has no pinned Qwen dense profile for target geometry {geometry}"
                )
            expected = _PINNED_DFLASH_PROFILES[geometry]
        return DFlashConfig.from_dict(
            text,
            target_hidden=target.hidden,
            target_vocabulary=target.vocabulary,
            target_layers=len(target.layers),
            expected=expected,
        )
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    return DFlash2Config.from_dict(
        text,
        target_hidden=target.hidden,
        target_vocabulary=target.vocabulary,
        target_layers=len(target.layers),
        expected=PROFILE if expected is None else expected,
    )


def load(snapshot: str | Path, target, *, expected: dict | None = None):
    raw = json.loads((Path(snapshot) / "config.json").read_text())
    return from_dict(raw, target, expected=expected)
