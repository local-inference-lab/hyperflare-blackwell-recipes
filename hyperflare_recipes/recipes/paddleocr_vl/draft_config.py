# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DFlash2 draft geometry contract for PaddleOCR-VL (2L GQA, block_size=8, taps=[3, 8, 13, 16])."""

from __future__ import annotations

from pathlib import Path

from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

from .config import (
    HEAD_DIM,
    HIDDEN,
    INTER,
    KV_HEADS,
    NUM_LAYERS,
    Q_HEADS,
    VOCABULARY,
)

DRAFT_SUBDIR = "dflash2"

DRAFT_LAYERS = 2
DRAFT_Q_HEADS = Q_HEADS      # 16
DRAFT_KV_HEADS = KV_HEADS    # 2
DRAFT_HEAD_DIM = HEAD_DIM    # 128
DRAFT_SLIDING_WINDOW = 2048
DRAFT_BLOCK_SIZE = 8
DRAFT_CONV_KERNEL_SIZE = 2
DRAFT_CONV_GROUP_SIZE = 16
DRAFT_SELECTOR_RANK = 128
DRAFT_SELECTOR_TOP_K = 16
DRAFT_MASK_TOKEN_ID = 100274  # <mask:1> verified in PaddleOCR-VL tokenizer.json
DRAFT_RMS_NORM_EPS = 1e-5
DRAFT_ROPE_THETA = 500000
# Excludes final layer 17 so cache_only_last=True applies on non-terminal prefill chunks.
DRAFT_TARGET_LAYER_IDS = [3, 8, 13, 16]

PROFILE = dict(
    hidden_size=HIDDEN,
    intermediate_size=INTER,
    num_hidden_layers=DRAFT_LAYERS,
    num_attention_heads=DRAFT_Q_HEADS,
    num_key_value_heads=DRAFT_KV_HEADS,
    head_dim=DRAFT_HEAD_DIM,
    vocab_size=VOCABULARY,
    max_position_embeddings=131072,
    num_target_layers=NUM_LAYERS,
    rms_norm_eps=DRAFT_RMS_NORM_EPS,
    sliding_window=DRAFT_SLIDING_WINDOW,
    is_causal=False,
    rope_parameters=dict(rope_type="default", rope_theta=DRAFT_ROPE_THETA),
    dflash_config=dict(
        block_size=DRAFT_BLOCK_SIZE,
        conv_kernel_size=DRAFT_CONV_KERNEL_SIZE,
        conv_group_size=DRAFT_CONV_GROUP_SIZE,
        selector_rank=DRAFT_SELECTOR_RANK,
        selector_top_k=DRAFT_SELECTOR_TOP_K,
        mask_token_id=DRAFT_MASK_TOKEN_ID,
        target_layer_ids=list(DRAFT_TARGET_LAYER_IDS),
    ),
)


def default_config_dict() -> dict:
    return {
        "model_type": "qwen3",
        "architectures": ["DFlash2DraftModel"],
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "is_causal": False,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": DRAFT_LAYERS,
        "num_attention_heads": DRAFT_Q_HEADS,
        "num_key_value_heads": DRAFT_KV_HEADS,
        "head_dim": DRAFT_HEAD_DIM,
        "vocab_size": VOCABULARY,
        "num_target_layers": NUM_LAYERS,
        "sliding_window": DRAFT_SLIDING_WINDOW,
        "max_position_embeddings": 131072,
        "layer_types": ["sliding_attention"] * DRAFT_LAYERS,
        "rms_norm_eps": DRAFT_RMS_NORM_EPS,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": DRAFT_ROPE_THETA,
        },
        "dflash_config": {
            "block_size": DRAFT_BLOCK_SIZE,
            "conv_kernel_size": DRAFT_CONV_KERNEL_SIZE,
            "conv_group_size": DRAFT_CONV_GROUP_SIZE,
            "selector_rank": DRAFT_SELECTOR_RANK,
            "selector_top_k": DRAFT_SELECTOR_TOP_K,
            "mask_token_id": DRAFT_MASK_TOKEN_ID,
            "target_layer_ids": list(DRAFT_TARGET_LAYER_IDS),
        },
    }


def from_dict(text: dict, target) -> DFlash2Config:
    return DFlash2Config.from_dict(
        text,
        target_hidden=target.hidden,
        target_vocabulary=target.vocabulary,
        target_layers=target.layers,
        expected=PROFILE,
    )


def load(snapshot: Path | str, target) -> DFlash2Config:
    return DFlash2Config.load(
        snapshot,
        target_hidden=target.hidden,
        target_vocabulary=target.vocabulary,
        target_layers=target.layers,
        expected=PROFILE,
    )
