# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned DFlash2 draft and the Flash Next target feature geometry."""

from dataclasses import dataclass

REPOSITORY = "incoai/Qwen3.8-Flash-Next-DFlash2"
REVISION = "a22a1744e85c17364dcc54a6a420af7135d4c7f6"
# BF16 tensor payload plus the stacked context KV projection retained alongside layer QKV.
WEIGHT_BYTES = 1_206_131_200 + 52_428_800

EXPECTED = dict(hidden_size=2560, intermediate_size=7680, num_hidden_layers=5,
    num_attention_heads=32, num_key_value_heads=8, head_dim=128, vocab_size=248320,
    max_position_embeddings=262144, num_target_layers=48, rms_norm_eps=1e-6, sliding_window=2048,
    rope_parameters=dict(rope_type="default", rope_theta=10000),
    dflash_config=dict(block_size=8, conv_kernel_size=2, conv_group_size=16,
        selector_rank=256, selector_top_k=16, mask_token_id=248077,
        target_layer_ids=[5, 15, 25, 35, 45]))


QWEN4_35B_REPOSITORY = "RadixArk/Qwen4-35B-A3B-Dflash2"
QWEN4_35B_REVISION = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
QWEN4_35B_WEIGHT_BYTES = 790_317_568 + 10_485_760

# RadixArk Qwen4-35B DFlash2 draft uses causal block attention (is_causal=True).
QWEN4_35B_EXPECTED = dict(hidden_size=2048, intermediate_size=6144, num_hidden_layers=5, is_causal=True,
    num_attention_heads=16, num_key_value_heads=2, head_dim=128, vocab_size=248320,
    rms_norm_eps=1e-6, sliding_window=2048, rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=1.0, use_fope=False),
    dflash_config=dict(block_size=8, conv_kernel_size=2, conv_group_size=16,
        selector_rank=256, selector_top_k=16, mask_token_id=248077,
        target_layer_ids=[19, 23, 27, 31, 35]))


@dataclass(frozen=True)
class DraftSpec:
    repository: str
    revision: str
    weight_bytes: int
    expected: dict


def draft_spec(geometry=None) -> DraftSpec:
    from .geometry import QWEN4_35B_GEOMETRY

    if geometry is not None and geometry.name == QWEN4_35B_GEOMETRY.name:
        return DraftSpec(QWEN4_35B_REPOSITORY, QWEN4_35B_REVISION, QWEN4_35B_WEIGHT_BYTES, QWEN4_35B_EXPECTED)
    return DraftSpec(REPOSITORY, REVISION, WEIGHT_BYTES, EXPECTED)


def load(snapshot, *, geometry=None):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config
    from .geometry import QWEN38_GEOMETRY

    g = QWEN38_GEOMETRY if geometry is None else geometry
    return DFlash2Config.load(snapshot, target_hidden=g.hidden_size, target_vocabulary=g.vocab_size,
                              target_layers=g.num_hidden_layers, expected=draft_spec(g).expected)
