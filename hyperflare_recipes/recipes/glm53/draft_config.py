# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pinned DFlash2 MXFP8 draft and the GLM-5.3-Flash target feature geometry."""

from pathlib import Path

DRAFT_DIRECTORY = "dflash2"
REPOSITORY = "incoai/GLM-5.3-Flash-DFlash2"
REVISION = "6cc6c481eee930a5139619ed919f78726371adbc"
WEIGHT_BYTES = 2_342_169_800

EXPECTED = dict(
    hidden_size=4096,
    intermediate_size=12288,
    num_hidden_layers=5,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    vocab_size=154880,
    num_target_layers=45,
    rms_norm_eps=1e-5,
    sliding_window=2048,
    rope_parameters=dict(rope_type="default", rope_theta=10000.0),
    dflash_config=dict(
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        mask_token_id=154856,
        target_layer_ids=[5, 14, 24, 33, 42],
    ),
)


def resolve_draft_snapshot(snapshot=None, *, cache_dir=None) -> Path:
    """Resolve the GLM-5.3 DFlash2 MXFP8 draft directory from a colocated checkpoint subdir or HF Hub."""
    if snapshot is not None:
        colocated = Path(snapshot).expanduser().resolve() / DRAFT_DIRECTORY
        if (colocated / "config.json").is_file():
            return colocated
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPOSITORY, revision=REVISION, cache_dir=cache_dir,
                                  allow_patterns=("config.json", "*.safetensors", "*.safetensors.index.json")))


def load(snapshot):
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    return DFlash2Config.load(
        snapshot,
        target_hidden=EXPECTED["hidden_size"],
        target_vocabulary=EXPECTED["vocab_size"],
        target_layers=EXPECTED["num_target_layers"],
        expected=EXPECTED,
    )
