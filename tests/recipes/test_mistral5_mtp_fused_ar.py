# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Mistral 5 MTP fused MoE all-reduce gating."""

from __future__ import annotations

from unittest.mock import patch

from hyperflare_recipes.recipes.mistral5.bootstrap import _should_fuse_mtp_moe_all_reduce


def test_should_fuse_mtp_moe_all_reduce_disabled_when_k_sharded_up() -> None:
    with patch(
        "hyperflare_recipes.recipes.mistral5.bootstrap.can_fuse_moe_all_reduce",
        return_value=True,
    ) as mock_can_fuse:
        assert (
            _should_fuse_mtp_moe_all_reduce(
                world_size=2,
                latent_dim=768,
                hidden=2048,
                decode_caps=(1, 2, 4, 8, 16, 32),
                runtime=object(),
                k_sharded_up=True,
            )
            is False
        )
        mock_can_fuse.assert_not_called()


def test_should_fuse_mtp_moe_all_reduce_enabled_when_not_k_sharded_up() -> None:
    with patch(
        "hyperflare_recipes.recipes.mistral5.bootstrap.can_fuse_moe_all_reduce",
        return_value=True,
    ) as mock_can_fuse:
        assert (
            _should_fuse_mtp_moe_all_reduce(
                world_size=2,
                latent_dim=768,
                hidden=2048,
                decode_caps=(1, 2, 4),
                runtime=object(),
                k_sharded_up=False,
            )
            is True
        )
        assert mock_can_fuse.call_count == 3
