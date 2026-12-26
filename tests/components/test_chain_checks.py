# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Keep fused verification local to single-rank TrellisMX offload with DSpark."""

from dataclasses import replace

import pytest

from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, SpeculationParameters


@pytest.mark.parametrize("mtp_only", [True, False])
def test_chain_check_policy(mtp_only):
    base = DeepSeek41Parameters(speculation=SpeculationParameters(7, mtp_only=mtp_only))
    offload = replace(base, tiered_moe_offload=replace(base.tiered_moe_offload, enabled=True))
    enabled = replace(offload, fuse_chain_checks=True)

    def policy(params, world=1, trellis=True):
        return params.resolve_policy(world_size=world, trellismx=trellis)

    before, after = policy(offload), policy(enabled)
    assert not before.decode.fuse_chain_checks
    assert after.decode.fuse_chain_checks
    assert build_forward_namespace(None, before) == {}
    assert build_forward_namespace(None, after) == {"fuse_chain_checks": True}
    assert before.target_weight_layout_fingerprint() == after.target_weight_layout_fingerprint()
    assert before.draft_weight_layout_fingerprint() == after.draft_weight_layout_fingerprint()
    assert not policy(enabled, world=2).decode.fuse_chain_checks
    assert not policy(enabled, trellis=False).decode.fuse_chain_checks
    assert not policy(replace(base, fuse_chain_checks=True)).decode.fuse_chain_checks
    assert not policy(replace(enabled, speculation=None)).decode.fuse_chain_checks
    assert policy(replace(enabled, speculation=SpeculationParameters(1, mtp_only=mtp_only))).decode.fuse_chain_checks
    with pytest.raises(TypeError, match="fuse_chain_checks"):
        replace(offload, fuse_chain_checks=1)
