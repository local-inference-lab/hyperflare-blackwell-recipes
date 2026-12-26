# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0


"""Only packed DSpark targets may use the single-rank block verifier."""

from dataclasses import replace

import pytest

from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from tests.recipes.test_deepseek41_catalog import register_catalog as register_catalog


@pytest.mark.parametrize("enabled", [False, True])
def test_block_verification_only_applies_to_packed_targets(register_catalog, enabled):
    params = PreparationConfig().parameters
    offload = replace(params.tiered_moe_offload, enabled=True, offload_only=True)
    params = replace(params, tiered_moe_offload=offload, draft_block_verification=enabled)
    if enabled:
        with pytest.raises(ValueError, match="single standard DSpark rank"):
            PreparationConfig(parameters=params, devices=(0, 1))
    config = PreparationConfig(parameters=params, devices=(0,))
    records, _, _, constructed, _ = register_catalog(config)
    targets = {forward.target for _, forward, sig in records if sig.token_capacity > 1}
    assert targets and targets != set(constructed)
    for operation in constructed:
        assert operation.options.get("block_verification", False) is (enabled and operation in targets)
        assert operation.options.get("target_offset_in_blocks", False) is (enabled and operation.width == 1)
