# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0


from dataclasses import replace

import pytest

from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from tests.cli.test_speculative_graph_budget import _declared, selected_params


def test_draft_block_verification_requires_packed_single_rank_offload():
    field = "draft_block_verification"
    flags = ("--enable-offload", "--offload-only", "--offload-predictor", "none")
    option = "--draft-block-verification"
    model = _declared("deepseek-v4.1-flash")
    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint, world_size=1)
    default = selected_params(*flags)
    assert field not in default.to_dict(ctx)["speculation"]
    assert option not in default.reproduction_args(ctx)
    assert "speculation." + field not in {key for key, _, _ in default.manifest_parameters(ctx)}
    params = selected_params(*flags, option)
    assert params.to_dict(ctx)["speculation"][field] is True
    assert getattr(selected_params(*flags, "--speculative-method", "dspark", option), field)
    assert option in params.reproduction_args(ctx)
    assert {k: v for k, _, v in params.manifest_parameters(ctx)}["speculation." + field]
    with pytest.raises(UsageError, match="single-rank"):
        params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError, match="single-rank"):
        selected_params(option)
    with pytest.raises((UsageError, ValueError), match="cannot accompany|positive learned"):
        selected_params(*flags, "--mtp-draft-tokens", "0", option)
