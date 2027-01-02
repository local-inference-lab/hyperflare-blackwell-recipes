# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify the target and draft weight contract for DeepSeek V4.1 offload."""

from dataclasses import replace

import pytest
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.deepseek41.recipe import RESIDUAL_HEAD_LAYOUT


def _export(*flags, minor=0):
    alias = "deepseek-v4.1-flash-1214"
    model = resolve(alias)
    args = parse_args([
        "export", alias, "--tp", "1", "--enable-offload", "--offload-only",
        "--draft-head-quantization", "nvfp4", "--prompt-logprobs", *flags,
    ], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    context = ParameterContext(
        recipe=model.recipe, checkpoint=model.checkpoint, command="export", world_size=1,
        root=params, defaults=model.recipe.parameters,
        gpus=(Gpu(0, f"SM12{minor}", "GPU-0", 96 << 30, 96 << 30, (12, minor)),),
    )
    params.validate(context)
    return params, context


@pytest.mark.parametrize("minor", [0, 1])
def test_packing_changes_only_the_target_layout(minor):
    base, original = _export(minor=minor)
    assert "pack_vocabulary_head" not in base.to_dict(original)
    assert "--pack-vocabulary-head" not in base.reproduction_args(original)
    packed, ctx = _export("--pack-vocabulary-head", minor=minor)
    assert packed.draft_quantization == base.draft_quantization
    assert packed.filter_world_sizes((1, 2, 3, 4), ctx) == (1,)
    assert packed.to_dict(ctx)["pack_vocabulary_head"]
    assert "--pack-vocabulary-head" in packed.reproduction_args(ctx)
    manifest = packed.manifest_parameters(ctx)
    assert ctx.defaults.from_manifest({k: v for k, _, v in manifest}).pack_vocabulary_head
    manifest.remove(("pack_vocabulary_head", ParameterScope.TARGET_WEIGHT, True))
    manifest.remove(("deepseek41.vocabulary_predictor", ParameterScope.TARGET_WEIGHT, RESIDUAL_HEAD_LAYOUT))
    assert manifest == base.manifest_parameters(original)
    assert not packed.without_speculation().pack_vocabulary_head
    config = PreparationConfig(parameters=packed, devices=(0,), is_sm121=bool(minor))
    assert config.packed_speculative_shapes == replace(config, parameters=base).packed_speculative_shapes


def test_packing_rejects_incompatible_draft_or_placement():
    params, ctx = _export("--pack-vocabulary-head")
    draft = params.draft_quantization
    for candidate in (
        replace(params.without_speculation(), pack_vocabulary_head=True),
        replace(params, speculation=replace(params.speculation, method="dfly2")),
        replace(params, draft_quantization=replace(draft, draft_head_quantization=None)),
        replace(params, draft_quantization=replace(draft, draft_head_quantization="mxfp8")),
    ):
        with pytest.raises(UsageError, match="DSpark"):
            candidate.validate(replace(ctx, root=candidate))
    for context in (replace(ctx, lcm_shards=2), replace(ctx, world_size=2), replace(ctx, tp_sizes=(1, 2)),
                    replace(ctx, gpus=(replace(ctx.gpus[0], capability=(10, 3)),))):
        with pytest.raises(UsageError, match="TP1|SM120"):
            params.validate(context)
    candidate = replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, offload_only=False))
    with pytest.raises(UsageError, match="offload-only"):
        candidate.validate(replace(ctx, root=candidate))
    with pytest.raises(ValueError, match="TP1"):
        PreparationConfig(parameters=params, devices=(0, 1))
    with pytest.raises(TypeError, match="boolean"):
        replace(params, pack_vocabulary_head=1)
