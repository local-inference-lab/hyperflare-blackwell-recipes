# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared export helper for DeepSeek V4.1 offload parameter tests."""

from dataclasses import fields

from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Checkpoint


def _export(*flags):
    alias = "deepseek-v4.1-flash-1214"
    model = resolve(alias)
    args = parse_args([
        "export", alias, "--enable-offload", "--offload-only",
        "--mtp-draft-tokens", "7", "--include-no-mtp", *flags,
    ], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    sidecar = 176_664_084_480
    size = model.checkpoint.device_bytes - params.tiered_moe_offload.offloaded_expert_bytes + sidecar
    metadata = {f.name: getattr(model.checkpoint, f.name) for f in fields(model.checkpoint)}
    metadata.update(device_bytes=size, scale_compressed_device_bytes={"csf": size})
    checkpoint = DeepSeek41Checkpoint(**metadata, trellismx_sidecar_bytes=sidecar)
    ctx = ParameterContext(
        recipe=model.recipe, checkpoint=checkpoint, command="export",
        world_size=1, root=params, defaults=model.recipe.parameters,
    )
    params.validate(ctx)
    return params, ctx
