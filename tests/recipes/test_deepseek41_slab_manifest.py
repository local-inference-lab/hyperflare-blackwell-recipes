# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.parameters import ParameterContext


def test_shared_slab_scale_format_survives_manifest():
    defaults = RECIPE.parameters
    checkpoint = next(c for c in RECIPE.checkpoints if c.scale_compressed_device_bytes)
    for encoding in (None, "csf"):
        params = replace(
            defaults,
            tiered_moe_offload=replace(defaults.tiered_moe_offload, enabled=True, cross_layer_slabs=True),
            expert_scale_compression=replace(
                defaults.expert_scale_compression, encoding=encoding, implicit_default=False,
            ),
        )
        ctx = ParameterContext(
            recipe=RECIPE, checkpoint=checkpoint, root=params, defaults=defaults, world_size=1, command="export",
        )
        manifest = {key: value for key, _, value in params.manifest_parameters(ctx)}
        assert manifest["offload_cross_layer_slabs"]
        assert manifest.get("expert_scale_compression") == encoding
        restored = defaults.from_manifest(manifest)
        scales = restored.expert_scale_compression
        assert scales.encoding == encoding
        args = scales.reproduction_args(replace(ctx, root=restored))
        assert args == ["--expert-scale-compression", encoding or "native"]
    assert defaults.from_manifest({}).expert_scale_compression == defaults.expert_scale_compression
