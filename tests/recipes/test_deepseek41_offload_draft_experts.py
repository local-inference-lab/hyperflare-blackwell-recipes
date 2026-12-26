# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Placement, reuse and per-rank planning for DSpark expert values."""

from dataclasses import fields, replace

import pytest
from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, UsageError, fit

from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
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


@pytest.mark.parametrize("count", [1, 2, 3])
def test_placement_is_a_draft_weight_parameter(count):
    params, ctx = _export("--offload-draft-experts", str(count))
    manifest = params.manifest_parameters(ctx)
    assert ("offload_draft_experts", ParameterScope.DRAFT_WEIGHT, count) in manifest
    assert ctx.defaults.from_manifest({k: v for k, _, v in manifest}).offload_draft_experts == count
    assert ctx.defaults.from_manifest({"offload_draft_experts": count}).offload_draft_experts is None
    args = params.reproduction_args(ctx)
    assert args[args.index("--offload-draft-experts") + 1] == str(count)
    assert params.without_speculation().offload_draft_experts is None

    base, base_ctx = _export()
    mapped = params.resolve_policy(ctx)
    resident = base.resolve_policy(base_ctx)
    assert mapped.memory.draft_expert_host_layers == count
    assert resident.memory.draft_expert_host_layers == 0
    assert build_forward_namespace(None, mapped)["draft_expert_host_layers"] == count
    assert "draft_expert_host_layers" not in build_forward_namespace(None, resident)
    assert "offload_draft_experts" not in {k for k, _, _ in base.manifest_parameters(base_ctx)}
    assert "draft_expert_host_layers" not in resident.draft_weight_fingerprint_fields()
    assert mapped.draft_weight_layout_fingerprint() != resident.draft_weight_layout_fingerprint()
    assert mapped.target_weight_layout_fingerprint() == resident.target_weight_layout_fingerprint()
    gpu = Gpu(0, "SM120", "GPU-0", 96 << 30, 96 << 30, (12, 0))
    original = fit(base_ctx.recipe, base_ctx.checkpoint, (gpu,), parameters=base)
    plan = fit(ctx.recipe, ctx.checkpoint, (gpu,), parameters=params)
    assert original.fits and plan.fits
    delta = original.weights_bytes - plan.weights_bytes
    assert delta == mapped.memory.host_offload_bytes - resident.memory.host_offload_bytes
    assert delta == count * (1440 + 720) * (1 << 20)


def test_miss_slots_survive_without_draft_experts():
    params, ctx = _export("--offload-miss-slots", "72", "--offload-draft-experts", "2")
    assert params.filter_world_sizes((1, 2, 3), ctx) == (1,)
    target = params.without_speculation()
    assert target.offload_miss_slots == 72
    assert target.resolve_policy(replace(ctx, root=target)).memory.draft_expert_host_layers == 0


def test_draft_placement_requires_single_gpu_dspark_offload():
    params, ctx = _export("--offload-draft-experts", "2")
    for count in (0, 4):
        with pytest.raises(UsageError, match="--offload-draft-experts"):
            replace(params, offload_draft_experts=count).validate(ctx)
    with pytest.raises(TypeError, match="offload_draft_experts"):
        replace(params, offload_draft_experts=True)
    with pytest.raises(UsageError, match="--offload-draft-experts"):
        params.validate(replace(ctx, world_size=2))
    with pytest.raises(UsageError, match="--offload-draft-experts"):
        params.validate(replace(ctx, lcm_shards=2))
    gpu = Gpu(0, "GB10", "GB10-0", 128 << 30, 120 << 30, (12, 1), integrated=True)
    with pytest.raises(UsageError, match="SM120"):
        params.validate(replace(ctx, gpus=(gpu,)))
    with pytest.raises(UsageError, match="--offload-only"):
        replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, offload_only=False)).validate(ctx)
    with pytest.raises(UsageError, match="DSpark"):
        replace(params, speculation=None).validate(ctx)
    with pytest.raises(UsageError, match="DSpark"):
        replace(params, speculation=replace(params.speculation, method="dfly2")).validate(ctx)


def test_policy_resolve_gates_draft_expert_host_layers_by_topology():
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    supported = DeepSeek41TP3Policy.resolve(
        world_size=1, trellismx=True, tiered_offload=True, dspark=True,
        is_sm121=False, is_dfly2=False, draft_expert_host_layers=3,
    )
    assert supported.memory.draft_expert_host_layers == 3

    for kwargs in (
        dict(world_size=2, dspark=True, is_sm121=False, is_dfly2=False),
        dict(world_size=1, dspark=True, is_sm121=True, is_dfly2=False),
        dict(world_size=1, dspark=False, is_sm121=False, is_dfly2=False),
        dict(world_size=2, dspark=True, is_sm121=False, is_dfly2=True),
    ):
        pol = DeepSeek41TP3Policy.resolve(
            trellismx=True, tiered_offload=True, draft_expert_host_layers=3, **kwargs,
        )
        assert pol.memory.draft_expert_host_layers == 0, kwargs
