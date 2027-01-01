# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Placement, reuse and per-rank planning for DSpark expert values."""

from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch
from ignition.cli import parse_args, preparation
from ignition.parameters import ParameterContext, ParameterScope
from ignition.planning import Gpu, UsageError, fit

from hyperflare_recipes.components.split_experts import SplitExperts, bank_order
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Checkpoint
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader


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


def _write_counts(path, counts=None):
    from safetensors.torch import save_file

    if counts is None:
        # Requests fall with the expert ID, so the first layer keeps the most experts.
        counts = torch.arange(128, 0, -1).repeat(3, 1) * torch.tensor([[4], [3], [2]])
    save_file({"expert_counts": counts}, path)
    return str(path)


def _split_export(tmp_path, resident=264):
    return _export("--offload-draft-resident-experts", str(resident),
                   "--offload-draft-expert-counts", _write_counts(tmp_path / "counts.safetensors"))


def test_placement_is_a_draft_weight_parameter(tmp_path):
    params, ctx = _split_export(tmp_path)
    manifest = params.manifest_parameters(ctx)
    assert ("offload_draft_resident_experts", ParameterScope.DRAFT_WEIGHT, 264) in manifest
    restored = ctx.defaults.from_manifest({k: v for k, _, v in manifest})
    assert restored.offload_draft_resident_experts == 264
    assert restored.offload_draft_expert_counts == params.offload_draft_expert_counts
    args = params.reproduction_args(ctx)
    for flag, value in (("--offload-draft-resident-experts", "264"),
                        ("--offload-draft-expert-counts", params.offload_draft_expert_counts)):
        assert args[args.index(flag) + 1] == value
    target = params.without_speculation()
    assert target.offload_draft_resident_experts is target.offload_draft_expert_counts is None

    base, base_ctx = _export()
    split = params.resolve_policy(ctx)
    resident = base.resolve_policy(base_ctx)
    placement = split.memory.draft_resident_experts
    assert sum(map(len, placement)) == 264 and all(kept == tuple(range(len(kept))) for kept in placement)
    assert len(placement[0]) > len(placement[1]) > len(placement[2]) >= 3
    assert resident.memory.draft_resident_experts is None
    assert build_forward_namespace(None, split)["draft_resident_experts"] == placement
    assert "draft_resident_experts" not in build_forward_namespace(None, resident)
    assert not {k for k, _, _ in base.manifest_parameters(base_ctx) if k.startswith("offload_draft")}
    assert "draft_resident_experts" not in resident.draft_weight_fingerprint_fields()
    assert split.draft_weight_layout_fingerprint() != resident.draft_weight_layout_fingerprint()
    assert split.target_weight_layout_fingerprint() == resident.target_weight_layout_fingerprint()

    gpu = Gpu(0, "SM120", "GPU-0", 96 << 30, 96 << 30, (12, 0))
    original = fit(base_ctx.recipe, base_ctx.checkpoint, (gpu,), parameters=base)
    plan = fit(ctx.recipe, ctx.checkpoint, (gpu,), parameters=params)
    assert original.fits and plan.fits
    assert original.weights_bytes - plan.weights_bytes == 120 * 17_694_720 == split.memory.draft_expert_host_bytes


def test_new_counts_change_the_draft_weight_layout(tmp_path):
    params, ctx = _split_export(tmp_path)
    before = params.resolve_policy(ctx)
    path = tmp_path / "other.safetensors"
    _write_counts(path, torch.arange(1, 129).repeat(3, 1))
    other = replace(params, offload_draft_expert_counts=str(path))
    after = other.resolve_policy(replace(ctx, root=other))
    assert after.draft_weight_layout_fingerprint() != before.draft_weight_layout_fingerprint()


def test_draft_placement_requires_single_gpu_dspark_offload(tmp_path):
    params, ctx = _split_export(tmp_path)
    assert params.filter_world_sizes((1, 2, 3), ctx) == (1,)
    with pytest.raises(TypeError, match="offload_draft_resident_experts"):
        replace(params, offload_draft_resident_experts=True)
    for changes in (dict(offload_draft_resident_experts=None), dict(offload_draft_expert_counts=None)):
        with pytest.raises(UsageError, match="require each other"):
            replace(params, **changes).validate(ctx)
    for changes in (dict(world_size=2), dict(lcm_shards=2)):
        with pytest.raises(UsageError, match="single-GPU"):
            params.validate(replace(ctx, **changes))
    gpu = Gpu(0, "GB10", "GB10-0", 128 << 30, 120 << 30, (12, 1), integrated=True)
    with pytest.raises(UsageError, match="SM120"):
        params.validate(replace(ctx, gpus=(gpu,)))
    with pytest.raises(UsageError, match="--offload-only"):
        replace(params, tiered_moe_offload=replace(params.tiered_moe_offload, offload_only=False)).validate(ctx)
    for speculation in (None, replace(params.speculation, method="dfly2")):
        with pytest.raises(UsageError, match="DSpark"):
            replace(params, speculation=speculation).validate(ctx)


def test_unusable_counts_are_reported_as_usage_errors(tmp_path):
    params, ctx = _split_export(tmp_path)
    (tmp_path / "text.safetensors").write_text("not safetensors")
    cases = {
        str(tmp_path / "missing.safetensors"): "No such file",
        str(tmp_path / "text.safetensors"): "text.safetensors",
        _write_counts(tmp_path / "shape.safetensors", torch.ones(2, 128, dtype=torch.int64)): r"\[3, 128\]",
    }
    for path, reason in cases.items():
        with pytest.raises(UsageError, match=reason):
            replace(params, offload_draft_expert_counts=path).validate(ctx)
    for resident in (0, 384):
        with pytest.raises(UsageError, match="between 1 and 383"):
            replace(params, offload_draft_resident_experts=resident).validate(ctx)
    with pytest.raises(UsageError, match="layer 2 would keep"):
        replace(params, offload_draft_resident_experts=100).validate(ctx)


def test_policy_drops_the_placement_on_unsupported_topologies():
    from hyperflare_recipes.recipes.deepseek41.tp3_policy import DeepSeek41TP3Policy

    placement = ((0, 1, 2),) * 3
    supported = dict(world_size=1, dspark=True, is_sm121=False, is_dfly2=False)

    def resolve(**changes):
        return DeepSeek41TP3Policy.resolve(
            trellismx=True, tiered_offload=True, draft_resident_experts=placement, **{**supported, **changes},
        ).memory

    assert resolve().draft_resident_experts == placement
    for changes in (dict(world_size=2), dict(is_sm121=True), dict(dspark=False), dict(is_dfly2=True)):
        assert resolve(**changes).draft_resident_experts is None, changes
    for invalid in (placement[:2], ((2, 1, 0),) * 3, ((),) * 3, ((0, 1, 128),) * 3):
        with pytest.raises(ValueError, match="draft_resident_experts"):
            replace(resolve(), draft_resident_experts=invalid)


def _loader(placement):
    loader = object.__new__(DeepSeekWeightLoader)
    loader.config = SimpleNamespace(
        text=dict(hidden_size=32, moe_intermediate_size=32, swiglu_limit=10.0),
        draft=SimpleNamespace(experts=8, layers=2), is_exl3=False,
    )
    loader.policy = SimpleNamespace(
        memory=SimpleNamespace(draft_resident_experts=placement, tight_vram_export=False))
    loader.trellismx_source, loader.expert_scale_compression = None, None
    loader._expert_scale_scratch, loader._shared_reads = {}, lambda: None
    return loader


def test_loader_builds_two_banks_and_reorders_only_split_layers():
    parked, calls = [], []

    def host_allocate(name, shape, dtype):
        parked.append(name)
        return SimpleNamespace(device_view=torch.empty(shape, dtype=dtype))

    def load_mxfp4_experts(prefixes, *, place_weights=None, **kwargs):
        calls.append((tuple(prefixes), place_weights is not None))
        if place_weights is not None:
            for name in ("w13", "w2"):
                assert torch.equal(place_weights(name, torch.ones(2)), torch.ones(2))
        return SimpleNamespace(num_experts=len(prefixes), prefixes=tuple(prefixes))

    loader = _loader(((1, 4, 6), tuple(range(8))))
    loader._host_allocator = host_allocate
    loader.load_mxfp4_experts = load_mxfp4_experts
    prefixes = [f"mtp.0.ffn.experts.{i}" for i in range(8)]
    experts = loader.load_experts(prefixes, (0, 32), layer=0, draft=True)
    order = bank_order((1, 4, 6), 8)
    assert isinstance(experts, SplitExperts)
    assert experts.resident.prefixes + experts.host.prefixes == tuple(prefixes[i] for i in order)
    assert calls == [(experts.resident.prefixes, False), (experts.host.prefixes, True)]
    assert parked == ["mtp.0.ffn.experts.w13", "mtp.0.ffn.experts.w2"]
    assert loader._draft_bank_order(0) == (order, 3)
    # A fully resident layer keeps the checkpoint order and one bank.
    assert loader._draft_bank_order(1) == (None, 0)
    assert loader.load_experts(prefixes, (0, 32), layer=1, draft=True).prefixes == tuple(prefixes)
    loader._host_allocator = None
    with pytest.raises(ValueError, match="host allocator"):
        loader.load_experts(prefixes, (0, 32), layer=0, draft=True)


def test_loader_reorders_routing_rows_to_match_the_banks():
    loader = _loader(None)
    gate = torch.arange(24.0).view(8, 3)
    loader.load_tensor = lambda name, *, temporary=False: gate.clone()
    order = bank_order((1, 4, 6), 8)
    assert torch.equal(loader._load_routing_tensor("gate", order), gate[list(order)])
    assert torch.equal(loader._load_routing_tensor("gate", None), gate)
    assert loader._draft_bank_order(0) == (None, 0)
