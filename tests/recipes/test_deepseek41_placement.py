# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import argparse
from dataclasses import replace
from datetime import timedelta
import hashlib
from itertools import product
import json
import struct

import numpy as np
import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.offload_placement import PlacementProfile, rate_digest
from hyperflare_recipes.components.tiered_moe import TieredMoeAttachment
from hyperflare_recipes.components.tiered_moe.packer import SizeClassLayout, _tp_pad_1d
from hyperflare_recipes.recipes.deepseek41.recipe import RECIPE
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from scripts.fit_offload_placement import fit, select_experts


SIZES = [4096, 8192]
RATES = [[0, 1, 0], [1, 1, 0]]


def write_profile(path, **updates):
    data = {
        "format": "trellismx-placement-v1",
        "rate_sha256": rate_digest(SIZES, RATES),
        "layer_weights": [1, 2],
        "priority_order": [[2, 0, 1], [1, 0, 2]],
    }
    path.write_text(json.dumps({**data, **updates}))
    return path


def test_profile_matches_packed_rates(tmp_path):
    profile = PlacementProfile.read(write_profile(tmp_path / "profile.json"))
    expected = np.array([1 / 3, 2 / 3], dtype=np.float32)
    np.testing.assert_array_equal(profile.layer_weights, expected)
    assert profile.priority_order == ((2, 0, 1), (1, 0, 2))
    profile.check_rates(SIZES, RATES)
    shards = [size // 2 for size in SIZES]
    profile.check_rates(shards, RATES, world_size=2)
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(SIZES, RATES, world_size=2)
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(shards, RATES[::-1], world_size=2)
    with pytest.raises(ValueError, match="dimensions"):
        profile.check_rates(SIZES, RATES[:1])
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(SIZES[::-1], RATES)
    with pytest.raises(ValueError, match="rate_sha256"):
        profile.check_rates(SIZES, [[1, 0, 0], [1, 1, 0]])


@pytest.mark.parametrize("invalid", [
    {"layer_weights": w} for w in ([1], [0, 1], [-1, 2], [1e-50, 1], [True, 1], [float("nan"), 2], [1, float("inf")])
] + [
    {"priority_order": [[0, 1, 2], row]}
    for row in ([1, 1, 2], [2, 1], [-1, 0, 1], [1, 2, 3], [0, True, 2], [1.0, 0, 2])
] + [{"rate_sha256": "abc"}])
def test_invalid_placement(tmp_path, invalid):
    with pytest.raises(ValueError):
        PlacementProfile.read(write_profile(tmp_path / "profile.json", **invalid))


def test_cross_layer_slabs(tmp_path):
    defaults = RECIPE.parameters
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    assert not defaults.tiered_moe_offload.cross_layer_slabs
    flag = "--offload-cross-layer-slabs"
    args = parser.parse_args(["--enable-offload", "--offload-only", flag])
    params = defaults.resolve(args, None, "", context)
    context = replace(context, root=params)
    params.validate(context)
    group = params.tiered_moe_offload
    assert group.cross_layer_slabs and group.resolved_predictor_mode(world_size=1) == "none"
    assert params.reproduction_args(context).count(flag) == 1
    manifest = params.manifest_parameters(context)
    assert ("offload_cross_layer_slabs", ParameterScope.DEPLOYMENT, True) in manifest
    hydrated = defaults.from_manifest({k: v for k, _, v in manifest}).tiered_moe_offload
    assert hydrated.cross_layer_slabs and hydrated.offload_only
    hydrated.validate(context)
    attached = TieredMoeAttachment.configure(
        group, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120, intermediate_size=2304,
        top_k=6, kernel_cache=tmp_path, external_experts=True,
    )
    assert attached.config.cross_layer_slabs and attached.config.predictor_mode == "none"
    for options in (dict(offload_only=False),
                    dict(predictor_mode="learned"), dict(predictor_mode="direct"), dict(predictor_mode="router")):
        with pytest.raises(UsageError):
            replace(group, **options).validate(context)
    tp2 = replace(context, world_size=2)
    params.validate(tp2)
    with pytest.raises(UsageError):
        group.validate(replace(tp2, lcm_shards=4))
    split = replace(group, resident_first=True, concurrent_wait=True, fuse_trellis_experts=True,
                    single_pass_trellis_experts=True, default_multi_gpu_predictor="none")
    combined = replace(params, tiered_moe_offload=split, tensor_parallel=2, offload_grouped_demand=True,
                       dense_l2_prefetch_nonblocking=True)
    combined.validate(replace(tp2, root=combined))
    assert combined.resolve_policy(world_size=2, trellismx=True).decode.dense_l2_prefetch_nonblocking
    for rank in range(2):
        attachment = TieredMoeAttachment.configure(
            split, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
            intermediate_size=1152, top_k=6, kernel_cache=tmp_path, external_experts=True,
            world_size=2, rank=rank, grouped_demand=True, lcm_shards=2,
        )
        assert attachment.config.extents_dir.name == f"tp2_rank{rank}"
        assert attachment.config.predictor_weights_path is None
        assert attachment.config.single_pass_trellis_experts
        assert attachment.config.grouped_demand
        assert attachment.packer.lcm_shards is None
        assert attachment.identity_fields()["tiered_moe_cross_layer_slabs"] == "1"


def _rank_layout(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=60))
    try:
        for dtype in (torch.uint8, torch.int32):
            for n in (3234584, 3280216):
                length = n if not rank else 3234584 + 3280216 - n
                scales = torch.arange(length, dtype=torch.int32).to(dtype)
                assert _tp_pad_1d(scales, None) is scales
                padded = _tp_pad_1d(scales, dist.group.WORLD)
                assert padded.shape == (3280216,) and padded.dtype == dtype
                assert torch.equal(padded[:length], scales)
                assert not padded[length:].count_nonzero()
        with pytest.raises(ValueError, match="incompatible P8 scale bindings"):
            _tp_pad_1d(None if rank else scales, dist.group.WORLD)
        order = torch.arange(384, dtype=torch.int32).view(1, -1)
        placement = dict(layer_weights=torch.ones(1), priority_order=order)
        for count in range(1, 9):
            sizes = tuple(4096 * (i + 1) for i in range(count))
            rates = torch.arange(384, dtype=torch.int32) % count
            layout = SizeClassLayout(sizes, max(sizes), sum(sizes[i] for i in rates.tolist()))
            layout.validate_rank_layout([rates], 2, dist.group.WORLD, **placement)
            assert layout.pool_bytes % (2 << 20) == 0
            assert 0 <= layout.pool_bytes - layout.total_model_bytes < 2 << 20
        if rank:
            rates[:2] = rates[:2].flip(0)
        with pytest.raises(ValueError, match="differ across TP ranks"):
            layout.validate_rank_layout([rates], 2, dist.group.WORLD, **placement)
        rates = torch.arange(384, dtype=torch.int32) % count
        if rank:
            placement["priority_order"] = order.flip(1)
        with pytest.raises(ValueError, match="differ across TP ranks"):
            layout.validate_rank_layout([rates], 2, dist.group.WORLD, **placement)
        placement["priority_order"] = order
        if rank:
            layout = replace(layout, rate_bytes=sizes[::-1])
        with pytest.raises(ValueError, match="differ across TP ranks"):
            layout.validate_rank_layout([rates], 2, dist.group.WORLD, **placement)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_cross_layer_rank_agreement(tmp_path):
    torch.multiprocessing.spawn(_rank_layout, args=((tmp_path / "group").as_uri(),), nprocs=2)


@pytest.mark.parametrize("mode", ["learned", "router"])
@pytest.mark.parametrize("wide", [False, True])
def test_cross_layer_lookahead(tmp_path, wide, mode):
    defaults = RECIPE.parameters
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    flags = [
        "--enable-offload", "--offload-only", "--offload-cross-layer-slabs", "--offload-predictor", mode,
        "--offload-wide-decode", "--offload-prefetch-policy", "single-strict",
    ]
    if mode == "learned":
        flags.extend(["--offload-predictor-weights", str(tmp_path / "predictor.safetensors")])
    else:
        pass
    if wide:
        flags.extend(["--offload-wide-prediction", "--offload-defer-predict-join"])
    params = defaults.resolve(parser.parse_args(flags), None, "", context)
    params.validate(replace(context, root=params))
    group = params.tiered_moe_offload
    attached = TieredMoeAttachment.configure(
        group, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120, intermediate_size=2304,
        top_k=6, kernel_cache=tmp_path, external_experts=True, k_dma=1,
        max_decode_tokens=params.offload_decode_tokens(world_size=1, trellismx=True),
        wide_prediction=params.offload_wide_prediction,
    )
    config = attached.config
    assert config.cross_layer_slabs and config.predictor_mode == mode
    assert not group.early_router and not config.early_router
    assert "tiered_moe_early_router" not in attached.identity_fields()
    assert config.max_decode_tokens == 16 and config.prefetch_policy == "single-strict"
    assert config.wide_prediction == config.defer_predict_join == wide
    rows = 16 if wide or mode == "router" else 8
    assert config.prediction_rows == rows
    assert replace(config, cross_layer_slabs=False).prediction_rows == rows
    assert attached.identity_fields()["tiered_moe_cross_layer_slabs"] == "1"
    assert attached.identity_fields()["tiered_moe_offload"] == mode
    with pytest.raises(ValueError, match="single-strict"):
        replace(config, prefetch_policy="adaptive")
    if mode == "router":
        assert config.predictor_weights_path is None
        assert attached.identity_fields()["tiered_moe_weights"] == ""
        group.validate(replace(context, world_size=2))
        with pytest.raises(UsageError):
            replace(group, cross_layer_slabs=False).validate(replace(context, world_size=2))


def test_early_router(tmp_path):
    defaults = RECIPE.parameters
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    flags = [
        "--enable-offload", "--offload-only", "--offload-cross-layer-slabs",
        "--offload-predictor", "router", "--offload-prefetch-policy", "single-strict",
        "--offload-defer-predict-join", "--offload-early-router",
    ]
    params = defaults.resolve(parser.parse_args(flags), None, "", context)
    params.validate(replace(context, root=params))
    group = params.tiered_moe_offload
    attached = TieredMoeAttachment.configure(
        group, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120,
        intermediate_size=2304, top_k=6, kernel_cache=tmp_path, external_experts=True, k_dma=1,
    )
    assert group.early_router and attached.config.early_router
    args = group.reproduction_args(context)
    assert args.count("--offload-early-router") == 1
    replay = defaults.resolve(parser.parse_args(args), None, "", context)
    replay.validate(replace(context, root=replay))
    assert replay.tiered_moe_offload == group
    assert attached.identity_fields()["tiered_moe_early_router"] == "1"
    with pytest.raises(TypeError, match="early_router"):
        replace(group, early_router="false")
    group.validate(replace(context, world_size=2))
    with pytest.raises(UsageError, match="early-router"):
        group.validate(replace(context, world_size=3))
    for change in (dict(cross_layer_slabs=False), dict(predictor_mode="learned"), dict(defer_predict_join=False)):
        with pytest.raises(UsageError, match="early-router"):
            replace(group, **change).validate(context)
    for change in (dict(world_size=2), dict(num_experts=128), dict(hidden_size=4096), dict(top_k=8)):
        with pytest.raises(ValueError, match="early router"):
            replace(attached.config, **change)


def test_shared_slab_policy(tmp_path):
    defaults = RECIPE.parameters
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    flags = [
        "--enable-offload", "--offload-only", "--offload-cross-layer-slabs",
        "--offload-decayed-admission", "--offload-idle-refill", "--offload-refill-window-us", "1600",
    ]
    params = defaults.resolve(parser.parse_args(flags), None, "", context)
    context = replace(context, root=params)
    params.validate(context)
    group = params.tiered_moe_offload
    assert set(group.reproduction_args(context)) == set(flags)
    values = {k: v for k, _, v in params.manifest_parameters(context)}
    restored = defaults.from_manifest(values).tiered_moe_offload
    assert restored.idle_refill and restored.decayed_admission
    assert restored.refill_window_us == 1600
    attached = TieredMoeAttachment.configure(
        group, model_tag="deepseek41", num_layers=40, num_experts=384, hidden_size=5120, intermediate_size=2304,
        top_k=6, kernel_cache=tmp_path, external_experts=True,
    )
    assert attached.config.idle_refill and attached.config.decayed_admission
    group.validate(replace(context, world_size=2))
    with pytest.raises(UsageError, match="idle-refill"):
        replace(group, cross_layer_slabs=False, decayed_admission=False).validate(
            replace(context, world_size=2)
        )


def test_tp2_router_slabs(tmp_path):
    defaults = RECIPE.parameters
    path = write_profile(tmp_path / "placement.json")
    group = replace(
        defaults.tiered_moe_offload, enabled=True, offload_only=True, cross_layer_slabs=True,
        placement_profile=str(path), predictor_mode="router", prefetch_policy="single-strict",
        defer_predict_join=True, early_router=True, saved_victims=True, idle_refill=True,
        decayed_admission=True, decayed_eviction=True,
    )
    params = replace(defaults, tensor_parallel=2, tiered_moe_offload=group, offload_miss_slots=96)
    ctx = ParameterContext(recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
                           world_size=2, lcm_shards=2, root=params, defaults=defaults)
    params.validate(ctx)
    manifest = {k: v for k, _, v in params.manifest_parameters(ctx)}
    restored = defaults.from_manifest(manifest)
    restored.validate(replace(ctx, root=restored))
    assert restored.tiered_moe_offload.placement_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    for rank in (0, 1):
        attachment = TieredMoeAttachment.configure(
            restored.tiered_moe_offload, model_tag="deepseek41", num_layers=40, num_experts=384,
            hidden_size=5120, intermediate_size=1152, top_k=6, kernel_cache=tmp_path, external_experts=True,
            rank=rank, world_size=2, lcm_shards=2, k_dma=1,
            max_decode_tokens=restored.offload_decode_tokens(world_size=2, trellismx=True),
            **restored.offload_staging(trellismx=True),
        )
        config = attachment.config
        assert config.extents_dir.name == f"tp2_rank{rank}" and config.lcm_shards is None
        assert config.max_decode_tokens == config.prediction_rows == 16 and config.s_active_decode == 96
        assert config.early_router and config.defer_predict_join and config.predictor_mode == "router"
        assert config.saved_victims and config.idle_refill and config.decayed_admission and config.decayed_eviction
        with pytest.raises(ValueError, match="one extent"):
            replace(config, lcm_shards=4)
    for update in (dict(cross_layer_slabs=False), dict(idle_refill=False), dict(early_router=False),
                   dict(defer_predict_join=False), dict(decayed_admission=False)):
        with pytest.raises(UsageError):
            replace(group, **update).validate(ctx)


def test_placement_export_identity(tmp_path):
    defaults = RECIPE.parameters
    context = ParameterContext(
        recipe=RECIPE, command="export", checkpoint=RECIPE.checkpoints[0],
        world_size=1, root=defaults, defaults=defaults,
    )
    parser = argparse.ArgumentParser()
    defaults.add_arguments(parser, context)
    flag = "--offload-placement-profile"
    path = write_profile(tmp_path / "profile.json")
    args = parser.parse_args(["--enable-offload", "--offload-only", "--offload-predictor", "none", flag, str(path)])
    params = defaults.resolve(args, None, "", context)
    context = replace(context, root=params)
    params.validate(context)
    group = params.tiered_moe_offload
    with pytest.raises(UsageError, match=flag):
        replace(group, offload_only=False).validate(context)
    with pytest.raises(UsageError, match=flag):
        group.validate(replace(context, world_size=2))
    assert params.reproduction_args(context).count(flag) == 1
    manifest = params.manifest_parameters(context)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert ("offload_placement_sha256", ParameterScope.TARGET_WEIGHT, digest) in manifest
    assert ("offload_placement_rate_sha256", ParameterScope.TARGET_WEIGHT, rate_digest(SIZES, RATES)) in manifest
    hydrated = defaults.from_manifest({k: v for k, _, v in manifest}).tiered_moe_offload
    assert hydrated.offload_only
    hydrated.validate(context)
    with pytest.raises(UsageError, match="missing placement digests"):
        defaults.from_manifest({"offload_placement_profile": str(path)})
    identity = TieredMoeAttachment.identity_fields_for(group)
    assert identity == TieredMoeAttachment.identity_fields_for(hydrated)
    assert identity["tiered_moe_placement_sha256"] == digest
    assert identity["tiered_moe_placement_rate_sha256"] == rate_digest(SIZES, RATES)

    attached = TieredMoeAttachment.configure(
        group, model_tag="deepseek41", num_layers=2, num_experts=3, hidden_size=5120, intermediate_size=2304,
        top_k=2, kernel_cache=tmp_path, external_experts=True,
    )
    write_profile(path, layer_weights=[2, 1])
    new = defaults.resolve(args, None, "", context).tiered_moe_offload
    assert identity != TieredMoeAttachment.identity_fields_for(new)
    with pytest.raises(ValueError, match="changed"):
        attached.bind_routers((), device="cuda", core_storage=None)


def test_static_placement_optimum():
    sizes = np.asarray(SIZES)[RATES]
    counts = np.array([[2, 5, 3], [12, 5, 1]])
    benefits = sizes * counts
    masks = np.array(list(product([False, True], repeat=sizes.size))).reshape(-1, *sizes.shape)
    bytes_needed = (sizes * masks).sum(axis=(1, 2))
    for budget in range(4096, int(sizes.sum()), 4096):
        optimum = (benefits * masks[bytes_needed <= budget]).sum(axis=(1, 2)).max()
        mask = select_experts(sizes, counts, budget)
        assert sizes[mask].sum() <= budget
        assert benefits[mask].sum() == optimum


@pytest.mark.parametrize("world", [1, 2])
def test_disjoint_placement_fit(tmp_path, world):
    sizes = np.asarray(SIZES)[RATES]
    sidecar = hashlib.sha256(sizes.tobytes()).hexdigest()
    manifest = {
        "format": "trellismx_p8_rate_grouped", "world_size": world, "rate_bytes": SIZES,
        "num_layers": 2, "num_experts": 3, "total_model_bytes": int(sizes.sum()),
        "sidecar_manifest_sha256": sidecar,
    }
    (tmp_path / "extents_manifest.json").write_text(json.dumps(manifest))
    offset = 0
    with (tmp_path / "directory.bin").open("wb") as directory:
        for size in sizes.flat:
            directory.write(struct.pack("<IIQQ", 0, 0, offset, size))
            offset += size

    def stats(name, prompt, counts):
        path = tmp_path / name
        path.write_text(json.dumps({
            "sidecar_manifest_sha256": sidecar,
            "prompt_sha256": [hashlib.sha256(prompt).hexdigest()],
            "tokens": 20,
            "counts": counts,
        }))
        return path

    train = stats("train", b"train", [[2, 5, 3], [12, 5, 1]])
    heldout = stats("heldout", b"test", [[2, 3, 1], [4, 2, 1]])
    first = tmp_path / "first.json"
    report = fit(tmp_path, train, heldout, 6 * 4096, 1, first)
    assert report["fit_static"]["heldout_miss_bytes"] == (2 + 1 + 2 * 2 + 1) * 4096
    assert report["baseline_static"]["heldout_miss_bytes"] == (3 * 2 + 2 * 2 + 1) * 4096
    assert report["fit_static"]["training_miss_bytes"] == report["static_training_min_miss_bytes"]
    profile = PlacementProfile.read(first)
    profile.check_rates(SIZES, RATES, world_size=world)
    profile.check_rates([world * size for size in SIZES], RATES)
    shares = tmp_path / "shares.json"
    result = fit(tmp_path, train, heldout, 6 * 4096, 1, shares, shares_only=True)
    assert result["fit_static"] == report["shares_static"]
    assert PlacementProfile.read(shares).layer_weights == PlacementProfile.read(first).layer_weights
    assert PlacementProfile.read(shares).priority_order == ((0, 1, 2), (0, 1, 2))
    changed = stats("other", b"test", [[0, 0, 0], [0, 0, 7]])
    second = tmp_path / "second.json"
    other = fit(tmp_path, train, changed, 6 * 4096, 1, second)
    assert report["fit_static"]["heldout_miss_bytes"] != other["fit_static"]["heldout_miss_bytes"]
    assert first.read_bytes() == second.read_bytes()
    overlap = stats("overlap", b"train", [[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="prompt overlap"):
        fit(tmp_path, train, overlap, 6 * 4096, 1, tmp_path / "overlap.json")
    bad = stats("bad", b"distinct", [[1, 2, 3], [4, True, 6]])
    with pytest.raises(ValueError, match="nonnegative integer"):
        fit(tmp_path, bad, heldout, 6 * 4096, 1, tmp_path / "bad.json")
    manifest["sidecar_manifest_sha256"] = hashlib.sha256(b"other").hexdigest()
    (tmp_path / "extents_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="same sidecar"):
        fit(tmp_path, train, heldout, 6 * 4096, 1, tmp_path / "mismatch.json")
