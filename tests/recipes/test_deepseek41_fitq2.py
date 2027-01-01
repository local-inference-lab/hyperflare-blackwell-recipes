# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for DeepSeek V4.1 FITQ 2.0 sidecar policy, guards, and runtime scaffolding."""

from __future__ import annotations

from dataclasses import fields, replace
import fnmatch
from pathlib import Path
import tomllib
from types import SimpleNamespace

import pytest

from hyperflare_recipes.components.fitq2_experts import Fitq2PreparedExperts, PreparedFitq2RoutedExperts
from hyperflare_recipes.recipes.deepseek41 import prepared_weights, recipe
from ignition import planning
from ignition.errors import UsageError
from ignition.parameters import ParameterContext
from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS


def _fitq2_checkpoint():
    base = recipe.RECIPE.checkpoints[0]
    fitq2_device_bytes = 190 << 30
    base_fields = {f.name: getattr(base, f.name) for f in fields(base)}
    base_fields.update(
        device_bytes=fitq2_device_bytes,
        scale_compressed_device_bytes={"csf": fitq2_device_bytes},
        ranks=recipe._rank_costs_table(3_043_840, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
        plain_ranks=recipe._rank_costs_table(2_841_088, low_overhead_worlds=(1, 2), worlds=(1, 2, 3, 6)),
    )
    return recipe.DeepSeek41Checkpoint(
        **base_fields,
        fitq2_sidecar_bytes=165 << 30,
    )


def _ctx(gpus, world_size, params, ckpt):
    return ParameterContext(
        recipe=recipe.RECIPE,
        checkpoint=ckpt,
        root=params,
        defaults=recipe.RECIPE.parameters,
        gpus=tuple(gpus),
        world_size=world_size,
        explicit_flags=frozenset(),
    )


def test_fitq2_rejects_sm103_and_mixed_host_selects_sm120() -> None:
    ckpt = _fitq2_checkpoint()
    params = replace(recipe.RECIPE.parameters, max_concurrency=4, speculation=None, reserve_bytes=6 << 30)
    sm120 = lambda i: planning.Gpu(i, "RTX PRO 6000", f"GPU-SM120-{i}", 128 << 30, 120 << 30, (12, 0))
    sm103 = lambda i: planning.Gpu(i, "NVIDIA B300", f"GPU-SM103-{i}", 256 << 30, 240 << 30, (10, 3))

    selected = planning.plan(recipe.RECIPE, ckpt, (sm120(0), sm120(1), sm103(2)), parameters=params)
    assert tuple(gpu.index for gpu in selected.gpus) == (0, 1)
    selected_head = planning.plan(recipe.RECIPE, ckpt, (sm103(0), sm120(1), sm120(2)), parameters=params)
    assert tuple(gpu.index for gpu in selected_head.gpus) == (1, 2)

    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, (sm103(0), sm103(1)), parameters=params)
    with pytest.raises(UsageError, match="SM103"):
        planning.plan(recipe.RECIPE, ckpt, (sm120(0), sm120(1), sm103(2)), selected=(0, 2), parameters=params)

    # adjust_headroom_bytes must disqualify SM103 probes on mixed hosts for FITQ 2.0.
    mixed = (sm120(0), sm120(1), sm103(2))
    ctx = _ctx(mixed, 2, params, ckpt)
    assert params.adjust_headroom_bytes(0, ctx) == max(gpu.free_bytes for gpu in mixed) + 1


def test_fitq2_sm120_pcie_tp3_does_not_take_mxfp4_tight_resident_policy() -> None:
    ckpt = _fitq2_checkpoint()
    params = replace(recipe.RECIPE.parameters, speculation=None)
    gpus = tuple(
        planning.Gpu(i, "RTX PRO 6000", f"GPU-SM120-{i}", 96 << 30, 92 << 30, (12, 0))
        for i in range(3)
    )
    policy = params.resolve_policy(_ctx(gpus, 3, params, ckpt))
    assert policy.memory.tight_vram_export is False
    assert policy.memory.embed_host is False


def test_fitq2_rejects_rebuild_and_prepared_weight_catalog_fail_closed() -> None:
    ckpt = _fitq2_checkpoint()
    plan = SimpleNamespace(
        parameters=recipe.RECIPE.parameters, speculation=None, checkpoint=ckpt,
    )
    with pytest.raises(UsageError, match="FITQ 2.0"):
        recipe.rebuild(None, plan, compile_forwards=False, kernel_cache=None, progress=None)
    plan_a16 = SimpleNamespace(
        parameters=replace(recipe.RECIPE.parameters, fitq2_a16_decode=True),
        speculation=None, checkpoint=recipe.RECIPE.checkpoints[0],
    )
    with pytest.raises(UsageError, match="FITQ 2.0"):
        recipe.rebuild(None, plan_a16, compile_forwards=False, kernel_cache=None, progress=None)

    catalog = SimpleNamespace(external_extents=False, views=["weights.0.experts.stream_slab"])
    with pytest.raises(ValueError, match="FITQ 2.0"):
        prepared_weights._validate_supported_source_catalog(catalog)


def test_fitq2_prepared_experts_declares_persistent_weight_container() -> None:
    key = f"{Fitq2PreparedExperts.__module__}.{Fitq2PreparedExperts.__qualname__}"
    assert CONTAINER_FIELDS[key] == ("stream_slab", "s_row_slab", "signs_slab", "descs")


def test_fitq2_prepared_routed_experts_reserves_scratch_arena_and_rejects_unknown_kwargs() -> None:
    import torch
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cpu")
    slabs = Fitq2PreparedExperts(
        layer=0, rank=0, world_size=1, num_experts=2, hidden_size=128,
        local_intermediate_size=128, top_k=1, swiglu_limit=10.0,
        gate_up_rot_in_log2=0, gate_up_in_signs_offset=-1,
        stream_slab=torch.zeros(16, dtype=torch.int32),
        s_row_slab=torch.zeros(16, dtype=torch.float32),
        signs_slab=torch.zeros(16, dtype=torch.int32),
        descs=torch.zeros((4, 32), dtype=torch.uint8),
    )
    source = torch.zeros((4, 128), dtype=torch.bfloat16)
    ids = torch.zeros((4, 1), dtype=torch.int32)
    weights = torch.ones((4, 1), dtype=torch.float32)
    output = torch.zeros((4, 128), dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)
    prepared = PreparedFitq2RoutedExperts(
        source, slabs, ids, weights, output,
        session=object(), name="fitq2.test", workspace=arena,
    )
    assert arena.nbytes >= prepared.scratch_nbytes
    assert prepared.scratch is not None and prepared.scratch.nbytes == prepared.scratch_nbytes
    with pytest.raises(TypeError, match="unexpected keyword"):
        prepared(bogus_argument=1)


def test_split_lagged_mhc_finalize_skips_b12x_prequant_query_for_fitq2_experts(monkeypatch) -> None:
    import torch
    from hyperflare_recipes.components import mhc_overlap

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("non-b12x FITQ 2.0 experts must not query b12x.moe.fused_moe.supports_prequant_mxfp8")

    monkeypatch.setattr("b12x.moe.fused_moe.supports_prequant_mxfp8", _forbidden)
    fake = SimpleNamespace(
        experts=SimpleNamespace(integrated_routing=False, accepts_prequant_mxfp8=False, plan=object()),
        tokens=1,
        emit_mxfp8=False,
        dense_projection=None,
        compile_post_y=False,
        device=torch.device("cpu"),
        _compile_and_load_sinkhorn=lambda: None,
        _finalized=False,
    )
    mhc_overlap.SplitLaggedMHC._finalize(fake)
    assert fake.emit_mxfp8 is False
    assert fake.experts is None


def test_fitq2_prepared_experts_gate_up_in_signs_views_and_bounds() -> None:
    import torch

    signs = torch.arange(20, dtype=torch.int32)
    rot = Fitq2PreparedExperts(
        layer=0, rank=0, world_size=1, num_experts=2, hidden_size=128,
        local_intermediate_size=128, top_k=1, swiglu_limit=10.0,
        gate_up_rot_in_log2=7, gate_up_in_signs_offset=8,
        stream_slab=torch.zeros(16, dtype=torch.int32),
        s_row_slab=torch.zeros(16, dtype=torch.float32),
        signs_slab=signs,
        descs=torch.zeros((4, 32), dtype=torch.uint8),
    )
    assert rot.signs_slab_head.shape == (1,)
    assert rot.gate_up_in_signs.shape == (4,)
    assert torch.equal(rot.gate_up_in_signs, signs[8:12])

    unrot = Fitq2PreparedExperts(
        layer=0, rank=0, world_size=1, num_experts=2, hidden_size=128,
        local_intermediate_size=128, top_k=1, swiglu_limit=10.0,
        gate_up_rot_in_log2=0, gate_up_in_signs_offset=-1,
        stream_slab=torch.zeros(16, dtype=torch.int32),
        s_row_slab=torch.zeros(16, dtype=torch.float32),
        signs_slab=signs,
        descs=torch.zeros((4, 32), dtype=torch.uint8),
    )
    assert unrot.gate_up_in_signs.shape == (0,)

    with pytest.raises(ValueError, match="exceeds signs_slab length"):
        Fitq2PreparedExperts(
            layer=0, rank=0, world_size=1, num_experts=2, hidden_size=128,
            local_intermediate_size=128, top_k=1, swiglu_limit=10.0,
            gate_up_rot_in_log2=7, gate_up_in_signs_offset=18,
            stream_slab=torch.zeros(16, dtype=torch.int32),
            s_row_slab=torch.zeros(16, dtype=torch.float32),
            signs_slab=signs,
            descs=torch.zeros((4, 32), dtype=torch.uint8),
        )


def test_fitq2_functional_make_fx_does_not_cache_scratch_and_skips_arena_finalize(monkeypatch) -> None:
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx
    from ignition.preparation.scratch import ScratchArena
    import ignition.preparation.tuning as tuning

    finalizers: list = []
    monkeypatch.setattr(tuning, "register_finalizer", lambda _session, cb, workspace=None: finalizers.append(cb))

    device = torch.device("cpu")
    slabs = Fitq2PreparedExperts(
        layer=0, rank=0, world_size=1, num_experts=2, hidden_size=128,
        local_intermediate_size=128, top_k=1, swiglu_limit=10.0,
        gate_up_rot_in_log2=7, gate_up_in_signs_offset=0,
        stream_slab=torch.zeros(16, dtype=torch.int32),
        s_row_slab=torch.zeros(16, dtype=torch.float32),
        signs_slab=torch.zeros(16, dtype=torch.int32),
        descs=torch.zeros((4, 32), dtype=torch.uint8),
    )
    source = torch.zeros((4, 128), dtype=torch.bfloat16)
    ids = torch.zeros((4, 1), dtype=torch.int32)
    weights = torch.ones((4, 1), dtype=torch.float32)
    output = torch.zeros((4, 128), dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)

    prepared = PreparedFitq2RoutedExperts(
        source, slabs, ids, weights, output,
        session=object(), name="fitq2.func", workspace=arena,
    )
    prepared.functional(session=object())

    # Simulate a frozen/trimmed arena where views() must not be called for functional experts.
    def _forbidden_views(*_args, **_kwargs):
        raise AssertionError("functional PreparedFitq2RoutedExperts finalizer must not slice ScratchArena")

    monkeypatch.setattr(arena, "views", _forbidden_views)
    for cb in finalizers:
        cb()
    assert prepared.scratch is None

    # Tracing with make_fx (fake mode, matching AOT/Dynamo) must not latch a FakeTensor onto prepared.scratch.
    from torch._subclasses.fake_tensor import FakeTensorMode

    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    with fake_mode:
        gm = make_fx(lambda x, r_ids, r_w: prepared(x, r_ids, r_w))(
            fake_mode.from_tensor(source),
            fake_mode.from_tensor(ids),
            fake_mode.from_tensor(weights),
        )
    assert gm is not None
    assert prepared.scratch is None


def test_pyproject_packages_fitq2_cuda_sources() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = data["tool"]["setuptools"]["package-data"]["hyperflare_recipes.components.fitq2_moe_kernel"]
    root = repo_root / "hyperflare_recipes/components/fitq2_moe_kernel"
    expected_files = [
        str(p.relative_to(root))
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in (".cu", ".cuh", ".cpp")
    ]
    assert expected_files
    for rel_file in expected_files:
        assert any(fnmatch.fnmatch(rel_file, pat) for pat in patterns), (
            f"fitq2_moe_kernel package-data {patterns!r} does not match {rel_file!r}"
        )
